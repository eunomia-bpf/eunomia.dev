# Why can installing the TLS ULP on a socket that is in a sockmap make close spin forever, and who is allowed to win that race?

**Short answer:** because the two protections on that combination guard
different moments. Adding a socket to a sockmap refuses a socket that already
has a ULP, and configuring TLS *keys* refuses a socket that already has a
psock — but nothing refuses the lightweight step between them: loading the
TLS ULP itself, before any keys are set. The kernel-side path that takes that
step runs under the socket lock, while a BPF program can enroll a socket into
a sockmap without ever taking that lock, so the two checks can pass on
opposite sides of a genuine race. When the socket then leaves the map, the
psock teardown restores only the callbacks it remembers, which are from
before the ULP existed, and the mismatch can leave the teardown walking the
same close path forever. The proposed fix does not add another check on the
TLS side; it moves the boundary into the ULP installation itself: set the
ULP pointer under the callback lock, before the ULP's own initialization
runs, and refuse when a psock is already there.

## The mechanism

### 1. Two protections, and the gap between them

A TCP socket can carry two independent layers: a ULP (upper-level protocol,
such as TLS) attached with `setsockopt(TCP_ULP, "tls")`, and a psock — the
`struct sk_psock` the kernel attaches when a socket enters a sockmap or
sockhash. The two are mutually exclusive by design, and each side has its own
guard:

- `sk_psock_init()`, in `net/core/skmsg.c`, runs under the callback lock and
  refuses the socket outright if a ULP is already installed:

```c
	write_lock_bh(&sk->sk_callback_lock);

	if (sk_is_inet(sk) && inet_csk_has_ulp(sk)) {
		psock = ERR_PTR(-EINVAL);
		goto out;
	}
```

- The TLS key configuration path, `do_tls_setsockopt_conf()` in
  `net/tls/tls_main.c`, refuses a socket that already has a psock:

```c
	/* TLS and sockmap are mutually exclusive. A socket already in a
	 * sockmap (i.e. with a psock attached) cannot be upgraded to TLS.
	 * sockmap rejects TLS sockets already (see sk_psock_init()).
	 */
	rcu_read_lock();
	if (sk_psock(sk)) {
		rcu_read_unlock();
		return -EINVAL;
	}
	rcu_read_unlock();
```

The gap is the step between them: installing the ULP. `setsockopt(TCP_ULP)`
takes the socket lock and calls `tcp_set_ulp()`; on success, `__tcp_set_ulp()`
publishes the ULP pointer only after the ULP's own `init()` has completed:

```c
	err = ulp_ops->init(sk);
	if (err)
		goto out_err;

	icsk->icsk_ulp_ops = ulp_ops;
```

TLS's `init()` swaps `sk->sk_prot` and later arms `tls_write_space()` in
place of the socket's own write-space callback — the psock, meanwhile,
remembers `saved_write_space` and `sk_proto` from the moment it was attached.
A check placed in the ULP path has to decide *where* between these steps it
runs, and a check placed on the TLS side has to race against a sockmap writer
that does not take the socket lock at all.

### 2. Why the sockmap side can win the race

The thread that fixes this, and the earlier commit that split the two
protections, both state the asymmetry plainly: sockmap enrollment from a BPF
program does not take the socket lock. The original 2022 commit that moved
the ULP check into `sk_psock_init()` explains the ordering requirement it was
fixing: if the psock is allowed to attach while a ULP is present, the psock
destruction path calls the ULP update helper with the ULP's own protocol as
the "original" protocol, "which will most likely result in the ULP looping its
callbacks." The 2026 fix for the remaining gap keeps the same shape and adds
the missing direction: publish `icsk_ulp_ops` *before* `init()` runs, under
`sk->sk_callback_lock`, and only when no psock exists; `sk_psock_init()`
checks for the ULP under that same lock, so the two sides serialize on one
lock instead of each trusting its own.

The lock choice is not incidental. The callback lock is the one lock both
sides already hold when they publish their marker: the psock attaches under
it, and the ULP pointer must now publish under it, so whichever side gets
there second sees the first side's marker and returns an error
(`-EBUSY` from the ULP side, `-EINVAL` from the psock side).

### 3. What the teardown actually loses

The hang is in `sock_map_close()`, in `net/core/sock_map.c`:

```c
retry:
	lock_sock(sk);
	rcu_read_lock();
	psock = sk_psock_get(sk);
	if (likely(psock)) {
		saved_close = psock->saved_close;
		sock_map_remove_links(sk, psock);
		rcu_read_unlock();
		sk_psock_stop(psock);
		release_sock(sk);
		cancel_delayed_work_sync(&psock->work);
		sk_psock_put(sk, psock);
		...
	} else {
		saved_close = READ_ONCE(sk->sk_prot)->close;
		...
	}

	saved_close(sk, timeout);
```

The psock restores what it saved. For a TCP socket whose psock had a verdict
or parser program, `tcp_bpf_update_proto()` — in `net/ipv4/tcp_bpf.c` — is
the restore path, and it branches on exactly the state the race corrupted:

```c
	if (restore) {
		if (inet_csk_has_ulp(sk)) {
			WRITE_ONCE(sk->sk_prot->unhash, psock->saved_unhash);
			tcp_update_ulp(sk, psock->sk_proto, psock->saved_write_space);
		} else {
			WRITE_ONCE(sk->sk_write_space, psock->saved_write_space);
			sock_replace_proto(sk, psock->sk_proto);
		}
		return 0;
	}
```

The ULP-aware branch exists precisely so the restore cooperates with a ULP
that was there *first*: it routes the write-space callback through
`tcp_update_ulp()` rather than writing the socket field directly. A ULP that
arrived *after* the psock never went through this cooperation: the fix's
cover letter describes the residue — the write-space callback is not
restored, and when the map carries an `sk_skb` program the protocol pointer
is not either. The close path then walks a `close` pointer that leads back
into the sockmap teardown rather than out of it, and the worker spins.

The current tree carries the ULP-cooperation branch because the combination
was *supported* once: TLS-over-sockmap used to work, was then rejected as
"latent bugs … definitely exploitable" with nobody found using it, and the
dead TLS-side update helpers (`tls_update()`, `tcp_update_ulp()`, and the
psock check in TLS) are what the fix now removes entirely. The history is
the answer to "why is the teardown so tangled": each layer still carries
compatibility code for the era when the other layer could arrive in either
order, and the fix's cleanup removes the direction that no longer exists.

## Verification and debugging path

1. **Reproduce the ordering, not the symptom.** The fix's series covers it
   with a selftest: put a socket into a sockmap, then attempt
   `setsockopt(TCP_ULP, "tls")` on it and expect failure. Before the fix
   lands, that setsockopt succeeds on a stock kernel — the reproduction of
   the bug is the *successful* ULP install, followed by removing the socket
   from the map and closing it.
2. **Distinguish the three errors.** `setsockopt(TCP_ULP)` returning
   `-EBUSY` is the fixed kernel refusing the ULP on a psock socket; the
   key-configuration step returning `-EINVAL` for the same socket is the
   older keys-only guard. If you see the keys error but not the ULP error on
   a socket you believe is in a map, you are on an unfixed kernel.
3. **Read the hang where it lives.** A close that never returns with a
   sockmap plus a TLS ULP on the same socket should be reported with the
   worker's kernel stack: the loop is in the sockmap close path, not in TLS
   or the application.
4. **Do not enroll sockets from arbitrary packet paths.** The kernel-side
   writer that makes the race real is a BPF program adding a socket to a
   sockmap without the socket lock. Enrollment from control-plane code, or
   from the documented `BPF_PROG_TYPE_SOCK_OPS` path, keeps the ordering
   decisions in one place; the TC-path insertion question has its own
   separate hazards documented earlier on this site.

## Limitations

- The fix described here is a patch series under review at the time of
  writing, not merged behavior: on a stock kernel today, the ULP install
  succeeds and the hang is real. The selftest in the series asserts the
  rejection, so a fixed kernel will fail the setsockopt instead.
- The fix's cleanup deletes the TLS-side cooperation helpers because the
  only ordering that needed them (ULP first, psock second, then restore)
  becomes impossible. A kernel between the 2026 rejection commit and this
  fix still carries both halves of the old cooperation code, which is why
  reading an intermediate tree can suggest the combination is partially
  supported when it is not.
- The race window itself is narrow: it requires a sockmap enrollment to
  interleave with a ULP install on the same socket from contexts with
  different locking. It is not a general statement that sockmap operations
  race with all socket options.
- Anonymity of sources is deliberate: the mechanism comes from a public
  mailing-list thread and public kernel history; this page quotes the code,
  not the participants.

## References

- [BPF mailing list thread: reject a ULP on a socket with a psock](https://lore.kernel.org/bpf/20261204061110.1929596-1-rhkrqnwk98@gmail.com/T/) — the v2 fix series: the psock teardown residue, the EBUSY rejection, publishing the ULP pointer under the callback lock before init, and the removal of the dead TLS-side helpers.
- [The psock attach guard in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/skmsg.c) — `sk_psock_init()` refusing a socket with a ULP under `sk_callback_lock`, and the saved callbacks the psock carries.
- [The ULP installation path in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp_ulp.c) — `tcp_set_ulp()` requiring the socket lock, and `__tcp_set_ulp()` publishing `icsk_ulp_ops` after the ULP's `init()`.
- [The TLS keys guard in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/tls/tls_main.c) — `do_tls_setsockopt_conf()` refusing a psock socket, and the write-space callback swap on the configuration path.
- [The sockmap close loop in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock_map.c) — `sock_map_close()` with its retry loop and the saved-close restore.
- [The TCP psock restore path in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp_bpf.c) — `tcp_bpf_update_proto()` branching on `inet_csk_has_ulp()` and routing the write-space restore through `tcp_update_ulp()`.
- [The setsockopt entry point in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp.c) — `TCP_ULP` option handling under the socket lock.
- [The commit rejecting the TLS and sockmap combination](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=460e6486617c) — why key configuration was made to refuse a psock: the exploitability of the integration and the race with a sockmap that does not hold the socket lock.
- [The commit redoing the psock versus ULP protection check](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=e34a07c0ae39) — the earlier ordering fix: why the psock must fail at `sk_psock_init()` rather than at protocol-update time.
- [The sockmap map documentation](https://docs.kernel.org/bpf/map_sockmap.html) — what the kernel documents about sockmap insertion and program attachment.

## Community discussion today

Coverage: two archive-opted Slack workspaces (three allowlisted channels)
were read through the approved read-only archive and held no message in either
the 24-hour or the 7-day window, so that side is quiet rather than unread. The
two allowlisted Discord workspaces (ten channels) could not be read — the
visible web client has no active session — so their activity is a coverage
gap, not silence. The public r/eBPF page was blocked by a platform
network-security wall and could not be read; recorded as a gap, not as no
content. The bpf mailing list archive, read as a public web page, supplied the
question above and the rest of this section; its daily window held roughly two
dozen thread roots, most of them patch series in review.

**The question of the day (this page's anchor).** The sockmap-versus-ULP
series above was the day's most active new fix, and it closed a loop the
community had already visited twice: the 2022 commit that first ordered the
two protections, and the 2026 commit that gave up on the combination
entirely. What the thread adds is the third leg — the missing direction of
the check, placed where both sides serialize on one lock — and a cleanup that
deletes the TLS-side cooperation helpers the old orderings required. The
practical reading for anyone using kTLS near sockmaps: on today's kernels the
mutual exclusion is keys-versus-psock, not ULP-versus-psock, and the
selftest in the series is the exact probe to run before trusting a kernel
with the combination.

**CO-RE enum values that no longer fit the instruction.** A libbpf series
handles the case where a relocated enumerator's target value does not fit in
the 32-bit immediate the compiler now emits: clang learned to load a 32-bit
relocated enum value with a single move instruction (sign-extending for a
signed enumerator, zero-extending for an unsigned one) instead of a 64-bit
literal load, and libbpf had been patching the immediate with the low 32
bits without checking that the target value fits. An out-of-range target
value was silently truncated — a program that runs, with a wrong value. The
fix poisons the instruction, exactly as a missing enumerator is handled
today, so the program is rejected only if the instruction is reachable. For
CO-RE users this is the second enum-value boundary in a month, and the same
advice as the earlier page applies: keep enum relocations to values that
are small, and treat any enum relocation of a value above 31 bits as
something to check on the actual loader version in use.

**A vhost worker that spins on one malformed packet.** A vhost-net fix
addresses the batched transmit path: when building an XDP buffer fails with
an error a retry cannot fix — the named case is a checksum offset beyond
the packet, giving `-EINVAL` — the worker puts the descriptor back and
retries the identical packet immediately, forever, taking a full CPU and
stopping the queue. The fix drops the packet on `-EINVAL` and `-EFAULT` as
the non-batched path already does, and keeps the retry only for `-ENOMEM`,
where nothing has been copied yet. The general diagnostic for anyone running
virtio workloads behind an XDP-enabled backend: a stuck vhost worker at 100
percent CPU with no progress is worth reading as a data-plane error loop
before it is read as a scheduling problem.

**Tail-call context bounds, now with patches.** The report that a program
reachable through a program array can read past the context buffer its
caller was verified against — covered on this site yesterday as a
patch-less report — returned today carrying a two-patch fix: give a
raw-tracepoint test-run program the largest context the type allows, and
add a selftest for the padded context. The maintainer-side boundary stands
(the gap only moved once patches appeared), and the fix direction — size
the context to the type, not to the caller — is the one the report
proposed.

**The per-file SCM_RIGHTS verdict continues.** Yesterday's anchor thread
moved again: the downstream demand was restated with the concrete motivating
example (services that must accept some file descriptors but never certain
file types, with FUSE files named), and the design discussion converged on
a per-slot sentinel for dropped descriptors that preserves ordering, plus a
non-failure flag so receivers can distinguish "some were dropped" from
error. The series author asked for concrete usage examples to justify the
feature and avoid review churn; the answer sketched request filtering on
socket and pidfd xattrs as a second use beyond security. The gap this site
documented yesterday — no hook today judges individual files at send time
— is unchanged, and the BPF-only successor series is still promised rather
than posted.

**Map freeze ordering, revisited as a barrier problem.** A single-patch fix
for read-only maps fences both sides of the frozen-flag check: the updater
needs a full barrier between incrementing the write count and reading the
frozen flag, and the verifier-side reader needs one before re-reading. The
unfenced window lets a racing write land after the freeze — reintroducing a
constant-scalar TOCTOU an older commit closed. For anyone reasoning about
read-only map guarantees, the lesson generalizes: "frozen" is a two-party
protocol, and each party's ordering obligation must be written down, not
assumed from the lock on the other side.
