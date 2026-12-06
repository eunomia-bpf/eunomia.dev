# Why can no BPF hook today reject one passed file descriptor on the AF UNIX send path, and what must a per-file send verdict guarantee?

**Short answer:** because every hook that runs on the send path judges the
whole message, not the files inside it, and every hook that judges individual
files runs only after the kernel has already queued them to the receiver. A
datagram or seqpacket `sendmsg()` runs the receiver's socket filter — and with
it any BPF LSM attached to the receive-side skb hook — but that filter can only
drop the entire skb: the sender still sees success, and a program that wanted
to accept one file and refuse another has no way to say so. The stream send
path runs no filter at all; its only gate on descriptor passing is the
all-or-nothing `SO_PASSRIGHTS` socket option. On the receive side, a BPF LSM
attached to the file receive hook does judge each file, and since the
`SO_RIGHTS_NOTRUNC` socket option it can even report the refusal per slot —
but by then the file is already queued, the receiver may hold its last
reference, and the refuse-and-release work happens in the receiver's context.
What a send-path per-file verdict has to guarantee, and what today's hooks
cannot express, is the combination the current revival thread spells out: the
rejected file is dropped in the sender's context *before* it is queued and
*before* inflight accounting counts it, while the receiver sees a sentinel in
that slot instead of a silently shortened array.

## The mechanism

### 1. Where descriptors get attached, and where the queue decisions live

A `SCM_RIGHTS` control message is collected from the send buffer into an
`scm_cookie`, and `unix_scm_to_skb()` moves the file list onto the skb. In
`net/unix/af_unix.c` that is one call per skb, with a guard so the fds ride
only the first skb of a stream message:

```c
	err = unix_scm_to_skb(&scm, skb, !fds_sent);
```

Inside, `unix_attach_fds()` enforces the only global limit on the send path —
the inflight count against `RLIMIT_NOFILE`, returning `ETOOMANYREFS` — and
hands the list to the skb. Up to 253 files fit in one message
(`SCM_MAX_FD`). From this moment the skb, not the sender's control message,
is what carries the files.

### 2. The datagram send path: a whole-skb verdict, after the files are aboard

For datagram and seqpacket sockets, `unix_dgram_sendmsg()` is the one path
that consults a receiver-side policy in the sender's context:

```c
	if (sk_filter(other, skb) < 0) {
		/* Toss the packet but do not return any error to the sender */
		err = len;
		goto out_sock_put;
	}
```

`sk_filter()`, in `net/core/filter.c`, runs three things in order: the cgroup
ingress program for the receiver, the LSM receive-side skb hook, and the
socket filter attached with `SO_ATTACH_FILTER` — the classic BPF or BPF
program attached to the receiving socket. Two properties of this call matter
for descriptor filtering:

- **It runs after `unix_scm_to_skb()`**, so a program there can observe the
  skb's file list (`UNIXCB(skb).fp`) and the receiving socket. A BPF LSM
  attached to the `socket_sock_rcv_skb` hook — the LSM hook behind
  `security_sock_rcv_skb()` inside `sk_filter()` — is the one existing
  combination that sees both the receiver and the queued files at send time.
- **Its verdict is per-skb and total.** The kernel drops the whole packet, the
  comment in the source states the sender sees success, and the per-file
  decision never existed. A program that wants "accept the socket, refuse the
FUSE file" cannot express it.

### 3. The stream send path: no policy at all

`unix_stream_sendmsg()` has no `sk_filter()` call. The only check touching
descriptor passing is:

```c
		if (UNIXCB(skb).fp && !other->sk_scm_rights) {
			unix_state_unlock(other);
			err = -EPERM;
			goto out_free;
		}
```

`sk_scm_rights` is the `SO_PASSRIGHTS` socket option, handled in
`net/core/sock.c`. It defaults to enabled for unix sockets and is
all-or-nothing: a receiver that clears it refuses *every* message carrying
fds, losing the ability to accept any of them. The out-of-band path
(`queue_oob()`) does the same check. So on stream sockets, the only
per-file-relevant hook that could run in the sender's context does not run,
and what remains is a boolean.

### 4. The receive side: per-file, but too late

When the receiver dequeues the message, `scm_recv_unix()` calls
`scm_detach_fds()`, which loops over the file list and, for each file, calls
`scm_recv_one_fd()` in `net/core/scm.c`:

```c
	error = security_file_receive(f);
	if (error)
		return notrunc ? put_user(error, ufd) : error;
```

`security_file_receive()` is the LSM hook `file_receive`, and a BPF LSM
program can attach to it; it runs once per file. With
`SO_RIGHTS_NOTRUNC` set on the receiving socket, a refusal writes the error
number into that fd slot and keeps the array's length; without it, the array
is truncated and `MSG_CTRUNC` is set, which most userspace treats as a hard
failure. So per-slot refusal exists — but the refuse happens in the
receiver's context, and the file has already traveled: it was queued, it may
hold the last reference after the sender closed it, and the receiver must
release it. The thread's security argument is that this gap is not just
inconvenient: being forced to accept and then release files a policy wanted
to refuse is a cleanup obligation a peer can impose on a service, and it is
the reason the discussion insists the verdict must run in `sendmsg()`
itself.

### 5. Why inflight accounting makes "queued" a one-way door

`scm_stat_add()` — called as each skb lands on the receive queue for every
socket type — is where the passed unix sockets enter the garbage collector's
world:

```c
	if (unlikely(fp && fp->count)) {
		atomic_add(fp->count, &u->scm_stat.nr_fds);
		unix_add_edges(fp, u);
	}
```

`unix_add_edges()`, in `net/unix/garbage.c`, adds graph edges for the passed
unix-socket files so the collector can detect cycles of inflight fds. Once
this runs, the file's lifecycle is accounted to the receive queue, and a
send-path rejection has to happen *before* it — otherwise the rejection would
be a receive-queue teardown, not a refusal. This is the second half of the
"too late" argument above: the receive-side hook not only runs late, the
costs it leaves behind (last-reference release, GC graph membership) are
exactly what a sender-context drop avoids.

## Verification and debug path

1. **Prove to yourself which hooks fire on your kernel.** Attach a trivial
   BPF LSM program to `socket_sock_rcv_skb` and one to `file_receive`, send
   an `SCM_RIGHTS` message over a datagram socket, then over a stream
   socket. The datagram send fires the first; the stream send fires neither;
   both receives fire the second. That asymmetry is the whole gap in one
   experiment.
2. **Confirm the silent-drop behavior.** With a socket filter (or an LSM
   program on the receive-side skb hook) returning a drop verdict, the
   sender's `sendmsg()` still returns the full length on a datagram socket,
   while the receiver's queue stays empty. Trace with a `kfunc`-free
   approach or a plain strace: no error on the send side is the documented
   behavior, not a bug in your program.
3. **Reproduce the receive-side cost.** Send a file, close it, and let an
   LSM program on `file_receive` refuse it: with `SO_RIGHTS_NOTRUNC` the
   slot shows the error number; without it the array truncates and
   `MSG_CTRUNC` appears. Watch the file object's release happen in the
   receiver's process context — the obligation the thread wants moved.
4. **Check your own policy against `SCM_MAX_FD`.** The per-message limit of
   253 files and the `RLIMIT_NOFILE` inflight guard are the only
   quantity-based gates on this path today; a policy that assumes a smaller
   bound must implement it in the program.

## Limitations

- Nothing in this answer is merged. The per-file send verdict is a design
  discussion on the mailing list — an LSM-based series from 2025 that stalled
  in review, now revived with a planned BPF-only successor that has not been
  posted at the time of writing. On any kernel you run today, the behavior is
  exactly the gap described: whole-skb or no verdict on send, per-file
  verdict only at receive.
- The proposed API has open questions the thread itself flags: the sentinel
  for dropped slots (`EBADF` in the slot with a new message flag, not
  `MSG_CTRUNC`), and the behavior for receivers that have not opted into
  holes in the array — the proposal fails such sends with `EPERM`, mirroring
  `SO_PASSRIGHTS`.
- The receive-side `file_receive` hook carries its own subtlety for policy
  writers: refusing there is a per-slot answer only with
  `SO_RIGHTS_NOTRUNC`, and the refusal still leaves the receiver holding the
  file's last reference.
- Anonymity of sources is deliberate: the design positions above come from a
  public mailing-list thread, and this page quotes the mechanisms, not the
  participants.

## References

- [BPF mailing list thread on filtering SCM_RIGHTS at sendmsg time](https://lore.kernel.org/bpf/20261205-wimpel-mitmachen-wachsen-c767aabe9f96@brauner/T/) — the revival of the 2025 BPF LSM series: the sender-side requirements, the sk_filter analysis, the per-file verdict design, and the planned BPF-only successor.
- [AF_UNIX implementation in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/unix/af_unix.c) — `unix_scm_to_skb()`, `unix_dgram_sendmsg()` with its `sk_filter()` call, `unix_stream_sendmsg()` with only the `SO_PASSRIGHTS` gate, and `scm_stat_add()`.
- [SCM helper layer in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/scm.c) — `scm_recv_one_fd()` with the `file_receive` LSM hook and the `SO_RIGHTS_NOTRUNC` slot behavior, and `scm_fp_copy()` with the 253-file limit.
- [The socket filter entry point in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — `sk_filter_trim_cap()`: cgroup ingress, the receive-side skb LSM hook, and the attached socket filter, one whole-skb verdict.
- [Socket options in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock.c) — `SO_PASSRIGHTS` as the all-or-nothing `sk_scm_rights` switch.
- [LSM hook definitions in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/lsm_hook_defs.h) — the three relevant hooks by name: `file_receive`, `unix_may_send`, and `socket_sock_rcv_skb`.
- [SCM_RIGHTS structures in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/scm.h) — `SCM_MAX_FD` and the `scm_fp_list` layout.
- [The unix garbage collector in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/unix/garbage.c) — `unix_add_edges()` and the inflight accounting a send-context drop must precede.

## Community discussion today

Coverage: two archive-opted Slack workspaces (three allowlisted channels) were
read through the approved read-only archive and held no message in either the
24-hour or the 7-day window, so that side is quiet rather than unread. The two
allowlisted Discord workspaces (ten channels) could not be read — the visible
web client has no active session — so their activity is a coverage gap, not
silence. The public r/eBPF page was blocked by a platform network-security
wall and could not be read; recorded as a gap, not as no content. The bpf
mailing list archive, read as a public web page, supplied the question above
and the rest of this section.

**The question of the day (this page's anchor).** A 2025 proposal to filter
descriptor passing with BPF LSM returned to the list after the downstream
init-system maintainers reported concrete demand: services that must accept
some fds but never certain file types, with FUSE files the named example, and
request filtering on sockets and pidfds via xattrs. The thread's arc today:
the original author asked what changed since the earlier review; a BPF
maintainer mapped what existing hooks already cover (the table of
`socket_sock_rcv_skb` and `file_receive` above); and the fs maintainer
closing the day wrote the per-file verdict design out in full — placement
after fd attach and before queueing, the `EBADF`-sentinel API, the refusal
of hole-sensitive receivers, and a BPF-only successor series promised soon.
The gap this column documents is live and moving.

**An xattr-setting kfunc that deadlocks itself.** A report showed a sleepable
LSM program hanging when it calls the kfunc that sets a dentry xattr, in two
scenarios: from the link LSM hook, where the path lookup already holds the
parent directory lock and the kfunc then takes the inode lock; and from a
file server calling getxattr, which holds the inode lock in shared mode while
the security hook for getxattr — reaching the same kfunc — tries to take it
exclusive. Both produce unkillable D-state tasks; lockdep caught only the
second. The writeup is a clean study of kfuncs whose implementations take
locks a caller may already hold: the fix belongs to the kfunc's contract, not
the program.

**may_goto state moves from shared per-CPU memory into a register.** A
7-patch series gives each program invocation its own loop-bound state for
the timed back-jump instruction: `r11` on x86-64, `x24` on arm64, the task
struct elsewhere. The bug being fixed is real and subtle — the old counter
lives in per-CPU memory shared by all invocations, so preemption between
two invocations of the same program can cancel a loop early or let one run
unbounded. The benchmarks in the cover letter (empty loop 1.81 to 0.29 ns
per iteration on Ice Lake) make the register also the faster answer. The
cost: programs that pass the state through subprograms via the current task
under tail calls, and a refusal of freplace on subprograms of programs that
use the instruction.

**The JIT predictor flush finds only the CPUs that ran BPF.** Systems with
isolated CPUs see latency spikes when classic BPF runs elsewhere on the
machine (the named background users: a network manager and seccomp), because
releasing JIT memory broadcasts a branch-predictor flush to every online
CPU. The two-patch series tracks which CPUs have actually executed BPF since
the last flush and flushes only those — the correctness argument being that
stale predictions for a reused JIT block can only exist on CPUs that ran the
old code. For anyone colocating latency-sensitive and BPF-using workloads,
this is the one to watch.

**A stripped-binary fix for symbol-based uprobes.** Uprobe multi-attach by
symbol fails with `ENOENT` on binaries that ship only a dynamic symbol table
(the named case: a distribution libc), because the loader returns the "no
static symbol table" error even when it found every requested symbol in the
dynamic table. The one-line fix clears the error when a table is absent but
the symbols were resolved. Symptom to remember: attach-by-name failing only
on stripped binaries, while the same symbols resolve with readelf.

**Weak typed kernel symbols without vmlinux BTF.** A libbpf series stops
forcing a vmlinux BTF load when an object declares weak typed ksym
references: today any typed ksym makes the loader demand vmlinux BTF, which
fails on kernels without BTF even when every weak reference will stay
unresolved and the object uses a custom BTF for relocations. The series
leaves weak typed ksyms unresolved instead; the discussion cites the
cilium/ebpf Go loader's precedent, and kfunc resolution still requires BTF.

**A weakly-ordered owner store in the BPF rbtree.** Formal analysis (not a
field report) found that the node-clearing helper nulls the owner field with
a plain store after unlinking; on another CPU, an add-to-another-tree
sequence can observe the null owner, link the node, and then see the late
owner store — making the node its own parent. The fix is a release store on
the owner field. Worth a line because it is the pattern, not the tree:
derived writes that publish ownership need release semantics even when the
data structure's own locking looks sufficient.

**Read-only map freeze order.** A fix pairs the update side
(increment-then-check) with the verifier's read side (check-then-increment)
so both orderings are fenced: the update side needs a full barrier after the
increment before reading the frozen flag, and the reader needs one before
re-reading. The unfenced window lets a write race the freeze and land after
it — the regression that reintroduces a constant-scalar TOCTOU an older
commit closed.

**A tail-call context bound checked only on the entry program.** A report
(with reproducer) shows three paths validating the context size of the
attached program but not of the programs reachable through a program array;
the named type lets the callee read far past the caller-sized buffer, with
KASAN splats attached. The reply it drew — that patch-less reports would be
ignored — is the maintainer-side boundary worth remembering; the gap itself
carries no fix yet.

**A modify-return program that returns an arbitrary value.** A report showed
a modify-return program on a security hook returning a non-error, non-zero
value (the example: 0x700000003) which truncates to 3 in the caller's error
check, becomes a fake error pointer, and is later dereferenced. Same
maintainer boundary as above: reports without patches get ignored. The
underlying rule for authors of such programs: the verifier's allowed return
set exists precisely to keep the value out of error-pointer interpretations.
