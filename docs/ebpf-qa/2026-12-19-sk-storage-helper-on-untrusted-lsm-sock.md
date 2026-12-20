# Why can a BPF LSM program put a half-built socket into a socket storage map, and what is the verifier unable to check here?

**Short answer:** because the two checks that stand between a program and that map
never look at the object. A socket-storage helper declares its socket argument as "a
pointer to a socket-common object", and the register type it accepts includes a plain
kernel pointer — the trusted flag is not part of the requirement. An LSM program's
arguments are exactly that plain pointer, with the trusted flag added only for hooks
that are not on a list of hooks whose arguments are known to be odd. So the verifier
verdict is the same for a socket taken from a healthy socket option hook and for one
handed over by a hook that fires while the socket is still being allocated, or while
it is being freed. A patch posted to the BPF mailing list today stops those two
helpers on the hooks named in that list, and the report attached to it shows what a
program can do with the pointer in the meantime: read a field of an object that is
not a socket yet, and publish a map entry that the kernel then throws away.

The deeper point is that this is not a missed check that some other check nearly
catches. The hook list was written for a different question — is this pointer allowed
to be NULL — and the argument that caused the worst symptom, the new socket inside a
clone, is never NULL. It is simply not finished.

## The mechanism

### 1. Two declarations, and the gap between them

The helper's argument type, from the socket-storage implementation:

```c
const struct bpf_func_proto bpf_sk_storage_get_proto = {
	.func		= bpf_sk_storage_get,
	...
	.arg1_type	= ARG_CONST_MAP_PTR,
	.arg2_type	= ARG_PTR_TO_BTF_ID_SOCK_COMMON,
	...
};
```

That argument type carries no trust modifier, and the verifier's list of register types
accepted for it is: `PTR_TO_SOCK_COMMON`, `PTR_TO_SOCKET`, `PTR_TO_TCP_SOCK`,
`PTR_TO_XDP_SOCK`, plain `PTR_TO_BTF_ID`, and `PTR_TO_BTF_ID` with the trusted flag.
The plain, untrusted kernel pointer is on that list. When an argument requires trust,
the verifier says so at load time with a message that names the argument; that test
is simply never reached here, because nothing about this argument asks for trust.

On the other side, an LSM program's arguments are typed from the hook's own BTF
prototype, and the trusted flag is added by one conditional:

```c
	info->reg_type = PTR_TO_BTF_ID;
	if (prog_args_trusted(prog))
		info->reg_type |= PTR_TRUSTED;
```

For an LSM program that conditional is "this hook is not in the untrusted set", and
the set is a short list of hooks whose arguments the kernel does not vouch for:
`sk_alloc_security`, `sk_free_security`, `task_free`, the file and namespace
allocation and release hooks, a few others. `sk_clone_security` is not on it today.

So on three socket hooks — the allocation hook, the release hook, and the clone hook —
a program receives a pointer that the verifier types as an ordinary socket-common
pointer, and may pass it to the two socket-storage helpers. The load succeeds, and the
load is the only thing the verifier can see.

### 2. The allocation and release hooks: the object is not a socket yet

The socket allocation path is short enough to read in one piece. The security hook runs
immediately after the slab allocation:

```c
	if (sk != NULL) {
		if (security_sk_alloc(sk, family, priority))
			goto out_free;

		if (!try_module_get(prot->owner))
			goto out_free_sec;
	}
```

Nothing has been initialized at that point: not the reference counter, not the locks,
not the state. On the release side the order is the mirror image, and which of the two steps comes
first is the whole story: the teardown function drops the socket's local storage part
way through, and the security hook runs later in the same chain, once the filters and
credentials are gone and just before the object goes back to its slab:

```c
#ifdef CONFIG_BPF_SYSCALL
	bpf_sk_storage_free(sk);
#endif
	...
	sk_prot_free(sk->sk_prot_creator, sk);   /* calls security_sk_free() inside */
```

A program on either hook therefore reads an object whose fields may hold anything the
previous occupant of the slab slot left. What the helper actually reads, in order:

1. the socket state, to decide whether this is a "full socket" — and that test passes
   for every state except the two time-wait and request states, so an uninitialized
   state byte is far more likely to say "yes" than "no";
2. the local-storage pointer of the socket, which is what a lookup walks;
3. on a create, the reference counter: the helper takes a reference only if the count
   is non-zero, and treats a zero count as "this socket is going away".

The report that started today's patch shows the first of these going wrong under KASAN: a
slab use-after-free, an eight-byte read inside the storage lookup, from a program attached
to the socket allocation hook, called during a socket clone in a TCP handshake. No
verifier rule was broken by that program, and the socket it was handed is a real, mapped,
freshly allocated object. The read that failed was of the address held by one of that
object's own fields: the local-storage pointer still contained whatever the previous
occupant of the slab slot had left there, and that storage had already been freed. At that
instant the object was not a socket in any useful sense.

One honest qualification: this is not a confidentiality hole for an ordinary user. An
LSM program is in the group of program types that cannot be loaded without the
performance-monitoring capability, and a holder of that capability can read kernel
memory directly. What the hole is made of is the verifier's own account: it is the
component that decides what a program may touch, and here it approves a call whose
behaviour depends on invariants nobody established.

### 3. The clone hook: a write the kernel throws away, and remembers

This is where the answer stops being about a bad read, because the program can also
write — and a write here has three outcomes, none of which is what the program asked
for. The clone path runs the hook and the socket's own bookkeeping in this order:

| step | what happens to the new socket |
| --- | --- |
| allocate and copy | `sock_copy()` memcpy's the two halves of the object, then calls the clone security hook at its end |
| just after | the local-storage pointer is set to NULL |
| later | storage is copied for maps that ask for it, and the copy clears the reference counter first |
| at the end | a write barrier, then the reference counter is set to 2 |

The kernel's own comment in the storage code says the middle part out loud: until the
clone finishes, the reference counter "holds whatever the slab object held before: no
reference can be had yet."

A create call made from the hook now depends on what the fresh slab slot happens to
contain:

| what the new socket's fields hold | what the helper does | the result |
| --- | --- | --- |
| the parent's storage pointer, copied by the memcpy | finds the parent's value, returns it | the program reads and writes the parent's entry, believing it belongs to the child |
| zero, because page init on allocation is on | no storage; the count is zero, so the create takes no reference | returns nothing, which is right by accident |
| a non-zero count from the previous occupant | takes a reference on it, publishes storage into the socket, then drops the reference | the pointer is published into a field the clone then overwrites with NULL |

The third row is the one that survives the clone. The map now has an entry whose owner
pointer is the new socket, and the new socket no longer knows about the entry. When the
socket dies, the teardown step that frees local storage reads a NULL pointer and frees
nothing; the entry's memory is released under the map's own accounting, and the
dangling owner is what a later map teardown trips over. The trace in the net-side
thread that has been working this same problem since early December is exactly that:
a use-after-free in the uncharge step, with the allocation stack naming the socket
clone and the free stack naming a map being freed from user space.

Why can the fix not be "mark that argument untrusted"? Because of section 1: the
helper accepts an untrusted pointer on purpose. Untrusted arguments would reject calls
that require trust; this call does not. And the marking is per hook, not per argument,
so it cannot say "the parent is fine, the child is not". The lever that works is the
helper table, which is what today's patch pulls: for a program whose hook is in the
untrusted set, the two socket-storage helpers are simply not offered.

### 4. What the rejection sounds like

Once the helpers are withheld, a program that calls one on such a hook fails to load
with the generic line the verifier prints whenever a helper lookup returns nothing:

```
program of this type cannot use helper bpf_sk_storage_get#107
```

That message is worth reading carefully, because it misleads in three ways at once. The
program type is not the problem — the same program, unchanged, loads when attached to a
socket option hook. The helper exists and is fine. And nothing about the message names
the hook, which is the only thing that actually decides the verdict. Since the helper
table is chosen at load time, this is also a verdict that can change under a program
when the kernel changes, with no change to the program — the same shape as a helper
disappearing from a program type in a stable release.

One open item in the review the patch drew today, stated plainly: the patch also
refuses the two helpers for programs that extend another program, and that half cannot
currently be reached. The load path refuses a destination program for any program type
except tracing and extension, so an LSM program never has one, and the verifier refuses
an extension whose target is an LSM program. The reviewer's conclusion is that the
extra test is dead code and that the commit message overstates what it does. The live
half of the change is the hook test.

## Verification and debugging path

1. **Ask which hook, not which type.** Look the attach target up in the untrusted set
   in the LSM source. If the hook is there, treat the arguments as a pointer you may
   read carefully but must not hand to a helper that trusts the object.
2. **Separate the two "untrusted" ideas.** An LSM pointer argument is typed as never
   NULL even on a hook where NULL is legal, so a program's own NULL test on such an
   argument is removed as dead code. On the allocation and release hooks the argument
   is not NULL — it is not ready. Both failure modes come from the same one bit of
   type information, and neither is what the trusted flag protects.
3. **Reproduce the clone case on one host.** Make a socket-storage map with the clone flag
   set, attach a program to the socket clone hook, and have it do a create on the second
   argument, then compare the value read back through the parent's key. Whether the create
   lands on the parent's entry depends on the slab, so check the running kernel's page-init
   setting on its command line before concluding the test passed: with initialization on,
   the second row of the table is the only one you can reach, and the bug is invisible.
4. **Read the two stacks in the KASAN report.** A use-after-free in the local-storage
   uncharge path whose allocation stack names a socket clone and whose free stack names
   a map being freed from user space is the leaked clone entry. A read inside the storage
   lookup itself, reached from a program attached to the allocation hook, is the
   uninitialized-object case — and the two can share one host, because both come from the
   same two helpers.
5. **Check for both fixes, not one.** Grep the LSM source for the clone hook in the
   untrusted set and for the two guards in the helper table; grep the socket core for
   whether the clone security call still sits inside the copy step. The load-time
   rejection and the ordering fix close different holes, and either one alone leaves
   the other's symptom reachable.

## Limitations

- Today's rejection is a proposal, not shipped behaviour. Both of its `Fixes:` tags
  point at commits from 2021 and 2022, so every kernel you can boot has the hole.
- The change covers exactly the two socket-storage helpers. The inode-storage helpers
  are offered to every LSM hook with the same reasoning, and hooks that release an
  inode are on the same list; nothing here closes that pair.
- The untrusted set is a hand-maintained list. It answers "may this argument be NULL,
  or is it transient", which is closer to the truth than trusting everything, but it is
  not derived from the call paths — which is why the clone hook, whose argument is the
  least ready of the three, was not on it.
- Per-hook capability gates for socket option helpers already existed as precedent, and
  they are the same idea: availability decided by the hook rather than by the program
  type. This does not make a rejected program correct on the next kernel; it makes the
  rejection explainable.
- This is not an unprivileged information leak: the program type needs the
  performance-monitoring capability. The affected boundary is the program's own view of
  which object it is talking about.

## References

- [The patch posted today](https://lore.kernel.org/bpf/20261219192910.1142731-5-bestswngs@gmail.com/) — the commit message with the KASAN read, both fixes tags, and the guard in the helper table.
- [The review it drew today](https://lore.kernel.org/bpf/sashiko-outbox-279809@kernel.org/) — why the extension half of the guard cannot be reached.
- [The net-side thread](https://lore.kernel.org/netdev/20261207171102.3101477-1-bestswngs@gmail.com/) — the clone-ordering fix, the same three symptoms, and the second KASAN trace.
- [The LSM program plumbing](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/bpf_lsm.c) — the helper table for this program type, the untrusted hook set, and the trust predicate.
- [The socket allocation, clone, and release paths](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/sock.c) — where each security hook runs, and where the reference counter and storage pointer are set.
- [The socket storage implementation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/bpf_sk_storage.c) — the full-socket test, the reference-count guard, and the clone pass with its comment about the slab.
- [Context argument typing](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) — the conditional that adds the trusted flag, and the program-type test behind it.
- [The verifier's argument checks](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) — the register types accepted for this argument, the trust test that this argument skips, and the load-time message.
- [The hook declarations](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h) — the three socket hooks and their argument types.
- [The socket structure and its helpers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/net/sock.h) — the local-storage pointer, the full-socket test, and the copied range.
- [The helper's user API documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/bpf.h) — the documented promise that the argument is a kernel socket pointer for LSM programs, and the full-socket requirement.
- [The program load path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/syscall.c) — the capability requirement for this program type, and the restriction on destination programs.
- [The commit that opened local storage to LSM programs](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=30897832d8b9) and [the commit that stopped trusting certain hook arguments](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=c0c852dd1876) — the two halves the fix tags.

## Community discussion today

**Coverage.** Two archive-opted chat workspaces (three allowlisted channels) were
read through the approved read-only archive. Its 24-hour window held **zero** messages
and its bounded seven-day window also held **zero**, so the archive contributed nothing
today and is reported as empty rather than unread. The two allowlisted chat workspaces
with no archive (ten channels) stayed **inaccessible**: their web client answers a
sign-in form and this host holds no session, re-confirmed in the visible browser during
this run. Two public sources were readable in full: the kernel BPF mailing list, whose front page
listed 30 active threads, 23 of them touched today, and one public practitioner forum,
whose newest items were two project releases, one new technical question that has drawn
a dozen replies, and one older technical question still without any. The question above
came from the mailing-list review.

**Sharing one XDP hook between several owners.** A third version of a twelve-patch
series returned to the list and drew review the same day. The series lets several
programs share a device's XDP hook through individual links, ordered and queried
through the same multi-program machinery that the traffic-control and netkit hooks
already use, with a new verdict that means "pass it to the next program". The concrete
pain it names is real and familiar: today the last writer to a netlink-managed hook
silently replaces everyone else, and a link owned by one application locks the others
out, so the only shared setup is a user-space dispatcher that works only if every
application agrees to use it and its pinned state. Review today was about process and
edge conditions rather than the model — including the point that attach types are a
scarce resource, which is why the series carries the mode in the link instead of adding
one attach type per mode. That trade is worth knowing about even if you never attach a
program by hand: it explains why some capabilities are only expressible through link
create flags. Reference: [the series cover letter](https://lore.kernel.org/bpf/20261217134102.1002987-1-razor@blackwall.org/).

**What it means when your program does not run.** A twenty-two-patch series about the
build-time tooling that decides which "run and maybe change the return value" targets
are safe to skip drew a concrete behavioural test today: attaching such a program to a
file-measurement function and returning an out-of-memory error stops the kernel from
measuring files while reads keep succeeding. The author and the reviewer agreed that
this is acceptable — the same change normally needs root, and here it needs only the
BPF capabilities — and the general rule they point to is the useful one: a target whose
skip could turn a denial into a permission goes on an explicit deny list. For anyone
writing policy in this program type, that is the practical question to ask before
attaching: does my verdict matter to the kernel, and what happens on the path where it
is never consulted? Reference: [the review](https://lore.kernel.org/bpf/CAEXv5_j3sGo-o834xiiKB_ammHi+792JBAiPsTZfpm1yB078VQ@mail.gmail.com/).

**The same shape of argument in the socket-assign helper.** A patch that lets a
socket-assignment helper accept a different kind of listener drew a review today that
found a new NULL-dereference avenue reachable from a traffic-control program. The
reply argued that other such avenues already exist and cannot be fully prevented; the
reviewer's answer is the argument this page's question also rests on: existing holes are
no reason to add another one, especially a check that a simple test closes.
Reference: [the review](https://lore.kernel.org/bpf/willemb.13cdac9141319@google.com/).

**Driver bookkeeping and XDP program references.** A three-patch driver fix in the
window is a good neighbour to the two threads above, because it is the same failure
class at driver level: when a device falls back to a single queue because a sub-channel
failed to open, the paths that lower the queue count did not delete the poll contexts
added for the higher count and did not release the XDP program references held for
them, so a program attached while that setup was pending leaked a reference on every
path. Its reproducer is a widely used Linux-on-Windows setup, where the host changing
the virtual NIC's MTU is enough to trigger the hang. The general lesson: a device's
queue count can change underneath an attached program, and the references taken per
queue have to be dropped on every path that lowers it.
Reference: [the series](https://lore.kernel.org/bpf/20261219201701.1672758-1-julius@bairaktaris.de/).

**A carried question, still unanswered.** The practitioner forum's open technical
question, posted earlier this week and still with no replies, is the mirror image of
this page's subject: a policy program that gates cross-group signalling covers six
hooks and finds that the I/O-signal delivery path bypasses all of them, and the author
records two things learned the hard way — that the device number a stat hands user
space is encoded differently from the value the kernel packs in an inode, so every map
lookup missed and, because the map was a deny list, missed quietly; and that the
verifier removed a NULL test on a security-hook pointer argument as dead code, which
only showed up in a run as root. That second observation is the trusted-typing story
above seen from the other end, and it was already noted in an earlier answer here.
Reference: [the kernel device-number encoding](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/kdev_t.h).

**Also in the window.** A six-patch series on the security subsystem's list continued:
it adds a capability hook so that the capability one security module needs to manage its
own policy is not judged by the other loaded modules, which matters to anyone whose LSM
programs or sandboxes restrict capability use in general. The other active threads were
the socket-assignment patch mentioned above, a two-patch series that gives a tail-calling
program a frame large enough for whatever it jumps into — seventh version, review still
open, and the failure it fixes is a target writing below the frame its caller was given —
and an eighty-three-patch request-for-comments series. None of these produced a second
question worth a page of its own today.
