# Why can an fexit program on a socket release function read a freed socket, and what makes the helper call stop being safe?

**Short answer:** because an fexit (and fsession) program runs *after* the
attached kernel function has returned, and a release function's whole job is
to drop the last reference on the object it was passed. When that reference
was the last one, the object is already back on its slab by the time the
program sees the argument, so the first helper that dereferences it reads
freed memory. The fentry side of the same attach is safe; the fexit side is
not, and the only verifier-grade fix being discussed upstream marks the
arguments of known release functions as untrusted so the helper call is
rejected at load time.

This is not a verifier bug in the sense of a missed check on a valid
program: the program genuinely cannot be allowed to pass that pointer to a
helper, because the pointer's lifetime ended inside the traced call. A real
report reproduced it this week with a KASAN slab-use-after-free in a socket
cast helper called from an fexit program attached to a generic socket
release path, during network-namespace teardown.

## The mechanism, end to end

The generic release path for a socket ends in `sk_common_release()`. Its
final statement is `sock_put(sk)`, and `sock_put()` is an inline that
decrements `sk->sk_refcnt` and, when it reaches zero, calls `sk_free()`.
The chain continues through `__sk_free()` and `sk_destruct()` to
`sk_prot_free()`, which is the step that returns the object to its
protocol's slab cache. All of this happens *inside* the traced function's
own call frame.

An fexit program is different from an fentry program in exactly one
load-bearing way: the trampoline calls the BPF program after the target
function returns, so the arguments the program receives are the same values
the function saw — but the world the function left behind has already
changed. A release function is the canonical case where the value is still
a valid kernel virtual address while the object it points to is gone.

The reproducing path makes the "last reference" condition trivial to hit.
Per-network-namespace state for IGMP creates a kernel control socket with
`inet_ctl_sock_create()`. That socket has no file descriptor and no other
holders — its only reference is the one the network namespace itself holds.
When the namespace is torn down (an `unshare` of a new network namespace, or
any other short-lived namespace, triggers this through the cleanup work
item), the exit callback for that per-network-namespace state destroys the
control socket, which walks socket release, inet release, and the protocol
close function, which is a thin wrapper that calls `sk_common_release()`.
With no other holders, the reference count is one before the call and zero
inside it, and the object is freed before the fexit program runs.

The helper family in question — the socket-cast helpers that convert a
generic `struct sock *` into a concrete protocol socket type — is the
cheapest way to trip this, because every one of them starts by reading a
field of the socket to decide whether the cast is valid: the full-socket
check reads `sk_state`, and the protocol checks read `sk_protocol`,
`sk_type`, and `sk_family`. One byte-sized read into a freed 1984-byte UDP
object is exactly what the KASAN report pinned, with the allocation stack
naming the control-socket creation and the free stack naming the namespace
teardown. The same rule is not specific to these helpers: any read through
the argument of a release function's fexit program is a use-after-free
waiting for the object's memory to be reused.

## Why the verifier did not already stop this

For a tracing program, the argument of the attached function arrives in the
BPF program as a BTF-typed context pointer. The BTF access check decides
whether the program may walk the type at all, and it also decides the
pointer's *class*: for a handful of attach kinds the pointer is marked
trusted (raw tracepoints, iterators, struct-ops arguments, and the LSM hooks
that are not on the untrusted list), but a plain fexit attach to a kernel
function gets an unannotated pointer-to-BTF-type, and nothing in that path
knows that the specific function being traced frees its argument.

So a program that loads its context argument into a register and calls a
socket-cast helper compiles, passes verification, and fails only at
runtime — sometimes. The pointer is a dangling kernel address, and the read
usually lands in memory that still holds the old object, which is why
reproducers need KASAN or a deliberate allocator collision to make the bug
visible. That invisibility is what makes release-function attaches more
dangerous than they look: the program can pass every test on a quiet
system.

The proposed kernel fix follows a pattern the verifier already uses in
three other places. A function list marks the release functions — the
generic socket release path, the free paths that protocol close wrappers
lead to, and similar release entry points for other socket families. At
verification time, a BTF context access for an fexit or fsession attach to
one of those functions tags the argument as untrusted. An untrusted
pointer still lets the program read scalar context, but it can no longer be
passed to helpers whose argument contract requires a trusted or plain
BTF-typed socket pointer, so the load fails with a type mismatch at the
helper call instead of crashing at runtime.

The precedent lists are all in the same spirit and each carries a comment
saying it is a manual workaround until something more robust exists: the
denial list that stops fexit and fmod_ret attaches to noreturn functions
(where the program would simply never run), the null-argument masks for
raw tracepoints, and the LSM hook set whose arguments are already marked
untrusted because those hooks run on the free path of their object.

## The verification and debugging path

1. **Reproduce cheaply.** A short-lived network namespace is enough when the
   attach point is on the release path of a per-namespace kernel socket:
   creating and dropping a namespace drives the same cleanup work item that
   the KASAN splat named. Under KASAN, the freed-object report's allocation
   and free stacks will name the creation and teardown paths.
2. **Check the attach point against the free path before blaming the
   helper.** If the traced function (or anything it calls) can drop the
   last reference of an argument, an fexit program reading that argument is
   reading post-free state. The decisive question is not "which helper
   crashed" but "what is the reference count of the argument when the
   function returns".
3. **Read the verifier log when the fix is in.** With the untrusted marking,
   the load failure names the argument type as untrusted at the helper
   call. A suggested companion change makes the log state the reason
   explicitly on the line that resolves the argument's BTF type — the
   function can free the argument, so it is marked untrusted — which turns
   the rejection from a bare type mismatch into an actionable message.
4. **Work around it today.** Attach the equivalent program as fentry, where
   the argument is still alive, and read the fields you need before the
   release path runs; or attach fexit only to functions that provably hold
   a reference across the call.

## Limitations

- The function-list approach is explicitly a stopgap. The list must be
  maintained by hand as release paths appear or change, and the reviewer
  who proposed it said so in the same words the other three lists use: it
  is the least bad way today, not the end state. A missed function leaves
  the same hole open.
- The marking is deliberately narrow: only fexit and fsession attaches to
  the listed functions, only direct attaches (not programs attached to
  other BPF programs), and only the argument that the list's function can
  free. Other helpers and other kernel free paths that the list does not
  cover keep their current behavior.
- An fexit program that reads *scalar* parts of its context, or fields that
  do not go through the freed object, remains loadable and correct. The
  marking rejects a specific data flow, not the attach kind.
- No released kernel carries the marking yet; this is a discussion patch
  on the mailing list, so today's kernel behavior on these attaches is the
  unsafe one.

## References

- [BPF mailing list: use-after-free in socket cast helpers from fexit on the generic socket release path](https://lore.kernel.org/bpf/20261130151212.504961-1-s.mahnur.a@gmail.com/) — the KASAN report, the short-lived-namespace reproducer, and the allocation and free stacks.
- [BPF mailing list: the untrusted-argument marking proposal](https://lore.kernel.org/bpf/DN92M6I4LTVS.G22ON77JZ6KQ@gmail.com/) — the release-function list, the untrusted marking in the BTF context access check, and the trampoline-map key change that goes with it.
- [BPF mailing list: follow-up on the marking and its limits](https://lore.kernel.org/bpf/20261204141902.605584-1-s.mahnur.a@gmail.com/) — the reviewer discussion of the whack-a-mole nature of the list and the unclear load-time error message.
- [BPF mailing list: maintainer reply closing the round](https://lore.kernel.org/bpf/DNC61UH34HBC.3SM71DFQL7LQJ@gmail.com/) — the manual-list precedent (raw tracepoint null masks, the untrusted LSM hook set, the noreturn denial list) and the suggested clearer verifier log line.
- [Generic socket release in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock.c) — `sk_common_release()` with its final `sock_put()`, plus the `sk_free`, `__sk_free`, `sk_destruct`, and `sk_prot_free` chain behind it.
- [Socket reference and type checks](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/sock.h) — `sock_put()` as the inline reference-drop, and the `sk_fullsock` state read the cast helpers begin with.
- [Socket cast helpers in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — the cast helper implementations and their argument contracts, each starting with a field read of the socket being cast.
- [BTF context access check in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/btf.c) — where a tracing program's argument becomes a typed pointer, where trusted arguments are marked for raw tracepoints and iterators, and the null-argument mask table.
- [Verifier argument checking in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — the socket-type argument table the cast helpers accept, the noreturn denial list, and the untrusted-pointer propagation into walked members.
- [LSM untrusted hook set in the kernel source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lsm.c) — the existing precedent list of hooks whose arguments are already marked untrusted because the hooks run on free paths.
- [Per-namespace IGMP control socket](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/igmp.c) — the control socket created per network namespace and destroyed in its exit callback.
- [Kernel control socket creation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/af_inet.c) — `inet_ctl_sock_create()`, the creation stack the KASAN report named.

## Community discussion today

Coverage for this run: the two archive-opted Slack workspaces, three
allowlisted channels in total, were read through the approved read-only
archive; both the 24-hour and 7-day windows held zero messages, so that part
of the monitored window was empty rather than unread. The two allowlisted
Discord workspaces, ten channels, remain inaccessible this run because the
visible web client has no active session, so their activity is a coverage
gap, not a claim of quiet. The public r/eBPF page was blocked by the
platform's network-security wall this run and could not be read: another
coverage gap, not silence. The bpf mailing-list archive was read as an
ordinary public web page and was the productive source of the day; it
supplied both the question above and every theme below.

**The release-path fexit use-after-free (the question above).** The report
and the proposed marking were both active in the window: the original KASAN
report, a marking proposal with a hand-maintained release-function list,
and a maintainer reply that accepted the list shape while pointing at the
three existing manual lists as precedent and suggesting a clearer verifier
log line. The open boundary is exactly the one the question documents: the
list is a stopgap, the reporter noted that the same shape of untrusted
pointer can appear through helpers and normal kernel paths the list does
not know about, and no patch has landed yet.

**AF-XDP zero-copy buffer ownership on failed redirects.** A fix series
explained the concrete corruption: when a redirect of a zero-copy buffer
fails — the target socket's receive ring is full, or a devmap, cpumap, or
ifindex target needs a copy and the redirect of the copy fails — two core
paths free the buffer themselves, and the driver frees it too. The second
free is harmless while the buffer is still on the pool's free list, but a
driver that recycles its buffers later (refilling receive hardware before
returning them) can have already handed the buffer out again, and the pool
corrupts. The series makes the core paths leave the buffer to the driver on
failure, and the cover letter carries per-case counts of buffer-free calls
and leaked pages for five redirect scenarios, with and without each patch.
The practical diagnostic for anyone hitting pool corruption under failed
redirects: count the free calls per packet, not just the leak.

**BPF JIT spraying flushes on isolated CPUs.** A two-patch series restricts
the branch-predictor flush that runs when BPF JIT memory is freed: today
the flush is broadcast to every online CPU, so on systems with isolated or
nohz-full cores an unprivileged classic-BPF load or free delivers
interprocessor interrupts and a predictor wipe to cores that never executed
any BPF — stealing time from latency-dedicated workloads. The series tracks
which CPUs have actually executed a BPF program since the last flush and
flushes only those, with the soundness argument that a stale prediction for
a reused JIT chunk can only exist on a CPU that executed the code that used
to live in that chunk. This matters to anyone running real-time or
latency-sensitive work next to unprivileged BPF on the same host.

**CO-RE integer matching across compilers.** A libbpf patch series relaxed
the type-matching rules for integer kinds: compilers spell the same integer
type differently in BTF (an unsigned short parameter can appear under two
different names depending on the compiler), and plain char's signedness
follows compiler flags, so the kernel's `-funsigned-char` build versus a
BPF object's default could stop CO-RE from matching types that contain char
members — with the process command line given as the concrete casualty. The
fix requires equal size and then accepts either matching signedness or
matching names. A review in the same thread pushed back on the comment
wording and asked whether char itself should be special-cased explicitly,
so the exact rule is still moving; the reported symptom (a CO-RE
relocation failing on a struct with char members) is the thing to check
against your own object and kernel pair.

**A quiet thread worth one line.** The ring-buffer wakeup coalescing
argument from earlier in the week continued, but the new messages were
about a vendor monitoring tool's CPU cost rather than the ring buffer
itself; the kernel question was already answered by this page's 12-01
predecessor on wakeup policy, so nothing new to record there.
