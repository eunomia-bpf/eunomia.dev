# Why can one BPF getsockopt call from a softirq hang a CPU, and why does the usercopy check run when nothing is copied to user space?

**Short answer:** because the socket-option getters that a BPF program calls now return the value through an iterator copy, and an iterator copy runs the hardened-usercopy check on its kernel source even when the destination is a kernel buffer. `bpf_getsockopt()` can run in a softirq, and on x86-64 a softirq runs on the per-CPU interrupt stack, which a default kernel allocates with `vmap()`. The check therefore sees a vmalloc address that is not on the current task's stack, and it looks that address up in the vmalloc area list under a plain spin lock. That lock is not softirq-safe. If the softirq interrupted a task on the same CPU that holds it, the CPU spins forever. A one-line fix posted to the BPF mailing list today wraps the helper's call in `pagefault_disable()`, which is the existing way to tell the check to skip that lookup.

## The mechanism

### 1. Two copies that look the same and are not

For a long time the option getters returned their value with a `sockptr_t` destination. That helper checks which side it is writing to and, for a kernel destination, does an ordinary memory copy:

```c
static inline int copy_to_sockptr_offset(sockptr_t dst, size_t offset,
		const void *src, size_t size)
{
	if (!sockptr_is_kernel(dst))
		return copy_to_user(dst.user + offset, src, size);
	memcpy(dst.kernel + offset, src, size);
	return 0;
}
```

A kernel-to-kernel `memcpy` is not checked by anything. During this development cycle the IPv4 and IPv6 getters were converted to the newer socket-option type, whose destination is an iterator, and their copies became `copy_to_iter()`. That wrapper runs the size and object checks before copying, whatever the iterator points at:

```c
static __always_inline __must_check
size_t copy_to_iter(const void *addr, size_t bytes, struct iov_iter *i)
{
	if (check_copy_size(addr, bytes, true))
		return _copy_to_iter(addr, bytes, i);
	return 0;
}
```

This is the whole asymmetry, and it is the first half of the answer to the question in the title: the checked object is the *source*, which is always in the kernel. Whether the destination is user memory or a kernel buffer changes the copy, not the check. So a BPF program that reads an option into its own buffer now pays a check that exists to protect user copies.

The check is compiled in by `CONFIG_HARDENED_USERCOPY` and can be turned off for a boot with `hardened_usercopy=off`; its default follows the "on by default" option of the same feature, which distribution kernels enable.

### 2. The check gives up early on a process stack, and only there

In `mm/usercopy.c`, the object check first asks whether the object is on the current task's stack:

```c
	switch (check_stack_object(ptr, n)) {
	case NOT_STACK:
		/* Object is not touching the current process stack. */
		break;
	case GOOD_FRAME:
	case GOOD_STACK:
		...
		return;
```

A `GOOD_STACK` verdict ends the check, so a getter that runs in process context is never looked at any further, even though a process stack is itself a vmalloc allocation on a default kernel. Only `NOT_STACK` falls through to the heap check, and that is exactly what happens when the frame belongs to a different allocation: the interrupt stack.

The heap check is the second decisive line:

```c
	if (is_vmalloc_addr(ptr) && !pagefault_disabled()) {
		struct vmap_area *area = find_vmap_area(addr);

		if (!area)
			usercopy_abort("vmalloc", "no area", to_user, 0, n);
		...
		return;
	}
```

Two conditions have to hold: the address must be in the vmalloc region, and page faults must be enabled. The fix uses the second one, because it is a promise the helper can honestly make — `__bpf_getsockopt()` never touches user memory. Kernel commit `d319f344561d` ("mm: Fix copy_from_user_nofault().") established that disabling page faults is the correct way to keep this lookup out of a no-fault path.

If page faults are enabled and the address is a vmalloc one, the check calls `find_vmap_area()`, which in `mm/vmalloc.c` takes a per-node lock with a plain `spin_lock()`:

```c
		if (mode == VMAP_LOCK) {
			spin_lock(&vn->busy.lock);
		} else {
			if (!spin_trylock(&vn->busy.lock))
				continue;
		}
```

A plain `spin_lock()` does not disable bottom halves. That is safe everywhere the holder is never interrupted by a softirq, and unsafe everywhere else — which is the whole bug.

### 3. Why the softirq stack is a vmalloc address

On x86-64, the interrupt stack is not a normal per-CPU array once `CONFIG_VMAP_STACK` is on, which it is by default:

```c
#ifdef CONFIG_VMAP_STACK
/*
 * VMAP the backing store with guard pages
 */
static int map_irq_stack(unsigned int cpu)
{
	...
	va = vmap(pages, IRQ_STACK_SIZE / PAGE_SIZE, VM_MAP, PAGE_KERNEL);
	...
	per_cpu(hardirq_stack_ptr, cpu) = va + IRQ_STACK_SIZE - 8;
}
```

So the frame of `do_ip_getsockopt()` — and the local variable it copies out — is inside a vmalloc area. Softirq code really does run there: the softirq entry either runs on the interrupt stack directly at irq exit, or switches to it explicitly, and that stack is the address assigned above:

```c
#define do_softirq_own_stack()						\
{									\
	__this_cpu_write(hardirq_stack_inuse, true);			\
	call_on_irqstack(__do_softirq, ASM_CALL_ARG0);			\
	__this_cpu_write(hardirq_stack_inuse, false);			\
}
```

Put the three pieces together and the requirement list is short: hardened usercopy on, `VMAP_STACK` on, and the helper called from a softirq. Without `VMAP_STACK` the interrupt stack is the raw per-CPU backing store, `is_vmalloc_addr()` is false, and the check quietly returns. That is why two machines with the same BPF program can disagree.

### 4. Which programs and which levels are exposed

The helpers that reach this path all funnel through the one internal function the fix patches, in `net/core/filter.c`:

```c
static int __bpf_getsockopt(struct sock *sk, int level, int optname,
			    char *optval, int optlen)
{
	...
	if (level == SOL_SOCKET)
		err = sol_socket_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_INET) && level == SOL_TCP)
		err = sol_tcp_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_INET) && level == SOL_IP)
		err = sol_ip_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_IPV6) && level == SOL_IPV6)
		err = sol_ipv6_sockopt(sk, optname, optval, &optlen, true);
```

The levels differ, and that matters for who is affected:

- **SOL_SOCKET** still goes through the old style, with `sk_getsockopt()` and a socket-pointer destination, so no iterator copy and no check.
- **SOL_TCP** is not converted yet on the current tree: the TCP getter still takes the old pair and copies with `copy_to_sockptr()`. The pending conversion of that getter does wrap its BPF entry point in `pagefault_disable()`, for TCP only, and a review note on that series asked whether the IPv4 and IPv6 paths carry the same exposure. Today's fix answers that by guarding all levels in the one place.
- **SOL_IP and SOL_IPV6** are converted, and they are the ones exposed on a kernel today. The IPv4 getter ends by copying a plain local integer, of a length only known at run time, into the option iterator — and that local is the checked source. The IPv6 file is already fully on the new style.

As for program types: what makes the difference is not the program type but the calling context. A socket-operations program is the clearest case, because several of its callbacks run from a softirq on the receive path; a `sock_ops` callback for a passively established connection, calling out with `SOL_IP` and `IP_TOS`, is the shortest route. A BPF congestion-control program can also call the same helper, and cgroup socket-address programs can too — those normally run in process context, where the stack check returns early, which is why the same program looks harmless in testing and hangs in production.

There is a further gate worth knowing about. The helpers first call an allowance check that refuses the call when the program runs inside an asynchronous callback (a map timer or work callback), so a program that reads an option from a map timer is refused outright rather than being exposed:

```c
static bool bpf_sockopt_allowed(const struct sock *sk)
{
	return sk && sk_fullsock(sk) && !bpf_in_async_cb();
}
```

A softirq is not an asynchronous callback in that sense, so the check does not help here.

### 5. What the failure looks like, and why it is intermittent

On a kernel with lockdep, the first sighting is a warning, not a hang, because the lock is taken in a state that conflicts with its recorded usage:

```text
 inconsistent {SOFTIRQ-ON-W} -> {IN-SOFTIRQ-W} usage.
 (&vn->busy.lock){+.?.}-{3:3}, at: find_vmap_area_lock
  find_vmap_area
  __check_object_size
  do_ip_getsockopt
  sol_ip_sockopt
  __bpf_getsockopt
```

Read the backtrace from the bottom: it is a BPF helper, not a socket system call, that pulled the vmalloc lookup into a softirq. The stack trace is also the reason this is diagnosable at all rather than mysterious: `__bpf_getsockopt` in a softirq frame is not something else wearing a disguise.

Without lockdep the symptom is a CPU that stops making progress, and only when the overlap actually happens: the interrupted task has to be holding that same per-node vmalloc lock at the moment the softirq fires. That is uncommon, so the practical signature of this bug is an occasional stall that does not reproduce on demand — and if the fleet sets the panic-on-soft-lockup or panic-on-RCU-stall options, an occasional reboot. On a `PREEMPT_RT` kernel, or with forced threading, softirq work usually runs in a kernel thread instead, in process context, on a task stack: the stack check returns early and the lookup never happens.

## Verification and debugging path

Work from the cheapest check to the most specific.

1. **Do you have the two preconditions at all?**

```bash
zcat /proc/config.gz 2>/dev/null | grep -E 'CONFIG_(HARDENED_USERCOPY|VMAP_STACK)' \
  || grep -E 'CONFIG_(HARDENED_USERCOPY|VMAP_STACK)' "/boot/config-$(uname -r)"
grep -o 'hardened_usercopy=[a-z]*' /proc/cmdline
```

Both symbols must be `y`, and `hardened_usercopy=off` on the command line means the checks are off and this bug cannot happen.

2. **Is your kernel in the affected window?** The exposure begins with the two conversion commits (`67582bdf5349` for IPv4, `52f243f4ff04` for IPv6), which are in the current development tree and not in 7.4. A source-level test in a kernel checkout is decisive — the fix is present if the helper's body contains the guard:

```bash
git grep -n -A3 'sol_ip_sockopt(sk, optname, optval, &optlen, true)' -- net/core/filter.c
git grep -n 'pagefault_disable' -- net/core/filter.c
```

On a 7.4 kernel the `SOL_IP` branch has no iterator at all and no guard is needed, so a kernel that predates the conversions is not affected.

3. **Reproduce it.** Load a socket-operations program that reads one IPv4 option from a receive-path callback, on a kernel with `CONFIG_PROVE_LOCKING`, and watch the log:

```bash
# sock_ops program, BPF_SOCK_OPS_PASSIVE_ESTABLISHED_CB:
#   bpf_getsockopt(sk, SOL_IP, IP_TOS, &buf, sizeof(buf));
watch -n1 dmesg | grep -E 'inconsistent|find_vmap_area'
```

The warning above is the positive result. Then confirm the causal link by adding the guard locally and rebuilding: a `pagefault_disable()` around the level dispatch in the internal helper makes the report disappear, which is the shape of today's one-line patch. Do not use `hardened_usercopy=off` as the test, because it removes a security check for the whole kernel to prove a point about one call site.

4. **Rule out the innocent neighbours.** A stall inside a BPF program on the receive path has other causes, and two are worth checking before blaming usercopy: a program that runs too long in softirq context (this page covered loop bounds and the time-limited exit in earlier entries, and a report today argues the new loop analysis has no runtime bound at all), and a genuine socket-locking mistake in a `struct_ops` program. The lockdep report separates them: this one names `find_vmap_area_lock` and `__check_object_size`, and the frame above `__bpf_getsockopt` is the getter, not your program.

A local kernel run was not possible for this answer: this host's `bpf()` system call returns a permission error under its container settings (unprivileged BPF is disabled and the effective capability set has no BPF capability), and the kernel cannot be rebuilt or rebooted here, so the log quoted above is the report's, and every other claim here is from reading the sources listed below rather than from execution.

## Limitations

- The answer covers one helper and one class of its call sites. The same reasoning applies to any kernel getter that reaches a checked copy from softirq context, but each one needs its own guard or its own conversion; the fix does not change the check.
- It is a softirq-context bug. In process context — a cgroup bind or connect program, a map timer callback (which is refused here anyway), a test runner — the stack check returns early and nothing happens, which is why this class of bug is invisible to most tests.
- The exposure is bounded in time in both directions: kernels before the conversions use the unchecked copy path, and a kernel with today's fix is guarded. A stable kernel that takes the conversions without the fix is the one to look for.
- `pagefault_disable()` suppresses the vmalloc lookup, and with it the containment check for vmalloc addresses, on this path. That is the accepted trade and it is not new: the no-fault copy path already works this way. It is not a general workaround for a check that is merely inconvenient.
- Nothing here says the deadlock is common. It needs the interrupted task to hold that specific lock, so a kernel without lockdep may run for months on the same program before it hits it.

## References

- [The fix posted today](https://lore.kernel.org/bpf/20261223170648.1178799-1-alexei.starovoitov@gmail.com/) — the lockdep report, the reasoning about the interrupt stack, and the guard for all levels.
- [The IPv4 conversion](https://github.com/torvalds/linux/commit/67582bdf5349) — the first `Fixes:` tag, and what changed at the leaf getter.
- [The IPv6 conversion](https://github.com/torvalds/linux/commit/52f243f4ff04) — the second `Fixes:` tag.
- [The no-fault copy precedent](https://github.com/torvalds/linux/commit/d319f344561d) — why disabling page faults is the accepted way to skip the vmalloc lookup.
- [The pending TCP conversion](https://lore.kernel.org/bpf/20261112-getsockopt_phase7-v1-2-1eb759dd0929@debian.org/) — the same guard applied to one level, in the series that led here.
- [The review that asked about it](https://lore.kernel.org/bpf/179476205975.2199510.5756511034430735330@kernel.org/) — the full call chain through the helper, quoted above.
- [The usercopy object check](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/usercopy.c) — the stack check that returns early, and the vmalloc branch.
- [The copy-size wrapper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/ucopysize.h) — where a copy grows into the object check.
- [The iterator copy entry point](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/uio.h) — the checked wrapper, and its unchecked sibling in the socket-pointer header.
- [The vmalloc area lookup](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/vmalloc.c) — the per-node lock taken with a plain spin lock.
- [The interrupt stack mapping](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/irq_64.c) — the `vmap()` of the interrupt stack, and the branch taken when it is off.
- [The interrupt-stack call helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/irq_stack.h) — how softirq work reaches that stack.
- [The softirq entry](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/softirq.c) — the two ways in, and the threaded case that avoids this.
- [The BPF networking file](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/filter.c) — the internal helper, the per-level dispatch, and the asynchronous-callback refusal.
- [The IPv4 getter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/ip_sockglue.c) and [the IPv6 getter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv6/ipv6_sockglue.c) — the checked copies and their local sources.
- [The TCP getter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/tcp.c) — the level that is still on the unchecked path.
- [The congestion-control helper table](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/bpf_tcp_ca.c) — one more program type that can call the helper.
- [The page-fault disable primitives](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/uaccess.h) — what the guard actually does.
- [The boot option](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/admin-guide/kernel-parameters.txt) — the option that disables the checks for a boot.
- [The virtual-stack option](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/Kconfig) — its default.

## Community discussion today

**Coverage.** The two archive-opted chat workspaces (three allowlisted channels) were read through the approved read-only archive. Both connections reported zero messages in the 24-hour window and zero in the bounded seven-day window, so the archive is empty for this window and is reported as empty, not as unread. The two allowlisted chat workspaces that have no archive (ten channels) stayed **inaccessible**: their channels need a signed-in web session, the shared visible browser this host would use did not answer at all during the run, and the ordinary browser used instead reached only public join and sign-in pages — one of them answered that its invitation is invalid or expired — so no channel content was readable. That is a coverage gap, not a quiet day. The public practitioner forum was reachable but this run answered its listing with a sign-in wall, so it contributed nothing either. The day's question and the whole briefing below therefore come from the one permitted source that was fully readable: the public mailing-list archive, plus the kernel sources it points at.

**The page's own bug had been flagged a month earlier, on the other level.** The most instructive part of today's fix is that the exposure was already described — in a review of the pending TCP conversion, which noted that a sibling path builds the same kernel-backed iterator and calls the converted getter with no guard, and asked whether the same softirq problem is present there. It was, and today's patch closes all levels at once instead of one. The general rule for anyone converting a widely-called getter to a checked copy: enumerate the in-kernel callers *before* the conversion, because the change is invisible in their source and only their calling context decides whether it matters. [The fix](https://lore.kernel.org/bpf/20261223170648.1178799-1-alexei.starovoitov@gmail.com/) and [the earlier review](https://lore.kernel.org/bpf/179476205975.2199510.5756511034430735330@kernel.org/).

**A proof about a pointer is not a proof about what it points to.** Two items on the same day, from opposite directions. A one-patch fix marks nine tracepoint arguments in two filesystem and memory-management tracepoints as nullable, with a table of when each one really is `NULL` — a hard link, an always-null reference, a disabled memory cgroup. Its reasoning is worth repeating: the checker treats an unannotated pointer as never null, so it deletes the program's null check as dead code, and then the load through it faults. The fix makes the checker keep the check and reject a program that dereferences without it. Separately, a source audit argues that walking a trailing flexible array through the trusted pointer types is not marked as fault-prone: the reads are not rewritten into the fault-safe form, and one ring-buffer helper's internal copy will accept such a pointer. It states plainly that there is no live reproducer yet. The tension is the one [this page described about fault-safe loads](/ebpf-qa/2026-11-22-probe-mem-smap-range-check-vs-page-fault-fixup/): trust in a pointer and a bound on a walk through it are separate proofs. Practical rule now: if a hook can pass `NULL`, the argument needs the nullable annotation, and a program that checks for it should be loaded on a kernel that keeps the check. [The nullable patch](https://lore.kernel.org/bpf/20261223025725.4158324-1-alexei.starovoitov@gmail.com/).

**An attach rule must be re-checked on every way in.** A two-patch fix closes a second route around a rule this page has touched from the other side: a program that writes its probe context registers may only be attached to a uprobe, because a kprobe's context belongs to a kernel function. The earlier fix for the same rule closed the program-replacement route; tail calls are the second one. The program-array compatibility check did not look at the write-context flag, so a writing program could sit in a non-writing program's array, and that non-writing program could attach to a kprobe and jump into it — so the writing program modified a probed kernel function's registers after all. The report's three-line table of what the kernel accepted and rejected is the clearest part of it. The fix records the flag in the map's owner and requires a match, set by whichever of caller or callee is seen first, which deliberately also forbids mixing writing and non-writing programs in one array. Read it as a rule for any attach restriction: if the property lives on the program, every path that can reach the program — direct attach, replacement, tail call, later a new dispatch mechanism — needs the same test. [The fix](https://lore.kernel.org/bpf/20261223045643.55814-1-flyingpeng@tencent.com/), and [the earlier one it copies](https://github.com/torvalds/linux/commit/611fe4b79af7).

**The verifier got stronger at proving loops and lost its runtime bound.** A bug report, with two architectures and a reproducer, makes the cost of the new loop analysis concrete. A nested counter loop is accepted after the checker processes thirteen instructions, with an estimated runtime measured in decades, because the trip counts the analysis derives are used to widen value ranges and never turned into a budget. Under a test run the loop trips the soft-lockup watchdog and the task is not killable even after a fatal signal. It needs the BPF capability, so the report is honest that it is privileged-only — and then gives the two consequences that matter for a fleet: a delegated capability lets one container occupy a host CPU for as long as it likes, and a host configured to panic on a soft lockup or an RCU stall turns it into a reboot. Its proposed fixes are the two shapes anyone can predict — instrument those back-edges the way the time-limited loop exit is instrumented, or refuse a program whose nested trip counts multiply past the iterator cap. This is the mirror image of the verifier-power questions covered here all autumn: a stronger load-time proof is not a run-time guarantee, and the old indirect bound (the checker walking each iteration) was also a budget. Until it is settled, the practical rule for a hot-path program is to keep the bounded constructs that do have a budget. [The report](https://lore.kernel.org/bpf/DU4P194MB2971C07C8BC80D8936112D98A727A@DU4P194MB2971.EURP194.PROD.OUTLOOK.COM/), and [the per-iteration cap constant](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/bpf.h) that the bounded helpers already honour.

**Teardown has to know which lock the user picked.** A lifetime fix arrived at its fifth version: the embedded list and rbtree roots may use a resilient spin lock, but the object-freeing path looks for a regular one, so when a program chose the resilient lock the cleanup skipped both containers. The consequences are the two that make any lifetime bug painful: the containers keep references they never release, and nodes that outlive the teardown still point at their old owner. The fix drains both containers without taking the lock at the point where no program can reach the roots any more, and adds a test that inserts a surviving node into a fresh list and rbtree. If you embed a container in an arena object and choose the resilient lock, until this lands the honest expectation is that its roots are not drained. [The series](https://lore.kernel.org/bpf/20261223082353.29507-1-m202672221@hust.edu.cn/).

**Two small bugs with a big lesson about length contracts.** Both are one-line reads once you see them. The formatted-output helper advanced its scratch cursor by what the string formatter returns, which is the length of the string it wanted to write, not the number of bytes stored; a value that does not fit pushed the cursor past the end, the remaining space went negative, and being unsigned it then became enormous — a warning in the formatter or a write past the buffer. What makes it a production bug rather than a corner case is that one of the formats prints source file and line number when the kernel is built with line-info enabled, so an ordinary stack trace can be the thing that does not fit; the fix returns a space error instead, including for the last argument, which used to be silently truncated. The second is a loader-side one: an application that frees its own per-program verifier log buffer after loading still had that pointer reported back by the getter, and there was no way to clear it; a posted change lets the reference be set to nothing and tests both the reset and the case that must keep failing. Both are the same discipline: a length is a contract between two sides, and the return value that means "how long it would have been" is not "how many bytes are here". [The formatting fix](https://lore.kernel.org/bpf/20261223025837.4159738-1-alexei.starovoitov@gmail.com/), [the loader change](https://lore.kernel.org/bpf/20261223114210.675-1-denghaowen59@gmail.com/).

**A subsystem rewrote its band-aids and started with tests.** The largest series of the day, twenty patches, reworks the lifetime and locking rules of the input-device BPF hooks after a run of individually reviewed fixes. Its own summary is the most honest kind of diagnosis: static analysis kept finding problems, every individual fix looked reasonable, and the real pattern was fixes stacked on fixes — serialisation where a read-copy-update guard was wanted — with no tests covering the races being fixed. The series therefore begins by adding unit tests, then groups the reports into three causes, all of them lifetime questions, and fixes the causes. If you maintain a young hook set, this is the shape to aim for: the test suite is the fix, and the code change follows from it. [The cover letter](https://lore.kernel.org/bpf/20261222-wip-hid-bpf-fixes-v1-0-dae7bfb60e48@kernel.org/).

**Also in the window, in one line each.** A test that fails intermittently in the continuous integration of kernels with lock debugging, because its insertion loop runs into the time-limited loop exit — the fix stops inserting when the arena is full, and a second patch fixes an integer overflow that only appears with 64K pages on another architecture, found while testing the first. A reviewer reply that kills a verifier patch: the author conceded that real programs do not need the general case and that a cheaper mask preserves the needed bound — a useful data point on how much strictness is worth its complexity. A selftests fix for a scheduler test whose kernel-function reference stays unresolved. A fifth-version change that stops taking a debugging lock before deferring work in a read-copy-update path. A cgroup statistics flush series that moves to per-node locks to cut contention, the same "one global lock, many CPUs" shape as the vmalloc lock in this page's subject. And the packet-memory class this page has followed since November continues: buffer-bound and teardown fixes across several Ethernet drivers, a leak in a zero-copy receive path, and a further revision of the page-pool leak series.
