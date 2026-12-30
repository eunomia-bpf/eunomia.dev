# Why does a tail call into an empty program-array slot still use up one of your 33 tail calls, and why does it depend on the CPU you run on?

**Short answer:** because the helper that performs a tail call has no side effect you can see — and several CPU backends spend one unit of the tail-call budget before they look at the slot at all. The kernel interpreter counts only tail calls that actually happen: it rejects an out-of-range index, rejects an exhausted budget, rejects an empty slot, and increments the counter only after the target program is known to exist. Some just-in-time compilers store the incremented counter first and test the slot afterwards, so a call into an empty slot costs one of 33 while the interpreter says it cost nothing. The result is a chain that works on one machine and falls through on another, with no error, no counter, and no log line. Five patches posted today fix this on five backends, and they name two — on s390 and on 64-bit PowerPC — that received the same correction years earlier.

## What the interpreter promises

The tail-call path in the interpreter is short, and its order is the whole contract:

```c
		if (unlikely(index >= array->map.max_entries))
			goto out;

		if (unlikely(tail_call_cnt >= MAX_TAIL_CALL_CNT))
			goto out;

		prog = READ_ONCE(array->ptrs[index]);
		if (!prog)
			goto out;

		tail_call_cnt++;
```

Three rejections come first — index out of range, budget spent, slot empty — and all three jump to `out`, which means "continue with the caller's next instruction". Only a call that transfers control increments the counter. That last detail was itself a fix: the interpreter used to count attempts, and commit `3733f4be2870` ("bpf: Do not increment tailcall count when prog is NULL") changed it to count transfers. The budget is `MAX_TAIL_CALL_CNT`, currently 33; it was 32 until commit `ebf7f6f0a6cd` raised it. The helper's own documentation records the number and adds that the macro is "not accessible to user space".

The other half of the contract is that nothing is reported. The verifier models the helper as returning nothing, so there is no status word to read, and the libbpf wrapper for a constant slot index is declared `void`. A rejected tail call and a successful one differ only in which instruction executes next.

## The backends disagree in two directions

Every backend has to emit the same four checks in native code, and the order of the counter update relative to the slot lookup is a free choice the compiler makes. Today's source tree contains both choices.

The backends that **spend the unit before the slot lookup** — so an empty slot costs budget — include the 32-bit ARM, 32-bit and 64-bit MIPS, 32-bit RISC-V, SPARC64, 32-bit x86 and 32-bit PowerPC compilers. In the SPARC64 sequence the counter is loaded, compared, incremented and stored back before the slot is even read:

```c
	emit_cmpi(tmp, MAX_TAIL_CALL_CNT, ctx);
	emit_branch(BGEU, ctx->idx, ctx->idx + OFFSET2, ctx);
	emit_nop(ctx);

	emit_alu_K(ADD, tmp, 1, ctx);
	off = BPF_TAILCALL_CNT_SP_OFF;
	emit(ST32 | IMMED | RS1(SP) | S13(off) | RD(tmp), ctx);
	/* ... only now: prog = array->ptrs[index]; if (prog == 0) goto out; */
```

The backends that **spend it only on a transfer** include x86-64, arm64, s390, 64-bit PowerPC and LoongArch64. The x86-64 emitter still carries a comment that describes the budget check and the increment as one step, but the code it emits compares the budget, loads the slot, tests it for null, and only then executes `add qword ptr [rax], 1`. The s390 path stores the increment after its null test, and the 64-bit PowerPC path keeps the incremented value in a register and writes it back only on a successful transfer. Both were fixed earlier for exactly this reason — commits `e4094d56c559` and `521bd39d9d28`, both titled around not incrementing the count when the program is null.

The second disagreement is about the index. The tail-call index is a 32-bit value, and most backends narrow the register before comparing it against the array size. Two did not: the 64-bit MIPS and SPARC64 compilers compare the whole register, so a perfectly valid index whose upper half is non-zero is treated as out of range and the call falls through. Neither can read out of bounds; the call simply does not happen. One-line fixes for both, adding the zero-extend, were posted today.

The asymmetry is what makes this survivable in testing and fatal in production. Spending the budget early means the limit is reached **too early, never too late**: a program that works on a buggy backend can only look more correct there, and a program that works on the fixed one works everywhere. That is why the difference usually shows up when you change architecture, not when you change code.

## What one spent unit actually looks like

Take a program that tail-calls an empty slot 33 times and then a populated one. The reported emulator results for the SPARC64 and 32-bit MIPS backends are the clearest statement of the bug, where `0xcc` is the target's return value and `0xb2` means "fell through, the caller returned its own value":

```text
  33 empty-slot tail calls, then a valid tail call:
         interpreter 0xcc, unfixed JIT 0xb2, fixed JIT 0xcc
  32 empty-slot tail calls, then a valid tail call:
         interpreter 0xcc, unfixed JIT 0xcc, fixed JIT 0xcc
```

After 32 empty slots both still reach the target; after 33, only the interpreter does. Note what is *not* in that output: no error, no verifier complaint, no drop counter. The program is valid, loads everywhere, and executes. The two fixes in today's patches are also instructive because they are two different answers to the same sentence in the contract. One backend keeps the incremented value in a register and stores it only after the slot check; the other drops its decrement from a branch delay slot and moves it below the slot check, so the counter update follows the transfer in program order. Both end with the compiler matching the interpreter. The chain limit itself does not move: a real chain of 40 programs still stops after 33 transfers on the interpreter and on the fixed backends alike.

There is a related, undocumented consequence worth knowing while you read the prologues. The newer backends keep a *pointer* to the counter in the frame — x86-64, arm64 and LoongArch64 all do — and their epilogues pop either the counter itself or that pointer, depending on whether the program that is exiting is a subprogram. The older ones keep the value itself — in a frame slot or in a fixed register — and share it along the chain by jumping past the target's prologue, which is the instruction the target's own entry code would otherwise use to reset it. Which counter a subprogram that tail-calls draws on therefore depends on the backend, and no public document says so.

## Verification path

1. **Compare against the interpreter on the machine you ship.** The cheapest oracle is the same kernel: run one program that tail-calls an empty slot, then a populated one, once with the JIT off and once with it on, and compare the return value. On x86-64 and arm64 the switch will not help you — the [JIT sysctl documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/Documentation/admin-guide/sysctl/net.rst) says that with the always-on option the value is 1 and cannot be changed, so those hosts always execute native code. The same comparison under an emulator, on the architecture you deploy to, is the usual way this class of bug is found.
2. **Count empty slots against your budget, not just real hops.** If your dispatcher probes several slots before choosing one, every probe on a buggy backend eats a unit. Either populate every entry, or make the last program in a chain the one that handles the fallthrough, so a spent budget degrades into a decision instead of a silent stop.
3. **Do not let a chain depend on the exact number.** The budget is 33 today and is not exported to user space, so a design that needs "at least 33 hops" is one compile-time constant away from breaking. The upstream selftest for tail calls asserts the count of 33 directly, which tells you what is a contract and what is a coincidence.
4. **Narrow your index by hand.** If you compute a slot index from anything wider than 32 bits — a hash, a masked counter, a value loaded from a map — write the truncation in the program rather than trusting each backend to do it. A wrong upper half on one architecture looks like a missing map entry.
5. **Check your kernel before you trust a backend.** Today's fixes are marked for the stable trees, and one of them notes that the commit which raised the limit from 32 to 33 is also the commit that introduced the misplaced decrement on that backend — so a backport that skips it changes which revision is at fault. On a released kernel, assume the backend's behaviour, not the interpreter's.
6. **Test the taken path with a value that differs from the fallthrough.** The whole reason `0xcc` against `0xb2` is legible is that the target returns something the caller never would. A test where both paths return the same number cannot see this bug at all.

## Limitation

This answer is about which of the 33 units a *failed* tail call spends, and it stops there. It does not say what else differs between the interpreter and a native backend: today's mail also carries fixes for a sign-extending store immediate, for shift counts that are not masked, and for signed division on 32-bit PowerPC — the same class, a different instruction. It does not cover the tail-call *compatibility* rules the verifier applies when a program is put into a map; a separate submission today shows that two kernel tracing programs with the same shape can still share one array and so escape per-target helper permissions, which is a second way a chain is not what it looks like. And it does not apply to the bounded loop helper or to a program's instruction limit: those are enforced by the verifier at load time and fail loudly, which is exactly what a tail call never does.

## References

- [A 32-bit MIPS fix, with the emulator results and the two earlier backend fixes](https://lore.kernel.org/bpf/20261229194206.1132404-1-utkuerol71@gmail.com/) — the empty-slot bug, the 32-versus-33 boundary, and the s390 and 64-bit PowerPC precedent.
- [The SPARC64 fix](https://lore.kernel.org/bpf/20261229193418.1130257-1-utkuerol71@gmail.com/) — the counter stored before the null check, and the matching interpreter commit.
- [The follow-up with the emulator comparison](https://lore.kernel.org/bpf/20261229195141.1153618-1-utkuerol71@gmail.com/) — before and after under an emulator, including the case where the budget was not leaked.
- [The 64-bit MIPS index fix](https://lore.kernel.org/bpf/20261229223714.1655609-3-utkuerol71@gmail.com/) — why a valid index with a non-zero high word falls through, and why no out-of-bounds access is possible.
- [The SPARC64 index fix](https://lore.kernel.org/bpf/20261229223656.1655556-3-utkuerol71@gmail.com/) — the same narrow index rule on the other backend, with the emulator check that shows the call reaching its target afterwards.
- [The 32-bit RISC-V fix, third revision](https://lore.kernel.org/bpf/20261229193303.1130041-1-utkuerol71@gmail.com/) — including why the recorded origin commit moved, and what that changes for stable backports.
- [The interpreter's tail-call path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/core.c) — the order of the three checks, the counter update, and the verifier prototype that returns nothing.
- [The helper's own documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/bpf.h) — failure modes, fallthrough behaviour, and the documented limit of 33.
- [The commit that made the interpreter count only transfers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=3733f4be2870)
- [The commit that raised the limit from 32 to 33](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=ebf7f6f0a6cd)
- [The x86-64 JIT tail-call emitter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/net/bpf_jit_comp.c) — the counter update placed after the slot test, and the pointer-versus-value epilogue.
- [The arm64 JIT tail-call emitter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/arm64/net/bpf_jit_comp.c) — compare, increment in a register, store only when the slot is populated.
- [The tail-call selftest that measures the budget](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/testing/selftests/bpf/prog_tests/tailcalls.c) — where the value of 33 is asserted from user space.
- [The constant-slot wrapper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/lib/bpf/bpf_helpers.h) — why the wrapper is declared to return nothing.
- [The JIT switch documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/Documentation/admin-guide/sysctl/net.rst) — which architectures can turn the JIT off at all.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope, and content was readable from one of them. The kernel BPF mailing list was fully readable and supplied every item below: on the run date, thirty-nine threads had their newest message dated that day, carrying at least 191 messages between them by the archive's own per-thread counts. The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive and reported zero messages in the 24-hour window and zero in the bounded seven-day window — genuinely empty, and reported as empty rather than as unread. Their public invitation pages resolve to a join screen whose channel views need a signed-in session, so they add nothing this run. The two chat workspaces with no archive (ten allowlisted channels) had no visible-browser session available on this host and are reported as inaccessible, not as quiet. The practitioner forum answered with its loading shell only, because its post list is built by script after the first byte; its content is therefore unavailable, not quiet.

**One day of differential testing against the interpreter.** The day's dominant shape was exactly the question above: counting revisions, more than a dozen threads used one method — run a native backend and the interpreter side by side under an emulator, and compare their answers. The findings behind those threads were the empty-slot budget on five backends, a 32-bit index compared as 64 on two, shift counts not masked to the operand width on three, a shift by the same register twice on two 32-bit backends, a store immediate zero-extended where it should be sign-extended, a sign-extended load that was not, and division by a constant computed the wrong way on one 32-bit backend. Two general lessons transfer. The first is that the verifier defines semantics and each backend re-implements them from scratch, so any per-instruction semantic is a candidate for divergence. The second is about test design: the reports that landed carry the *smallest* program that makes the two paths return different numbers, and each names the emulator, the configuration switch that permits the interpreter, and the number of boots per side.

**A permission that survives a jump when nobody meant it to.** The most substantial core fix today is a two-patch pair about what a tail call may carry with it. A previous change had tightened tail-call compatibility by comparing what each hook tells the verifier against its prototype, but kernel tracing programs still shared a single compatibility key, so two tracing programs attached to different functions with the same signature could sit in one program array and reach helpers that their own attach target forbids. The fix encodes the two per-target helper permissions into that key, guards them on the saved context type as well as the destination program so that detaching cannot widen them, and adds selftests for the direct insert, a two-hop bridge program that never calls anything, the reverse rejection at load time, and the invariance of the key across attach and detach. The report says all six negative assertions reproduced on an unpatched tree. This is the same boundary as the Q&A above, one level up: a tail call transfers control across a check that models the *shape* of the target, not everything the target is allowed to do.

**Virtual devices and XDP keep finding arithmetic that assumes too much.** Three items in the day's window are the same mistake with different variables. A virtual pair's checksum offload is being switched off on the peer while a program is attached, and today brought a selftest and review replies for that series; the underlying point is that a promise made by one end of a link is not carried across a redirect. A driver's choice of transmit queue compared the current queue count against the CPU count instead of asking whether dedicated queues exist at all, and the second revision added a first patch for the case where the device advertises one feature without another, so queues are counted that can never exist — an index past the end of an array, read without the lock that would at least make the access orderly. And a virtual device's configuration accepted any 16-bit headroom and tailroom: a maximum reservation makes a 16-bit header offset truncate, which turns a packet offset negative, which a later arithmetic step converts into a pointer four gigabytes past the buffer. The last of the three was applied today. The shared lesson is to bound a configuration value in the interface that accepts it, because every downstream user of the field would otherwise have to re-derive the limit.

**A loop the verifier accepts is a loop that runs.** A bug report from the previous week got its correction today, and the correction is the useful part: the privilege needed for a long accepted loop is broader than first reported, because the trip-count helper returns nothing at all unless a privileged flag is set, so a partially privileged caller is refused instead of running. The reproducer itself is two nested counter loops accepted after thirteen processed instructions, with a trip count at the ceiling for each level; the runtime check that would have caught it inspects each loop on its own, so nesting multiplies without limit. The observed failure is a soft lockup, and the task stayed runnable five seconds after being killed. Two fix directions were named: instrument the accepted back-edge the way the bounded-loop constructs are instrumented, or refuse a program whose nested trip counts multiply past the runtime budget. The first changes how long a program may run; the second changes which programs load. That trade-off is the whole argument, and it is not resolved in the window.

**A privileged loop as an availability problem.** The same report carries a consequence for anyone who delegates privileges rather than handing out full root: a token that grants the BPF capability to a container lets that tenant occupy one host CPU for as long as it likes, unkillably. Fleets that set the option to panic on a soft-lockup or on a stalled read-copy-update convert that into a host restart. The report is explicit that it tested the test-run path only, and that the same loop attached to a busy network or tracepoint hook is inferred rather than measured — a good example of a claim left visibly open.

**Loader cost, twice, and both cheaply described.** Two build and load-time items appeared. One tool's symbol-table loader parsed kernel symbols with unbounded field widths, which is the classic shape of a buffer written past its intended length by input nobody controls. The other is a report that the loader library's type-deduplication step behaves close to quadratically on one class of input, where the hash deliberately ignores referenced type identifiers so names that collide by design land in one bucket; the honest caveat inside the report is that the measurements were taken against a revision some weeks old, so it is a lead and not a verdict. For a practitioner the debug path for a slow load is the same in both cases: measure the step, not the whole load, and check whether the input has many same-shaped types.

**Tracing on the other side of the same machinery.** A twenty-six-patch series on the function-probe layer used by tracepoint-style programs touched registration, module teardown, locking, and argument parsing, and one of its patches exists because an exit handler still ran after its matching entry probe had been skipped. It is worth reading even for pure eBPF users: that layer is what several hook types sit on, and its teardown races show up as module-removal failures rather than as BPF errors.

**Two small applied fixes worth knowing about.** Besides the virtual-device room bound, a batched transmit path was made to discard a packet its transport rejects instead of retrying it forever, matching the behaviour a plain send already has; the symptom of the old behaviour is a stalled transmit queue with no error surfaced. Both were applied during the window, so they are a lead on which kernel version you need, not a discussion.

**What remains open across the day.** The empty-slot and index fixes are unreviewed at the close of the window; they are marked for the stable trees, and none of them has a maintainer reply saying the shape is right. The tracing-permission pair deliberately omits the stable tag, per the kernel's own developer guidance, while asking the maintainer to consider queuing its first patch for stable trees — and it needs an earlier core commit as a prerequisite, so older branches need a small backport adjustment either way. The accepted-loop report asks a direct question — was unbounded runtime intended? — and got no answer in the window. The virtual-pair checksum series has a selftest but no accepted review. And the quadratic loader report is a measurement against a stale revision that nobody has re-run. On the coverage side, both archive-backed chat workspaces are now empty in both the daily and the bounded weekly window for a second consecutive run, so the only substantive public discussion this run came from one source.
