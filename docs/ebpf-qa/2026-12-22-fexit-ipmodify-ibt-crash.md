# Why can an fexit program crash an IBT kernel when a kprobe or a livepatch shares the same function?

**Short answer:** because the two instrumentation mechanisms disagree about how to reach the traced function, and on x86-64 one of them reaches it with a plain indirect call to an address that is not a legal indirect-call target. An `fexit` or `fmod_ret` program normally calls the original function directly. When some *other* ftrace user also modifies the instruction pointer on that same function — a livepatch, a kprobe with a post-handler, or the `fail_function` error injector — the BPF trampoline is rebuilt with a flag that says "reach the function through the caller's saved address" instead, and on x86 that becomes `call *%rbx`. With Indirect Branch Tracking enabled, every indirect call must land on an `ENDBR` instruction. The address in that register is usually nine bytes into the function, or the error injector's private return stub, and neither has one, so the CPU raises a control-protection fault that by default panics the kernel. A patch posted to the BPF mailing list today changes the trampoline to *return* to that address, which is what the function tracer itself has always done.

## The mechanism

### 1. Two ways for a trampoline to reach the traced function

A return-only or return-modifying trampoline has to call the original function, so the BPF trampoline code sets two flags for it. In `kernel/bpf/trampoline.c`:

```c
	if (tnodes[BPF_TRAMP_FEXIT].nr_nodes ||
	    tnodes[BPF_TRAMP_MODIFY_RETURN].nr_nodes) {
		/* NOTE: BPF_TRAMP_F_RESTORE_REGS and BPF_TRAMP_F_SKIP_FRAME
		 * should not be set together.
		 */
		tr->flags |= BPF_TRAMP_F_CALL_ORIG | BPF_TRAMP_F_SKIP_FRAME;
	}
```

Later, in the same file, the flag that decides everything below is added — but only if another tracer shares the function:

```c
	if (tr->flags & BPF_TRAMP_F_CALL_ORIG) {
		if (tr->flags & BPF_TRAMP_F_SHARE_IPMODIFY) {
			tr->flags |= BPF_TRAMP_F_ORIG_STACK | BPF_TRAMP_F_SKIP_FRAME;
		} else if (IS_ENABLED(CONFIG_DYNAMIC_FTRACE_WITH_JMP)) {
			tr->flags &= ~BPF_TRAMP_F_SKIP_FRAME;
		}
	}
```

`BPF_TRAMP_F_ORIG_STACK` means: do not jump to the function's start, go to wherever the function tracer left the instruction pointer for this call. The reason is correctness, not performance. A livepatch wants unpatched tasks to keep running the old body and patched tasks to run the new one; a kprobe post-handler wants execution to resume after the probe site; an error injector wants to skip the body entirely. If the BPF trampoline jumped to the start of the old function, it would undo all three.

That sharing is negotiated by the function tracer rather than assumed. A livepatch, a kprobe post-handler and an error injector all register as operations with the `IPMODIFY` flag, and the function tracer records that fact per call site. When a direct call site — which is how a BPF trampoline attaches — is registered on top of such a call site, the tracer calls back into the BPF side, the BPF side sets `BPF_TRAMP_F_SHARE_IPMODIFY` and returns a retry code so the trampoline is rebuilt with the new flag. Without that handshake the attach is refused with a busy error: two users cannot both rewrite the instruction pointer at the same address.

### 2. The flag becomes one indirect call

On x86-64 the flag turns into two instructions, still present in the current just-in-time compiler in `arch/x86/net/bpf_jit_comp.c`:

```c
		if (flags & BPF_TRAMP_F_ORIG_STACK) {
			emit_ldx(&prog, BPF_DW, BPF_REG_6, BPF_REG_FP, 8);
			EMIT2(0xff, 0xd3); /* call *rbx */
		} else {
			/* call original function */
			if (emit_rsb_call(&prog, orig_call, image + (prog - (u8 *)rw_image))) {
```

Load the saved return address, call it. The `else` branch is worth noticing: every other path to the original function goes through a helper that first emits the call-depth accounting and then a direct call, so the call is subject to the return-stack-buffer machinery. The `call *%rbx` is raw. The patch posted today makes that its second complaint: the raw indirect call bypassed the retpoline and call-thunk machinery and was not counted for call-depth tracking, and its version of the fix restores both.

### 3. What actually sits at that address

Here is the layout that decides the bug. A kernel built with both Indirect Branch Tracking and function tracing starts every instrumented function with a four-byte landing pad and then the five-byte tracing call site:

```text
   0:  f3 0f 1e fa      endbr64
   4:  e8 .. .. .. ..   call <tracing site>
   9:  8d 47 01         ... the function body continues here
```

Those sizes are declared in the kernel headers: `ENDBR_INSN_SIZE` is four bytes (zero when the kernel is built without IBT) in `arch/x86/include/asm/ibt.h`, and `MCOUNT_INSN_SIZE` — the size of the tracing call, also spelt `X86_PATCH_SIZE` in the BPF JIT — is five bytes in `arch/x86/include/asm/ftrace.h`. The BPF JIT adds both when it wants the real function body:

```c
		if (is_endbr(orig_call))
			orig_call += ENDBR_INSN_SIZE;
		orig_call += X86_PATCH_SIZE;
```

So the resume address for a tracer that has just run at the entry is `function + 4 + 5 = function + 9` — three bytes past the landing pad, into the middle of the body, no `ENDBR` in sight. And that is precisely where the two common neighbours leave it:

- **A kprobe with a post-handler.** The kprobe handler for ftrace-backed kprobes sets the instruction pointer to the probe address plus one for the breakpoint emulation, and on resume it sets it to the probe address plus the tracing-call size, "as if there is a 5 byte nop", before running the post-handler. That is `function + 9`. Note that the kprobe code picks its operations set by exactly one test — whether a post-handler exists — so a kprobe *without* one is not an instruction-pointer modifier at all, and a `fentry` program sharing a function with it takes the direct-call branch instead.
- **A livepatch in transition.** The livepatch handler sets the instruction pointer to the new function for tasks in the patched state; for tasks still in the unpatched state it leaves it alone, which means `function + 9`, and it also leaves it alone for the "nop" replacements that retire a patch, because setting it there would loop forever. Its operations are registered with `FTRACE_OPS_FL_IPMODIFY`.

The patch's own measurements match this: every case it lists that faults involves `function + 9` — a kprobe post-handler plus a return trampoline, a livepatch disable transition, and the nop functions of an atomic-replace patch.

### 4. The injected case points somewhere else entirely

When the error injector actually injects, it does not resume at all. Its handler sets the return value and then redirects the instruction pointer to a private stub, defined in `arch/x86/lib/error-inject.c`:

```asm
	"just_return_func:\n"
		ANNOTATE_NOENDBR "\n"
		ASM_RET
```

The `ANNOTATE_NOENDBR` is a statement of fact: no landing pad, because the function tracer reaches it by returning, not by calling. So an injected error puts a bare `ret` at the target of the BPF trampoline's `call *%rbx` — again an illegal indirect-call target, and this one has nothing to do with the function's own layout. This is why the bug shows up in both directions: injecting and not injecting.

And the injector is an instruction-pointer modifier even when it injects nothing. The error injector registers a kprobe with a post-handler, and it is the presence of that post-handler that selects the instruction-pointer-modifying operations set, so simply naming a function in the injector's file is enough to put the trampoline into the `ORIG_STACK` shape.

### 5. Why the result is a panic and not a warning

Indirect Branch Tracking is the forward-edge half of Intel's Control-flow Enforcement Technology: an indirect call or jump faults unless the target begins with an `ENDBR` instruction. In the kernel's own configuration text, `X86_KERNEL_IBT` is `def_bool y` on x86-64 with a supporting toolchain, so this is the default for distribution kernels, not an expert setting.

The fault is handled in `arch/x86/kernel/cet.c`. It prints the function it landed in, then:

```c
	pr_err("Missing ENDBR: %pS\n", (void *)instruction_pointer(regs));
	if (!ibt_fatal) {
		...
		__warn(__FILE__, __LINE__, (void *)regs->ip, TAINT_WARN, regs, NULL);
		...
		return;
	}
	BUG();
```

`ibt_fatal` starts as true, and the boot option `ibt=warn` clears it. So the default behaviour on an affected call is `BUG()` — a dead kernel, from what looks like a harmless combination of one BPF program plus one debugging knob. With `ibt=warn` the same event is a warning, which is what makes it countable in a test. The reporter's trace from an emulated machine shows both the fault and its caller:

```text
 Missing ENDBR: __x64_sys_nanosleep+0x9/0xf0
 kernel BUG at arch/x86/kernel/cet.c:133!
 RIP: 0010:__x64_sys_nanosleep+0x9/0xf0
  bpf_trampoline_6442538053+0x77/0x121
```

### 6. Why "return to it" is the fix

The function tracer never had this problem, because it never calls the address. Its register-saving caller restores the registers and then simply returns to the saved value; where nothing had called it first, it pushes a dummy value so the return-stack buffer stays balanced. Its assembly says so:

```asm
	/*
	 * The above left an extra return value on the stack; effectively
	 * doing a tail-call without using a register. This PUSH;RET
	 * pattern unbalances the RSB, inject a pointless CALL to rebalance.
	 */
```

A `ret` is not an indirect branch call, so Indirect Branch Tracking does not check its target at all. The patch moves the same shape into the BPF trampoline — push the saved address, jump over a small rebalancing call, land on it, discard the extra slot, return — which also lets the call be given the accounting the raw `call *%rbx` skipped. The trade it accepts is that the final return is always mispredicted, which is acceptable precisely because this shape only exists while some other tracer shares the function, so no fast path is being lost.

The same class of bug was fixed on arm64 with its Branch Target Identification equivalent some time ago, in commit `738a96c4a8c3` ("bpf, arm64: Fixed a BTI error on returning to patched function"), which is a useful reminder that a BPF trampoline bug of this kind is usually architecture-specific and needs checking per architecture.

One variant is worse, and it is not about this patch's addresses. On a kernel with Fine Indirect Branch Tracking — enabled by `FINEIBT`, which is `def_bool y` whenever IBT, the compiler-side control-flow integrity and the retpoline mitigation are all on — function entry landing pads are *poisoned*: the `ENDBR` is replaced by a unique four-byte no-op and indirect callers are expected to go through the control-flow preamble instead. The BPF JIT knows about this for its own images, and refuses one feature because of it:

```c
	/*
	 * FineIBT poisons ENDBR at the entry of a JITed function and expects
	 * indirect callers to go through the CFI preamble instead.
	 */
	return cfi_mode != CFI_FINEIBT;
```

Under that configuration the counts were the largest of the whole measured matrix — seven hundred and four occurrences before the change, none after, against two hundred and ninety-two in the retpoline-with-call-depth configuration and twenty in the kprobe case. And it added cases that look safe: a redirect to a function that *does* have a landing pad, and a livepatch sitting quietly in steady state, both fault there too, because those landing pads are poisoned.

## Verification and debugging path

The cheapest reproduction, from the patch's cover letter, needs an x86-64 kernel with IBT enabled and the function error injector compiled in:

```bash
# terminal 1: make the traced function always return an error
echo __x64_sys_nanosleep > /sys/kernel/debug/fail_function/inject

# terminal 2: with a fexit program attached to __x64_sys_nanosleep
sleep 5
dmesg | grep 'Missing ENDBR'
```

Without a fix, the default kernel dies at that point. Boot with `ibt=warn` first if you want to survive it and count occurrences instead: that option is read in the same CET file that raises the fault. Two details make this debuggable rather than mysterious. The reported address is `function + 9` for the resume case and the injector's stub for the injected case, and the frame below it is a BPF trampoline, which tells you the *caller* is the trampoline rather than the traced function being corrupt. To tell whether your own function share is at fault, check what else is attached: any livepatch covering the function, any kprobe with a post-handler (`bpftrace` and other kprobe-based tracers use them), and any name written into the injector's file. Note that the injector's file keeps its effect until the name is removed, so clean up by writing it with a leading `!`.

The layout claim in section 3 is checkable without a kernel at all. Compile one small function with both the tracing call and branch protection enabled and disassemble it:

```bash
gcc -O1 -pg -fcf-protection=branch -fno-pie -c -o layout.o t.c
objdump -d layout.o | sed -n '/<traced>:/,/^$/p'
```

which gives the `endbr64` at offset zero and a five-byte call at offset four, so the body resumes at nine. Two instructions of the trampoline itself assemble and disassemble the same way, and with the rebalancing call of the new version left out the two shapes sit side by side:

```text
   0:  48 8b 5d 08   mov    0x8(%rbp),%rbx
   4:  ff d3         call   *%rbx
   6:  ff 75 08      push   0x8(%rbp)
   9:  c3            ret
```

That is the whole of the old and new shapes side by side; the old one calls a four-byte-padded body's middle, the new one returns to it. The live kernel run was not possible here: this host's CPU supports Indirect Branch Tracking, but the host cannot load BPF programs or be rebooted with a different CET option, so no in-kernel fault was reproduced on this machine — the reproduction numbers quoted above are the reporter's, from an emulator with the feature enforced.

The new selftest is the other half of the change, and the automated review it already drew contains two traps worth knowing even if you never touch this code. The test arms an injection through a per-thread counter, and a review note points out that any intervening syscall — including a buffered write on standard output, which verbose test mode performs — can consume that counter before the intended call runs, so the injection lands on the wrong call and the assertion fails for an unrelated reason. A second note is that the counter has to be reset in the teardown path, not only consumed, or the next test inherits it. Both are general rules for fault-injection tests, not x86 rules.

## Limitations

- This is about one architecture's implementation of one flag. The fault needs x86-64 with IBT enforced: `CONFIG_X86_KERNEL_IBT` on, a CPU and firmware that enable the feature, and `ibt=off` not on the kernel command line. `arm64` has its own, already-fixed version of the shape.
- Only the shared-function trampoline is affected. A return trampoline with no instruction-pointer-modifying neighbour takes the direct-call branch and is untouched, which is why the bug stays hidden until someone combines a BPF program with a debugging or patching tool on the *same* function.
- The combination is not rare but it is also not the common case: it needs a post-handler kprobe, a livepatch, or an error-injector entry, and a plain kprobe, a plain fentry or a plain tracepoint does not qualify.
- The fix is not backportable without adjustment. The patch says it applies as-is to kernels 6.12 and later, and that 6.1 and 6.6 need a small backport because their call-depth-accounting helper differs. Mainline still has the indirect call today, and the test is new, so nothing here is fixed in a kernel you are running now.
- The patch does not fix the thing the selftest deliberately avoids checking. As the test's own comment says, an injected return value does not survive this trampoline, before or after the change: the caller receives something arbitrary. That is a separate issue, and the selftest uses a system call precisely because its value is only read back in user space.

## References

- [The patch set posted today](https://lore.kernel.org/bpf/20261222173018.679096-1-yehoshuapw@gmail.com/) — the report, the reproduction recipe, the before-and-after fault counts across three compiler and mitigation configurations, and the stable-kernel backport note.
- [The trampoline change itself](https://lore.kernel.org/bpf/20261222173018.679096-2-yehoshuapw@gmail.com/) — the two instructions it replaces, the reasoning about the resume address, and the ftrace precedent.
- [The new selftest](https://lore.kernel.org/bpf/20261222173018.679096-3-yehoshuapw@gmail.com/) — why the error injector counts as an instruction-pointer modifier even when it injects nothing, and why the test uses a system call.
- [The automated review of that selftest](https://lore.kernel.org/bpf/sashiko-outbox-284744@kernel.org/) — the injected-counter traps quoted above.
- [The x86 BPF just-in-time compiler](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/net/bpf_jit_comp.c) — the flagged indirect call, the direct-call branch, the landing-pad arithmetic, and the FineIBT restriction.
- [The BPF trampoline](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/trampoline.c) — where the call-original flag is set, where the share flag turns into the caller-address flag, and the retry handshake.
- [The function tracer's instruction-pointer bookkeeping](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/trace/ftrace.c) — why a direct caller and an instruction-pointer modifier need an explicit agreement.
- [The register-saving ftrace caller](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/ftrace_64.S) — the return-to-address pattern and the rebalancing call the fix copies.
- [The kprobe side of the same file set](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/kprobes/ftrace.c) — where the resume address is set, and the post-handler branch.
- [Which kprobe operations set is used](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/kprobes.c) — the operations sets and the single post-handler test that selects the instruction-pointer-modifying one.
- [The error injector](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/fail_function.c) — its kprobe and post-handler, and where the redirect is armed.
- [The injector's return stub](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/lib/error-inject.c) — the stub with no landing pad.
- [The livepatch handler](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/livepatch/patch.c) — its operations flags, the transition logic, and the nop case.
- [The control-protection fault handler](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/cet.c) — the printed line, the fatal flag, and the boot option.
- [Indirect Branch Tracking in the headers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/ibt.h) — the landing-pad size, the poison value, and the sealing macro.
- [The kernel configuration entry](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/Kconfig) — the default-on IBT entry and the FineIBT entry above it.
- [The sealing pass](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/alternative.c) — where landing pads of functions that are not indirect targets are turned into padding.
- [The function tracer sizes](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/ftrace.h) — the tracing-call size used in every offset above.
- [The function error injection documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/fault-injection/fault-injection.rst) — the interface the reproduction writes to.
- [The arm64 fix for the same class](https://github.com/torvalds/linux/commit/738a96c4a8c3) — the branch-target-equivalent bug, fixed earlier on another architecture.
- [The commit this restores a correct target for](https://github.com/torvalds/linux/commit/316cba62dfb7) — the change that introduced the caller-address path.

## Community discussion today

**Coverage.** The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive, and the same run's probe reported zero messages for every one of them in the 24-hour window and zero in the bounded seven-day window: empty, and reported as empty rather than as unread. The two allowlisted chat workspaces that have no archive (ten channels) stayed **inaccessible** — this host's shared visible browser never accepted a connection during the run, and the ordinary browser used instead reached only a public invitation page, which answered that the invitation is invalid or expired, with no signed-in session available. That is a coverage gap, not a quiet day. The public practitioner forum was readable through the ordinary browser's newest-first listing, and the mailing list was read from its public index and raw message pages: the index carried 49 threads, 38 of them last active today (coordinated universal time), 27 of those concerning BPF, XDP or AF_XDP. The question above came from that list.

**The same bug, one architecture each.** The subject of this page is the clearest instance, but the day carried its second half separately: a fifth version of a change that makes arm64 stop reporting the caller twice when the kernel builds a call chain from registers the sampling layer filled in itself instead of an exception. Its history is the useful part for anyone writing a stack walker. One revision marked those registers with a processor-mode value and skipped the extra frame on that test, and it was rejected because that mode field has architectural meaning and cannot be borrowed as a marker; the next revision filtered the duplicate at the caller instead, and the fifth went back to deriving the frame from the caller's own frame pointer. Two lessons generalise to `bpf_get_stack`-style users: a field that means something to the hardware is not available as a flag for your bookkeeping, and a synthetic register set needs an explicit decision about whether the leaf frame is real. The x86-64 form of the duplicate was fixed earlier, so a stack trace can be correct on one architecture and wrong on another in the same kernel. [The series](https://lore.kernel.org/bpf/20261222204206.847953-1-andrii@kernel.org/).

**Attach latency is a grace period held under a global lock.** A single-patch report measures the cost of an ordinary XDP attach and detach and explains it precisely: the update path waits for a grace period so no caller is left in the half of the dispatcher image being rewritten, and that wait is the normal variant, taken while the networking lock is held — so every attach, and every device removal with a program attached, pays a full grace period under a global lock. The measured medians on a 32-virtual-CPU guest go from roughly eight milliseconds to about a quarter of one on attach and four to a quarter on detach, a little over ninety percent, by switching to the networking-aware variant, which expedites the wait when that lock is already held. The reasoning for why the expedited wait is safe is the part to keep: readers run the programs with bottom halves disabled, which the expedited grace period waits for as well. The follow-up the same day is a good example of a portability failure nobody on x86 would see: on two randomly configured older-toolchain architectures the change fails to link, because the symbol it needs does not exist in those builds, which is the same class of "works on my configuration" problem [this page met when a feature probe needed the kernel's error code](/ebpf-qa/2026-12-20-feature-probe-with-a-narrow-token/). [The patch thread, including the two build reports](https://lore.kernel.org/bpf/20261221-feat-xdp-dispatcher-sync-net-v1-1-e0ba1265669f@linux.dev/).

**A subsystem that kept getting band-aids rewrote them instead.** The largest series of the day, twenty patches, reworks the lifetime and locking rules of the input-layer BPF hooks after several months of individually reviewed fixes. Its own summary is the most honest kind: static analysis kept finding problems, each individual fix looked reasonable, and the real diagnosis was that the fixes were being stacked — mutexes over mutexes, serialization where a read-copy-update guard was wanted — with no tests covering the races being fixed. It groups the reports into three causes, all of them lifetime questions: a read-update guard whose lifetime ended too early relative to the device it protected, an event buffer that was not allocated and freed consistently with the device, and device teardown racing the hooks that still assumed a live device. It also states what could not be tested with the normal user-space test harness — the races between teardown states could not be driven reliably — and adds in-kernel unit tests for exactly those, keeping the user-space tests for the ordering cases they can control. For anyone attaching to hooks in a driver subsystem, this is the general warning: a program attached to a device hook outlives the device in every test that does not deliberately destroy one, and the interesting failures are detach racing teardown, and a program calling into a device that has stopped. The maintainer expects review in January rather than over the holidays, so the shape may still change. [The series](https://lore.kernel.org/bpf/20261222-wip-hid-bpf-fixes-v1-0-dae7bfb60e48@kernel.org/).

**The checker keeps losing facts it had, and the day produced three patches about it.** Three postings within twenty-four hours, and a fourth the day before, all describe the same shape from different angles: the verifier holds a bound, and then loses it across an operation that ought not to matter. Spilling a scalar to the stack and later writing through a pointer whose offset is not a constant can discard what the checker knew about the spilled value; a comparison whose two sides differ by a known amount can lose that difference; and a whole series in progress proposes recovering the missing bounds for indices handed to callback functions, for keys of a map read inside a callback, for context fields readable only through a narrower field, for read-only map reads at variable offsets, and for a few related cases. A selftest accompanied today's fix, which is the reliable signal for these changes: the fix is small and the interesting part is the program shape that used to be rejected. Two practical readings for anyone whose program is refused. First, if a check passes with a constant offset and fails with a variable one, the loss is in the checker's handling of the spill, not in your arithmetic — and the shape that works today is to prove the bound again after the store instead of before it. Second, a same-day note titled as a list of further false positives, explicitly framed as patches that would change how the verifier works, is a reminder that the rules you work around are themselves under repair. [Today's fix](https://lore.kernel.org/bpf/20261222230743.19188-1-priya13swarn@gmail.com/), [the same author's list of further cases](https://lore.kernel.org/bpf/20261221233650.4151522-1-priya13swarn@gmail.com/), [the in-progress bounds series](https://lore.kernel.org/bpf/20261221231643.4148390-1-priya13swarn@gmail.com/).

**What landed for the next merge window.** The BPF pull request was applied during the day, and the reply that records it repeats the summary the maintainer wrote: about ninety thousand lines added against twenty-six thousand removed, four hundred and forty commits, and roughly half of the added lines in tests. That ratio is worth stating plainly for readers who evaluate a subsystem by its feature list: the largest single category of work in this merge window is the machinery that proves behaviour, which is also why fixes arriving now so often come with a test that fails without them — the change on this page included, which adds its test in the same set. [The record](https://lore.kernel.org/bpf/179796339601.1050289.2824880385722238714.git-patchwork-notify@kernel.org/).

**A carried question from the public forum, and what the sources say.** The forum's one open technical question is still unanswered: a policy program that gates cross-group signalling over six hooks, and finds that a process can still direct asynchronous I/O signals at a task in another group because the delivery path bypasses all six. The public sources answer the two questions it asks. Both hooks it wonders about exist: the delivery one is declared as an integer hook with a default of zero — meaning it can deny — and the owner-setting one is declared as a void hook, which is why the reporter's instinct is right: the owner-setting side can record who asked, but cannot refuse. That asymmetry is written into the [hook declaration file](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h), so "record at set, judge at delivery" is the shape the hooks are built for rather than a workaround. The part the reporter asks about that the sources *do* qualify is the execution context: the kernel documents the asynchronous-signal send path as one that can be reached from interrupt state, so a program on the delivery hook must assume it may run there, which rules out anything sleepable and any map operation that is not safe in that context. A separate caution the reporter contributed is worth repeating because both halves of it are documented kernel behaviour rather than a quirk of their tooling: device and inode numbers are encoded differently in user space and in the kernel's own inode field, so a key built from one will silently miss every lookup made with the other — loudly for an allow list, silently for a deny list — and the verifier treats a hook's pointer argument as never null, so a null test written against it is removed as dead code rather than warned about. The unresolved part remains genuinely unresolved: whether a simpler gate exists that does not require a per-file record of the owner. [The question, including its own findings](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/), and the [hook declarations](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h) that settle the two asked parts.

**Also in the window, in one line each.** A fix in its fourth version for buffers leaked and never reclaimed when a zero-copy send from a packet socket fails, now spread across several drivers one by one; further driver changes around the same packet-socket memory, including one that stops a driver from calling a page-addressing helper on memory that was never handed to the page allocator; a networking change that keeps a fragment's mapped state correct when a device redirects a frame; a second version of a request that probe loads and atomic operations be normalized in the dumped instruction stream a user sees, so two programs that differ only in how a probe is written compare equal; one architecture gaining the sign-extending load and store instructions in both of its just-in-time back-ends, in a resend, which usually means the first version drew no review at all; a third back-end gaining atomic support; and a two-patch set that keeps only the header of a just-in-time compiled classic filter or subprogram, which is the memory-accounting counterpart of the "what does a loaded program actually cost" question. None of these had a reply in the window that changed what a program should do, so they are recorded as observation, not advice.
