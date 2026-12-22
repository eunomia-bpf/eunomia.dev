# Why can a BPF string search find a high byte in one kfunc and miss it in another, and why can the fix depend on the CPU?

**Short answer:** because those two functions declare the character they search for with different C types, and a scalar argument crosses the boundary between your program and the kernel as bits, not as a type. The kernel is built with unsigned `char`; a BPF object built by clang defaults to signed `char`. So a byte at or above 0x80 arrives in the register sign-extended. Where the parameter is `char`, the callee's comparison truncates both sides back to one byte and the two agree. Where the parameter is `int`, the comparison is 32 bits wide, the byte read from the string is zero-extended, and they can never be equal. A patch posted to the BPF mailing list today changes the last odd declaration to `char`, and a reply in the same thread explains why that fix is not complete: once the parameter says "unsigned, one byte", two CPU architectures' BPF just-in-time compilers are exactly the ones that skip the register cleanup the application binary interface asks for. The verifier is silent through all of this, because for it both declarations are simply "a scalar".

## The mechanism

### 1. What upstream declares today

The read-only string operations in `kernel/bpf/helpers.c` are a small family, and three of them take the character as `char`:

```c
__bpf_kfunc int bpf_strnchr(const char *s__ign, size_t count, char c)
__bpf_kfunc int bpf_strchr(const char *s__ign, char c)
__bpf_kfunc int bpf_strchrnul(const char *s__ign, char c)
```

The fourth takes it as `int`:

```c
__bpf_kfunc int bpf_strrchr(const char *s__ign, int c)
```

Every body is built the same way. It reads the haystack one byte at a time through a no-fault accessor into a local of type `char`, here named `sc`, and compares that local against the argument:

```c
	__get_kernel_nofault(&sc, s__ign, char, err_out);
	if (sc == c)
		return i;
```

So the whole question is what `sc == c` means when `sc` is `char` and `c` is `int`.

### 2. Two different "char" in one comparison

Two independent build decisions decide the answer.

The kernel says so in its own top-level `Makefile`, in the flags applied to every C file it compiles:

```make
KBUILD_CFLAGS += -funsigned-char
```

In the kernel, then, `sc` holds 0 to 255, and the integer value the comparison promotes it to is that same number with zeros above.

The other half happens on your machine. clang's own language-option table defaults plain `char` to signed, and its BPF target description — which does set the sizes and signedness of `long`, `ptrdiff_t`, `intptr_t` and `int64_t` — leaves the plain `char` type alone. Unless you pass the flag yourself, a byte stored in a `char` in your BPF program is therefore negative, and promoting it to `int` for a call sign-extends it: byte 0xE9 becomes -23, or 0xFFFFFFF9 in the 32-bit register.

Put those together and the asymmetry follows by itself:

- against an `int` parameter, the kernel compares 233 with 0xFFFFFFF9. Not equal. `bpf_strrchr()` reports "not found".
- against a `char` parameter, both sides are one byte, the truncation is implicit in the type, and 0xE9 equals 0xE9. `bpf_strchr()` reports the index it found.

This is exactly the report on the list today: for a string with 0xE9 at index 2 and again at index 5, the forward search returns 2 while the backward search returns -ENOENT, and the same result appears on both x86-64 and arm64.

It reproduces without a kernel. Compiling the two loop shapes twice — once with the kernel's unsigned `char`, once with clang's signed `char` — on the same byte value gives:

| caller's plain char | parameter type | result |
| --- | --- | --- |
| signed | `int` (today's odd one) | not found |
| signed | `char` (the other three) | index 5 |
| unsigned | `int` | index 5 |

and the third row is the useful one: with an `int` parameter, a caller whose `char` is unsigned already works, which is why the bug looks random across programs that search for the same byte.

### 3. Why the kernel's own C primitives do not have this problem

The plain C versions in `lib/string.c` take `int c` too — that is the shape the C standard gives them — and they are immune because they say the truncation out loud:

```c
char *strrchr(const char *s, int c)
{
	...
		if (*s == (char)c)
	...
}
```

That cast is the entire difference. A kfunc's body usually drops it, because the parameter type is expected to do the job — and a parameter type can only do that job when the caller and the callee agree about what a `char` means. A kfunc has no cast and no agreement available: the argument arrives as an opaque register, so the declared width is the only place the value can be cut back to a byte.

### 4. Why nothing complains at load time

You might expect the loader to notice that the program's `char` and the kernel's `char` are not the same type. It cannot, and does not try.

The BTF argument check accepts an integer argument of either declaration; the integer's own size is what the argument is measured in, and its per-argument flags record exactly one thing about signedness — whether the integer type is a *signed* integer. Nothing in that path compares the kernel's declaration against the caller's notion of `char`, because the compiled object does not carry the caller's notion: by the time the program is a BPF instruction, the argument is a scalar register with a 64-bit value and no type at all. The patch author puts the same point in one line: the prototype changes only from `int` to `char`, which the verifier treats as a scalar either way. That is a true statement about compatibility — no already-compiled program stops loading — and it is also the reason the mistake was invisible for as long as it was.

### 5. Why the fix is not portable

Here the reply on the same thread matters more than the patch. Once the parameter is `char`, BTF describes it as an *unsigned one-byte* argument, and the flag routine quoted above sets the "signed" flag only for signed integers, so this argument is now marked unsigned. Two 64-bit architectures whose application binary interfaces require a caller to zero-extend an unsigned one-byte or two-byte argument then rely on the BPF just-in-time compiler to have done that extension — and both of them skip precisely that case.

The RISC-V 64 compiler decides per argument whether any extension is needed at all:

```c
				bool sign = fm->arg_flags[idx] & BTF_FMODEL_SIGNED_ARG;
				u8 arg_sz = fm->arg_size[idx];

				if (arg_sz == 8 || (arg_sz != 4 && !sign))
					continue;
```

For a one-byte unsigned argument, `arg_sz` is neither 8 nor 4 and `sign` is false, so the loop continues and emits nothing: the upper bits of the register keep whatever they held. The LoongArch compiler has the same shape behind an explicit comment about the interface:

```c
	/* ABI requires unsigned char/short to be zero-extended */
	if (!sign && (size == 1 || size == 2))
		return;
```

The consequence is a second failure with the same symptom. On those two targets the callee compares the argument with dirty upper bits still present, so the new selftest still reports "not found" — the fix works only where the callee ignores the upper bits anyway. That is the ordinary pattern on the two big server architectures, and it is visible in the code a compiler emits for the two parameter types: with `char`, the comparison is a single-byte compare of the low register half, which cannot see the garbage; with `int`, it is a full 32-bit compare, which can. Compiling the same loop with both prototypes confirms the two different instructions.

So the real boundary is not "which type is right" — `char` is right, and matches the three siblings — but **who truncates**: the caller's interface rules, the just-in-time compiler, or the callee's instruction. Today the answer is different on each of the three, and that is why the reviewer asks for the extension to be emitted in both compilers rather than for the prototype to be walked back.

## Verification and debugging path

1. **Compare the forward and the backward search on one string.** Build a test string with a byte at or above 0x80 in two places, call the forward search and the backward search on it, and compare the answers. An asymmetry between two functions of the same family is the signature of this bug; a plain "not found" from both is a different problem, usually a zero byte stopping the scan early.
2. **Ask your own object which `char` it was built with.** One expression settles it at run time inside the program: `(char)255 < 0`. The same information is available to the preprocessor as `__CHAR_UNSIGNED__`. Both were re-checked here on a plain compiler with each flag in turn, and the two answers always agree, so a program can report its own signedness instead of guessing from its build system.
3. **Carry an explicit unsigned type until the kernel is fixed.** Passing the searched byte as `unsigned char` instead of `char` is enough on the affected declarations: the value the kernel receives is then already zero-extended, which is the third row of the table above. The same holds for a byte read out of a `u8` array or a map value.
4. **Run the high-byte case on every architecture you ship.** A prototype change that only alters a narrow argument type has no load-time effect and can be correct on one just-in-time compiler and wrong on another. The upstream selftest is the right place to add such a case — its own high-byte test expects index 5 and fails with -ENOENT before the change.

## Limitations

- The proposed prototype change is not enough by itself. Any kfunc argument of type `char`, `u8`, `u16` or a signed equivalent depends on the compiler to bring the register into the shape the interface expects, so the remaining work is one per-architecture fix that covers every narrow argument, not one per function. Until that lands, the `char` declaration is only as reliable as the compiler it runs on.
- The class of affected programs is narrow in another way: only bytes at or above 0x80 differ. A program that searches ASCII text sees the same answer from every member of the family, which is how the mismatch survived from the commit that introduced these functions until today's report.
- These functions remain C-string primitives whatever the argument type: every one of them stops at the first zero byte, and a string longer than the 65536-byte cap yields a size error rather than a partial scan. A byte above 0x80 is fine; a zero byte inside the buffer is not, and that limit is not going away.
- The verifier's silence is a general property, not a quirk of this family. A future prototype change to any narrow integer type will also be invisible at load, so a rejected or misbehaving program cannot be diagnosed by comparing prototypes alone.

## References

- [The patch posted today](https://lore.kernel.org/bpf/20261221065554.10647-1-li.richking@gmail.com/) — the four-declaration mismatch, the 0xE9 example with its before-and-after numbers, and the fixes tag it repairs.
- [The same-day reply on that thread](https://lore.kernel.org/bpf/sashiko-outbox-281059@kernel.org/) — the zero-extension argument, both compiler snippets, and the still-failing selftest on two targets.
- [The string kfunc implementations](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/helpers.c) — the three `char` declarations, the one `int` declaration, and the shared no-fault byte loop.
- [The kernel build flags](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Makefile) — the flag that makes the kernel's plain `char` unsigned.
- [The C string primitives](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/lib/string.c) — the standard functions with the explicit cast the kfuncs omit.
- [BTF argument typing and flags](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) — where an integer argument's size is taken, and where only a signed integer is flagged as signed.
- [The RISC-V 64 just-in-time compiler](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/riscv/net/bpf_jit_comp64.c) — the per-argument test that skips one-byte unsigned arguments.
- [The LoongArch just-in-time compiler](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/loongarch/net/bpf_jit.h) — the same skip, behind the comment naming the interface requirement.
- [The clang language option table](https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Basic/LangOptions.def) — the option that defaults plain `char` to signed.
- [Where clang builds the plain char type](https://github.com/llvm/llvm-project/blob/main/clang/lib/AST/ASTContext.cpp) — the one conditional that turns that option into a signed or unsigned type.
- [The BPF target description](https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Basic/Targets/BPF.h) — the integer types it does set, and the one it does not.
- [The string kfunc selftests](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/testing/selftests/bpf/progs/string_kfuncs_success.c) — the expected result per call, and where a high-byte case belongs.
- [The commit that added these kfuncs](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=e91370550f1f) — the change the mismatch dates from.
- [The extended attribute size limit](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/limits.h) — the 65536 cap these scans stop at.

## Community discussion today

**Coverage.** Two archive-opted chat workspaces (three allowlisted channels) were read through the approved read-only archive: both connections reported zero messages in the 24-hour window and zero in the bounded seven-day window, so the archive was empty for this run and is reported as empty, not as unread. The two allowlisted chat workspaces that have no archive (ten channels) stayed **inaccessible**: their channels need a signed-in web session, this host's shared visible browser did not answer at all during the run, and the ordinary browser used instead could reach only public invitation pages, which report that the invitation is invalid or expired — so no channel content was readable. That is a coverage gap, not a quiet day. Two public sources were fully readable: the kernel BPF mailing list, whose front page listed 69 active threads, 52 of them last touched inside this run's window (the list itself is dated in coordinated universal time), 33 of those about BPF, XDP and AF_XDP, libbpf, the verifier, the input/output ring integration, or the scheduler extension; and one public practitioner forum, whose newest item was two days old, so it contributed no question today. The question on this page comes from the mailing list.

**A narrow type at a boundary, twice in one report.** The subject above is the day's clearest example of a class that showed up in several threads: information the loader and the verifier do not carry across the program-to-kernel boundary. Its reply is the second half of the same class — a calling convention that the kernel trusts a compiler to honour. A reader who wants the general rule should take this from it: a scalar argument has no type once the program is loaded, so anything the kernel relies on about its width or signedness has to be enforced by an instruction, not by a declaration. [The argument flags](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) and [the per-argument extension test](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/riscv/net/bpf_jit_comp64.c) are the two places to check for any narrow kfunc argument.

**Programs that are safe but rejected, and the fixes that change the rules.** Two series and one request-for-comments arrived together, and together they are the most useful reading of the day for anyone who has been fought by the verifier. The first series gives bounds where the checker currently loses them: an index a loop callback receives, a key read of an array map inside a callback, a context field that is readable only through a narrower field, a read-only map read at a variable offset, the union of several spilled values on the stack, and a read-only data section. The second keeps a relation the checker already saw — the difference between the two numbers a jump compares — instead of dropping it. The letter that follows them is the honest one: five further classes were found in which a program that cannot go wrong is rejected, and each of those would need the checker's *rules* to change, not merely a bound it already knows to be propagated. Two examples are worth memorising as things to write around today: a global function is checked once for any argument, so a bound the caller established does not enter it and a bound it establishes does not leave it; and a helper result that could be a pointer plus a mask can lose the bound entirely. The practical consequence for a program author is unchanged for now — keep the bound and the indexed read in one function, and mask the index at the point of use rather than trusting a caller. [The five cases](https://lore.kernel.org/bpf/20261221233650.4151522-1-priya13swarn@gmail.com/), [the bounds series](https://lore.kernel.org/bpf/20261221231643.4148390-1-priya13swarn@gmail.com/) and [the comparison-relation series](https://lore.kernel.org/bpf/20261221232806.4149866-1-priya13swarn@gmail.com/) are all on the list.

**Closing a BPF link from inside a loop can hang the loop.** A thread that began last week reached a concrete diagnosis today. A change that made completion posting release a request's file synchronously, rather than deferring it, turns out to be wrong for one file type: putting the last reference to a link file attached to an input/output ring releases it while the ring's own lock is held, and the release path takes a global lock and then wants that same ring lock again — the reverse order from everywhere else. Inside a single ring that is a self-deadlock, and because the global lock is never released, the stall is not confined to the ring that caused it. The proposed remedy is to defer the release for exactly this file type. Anyone who tears down such a link from a submit path should read it as: close links from a plain thread, not from the loop you are also submitting in, until this lands. It is the same teardown-latency family as [the io-uring link question answered here last week](/ebpf-qa/2026-12-11-io-uring-bpf-stale-link-unregister/), and it arrived with [a related fix for a wait that never sleeps](https://lore.kernel.org/bpf/926da849-702c-4664-83e5-e7c176e9706c@gmail.com/).

**Memory a map allocates inside its own constructor is charged to nobody's cgroup.** A short patch names a mechanism that explains a common confusion in capacity planning. A map remembers which memory cgroup owns it only *after* its constructor has returned, so everything the constructor allocates — including the per-CPU value areas that dominate a preallocated per-CPU map — is charged to the root instead. The report's shape is a cgroup whose per-CPU maps are several times larger than its own limit, with no per-CPU usage in its statistics. The fix charges the creating task while the owner is not yet recorded, and distinguishes that case from the case where BPF accounting is off. Until it lands, the honest reading of a cgroup's statistics for such maps is incomplete, and the way to see the real cost is the host-level total, not the per-cgroup number. [The patch with its measurements](https://lore.kernel.org/bpf/20261221-fix-bpf-map-alloc-memcg-v1-1-c21419799ded@linux.dev/).

**A weak kernel symbol can fail to load on a kernel that has type information.** A two-patch loader fix documents a failure mode whose message points at the wrong thing: an object mixing a typeless kernel symbol with a *weak typed* one fails to load with a complaint about a pseudo type identifier that is neither variable nor function. The cause is that the loader, when it looks up the typeless symbol in the kernel symbol list, also settles the typed one from it, and then relocates it with an unresolved identifier — even though the kernel does have the type information the typed symbol wants. The practical rule: a symbol you resolve through the kernel symbol list should stay typeless, and a typed weak symbol needs the real path. The fix skips typed symbols in that lookup and adds such a symbol to the loader's own weak-symbol test. [The series and its error string](https://lore.kernel.org/bpf/20261221-libbpf-typed-ksyms-kallsyms-v1-0-4bbeb7f63aa4@condado.dev/).

**A register the probe never sees.** A fourth version of a kernel change returns to a limit described on this page in December: a uprobe program cannot read a floating-point argument whose only copy is in a vector register, because the probe hands it general-purpose registers and there is nothing on the stack to read. The proposal is now a sleepable call that copies the probed task's floating-point register set, in the layout the debugger interface uses, so the individual values become reachable by offset. The boundaries are worth noting: it works only where a probe of that kind is allowed, which means uprobes, and it refuses with a permission error from work-queue and task-work callbacks. [The cover letter](https://lore.kernel.org/bpf/20261221220819.3618546-1-deparker@redhat.com/), against [the earlier answer on this subject](/ebpf-qa/2026-12-10-uprobe-cannot-read-float-argument-in-xmm-register/).

**A pointer the checker trusts, into memory it cannot bound.** A source audit, explicitly without a live reproducer, argues that a walk through a trailing flexible array on the trusted pointer types is not marked as fault-prone: the reads are not rewritten to their fault-safe form, a load-acquire on such a pointer is not rejected, and a plain memory copy inside one ring-buffer helper will accept one. It names the three pointer shapes involved and the exact predicates that let each case through, and the underlying tension is the one described [when this page looked at the fault-safe load path](/ebpf-qa/2026-11-22-probe-mem-smap-range-check-vs-page-fault-fixup/): a proof that a pointer is trustworthy is not a proof that an unbounded walk through it stays inside an object. Until a reproducer exists, the useful advice is the conservative one — bound such a walk in the program rather than relying on the trust flag. [The audit](https://lore.kernel.org/bpf/24stIfQpZ6oxQ5dw3mF37h0MQo3HBHnnoVfh@velvetcuriosity.com/).

**Invalidation is by function identity, not by what the call did.** In the same packet-metadata thread a reviewer makes a point that applies to every packet program: a call that can change the packet invalidates the packet pointers a program already holds, and today that list is keyed on the function alone, so a call that would only ever hand back a read-only view still invalidates them. The request is to key it on the argument flag instead. Meanwhile the behaviour is the conservative one, and the safe program shape is unchanged: reload the pointers after any such call rather than assuming the call was inert. [The review](https://lore.kernel.org/bpf/20261218221040.94340-1-joonwonkang@google.com/).

**A carried question, still unanswered, and what the answer is.** The practitioner forum's open technical question — a policy program that gates cross-group signalling over six hooks, and finds the signal-delivery path bypasses all six — has still had no replies since it was posted. It overlaps a second, older unresolved question there: a tracepoint program whose records go missing only under load, where the author's own instrumented comparison showed the kernel-side event stream complete and the BPF-side counts short, and who moved to a raw tracepoint program to work around it. That workaround has a documented reason, and it is worth stating here since the original thread has none. The ordinary tracepoint and kprobe run path keeps a per-CPU counter and steps around the program when that counter is not exactly one, with the comment that another program is already running on this CPU so nothing new is entered — and it *counts* what it skipped, per program, in a field a standard loader tool prints on request. A raw tracepoint program deliberately does not share that gate: the code says it runs despite the counter so that normal, interrupt and non-maskable-interrupt contexts can be used concurrently, at the cost of the caller providing its own re-entry safety through a per-program context. So "some events vanish silently" and "the totals differ between the two ways of attaching" are the expected behaviour of the first form, not a lost record, and the diagnosis path is the counter rather than a guess: read the per-program miss count, and if it moves while events are missing, the suppression is the cause. [The run path and both comments](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/trace/bpf_trace.c), [the per-program recursion context and its counter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/bpf.h), and [the tool that reports the counter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/bpf/bpftool/prog.c).

**Also in the window.** In one line each, from the same list: a change that makes one packet dispatcher update wait in the network-aware way rather than the ordinary one; a nine-patch fix, in its fourth version, for buffers leaked and never cleaned up when a zero-copy send from a packet socket fails, spread over six device drivers; a driver series that restores the address, the filter table and an attached packet program after a resume, one of whose revisions exists because a device reset drops all three at once; a request for comments about letting the lock validator refuse page faults under locks marked as such, which touches the same who-is-allowed-to-fault-here question as the fault-safe load path above; a request for comments, in its third version, about a minimum protection level that a kernel extension can ask for on another's behalf; the continuing request that one security module's policy-management capability stop being judged by which other modules happen to be loaded, now in its second version; two scheduler-extension fixes for deadlocks the validator cannot see because they hide behind a fork or a processor going away; a change that sizes a call frame by the deepest program a tail call can reach, now in its seventh version; a new call that asks the kernel to start reading a file ahead of a program's own reads; a tool change that dumps a large map with batched lookups instead of one key at a time; two just-in-time compiler changes on smaller architectures, one for two-byte return values, one for calls and instruction folding on a 32-bit port; a reorganization of the packet-buffer pool's memory layout, and a transmit-watchdog recovery series, both continuing from yesterday; and the stable-branch review batches, whose 40-message subject lines are a useful index of which fixes the maintainers think matter. None of these was both concrete enough and different enough from the pages above to carry a day of its own.
