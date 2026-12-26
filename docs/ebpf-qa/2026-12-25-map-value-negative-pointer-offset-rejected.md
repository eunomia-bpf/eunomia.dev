# Why does the verifier reject an in-bounds map value store after you subtract from the pointer, and what did the fixed offset become?

**Short answer:** because a constant you subtract from a pointer no longer lives in a separate signed field that gets folded into the access offset — it now lives in the register's variable-offset bounds, and the very first bounds check that runs on a memory access treats the *unsigned* maximum of those bounds as the worst-case offset. Subtract eight from a map value pointer and the unsigned maximum becomes an almost-64-bit-wide number, which trips the "far bigger than any realistic pointer offset" guard (`BPF_MAX_VAR_OFF`, half a gibibyte), and the store is refused as an "unbounded memory access" — even though the same instruction's positive offset puts the access exactly at zero. The access was never out of bounds; the offset bookkeeping that used to prove it in-bounds moved into a representation whose unsigned view reads a negative constant as a huge positive one. Load the pointer into a plain scalar-free form — or keep the pointer arithmetic in the non-negative direction and address backwards from the access instruction — and the program loads again on both old and new kernels.

## The program and the refusal

The reported reproducer is six instructions long once the map lookup is done. `r7` holds a value pointer into a one-entry array map whose values are 800 bytes; then:

```text
 9: r7 += -8
10: r1 = 1
11: *(u64 *)(r7 + 8) = r1
```

The actual byte touched is `r7 - 8 + 8`, offset zero of the map value — as in-bounds as an access can be. The store is a plain constant-offset store: nothing variable, nothing to prove at run time. On the kernels of one release ago this loads; on the current release it fails with:

```text
11: (7b) *(u64 *)(r7 +8) = r1
R7 unbounded memory access, make sure to bounds check any such access
```

The same shape comes out of compilers, not just hand-written assembly: any loop that walks an array from a negative index base — `for (i = -1; ...)` accessing `base[i+1]`, or a header pointer that starts before the payload — can be lowered to pointer subtraction followed by a store with a positive offset. Real affected programs exist: an agent-monitoring company's compiled object set contained tens of programs that stopped loading when the kernel changed, and they fixed it privately, in their own source, by reworking the accesses — without an upstream report. Today's report is the upstream version of that story, with a clean reproducer and a bisection.

## What the change actually was

For most of the verifier's life, a pointer register kept its offset in two pieces: a signed fixed part (`reg->off`) for constants you added or subtracted, and a "variable offset" tnum for everything runtime-dependent. A memory access added the fixed part into the instruction's offset before any bounds check ran. The old access path said so out loud:

```c
	/* for access checks, reg->off is just part of off */
	off += reg->off;
```

So for `r7 = value - 8`, `off` became `-8`; then the store's own `+8` brought it to zero; the unsigned maximum of the *variable* part stayed zero; every bounds check passed.

One release ago, that split representation was consolidated away. The commit's own summary is accurate — "All offsets are now represented solely using `.var_off` and min/max fields" — and its rationale is real: one place to check instead of two, and pointer registers that can be compared and widened for loop convergence without demanding the fixed part match exactly. That commit is in the current stable release tree; the two kernel versions on either side of it are the two answers to "did this always behave this way?": the parent of the commit accepts the reproducer, the commit itself refuses it, and current development kernels still refuse it.

## Why "unbounded" — the mechanism, step by step

After `r7 += -8`, the new representation computes the register's bounds as the arithmetic result of the subtraction: signed minimum and maximum are both `-8`, and the *unsigned* maximum is `2^64 - 8`, because unsigned bounds describe the same bits viewed unsigned. There is no rule at this point that says "a pointer's offset is a signed quantity clamped to a small range"; the bounds are just the arithmetic truth of the 64-bit value.

The access check that runs first for a map value is the generic region check, and its order is decisive:

```c
	if (reg_smin(reg) < 0 && ...) {
		verbose(env, "%s min value is negative, either use unsigned index or do a if (index >=0) check.\n", ...);
		err = -EACCES;
		goto report_error;
	}

	err = __check_mem_access(env, reg, argno, reg_smin(reg) + off, size, mem_size, ...);
	...
	if (reg_umax(reg) >= BPF_MAX_VAR_OFF) {
		verbose(env, "%s unbounded memory access, make sure to bounds check any such access\n", ...);
		err = -EACCES;
		goto report_error;
	}
```

Walk it for the reproducer. `off` here is the instruction's `+8`, and the fixed `-8` is *not* added to it — it is inside `reg_smin`/`reg_umax`. The signed-minimum branch: `reg_smin` is `-8`, which is less than zero, and `-8 + 8` is zero, which fits in an int and is not below zero — so this check passes silently. The minimum-bounds access check: `reg_smin + off` is `-8 + 8 = 0`, size 8, map value 800 — in bounds, fine. Then the guard: `reg_umax` is `2^64 - 8`, which is far above the half-gibibyte limit, and the error fires. The signed side of the arithmetic proved the access exact and safe; the *unsigned* side of the same register, read as a worst-case offset, is astronomically large, and the guard does not reason about which side is the right one to trust for a pointer that walked backwards.

That is the whole bug: not a bounds-check failure, not an imprecision in the analysis, but a representation change that moved a negative constant into a field whose unsigned interpretation is meaningless for offsets, combined with a guard that compares exactly that unsigned value against a small constant.

There is a second, quieter consequence of the same representation: any pointer whose bounds wander outside the "not far" window — signed minimum below or signed maximum above the same half-gibibyte magnitude — has its scalar facts deliberately blurred to a coarse range, so old knowledge about the pointer is *dropped* rather than preserved. For a small negative constant the register keeps exact bounds (`smin = smax = -8`), so this blur does not fire on the reproducer; but a program that subtracts a runtime-computed amount can hit it after the bounds check already rejected the access.

## Verification path

1. **Reproduce it in isolation.** Take any array map, look up a value, subtract eight, store with offset eight. The refusal message names the register and says "unbounded" — and the message is the tell: an *unbounded* complaint about an access whose every component is a constant means the checker is looking at bounds that include the negative constant, not at your access.
2. **Bisect the boundary yourself.** The two-kernel test is cheap and definitive: the parent commit accepts the program, the consolidation commit refuses it. If you carry distribution kernels, test the release that introduced the change rather than assuming a slow drift.
3. **Distinguish this from a real out-of-bounds store.** A genuinely out-of-bounds access on a current kernel reports the map value's size and the exact offset: "invalid access to map value, value_size=800 off=..." — the size-aware message, not the unbounded one. Seeing "unbounded" on a constant-offset access is the signature of the negative-constant case.
4. **Fix forward, in source.** The robust form works on both old and new kernels: keep the register's arithmetic non-negative, and put the negative reach in the access instruction. `*(u64 *)(r7 + 0)` after walking `r7` forward, or — when you genuinely need to walk backwards — re-base once: `r7 += 8` after the loop's negative walking, or address from the lookup result directly and let the compiler emit non-negative offsets.
5. **Check your build for the shape.** Compiled programs hit this through loop lowering; the pattern to look for in verifier failures is a pointer arithmetic instruction with a negative constant followed by a load or store with a positive constant offset. A one-off failure of that shape on a new kernel is this regression, not a bug in your bounds logic.

## Limitation

The report is one day old at the time of writing: the bisection is the reporter's, the mechanism reading above is from reading the current checker source, and no fix has been posted yet. A fix could take at least three shapes — re-folding a *constant* negative offset into the access offset the way the old code did; special-casing pointer registers so only the signed bounds feed the far-offset guard; or widening the guard's exemption range — and the shape matters for whether *your* particular program starts loading again. Until one lands, the practical answer stays source-level: walk pointers forward, address backwards.

One boundary holds regardless of the fix: a genuinely variable negative offset — a runtime value that can be negative, added to a pointer — was already refused before the change, with the "min value is negative" message, and will stay refused. The regression is strictly about constants.

## References

- [The regression report](https://lore.kernel.org/bpf/20261225214850.419544-1-priya13swarn@gmail.com/T/#u) — the reproducer, the exact verifier log, the four-kernel test matrix, the real-world program counts, and the regression-tracking tag.
- [The consolidating commit](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=022ac0750883) — "use reg->var_off instead of reg->off for pointers": the rationale, the migration verification, and its own list of selftests whose messages changed.
- [The register state definition](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/bpf_verifier.h) — pointer registers after the change: no fixed-offset field, offsets in the shared scalar bounds, and the signed and unsigned minimum and maximum accessors the checker reads.
- [The generic region check](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — `check_mem_region_access()`: the negative-signed-minimum branch, the minimum-bounds check, and the `BPF_MAX_VAR_OFF` guard that produces the "unbounded" message; the map-value path through `check_map_access()`; and `bpf_blur_far_offset()`, which drops offset knowledge for pointers whose bounds stray far.
- [The variable-offset limit](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/bpf_verifier.h) — the comment defining the half-gibibyte limit and why it exists: to keep offset plus size arithmetic from overflowing.
- [The verifier file before the change](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c?id=ed20a14309e0) — the parent version: `off += reg->off` in the access path, and the separate fixed-offset field in pointer arithmetic.
- [The release that carries the change](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tag/?h=v7.1) — the tag containing the consolidating commit.
- [The real-world fix, merged privately](https://github.com/elastic/quark/pull/360) — the agent-observability project's own rework of its bounded accesses, whose title names the kernel version where its programs stopped loading.

## Community discussion today

**Coverage.** Of the six allowlisted communities, one was readable with full content and four were honestly empty or unreachable. The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive: both connections succeeded and reported zero messages in the 24-hour window and zero in the bounded seven-day window — empty, and reported as empty rather than as unread. The two chat workspaces with no archive (ten channels) stayed **inaccessible**: their public invitation pages answered that the invitation is invalid or expired, and no channel content is reachable without a signed-in session — a coverage gap, not a quiet day. The public practitioner forum was readable through its newest-first listing and held one new item inside the window, a self-authored project post with no comments yet and no unresolved technical question. The public mailing list, read from its index and message pages, carried the day's weight: the question above came from it. In all, four communities and fourteen allowlisted channels were reviewed or probed, with one providing the day's discussion.

**A map value store that is in-bounds and still refused.** The question this page answers. The shape deserves the emphasis it got on the list: the store's offset arithmetic resolves to a constant, the map value is large, and the checker still calls it unbounded — because the negative constant the program subtracted from the pointer is now carried in the register's bounds, whose unsigned maximum is meaningless for offsets, and the guard that fires compares exactly that unsigned value against a small limit. The bisection is clean, the mechanism reading is from the checker source, and the reporter offered selftests for both the constant and variable-offset cases; what it still lacks is a posted fix and a decision about which side of the representation the fix belongs on. The wider lesson for anyone shipping compiled BPF: a change to how the verifier *represents* what it knows can reject programs whose access reasoning was always sound, and the only durable protection is to keep pointer arithmetic in the non-negative direction so no representation has to interpret a negative constant.

**A verifier-internal uninitialized value, now with a reproducer.** The memory-state checker's report about reading map *fields* (as opposed to map *values*) through a read-only map pointer moved a step forward: a reproducer now exists, and the automatic bisection blames a years-old commit. The underlying shape is small but instructive — a local type identifier is passed to a function that fills it only for struct-pointer fields, then handed onward uninitialized for scalar and plain-pointer fields; the consumer ignores it in those cases, so nothing is functionally wrong, but the memory checker flags the flow anyway. A one-line initialization patch was posted the previous day and has drawn no maintainer reply yet. The lesson generalizes to the same file this page's question lives in: the verifier's own bookkeeping is code too, and its variables deserve the same initialization discipline the checker enforces on everyone else. [The report with reproducer](https://lore.kernel.org/bpf/6b2edd02.4e65ba38.df62d.021e.GAE@google.com/T/#t) · [The one-line fix](https://lore.kernel.org/bpf/20261224181410.1823124-1-omermetekaya0@gmail.com/T/#u)

**A new way to consume a ring buffer, at second revision.** The record-by-record ring buffer interface returned for a second review round. The design problem it answers is real: in the kernel's overwrite mode the producer does not wait for the consumer, so a callback-based consumer can be handed a record that is being overwritten *while it reads it* — the callback pattern cannot express "copy first, then check whether the copy was invalidated". The new API returns records without consuming them, separates consumption (release) from progress, adds an explicit rewind, and exposes an invalidated test the consumer must use in overwrite mode. The revision's own changelog shows the review working: the invalidation test now checks the *last* record rather than the first since the release, a 32-bit library consumer can find the kernel's overwrite position through BTF instead of assuming field offsets, and the load ordering of the two positions now mirrors the kernel's own order. Two kernel-side ordering fixes for overwrite mode ride along in the same series and do not depend on the rest. Worth reading for anyone building event pipelines: the handshake between kernel producer and userspace consumer is a memory-ordering problem first and an API-shape problem second. [The series](https://lore.kernel.org/bpf/CAP01T75zfSOeyXXL2bOKsO2ey1dYQ8sZ2Myp4JAMR=1bVaE8mw@mail.gmail.com/T/#t)

**Linking objects with jump tables, fixed at the linker.** A two-patch libbpf fix for a load failure that only appears with recent compilers and the newest CPU target: a large switch becomes a jump table in a special section, entries are written as offsets from the section start with no relocation, and the static linker moves every object after the first — leaving the entries pointing where the code *used* to be. The loader then refuses the map it finds the table in. The fix teaches the linker to adjust each entry by its section's new base, once per table. The impact statement is the interesting part: a widely deployed security agent's probe object — over a hundred files linked into one object — had zero of its two hundred programs load in that configuration, and all load with the fix; the default build is unaffected because it does not select the newest CPU target. The reporter's own honesty is worth keeping: the compiler *could* emit relocations for these entries, and objects built today have none, so the linker needs the fix either way. [The series](https://lore.kernel.org/bpf/20261225194432.406225-1-priya13swarn@gmail.com/T/#t)

**Teaching the verifier how long the packet is.** The day's largest series, fifteen patches and thirty-eight messages, attacks the oldest practical limit in packet programming: the checker proves how many *constant* bytes a check has covered, but not that a length variable itself fits, so a checksum helper call with a runtime length, or a loop over the packet bounded only by data-end, is refused. The series makes the packet length one of the equations the verifier can relate, so the same programs load directly. The cover letter's measured claims are the unusual part: real projects' workaround code shrinks by an order of magnitude in some places (a checksum loop from thousands of instructions to dozens), no program that loads today is lost, and load-time cost stays within one percent on four large real-world program sets. The honest section is the bad-cases list: generated programs with several nested loops over plain numbers can *worse*n — some that load today are refused — because the same equation machinery explores more states. That trade — precision in one dimension bought with state-space growth in another — is the verifier's recurring dilemma, and this series is the most quantified statement of it in some time. [The series](https://lore.kernel.org/bpf/20261225130949.55536-1-sebastian@sebastiandrazsky.com/T/#t)

**A memory-management maintainer's late objection to a merged kfunc.** A thread that merged one release ago gained a maintainer reply today, and it is the sharpest governance signal of the window: the new "copy into the current task's user memory" kfunc uses the same forced-access flag that ptrace uses, and the memory-management maintainer's position is that this flag exists *for ptrace and similar core mechanisms only* — a new BPF entry point that writes into a process's address space, including over read-only private mappings, bypasses the policy machinery that was carefully built to constrain exactly that class of access, and the patch merged without a memory-management ack. The maintainer asks for a patch removing the forced-access usage in the current release, and the thread's other lesson is procedural: when a BPF feature touches core memory-management semantics, the relevant subsystem's maintainers belong in the loop before merge, not five weeks after. [The objection](https://lore.kernel.org/bpf/20261105102343.311331-1-jolsa@kernel.org/T/#m8fad97628c5cf90052e9bf01d4fda72f9da11e97)

**A scheduler's cancelled tasks, reported honestly.** A small sched-ext fix with an exemplary report: when a scheduler's root enable aborts partway, tasks that finished their init callback but never reached enable are still passed to the exit callback with the cancelled flag *false* — inconsistent with the sub-scheduler path and with the flag's documented meaning. The fix publishes a committed flag before the enable transition and clears it if the transition fails. The automated review of the patch raises the race worth thinking about: tasks exiting concurrently could observe a committed scheduler with the flag still clear, so the ordering of the publish against the state transition is the actual correctness question, and it is open until a human reviews it. [The fix](https://lore.kernel.org/bpf/sashiko-outbox-288290@kernel.org/T/#t)

**A practitioner forum thread.** The one new forum item in the window is a self-authored post: a bpftrace-syntax tracing tool that runs over SSH and executes from memory without touching disk, extending the probe-pair syntax to make latency measurement a first-class notion. No comments yet, and no unresolved question to carry — but the *shape* is the recurring one this year: observability tooling for machines you cannot leave files on, which is the same constraint set that keeps driving userspace eBPF runtimes and static-binary tracing distributions.

**What remains open across the day.** No maintainer has yet replied to the verifier regression report or its offered selftests; the decision of where the fix belongs — folding constants back into access offsets versus guarding the unsigned bound — is unmade. The forced-access kfunc objection needs a removal patch for the current release. The packet-length series has thirty-eight messages of review and no resolution in the window. And the ring buffer record API is one review round in, with the overwrite-ordering kernel fixes still riding in the same series.
