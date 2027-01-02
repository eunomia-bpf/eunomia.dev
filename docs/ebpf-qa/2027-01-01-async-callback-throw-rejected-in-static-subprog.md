# Why does a valid BPF program fail to load when a timer callback calls a subprogram that throws 99?

**Short answer:** because the verifier verifies a static subprogram called from an async callback as if it were on its own, and that standalone verification drops the one frame that says "this code runs inside an async callback". The throw check then falls through to the ordinary return range for the program type. A timer callback's return value is never read by anyone, so a thrown value should be exempt from that range, but once the frame is gone the exemption is invisible and a throw of 99 is rejected as an illegal verdict for an egress hook: `At program exit the register R1 has smin=99 smax=99 should have been in [0, 3]`. The same throw written directly in the callback body loads fine. Two repairs are in the window: refuse the standalone path for a throwing, non-recursive subprogram reached from an async callback, or carry the async-callback flag through the standalone path into the throw check.

## Where the frame disappears

An async callback is a function the kernel calls later on the program's behalf: a timer callback registered with `bpf_timer_set_callback()`, an RCU callback, a task work callback. When the verifier enters such a function through the normal call path, it marks the new frame with `in_async_callback_fn`. That single flag is what later exempts a thrown value from the return range:

```c
static int check_unwound_value(struct bpf_verifier_env *env, int regno, const char *reg_name)
{
	if (env->cur_state->frame[0]->in_async_callback_fn)
		return 0;
	...
	return check_return_code(env, regno, reg_name);
}
```

The comment above it states the rule plainly: in a program with `bpf_throw()`, landing pads pass the thrown value on and the main program returns it, so the value is checked like a normal return, except in an async callback, whose return value nobody reads.

Static subprograms are usually verified differently. When a call to a subprogram needs no caller state, the verifier runs it on its own, in a fresh single-frame state, instead of pushing a new frame onto the caller's stack. The decision is `func_is_on_its_own()`. Its standalone path, `call_func_on_its_own()`, rebuilds a fresh state and copies over exactly one context flag, the RCU one:

```c
	/* the frame that says so is not there when the function is verified */
	callee->in_rcu_callback_fn = in_rcu_callback(env);
```

The async-callback flag is not copied. So a subprogram that only ever runs from a timer callback is still verified standalone, with `frame[0]->in_async_callback_fn` false, and the exemption in `check_unwound_value()` never fires. The thrown value reaches `check_return_code()`, which enforces the return range of the program type. For a `cgroup_skb` egress program that range is the set of verdict values the hook accepts, reported as `[0, 3]`, and 99 is not in it.

This is why the identical throw in two places behaves differently. Put `bpf_throw(99)` in the callback function itself and the frame that entered it was marked when the verifier set up the callback, so the check returns early. Move the same throw into a static helper the callback calls, and the helper is verified on its own, the mark is gone, and the program is rejected.

## What the repairs change, and what they leave open

The first repair adds one guard to `func_is_on_its_own()`: when the subprogram might throw, is not recursive, and the current frame is inside an async callback, do not verify it on its own. The subprogram is then checked inside the caller's frames, `frame[0]` still carries the async-callback mark, and the throw is accepted. The conditions are each doing work:

- `might_throw` is set on a subprogram that calls `bpf_throw()` or calls something that does, so plain helpers keep the cheaper standalone path.
- Recursive subprograms stay standalone, because verifying them inside the caller's frames would run out of frames; they and their callees can still lose the mark, and the patch says so.
- A subprogram that only throws through `callx` may not carry `might_throw`, so it can still lose the flag on this repair.

A later revision takes the other shape: it propagates a new `from_async_callback` flag into the standalone callee's state and checks it in `check_unwound_value()`, so the standalone path keeps the exemption instead of being refused. An automated review of that revision asked whether the flag should only be set when the program can throw at all, since carrying it in the flow join key splits flow instances even when no throw exists. Neither revision is applied yet, and no maintainer reply is in the window, so this page describes proposed behavior, not a fixed kernel.

## Verification path

1. **Reproduce with the smallest shape.** An array map holding one `bpf_timer`, a `cgroup_skb/egress` program that starts the timer, a timer callback that calls a `__noinline` static subprogram, and that subprogram doing `bpf_throw(99)` when its argument is nonzero. Before the fix the load fails with the quoted range error; after it, the program loads.
2. **Isolate the subprogram path.** Move the throw into the callback body itself and reload: it loads even before the fix. That difference, not the throw itself, is the bug.
3. **Probe the stated boundaries.** A recursive subprogram that throws from a timer callback is still rejected by the first repair, by design. A throwing subprogram reached only through `callx` may also still be rejected, because `might_throw` can be missing there. If either matters to your program, test it against the revision you plan to ship.
4. **Run the selftest.** The companion patch adds a `__success` case named `async_cb_static_subprog_throw` to the exceptions selftest program, built around exactly the timer shape above. Run the exceptions selftests after applying a candidate fix; the case must flip from failure to success without changing other verdicts.

## Limitation

The demonstrated case is a timer callback in a `cgroup_skb/egress` program, where the enforced range happens to be small enough that 99 is visibly illegal. The mechanism is generic to any async callback, but the error text and the range depend on the program type, so on another type the same lost frame may surface as a different rejection or not at all. The repair also does not touch the other standalone shortcut in the same area: a second patch in this window fixes a stack-liveness instance lookup that picks an instance built for a different call chain and poisons a live stack slot, rejecting a valid program with `slot poisoned by dead code elimination`. Both bugs share a shape, a standalone decision made without the caller's context, but they need separate fixes.

## References

- [The async callback throw patch](https://lore.kernel.org/bpf/20270101055858.3684963-1-ewilde1311@gmail.com/T/#u) — the defect, the guard in `func_is_on_its_own()`, and the recursive and `callx` limits it states.
- [The selftest for the throw case](https://lore.kernel.org/bpf/20270101055858.3684963-2-ewilde1311@gmail.com/T/#u) — a timer callback calling a static subprogram that throws 99, expected to succeed.
- [The automated review of the next revision](https://lore.kernel.org/bpf/sashiko-outbox-294538@kernel.org/T/#u) — the flag-carrying repair shape and the question of gating it on whether the program throws.
- [The verifier source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — `func_is_on_its_own()`, `call_func_on_its_own()`, `check_unwound_value()`, and `check_return_code()`.
- [The verifier header](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/bpf_verifier.h) — the `might_throw` and `recursive` flags recorded per subprogram.
- [The timer helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/helpers.c) — `bpf_timer_set_callback()`, the helper that registers the callback whose return value nobody reads.
- [The exceptions selftest](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/testing/selftests/bpf/progs/exceptions_fail.c) — the existing `bpf_throw()` cases the new async case joins.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope. The two archive-backed chat workspaces, covering three allowlisted channels, were read through the approved read-only archive and were genuinely quiet: the snapshot returned zero messages for the bounded seven-day window on all three, so they are reported as quiet rather than unread. The two chat workspaces without an archive, covering ten allowlisted channels, could not be read at all: the browser stops at the sign-in screen for that client, so their activity is a coverage gap, not silence. The public subreddit was read as an ordinary public page and carried no post inside the daily window; its newest post is several days old and is a project introduction. The kernel BPF mailing list, read through its public archive, is the substantive source for this run, and the main question comes from a two-patch series posted in the window.

**A verifier shortcut that loses the caller's context, twice.** The main question and the second-largest verifier item share one shape. The stack-liveness fix addresses `lookup_instance()`, which searches for a cached stack-liveness instance by callsite, starting at the frame number and working down to depth zero. Static depth can be lower than the frame number, so the search can pick an instance created for a different call chain: two chains reach the same function at the same frame number, but one built its instance from a nullable map value and the other from a pointer into the main program's stack. The wrong instance says a slot was dead, and a valid program is rejected with `slot poisoned by dead code elimination`. The fix uses the parent instance's depth plus one, matching how instances are created, and falls back to the depth-zero instance, treating slots as live when there is none. The author reports the rejection on two kernel versions and a `veristat` check showing no verdict or instruction-count changes across 854 selftest programs. Both patches are about the same discipline: a cached or standalone decision must carry enough of the caller's context to know which chain it belongs to. See [the liveness patch](https://lore.kernel.org/bpf/20270101051540.3670223-1-ewilde1311@gmail.com/T/#u) and [the throw patch](https://lore.kernel.org/bpf/20270101055858.3684963-1-ewilde1311@gmail.com/T/#u).

**Ordering TCX programs from bpftool.** A four-patch series adds `before id` and `after id` to `bpftool net attach` for `tcx_ingress` and `tcx_egress`. The concrete need is ordering: if a classifier sets `skb->mark` and the next program returns `TCX_PASS`, a counter keyed by that mark has to run between the two, and bpftool today can only prepend or append. The implementation passes the reference program's ID through `relative_id` with the before or after flag, accepts a reference attached through a link, fails without changing the chain when the reference is missing, and rejects a zero reference ID because that would select the head or tail of the chain. The second revision also fixes an empty `dev` argument that detached the XDP program on loopback, caught by a new test, and adds guards for empty keywords in attach and detach. The open thread is whether those guards belong in `is_prefix()` itself: one reply shows that changing it makes JSON batch mode abort, because the usage path runs while the batch object is still open and hits a depth assertion, so the author kept the checks per-caller and left the batch error paths as separate work. See [the before and after patch](https://lore.kernel.org/bpf/20270101124823.822fd55ae1d04112.tcx@cmss.chinamobile.com/T/#u) and [the reply on the shared prefix helper](https://lore.kernel.org/bpf/20270101144133.03a4e2dd84e22c77.sashiko@cmss.chinamobile.com/T/#u).

**A MIPS32 JIT paying for register hazards.** Three patches fix the use of the global pointer in the 32-bit JIT and two hazards around it: do not use the global pointer as a temporary, do not write the high and low registers right after reading them, and fix 64-bit shifts by the same register. A companion pair fixes two more miscompilations, 64-bit shifts by the same register and using only the low 32 bits of the tail-call index, and a separate patch stops counting a null-slot tail call in the MIPS32 JIT. The pattern across them is that the miscompilation only appears on specific instruction sequences, so a program can load and run correctly on one architecture and corrupt state on this one. The diagnostic habit they suggest is to test shift and tail-call shapes on the affected JIT directly rather than trusting a load success. See [the global pointer series](https://lore.kernel.org/bpf/CAM1=_QQXJiJp_4B9r3LGh0Yt_9OoFNkuf9ThE6Lx5qtdvqCO_A@mail.gmail.com/T/#t).

**Zero-copy AF-XDP for tap devices, and a build that keeps its type data.** An eight-patch RFC series brings AF-XDP TX zero-copy to `tap`: it removes the DMA requirement on the XSK pool, adds a notification when the pool is disabled, prepares the device for XDP descriptors in the ring, and retries XSK transmission when ring space becomes available. The mechanism problem is pool lifetime: zero-copy needs the device to know when a pool goes away before it hands descriptors to it, and the retry path is what keeps a full ring from becoming a dropped packet. Separately, a three-patch kbuild series regenerates module BTF when the link command changes, not only when an input file is newer, collects a module's optional prerequisites into one variable, and relinks when the BTF generation script itself changes. The symptom it fixes is a rebuilt module carrying stale type data because nothing watched the command line. See [the tap series cover](https://lore.kernel.org/bpf/20270101194538.934666-1-janislacis06@gmail.com/T/#t) and [the kbuild cover](https://lore.kernel.org/bpf/20270101224022.804008-1-sashal@kernel.org/T/#t).

**What remains open at the close of the window.** The throw repair exists in two shapes and neither has a maintainer reply, so which one lands, and whether recursive or `callx` throwers get covered, is undecided. The liveness fix is unreviewed in the window. The TCX series is at its second revision with the JSON batch abort and the shared prefix-helper question explicitly deferred. The tap zero-copy series is an RFC, and the MIPS32 JIT fixes are unapplied. The archive-backed chat workspaces again returned an empty seven-day window, so there is no chat signal to compare against the list.
