# Why can closing an old BPF link unregister the loop a newer io-uring ring installed, and what must a link-aware teardown compare first?

**Short answer:** because an io_uring BPF struct_ops map identifies its target
ring by a *file-descriptor number* stored in the map value and re-resolves it
with `fget()` on every registration, while the unregistration path did not ask
which link it was closing — it ejected whatever the back-pointer held. A
struct_ops map created with `BPF_F_LINK` stays registration-capable after its
first link's target ring dies, and descriptor numbers get reused, so a second
link can legitimately install the same map on a new ring. Closing the first
link then ran `bpf_io_unreg()`, which ignored its `link` argument and tore down
the *new* ring's registration. The mainline fix stores the registering link in
the ops and makes the teardown a no-op unless the link it is called for is the
one that registered.

## The mechanism

### 1. What BPF_F_LINK changes about struct_ops registration

An ordinary struct_ops map registers when user space fills it in:
`bpf_struct_ops_map_update_elem()` calls the subsystem's `reg` callback and
moves the map to `INUSE`; deleting the element calls `unreg`. A map created
with `BPF_F_LINK` defers all of that. Updating it only advances the state to
`READY` — the comment in `kernel/bpf/bpf_struct_ops.c` says the point is to
let the link handle registration and unregistration — and element deletion is
rejected outright with `-EOPNOTSUPP`. The actual `reg(kvalue, link)` happens
in `bpf_struct_ops_link_create()`, and `unreg(kvalue, link)` happens in the
link's deallocation path. Two consequences matter here: one map can be given
several links over its lifetime, and the subsystem `reg`/`unreg` callbacks are
handed the specific `bpf_link` involved, which is exactly the argument this
subsystem used to ignore.

### 2. Why the ring is resolved by number, again, every time

The io_uring side (`io_uring/bpf-ops.c`) is unusual among struct_ops users:
its map value carries an integer `ring_fd`, and its `init_member()` copies
that raw number from user space. Each `bpf_io_reg()` call runs the ring's own
file-lookup helper, `io_uring_ctx_get_file()`, on the stored number — a plain
`fget()` in the common path — to find the target ring, then installs under two
guards: `-EBUSY` if the found ring already hosts a BPF loop, and `-EBUSY` if
this ops is already bound to some ring (`ops->priv`). Ring teardown,
`io_unregister_bpf_ops()`, clears the
back-pointer and ejects the loop from the ring's side. Note what it does not
do: it does not detach the bpf_link. A link whose ring has been closed stays
attached to a map still in `READY`, and the map is perfectly reusable.

### 3. The hole: an old link acting on a registration it never made

Because the map stores a number and resolution happens at each `reg()`, this
sequence is legal and silently wrong on the unregistration side:

1. create ring A; put its descriptor number `N` in the map value; create link
   L1 — ring A installs the loop;
2. close ring A; teardown clears `ops->priv` — the loop is gone, but L1 is
   still alive and the map is still `READY`;
3. create ring B; the allocator hands it the same number `N`; create link L2
   — `fget(N)` now resolves to ring B, both guards pass, ring B installs the
   loop, and `ops->priv` and `ops->link` now record ring B and L2;
4. close L1. The old code read `ops->priv` — ring B — and ejected ring B's
   registration. The new ring's BPF loop stops running, and nothing failed:
   closing a link always succeeds.

The reporter's reproducer uses raw `bpf()` and `io_uring_setup` calls with no
loader library and shows exactly this on a KASAN kernel: after closing the old
link, a later registration attempt on the new ring succeeds again, proving the
newer registration had been silently dropped. The impact is not memory
corruption; it is a BPF loop that quietly stops running on the ring you still
hold.

### 4. Two fixes, one confusion

The same fd-number identity model produced an earlier bug in the opposite
direction. Before the link-ownership fix, the first re-registration could
*orphan* a ring: the second `reg()` overwrote `ops->priv`, so teardown could
no longer reach the first ring, whose `loop_step` kept pointing into the
struct_ops trampoline image — a use-after-free of freed executable memory when
that ring later ran its loop. A first mainline commit closed that door by
rejecting registration while `ops->priv` is set, following the pattern the HID
struct_ops uses. The second commit, now in the mainline tree with a stable
backport request, fixed the teardown side described above: the ops remembers
which link registered it, `bpf_io_unreg()` returns early when called for any
other link, non-link registrations keep working because both sides are `NULL`,
and ring teardown still ejects unconditionally. The review reply in the bug
thread states the maintainers' direction for the remaining sharpness: rather
than blessing map reuse, the plan is to *disallow* reusing one map for a
second ring until proper sharing between rings exists — the two commits make
reuse either impossible or harmless, and a companion test for link ownership
with `BPF_F_LINK` was posted to the io_uring userspace test suite while that
was being decided.

The teardown question did not close with that commit. A report posted a few days
after it landed shows a real memory-safety bug next door: on a kernel without
full preemption, a link's unregister can still be inside the unlock of the ring's
mutex when the ring's own teardown path frees the ring, so the unlock's slow path
touches freed memory. The teardown path is the culprit by design — it takes the
ring lock *without* the global control mutex and returns early when the
installed-ops pointer is already clear, so it can slip past the unregistering path
the moment the unlock clears the lock's owner and reach the free before the unlock
finishes. Since the ring's release was moved to a deferred work item behind an RCU
grace period, no ordering of the two closes in user space avoids the window; the
fix has to be in-kernel, and it is still under review (see the community section
below).

## Verification and debugging path

1. **Check which side of the fix you are on.** In `bpf_io_unreg()` the fix is
   a single early return comparing the stored link with the passed one; on an
   unpatched kernel the parameter is unused. Kernel versions before the fix
   (the bug is tagged from the commit that introduced the registration code)
   need the loader to avoid the pattern entirely.
2. **Reproduce with raw syscalls before blaming the loader.** The sequence in
   section 3 needs only `bpf()` (load a struct_ops program, create a
   `BPF_F_LINK` map, `link_update`-style value fill, `LINK_CREATE`),
   `io_uring_setup` with `IORING_SETUP_DEFER_TASKRUN`, and two `close()`s. The
   ring must not use `SQPOLL` or `IOPOLL`; both are rejected at install.
   Struct_ops loading and map creation need `CAP_BPF` and `CAP_PERFMON`.
3. **Detect the silent loss at runtime.** Have the BPF loop perform a visible
   side effect on the ring (counting iterations through a map or a shared
   region obtained via the region kfunc), then run the L1-close step and issue
   an `io_uring_enter()`. Before the fix the side effect stops; after it, it
   continues, and only closing L2 stops it.
4. **Do not treat a live link as a live registration.** Polling the link
   reports hang-up only through the link's own release; ring teardown clears
   the registration without releasing the link. If a daemon closes rings and
   reopens them while keeping one map, assume you are running the reuse
   sequence above on affected kernels.
5. **Give each ring its own map instance.** That is the portable rule the
   maintainers' reply points at: one struct_ops map per ring, its own link,
   never re-fill one map with a second ring's descriptor number.

## Limitations

- The fix makes closing the stale link harmless; it does not make one map
  serving two rings a supported feature. The stated direction is to reject the
  reuse until program sharing between rings is implemented.
- The descriptor in the map value is resolved with `fget()` against the
  calling task's descriptor table. Numbers are per-process, so the map's
  meaning depends on which task performs each registration — there is no
  cross-process identity for the target ring.
- Non-link struct_ops maps (without `BPF_F_LINK`) register at update and
  unregister at element delete with a `NULL` link; they are not affected by
  the link-ownership rule either way.
- Other struct_ops users that key on a subsystem object rather than an fd have
  their own reuse rules (the rejection pattern named in section 4 originated
  with the HID struct_ops), so "one map, many links" should not be assumed to
  behave uniformly across subsystems.
- Making the stale link harmless did not settle teardown. As this page is
  published, a separate report shows a use-after-free of the ring context when a
  link's unregister races a ring close on a kernel without full preemption, with
  two candidate fixes under review. On affected kernels the visible symptom is a
  crash inside the lock-unlock path during ring close, not a lost registration.

## References

- [The bug report and its review](https://lore.kernel.org/bpf/CAD_UzBPaRF_BDH9QPP_FoXjyXr-48Rm8cY93GHsccCAqiKN7Xw@mail.gmail.com/T/) — the reproducer timeline, the observed output, and the maintainers' reply on disallowing map reuse.
- [The teardown fix](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=bdaa32b0ed9d832ef27486d3ddd6599503003c0e) — store the registering link, let `bpf_io_unreg()` undo only that link's registration.
- [The earlier registration guard](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=3afc64c61ce906a04f073ca350b46de10e8302f9) — reject a second registration while the ops is bound, with the orphaned-ring use-after-free explained.
- [The commit that introduced the registration code](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=98f37634b12b17ad5c56db8fb63cf9d7dc55d74c) — the change both fixes carry in their fixes tags.
- [The struct_ops map and link code](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_struct_ops.c) — the deferred registration for `BPF_F_LINK`, registration at link create, unregistration at link dealloc.
- [The io_uring struct_ops implementation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/io_uring/bpf-ops.c) — the ring fd member, the per-registration resolution, the install guards, and the fixed teardown.
- [The UAPI flag](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/bpf.h) — the map flag whose comment says the backed bpf_link does the register and unregister.
- [The ring lookup helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/io_uring/io_uring.c) — the file lookup that turns the stored number into a ring, `fget()` in the ordinary path.

## Community discussion today

Coverage: two archive-opted Slack workspaces (three allowlisted channels) were
read through the approved read-only archive. Its daily window held no messages,
and its bounded seven-day window held four short messages — byte-for-byte the
window earlier pages reported, so the archive side offered no new lead today.
That is a fact about the window, not about those communities. The two allowlisted
Discord workspaces (ten channels) could not be read: the visible web client lands
on a sign-in page and this host holds no session, so their activity is a coverage
gap, not silence. The public r/eBPF page was read through the visible browser and
held nothing new in the daily window: its newest item is a two-day-old project
post, and the rest of the recent list is project announcements and links rather
than answerable questions. The bpf mailing-list archive, read as a public web
page, supplied the question this page answers — a bug report from earlier in the week
whose teardown is still being argued — and every theme below, all from the day's
window: twenty-three of its thread roots carried traffic in that window, roughly
sixty messages between them, nearly all of it patch review.

**The same teardown, contested again days after the fix (this page's subject).**
The new report described in the limitation above is the day's most concrete
exchange. Its submission reproduced the fault by widening the unlock window,
checked that the object layout was unchanged, and ran several hundred race
iterations clean afterwards — while stating plainly that only one architecture was
run at runtime and that no sanitizer or fully preemptible configuration was
tested. The maintainer's reply, the same day, proposes a smaller shape: annotate
that pointer's publish and read, drop the ring lock from the unregister path, and
assert the ordering instead. Both sides treat the teardown path's early return as
the sharp edge; which shape lands is unresolved. The practical difference from the
bug this page describes is the symptom — this one crashes during ring close rather
than quietly stopping a loop — so a loader that survives the silent case can still
be the one that trips this.

**Multi-program XDP, settled by merge arithmetic.** The series that attaches
several XDP programs to one hook hit a same-day question that has nothing to do
with its design: it overlaps one hunk with the recent change that records XDP
programs propagated to lower devices. The author first offered to rebase after the
release candidate, which the maintainer rejected as costing a whole merge window
and asked for the overlap to be explained instead; within hours the author found
the conflict was avoidable entirely — keep the install helper untouched and give it
an early return when it is called without a driver callback — so the next revision
merges cleanly. Two things are worth keeping. The first is the boundary: on a
bonded device the program set on a slave can be the bond's own wrapper, so "the
XDP program on this device" stops being a single stable object once multi-program
attach and propagation both exist. The second is the review habit: a design that
reworks a hot path is being argued with concrete per-member costs and a fixed
dispatcher-slot budget, which is the arithmetic any loader author chaining programs
at one hook should re-derive for their own fan-out.

**A security mitigation's broadcast radius, shrunk to one CPU.** A series in its
second revision is fixing latency spikes on isolated CPUs caused by the
just-in-time-spraying hardening for *classic* BPF: every classic-BPF program
allocation flushes the indirect branch predictor on every online CPU, including
isolated ones that never run a BPF program, and background loads from a network
manager or a seccomp loader are enough to trigger it. The change flushes only the
current CPU, and only before an unprivileged classic program runs, which drops the
flush count to zero inside a critical section that runs no such program. Today's
message on that thread was the automated build farm reporting a missing symbol on a
non-x86 configuration: the design survived, the compile-time guard did not. That is
the usual shape of this bug class — a hardening hook added to generic code needs an
architecture-independent fallback, and generic-build coverage is what catches it.

**Driver code in BPF is being asked for evidence, not commit counts.** The proposal
to run parts of a network device driver through struct_ops met a reviewer today who
refused to accept a tally of memory-safety and crash fixes in the driver tree as the
case for moving it: without statistics separating the packet path from everything
else, the tally says nothing about which bugs the new language would have
prevented, and the reviewer's expectation is that most driver bugs live in the
non-packet parts — the glue to the physical-layer and serialisation code, the
statistics, and the settings surface. For anyone treating struct_ops as an
extension surface for subsystems, the bar being applied here is the signal: a
measured claim about where defects actually occur, plus an explicit interface to the
code that stays behind in C — not a demonstration that the mechanism works.

**A kill policy is only as good as its target choice.** The in-kernel
out-of-memory policy series had its most concrete exchange today, and it is about
which process dies. A reviewer argued for killing a whole control group as the
default on two grounds: the widely used userspace out-of-memory daemon stops the
rest of the unit after a kill anyway under its default policy, and a policy that
picks a group by its scan counter and current usage but then kills the first
eligible process an iterator returns is usually killing the oldest — often the
service's main process — rather than the one contributing to the pressure. In one
measurement a small parent was killed while a far larger child survived, and only a
second event reached the child, where the classic kernel heuristic went straight
for it. The code has not changed yet, so the open question is honest: an iterator
gives reach, not a ranking, and a policy layered on it must rank explicitly or
inherit iteration order.

**Uprobe cost on hardened user space, measured and fixed.** A two-patch series
today emulates the control-flow landing instruction as a no operation in the uprobe
path for x86, because distributions that build user space with control-flow
instrumentation start nearly every function with it — the submission counts the
function symbols in two named distribution base images at effectively complete
coverage — so every entry uprobe single-steps that instruction out of line and
takes a second trap per hit. The reported effect is an order of magnitude on the
kernel's own uprobe trigger benchmarks, and the reason those benchmarks never showed
it is that their target functions are built with the instrumentation switched off:
a benchmark suite can systematically exclude the distribution's own code shape. The
emulation is valid only while the kernel does not track indirect branches in user
space, and the patch records what must change if that ever lands, so this fast path
should be expected to be revisited when user-space landing-point checks arrive.

**A BTF section name is being renamed for what it will hold.** A short thread today
argues a one-word rename of the extra BTF section, because it has to carry more
than inline function call sites now. It matters to any loader or dumper that matches
sections by name rather than by flag: the name is a stable string in the object
file, and the review loop includes the build-system and module owners precisely
because the rename touches tooling outside the verifier.

**The instrumentation-convention thread the archive carried.** The same thread
earlier pages carried: a practitioner is making reasoning-token usage mean the same
thing for every model provider in the GenAI semantic conventions, mapping one
provider's thinking-token counter onto the published reasoning-output attribute,
with a conformance effort waiting on a maintainer pick-up. No new technical content
in the window; it is noted because it remains the only archive-visible activity,
which says more about the window than about the communities.

**Sources for this section.**

- [The teardown race patch and its reply](https://lore.kernel.org/bpf/8b826c08-a30b-40aa-983c-4acbd9ff61b0@kernel.dk/T/)
- [The multi-program attach thread](https://lore.kernel.org/bpf/d030c052-62d2-44fb-ae84-f54dd792cd83@blackwall.org/T/)
- [The predictor-flush series](https://lore.kernel.org/bpf/cover.1796999810.git.vmalik@redhat.com/T/)
- [The driver-in-BPF review reply](https://lore.kernel.org/bpf/9ada54af-60d8-457b-9fc3-6b4ea1ae671c@lunn.ch/T/)
- [The memory-policy thread](https://lore.kernel.org/bpf/CANgfPd_tK9B612LuPzASVa4EobadbAgRTW=9dUkOH7hpxUHLeA@mail.gmail.com/T/)
- [The uprobe landing-instruction series](https://lore.kernel.org/bpf/20261213-uprobe-endbr-v1-0-fc7927b91c41@s.mail.nagoya-u.ac.jp/T/)
- [The section-rename thread](https://lore.kernel.org/bpf/ax2xcUEG8504_-T1@levanger/T/)
