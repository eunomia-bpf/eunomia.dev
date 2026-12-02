# Why can BPF ring buffer wakeup policy today beat a wakeup coalescing sysctl, and what does each flag actually promise?

**Short answer:** because the wakeup flag on each record commit is already
per-program, per-call, and data-dependent. `bpf_ringbuf_submit()` and
`bpf_ringbuf_output()` accept `BPF_RB_NO_WAKEUP` and `BPF_RB_FORCE_WAKEUP`, and
the availability query on the ring tells the program how much unconsumed data
is sitting there at that moment — so a producer that wants coalescing can
compute the decision itself: stay silent until the backlog passes a threshold
it chooses, then force one wakeup. A patch proposed on the bpf mailing list to
move that decision into the kernel — a per-ring pending counter plus a global
`kernel.bpf_ringbuf_wakeup_threshold` sysctl — was rejected by a maintainer on
exactly those grounds: the existing controls were designed for this and are
documented, the kernel-side sysctl puts one number over every ring buffer on
the machine regardless of workload, and a tracing tool that burns CPU on
wakeups has a two-line fix in its own program.

## What the kernel does at commit time

In `kernel/bpf/ringbuf.c`, `bpf_ringbuf_commit()` publishes the record and then
does an equality test:

```c
if (flags & BPF_RB_FORCE_WAKEUP)
	irq_work_queue(&rb->work);
else if (cons_pos == rec_pos && !(flags & BPF_RB_NO_WAKEUP))
	irq_work_queue(&rb->work);
```

The wakeup is therefore decided per commit, from two inputs the producer sees:
the record's own notification flags, and whether the consumer position has
caught up to the record just published. The kernel documentation describes this
as the default "self-pacing" notification policy: the producer wakes the
consumer only when the consumer was known to be waiting at the catch-up point.
`BPF_RB_NO_WAKEUP` suppresses the automatic notification, and
`BPF_RB_FORCE_WAKEUP` sends one regardless of consumer position — both are
documented in the ring buffer documentation as the way a program takes over
the notification schedule.

## What the query-based pattern looks like

Because the flags are a per-call argument, a program can implement
data-size-based coalescing without any kernel change:

```c
avail = bpf_ringbuf_query(&rb, BPF_RB_AVAIL_DATA);
bpf_ringbuf_submit(rec, avail >= wakeup_data_size ?
                        BPF_RB_FORCE_WAKEUP : BPF_RB_NO_WAKEUP);
```

`avail` is the bytes not yet consumed. The reader wakes only when the backlog it
cares about has accumulated, one forced wakeup per threshold crossing. This is
the exact code the maintainer reply proposed: the program — which knows
whether its records are a dense sample stream or an occasional error report —
decides, per ring and per event, when the consumer should be woken.

## What the rejected patch proposed, and why the kernel declined

The patch added an atomic `pending_cnt` per ring buffer plus a run-time tunable
`kernel.bpf_ringbuf_wakeup_threshold` (default 1, i.e. today's behavior). In
`bpf_ringbuf_commit()`, when the consumer had caught up: the first pending
record since idle wakes immediately; further records count toward the
threshold; reaching it resets the counter and wakes. Measurements in the cover
letter: a VFS-monitoring workload that drove hundreds of epoll wakeups per
second per core via `irq_work` dropped system wakeups from about 1,100/s to
about 140/s with a threshold of 8, cutting roughly 1.8% CPU overhead.

The maintainer's rejection states three boundaries:

- **Not every ring buffer is a sample stream.** A global threshold cannot know
  that one ring on the same box carries error events where one dropped-minute
  notification matters and another carries 10,000 samples per second. The
  default stays 1; "somebody has to find that 8 for every box and every
  workload, then that one number applies to every ringbuf on the box."
- **The program-side controls already exist and are the documented design.**
  The notification policy section of the ring buffer documentation has said
  since the beginning that the producer can pace itself with the flags and the
  availability query.
- **An inefficient consumer-side tool is not a kernel problem.** The suggested
  fix for the motivating tracing tool was to change its own submit call, not to
  add a tunable that every workload pays a branch for.

The reviewer bot also flagged a correctness point worth knowing even outside
this patch: a coalescing scheme that delays the wakeup while records are being
published can stall a consumer that sleeps after the counter is reset but
before the next threshold crossing — the batched wakeup and the consumer's
position check have to be ordered so a record published after the counter
reset is still covered by a wakeup.

## Verification path

- Read `Documentation/bpf/ringbuf.rst` ("notifications", "reserved
  notifications", the flags table) and `kernel/bpf/ringbuf.c`
  (`bpf_ringbuf_commit()`).
- Reproduce the wakeup accounting: run a producer at a known rate with default
  flags and count wakeups (`perf stat -e irq_vectors:*` or a `kprobe` on
  `bpf_ringbuf_notify` via a tracepoint); then switch the submit to the
  availability-gated pattern above and compare.
- To check what a given BPF program actually passes, `bpftool prog dump xlated`
  shows the constant loaded into the flags register at each
  `bpf_ringbuf_submit` call site, or patch `bpf_ringbuf_commit` in the BPF
  tracing view and print `flags`/`cons_pos == rec_pos` per call.

## Limitation

Per-call flags decide at commit time; they cannot adapt to a consumer that is
slow but was caught up at the moment of the check, and a program using
`BPF_RB_NO_WAKEUP` exclusively must guarantee its own wakeup cadence (the
query-based pattern, a timer, or a consumer-side timeout), or a reader can sit
blocked after data was published. The query adds one helper call per record;
that is the cost the kernel-side counter would have partially moved off the
program, at the price of workload-blindness across every ring on the machine.

## References

- [Ring buffer commit path and wakeup decisions, kernel](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/ringbuf.c) — `bpf_ringbuf_commit()`, the flag-based branches, `bpf_ringbuf_notify()`, and `bpf_ringbuf_query()`.
- [BPF ring buffer design and notification policy](https://docs.kernel.org/bpf/ringbuf.html) — the notification modes, the self-pacing policy, and the no-wakeup/force-wakeup flags.
- [Patch: bpf: ringbuf: add wakeup coalescing](https://lore.kernel.org/bpf/5663e1035f52f0b358710721c1c77e5c73552a2e.1796135892.git.mst@redhat.com/) — the proposed counter, threshold sysctl, and the motivating measurements.
- [Reply on the ringbuf sysctl](https://lore.kernel.org/bpf/DN9U4ZGYM9RU.1E1JG2E31R76O@gmail.com/) — why the global threshold was declined and the program-side controls cited.
- [Reply proposing the availability-gated pattern](https://lore.kernel.org/bpf/DN9T701R1EG3.2P5CO3XIJLEQ5@gmail.com/) — the two-line program-side alternative with `bpf_ringbuf_query()` and `bpf_ringbuf_submit()`.

## Community discussion today

Coverage for this run: the two archive-opted Slack workspaces, three allowlisted
channels in total, were read through the approved read-only archive and held no
message in either the 24-hour or the 7-day window — the same empty result as
runs since late November, so that side is quiet rather than unread. The two
allowlisted Discord workspaces, ten channels, remain inaccessible: the web
client sits at its sign-in screen with no active session, so their activity is a
coverage gap, not silence. The public r/eBPF page was read as an ordinary web
page; the network blocked the listing request this run, which is a second
coverage gap, not a claim of quiet. The in-window material below comes from the
public bpf mailing-list archive, which was busy: 15 thread roots dated on the
day itself and 54 in the index window across patch series and replies.

**A wakeup policy patch that was declined in favor of the existing API.** The
anchor thread is the one the question above comes from. The author measured a
real cost — a VFS monitoring workload paying hundreds of epoll wakeups per
second per core through `irq_work` just to say a consumer had caught up — and
the kernel's answer was not a new tunable but the API that has been there since
the ring buffer was introduced: the notification decision belongs to the
program that knows the workload, exercised with the per-commit flags and the
availability query. The independently valuable detail in the thread is the
reviewer bot's latch on the counter design: a pending counter plus a threshold
has to answer "which wakeup covers which records", and any reset path that can
outrun the consumer check leaves a window where published data has no pending
wakeup. Anyone implementing batching of edge-triggered notifications, in the
kernel or in user space, inherits the same ordering question.

**A TCP header that was checked and then read again.** A one-line-series fix
closes a second instance of a familiar class in this archive: a value in
memory an attacker can write is validated, used, and then *read again*. The
syncookie helpers check the TCP header length the verifier allows, then call
the option parser, which re-reads the data-offset field from the same bytes; in
an AF_XDP zero-copy UMEM or an mmapable array map, userspace can flip that
field between the two reads and walk the option parser past the end of the
mapping. The fix passes the already-checked length down instead of re-reading.
The generalizable rule keeps repeating in this archive: any field the kernel
validates from shared memory must be snapshotted into kernel memory before it
is consumed, and every secondary reader of that field needs the snapshot, not
the original.

**A lockup report from NMI plus a scheduling tracepoint.** A bug report
combines a ring buffer written from NMI context with a `sched_switch`
tracepoint program and a slow clocksource, and reproduces a hard lockup; a
candidate fix, tried by the reporter, removes the deadlock. The thread is still
open at the report-and-test-candidate stage, so the transferable part is
diagnostic: when a lockup involves an NMI producer, the wake or lock path must
assume the producer ran with interrupts and preemption fully unavailable, and
any interaction between the ring's internal spinlock and a scheduler hook that
can run on the same CPU between the reserve and the commit is suspect before
the workload is.

**A nofault copy that skipped the NMI guard.** A small mm fix adds the missing
`nmi_uaccess_okay()` check to three of the four nofault user-access helpers —
`copy_to_user_nofault()`, `strncpy_from_user_nofault()`,
`strnlen_user_nofault()` — where only `copy_from_user_nofault()` had it. From a
BPF program running in NMI, a write through these helpers on the wrong CPU
configuration could collide with the per-CPU page-table switch that makes user
address space inaccessible. The diagnostic value is that the guard is a
per-architecture invariant applied per helper, so "the family" can be
incomplete while each member looks individually correct.

**A caller reported twice in arm64 stack traces.** A v3 series fixes duplicate
caller frames for callchains built from caller-regs — the perf and BPF path
that fills `pt_regs` from the current function rather than a real exception —
on arm64, where the unwinder emitted the leaf frame twice. The fix skips the
duplicate leaf for the synthetic mode-bit used by caller regs inside the
architecture unwinder, and adds BPF selftests for tracepoint, raw tracepoint
and fentry stack traces on arm64. Practitioners profiling on arm64 have
probably seen this as one identical top frame; the fix moves the correction
into the unwinder so every consumer (perf, BPF, ftrace) gets it at once.

**A proposal worth watching: shared subprograms.** A new series lets several
programs loaded in one call share global subprograms — one verified and JITed
copy of each shared function, entries as normal programs around one owner —
and reports for sched_ext schedulers that scx-lavd's 115,018 instructions of
copies fit into 66,090 shared, with cache-pressure microbenchmarks moving
from 10,075 to 9,133 nanoseconds per round trip when the working set is 2 MB
and shrinking single-digit percent at 1 MB, while a hot-cache run stays flat.
For anyone running many schedulers or a large dataplane, the practical
takeaway is that load-time sharing becomes the default when a libbpf version
supporting it lands and the kernel accepts it, and that the listed exclusions
(tracing, LSM and extension programs, and programs with tail calls) keep
their copies and so do not benefit.

**A verification regression report from the tree.** A bot report marks a
large drop in `stress-ng seccomp` ops per second attributed to an x86 BPF
mitigation commit, with a reproducer and a 95.7 percent regression; the thread
shows the classic bisect-and-quantify loop between the perf and BPF sides.
Worth noting for anyone benchmarking seccomp-heavy hosts: the measured number
is sensitive to speculation-mitigation commits that BPF shares its JIT entry
with, so a raw ops-per-second delta is not evidence of a BPF-side regression
without the mitigation configuration controlled.

**Quiet or inaccessible elsewhere.** The archived Slack channels were empty in
both windows; the Discord workspaces could not be read; r/eBPF was unreachable
this run. The list archive carried roughly 15 thread roots dated in the final
hours of the window and 40 more dated within the preceding day, which is where
every theme above comes from.
