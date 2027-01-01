# Why does attaching XDP to a virtio-net device stop its transmit queues dead, and which counter says whether the device really has dedicated XDP queues?

**Short answer:** because in the driver as it stands, two decisions are made from the wrong number. The helper that picks a transmit queue for an XDP redirect or an `XDP_TX` verdict asks "is `curr_queue_pairs` greater than `nr_cpu_ids`?" and treats a yes as proof that the device handed XDP its own queues, so it may skip the transmit lock. The function that would tell the device about a new queue count returns success without telling it anything at all when the multiqueue feature is absent. A device can offer RSS with several queue pairs and no multiqueue feature, and then both numbers are wrong at once: XDP records dedicated queues the device never granted, the regular queues lose their completion path, the transmit queue stops and is never woken, and the generic transmit watchdog fires about five seconds later. The field that answers the real question is `xdp_queue_pairs`: nonzero means dedicated XDP queues exist. That is what a three-patch fix posted to the kernel networking list today changes it to, along with making the queue-count call report an error instead of a silent success.

## What the driver means by a dedicated XDP queue

virtio-net needs a transmit queue that an XDP program running on receive can push packets into without contending with the network stack. It carves those queues out of the top of its pair array and records the split in two fields:

```c
/* # of queue pairs currently used by the driver */
u16 curr_queue_pairs;

/* # of XDP queue pairs currently used by the driver */
u16 xdp_queue_pairs;

/* xdp_queue_pairs may be 0, when xdp is already loaded. So add this. */
bool xdp_enabled;
```

Read the third comment as the project warning you about the second field: `xdp_queue_pairs` is zero both when XDP is not loaded and when XDP is loaded but had to share the regular queues. It is not a "is XDP active" flag; it is strictly "how many pairs are dedicated to XDP", and zero is a legal value while a program is attached.

The pair split is expressed by one predicate, and it is the definition of "dedicated":

```c
static bool is_xdp_raw_buffer_queue(struct virtnet_info *vi, int q)
{
        if (q < (vi->curr_queue_pairs - vi->xdp_queue_pairs))
                return false;
        else if (q < vi->curr_queue_pairs)
                return true;
        ...
}
```

So the pairs at indices `[curr_queue_pairs - xdp_queue_pairs, curr_queue_pairs)` are the XDP ones, and everything else is ordinary traffic. Three paths consult that predicate and change their behaviour, which is what makes a wrong split so expensive:

- the receive poll cleans completed transmit buffers for its own pair, and returns immediately when the pair is an XDP one;
- the transmit-side poll for a pair does the same, completing at once without freeing anything, because the XDP path frees its own buffers where it uses them;
- the queue-selection macro below decides between taking the transmit lock and taking none.

## The condition that stands in for a fact

Here is the selector as it stands, used by the redirect path and by the deferred kick at the end of the receive poll:

```c
#define virtnet_xdp_get_sq(vi) ({                                       \
        int cpu = smp_processor_id();                                   \
        ...
        if (v->curr_queue_pairs > nr_cpu_ids) {                         \
                qp = v->curr_queue_pairs - v->xdp_queue_pairs;          \
                qp += cpu;                                              \
                txq = netdev_get_tx_queue(v->dev, qp);                  \
                __netif_tx_acquire(txq);                                \
        } else {                                                        \
                qp = cpu % v->curr_queue_pairs;                         \
                txq = netdev_get_tx_queue(v->dev, qp);                  \
                __netif_tx_lock(txq, cpu);                              \
        }                                                               \
        v->sq + qp;                                                     \
})
```

The two branches differ in more than arithmetic. `__netif_tx_lock()` is a real spinlock; `__netif_tx_acquire()` is only a lock-tracking annotation for the static checker, so the first branch takes no lock at all. It can afford that because a dedicated XDP pair is used only on its own CPU, by the poll that ran the program. The matching release macro makes the same choice from the same condition.

`curr_queue_pairs > nr_cpu_ids` was never the fact itself. It was a stand-in: the driver gave XDP one extra pair per CPU, so if the total exceeded the CPU count, dedicated pairs must exist. The stand-in holds only when the extra pairs were actually granted *and* actually taken. Both can fail.

## Where the stall comes from

A device can negotiate RSS without the multiqueue feature. The queue-count helper in the driver as it stands does not notice:

```c
if (!vi->has_cvq || !virtio_has_feature(vi->vdev, VIRTIO_NET_F_MQ))
        return 0;
```

It returns success and changes nothing — not the device, and not `curr_queue_pairs`, because the early return skips the block that would update it. Its callers proceed as if the number had changed. Attaching XDP is one of those callers, and on a two-CPU device with eight queue pairs offered the sequence is:

```text
probe      curr_queue_pairs = 2      (CPUs, capped by the device maximum)
attach XDP xdp_qp = 2, driver asks for 4 pairs total
           queue-count call: no multiqueue feature, returns 0
           curr_queue_pairs stays 2, xdp_queue_pairs becomes 2,
           the receive queue count is raised to 4
so         is_xdp_raw_buffer_queue(0) -> 0 < 2 - 2 is false, 0 < 2 is true
           pair 0 and pair 1 now count as XDP-only pairs
```

Those are exactly the pairs the stack still transmits on, because the transmit side never changed. From this moment every completion path for them is closed: the receive poll skips them as XDP pairs, the transmit poll completes them immediately without freeing, and the interrupt handler hands the work to a poll that does nothing. The normal transmit path stops the queue when the ring runs down to near-empty, and the only things that wake such a stopped queue are the completion paths that just stopped running. Traffic on that queue stops and stays stopped.

Nothing in that failure is loud. The generic watchdog timer walks the transmit queues, finds a stopped queue whose last transmission is older than the device timeout, prints a critical line naming the queue and the age in milliseconds, and calls the driver's timeout handler, which bumps a per-queue counter and prints the virtqueue name and how long ago the queue last moved. If you look only at throughput you see a queue that went quiet, not an error.

The selector adds a second symptom. If the stack really does have more pairs than CPUs, the condition is true even when `xdp_queue_pairs` is zero because XDP could not get its own queues and had to share. Then the macro computes `curr_queue_pairs + cpu`, which is past the end of the pair array — the array is allocated for the device's maximum, and that index sits beyond the used region — and it touches it with no lock held. The reported shape is a slab-out-of-bounds found by the address sanitizer inside the completed-buffer free path, under `XDP_TX` load. A wrong "no lock needed" answer is also a wrong index, in the same line of code.

## What the fix changes, and what it makes loud

The three patches posted today replace the stand-ins with the facts, in the order that makes the backport safe.

The first fixes the queue-count call at its root. A new predicate asks whether *anything* can change the count — the control queue plus either the multiqueue feature or RSS — and the caller now gets an error when the count must change and nothing can change it, instead of a success that meant nothing. RSS can do it: the RSS configuration command has the same effect on the queue count as the multiqueue command does, because its payload carries the transmit queue count as well, so when the multiqueue feature is missing the driver sends the RSS configuration with the new count and keeps a user-configured indirection table intact. The device was willing all along; the driver simply never asked. The patch also makes the XDP attach size its request from the same predicate, so XDP stops claiming queues that nobody can grant, and shares the regular queues in the slower locked mode instead — the mode whose warning line the driver already prints when there are not enough queues.

The second patch closes a hole with the same shape on a different path: suspend drops the XDP programs but keeps `xdp_queue_pairs`, so after resume the queue count can be changed while those pairs are still counted as XDP pairs that no poll cleans. The fix gives the pairs back together with the programs.

The third patch is the one that answers the title. Both places that test `curr_queue_pairs > nr_cpu_ids` test `xdp_queue_pairs` instead, because that is the field whose nonzero value *is* the reason the lock can be skipped. It notes in the comment it updates that the old wording was the same approximation the code inherited. All three carry fixes tags and are addressed to the stable branch, and the third depends on the first two being right, because it trusts the value it now reads.

## Verification path

1. **Read the negotiated features, not the device model.** The guest exposes each virtio device's negotiated feature bits as a bit string in a read-only sysfs file under the virtio device directory; bit 22 is multiqueue and bit 60 is RSS, and the string is position-indexed, so bit 22 is the 23rd character. A string with a 1 at 60 and a 0 at 22 is the case this question is about.
2. **Compare the queue views.** `ethtool -l` reports the driver's own pair count and the device maximum; `ethtool -S` prints per-queue counters only for the pairs inside that count, and the XDP-only pairs appear as ordinary indices carrying `xdp_tx` and `xdp_drops` counters. An asymmetric picture — more receive rings listed than transmit queues, or a pair count that never moved after an attach that asked for more — is the fingerprint of a queue-count call that reported success and did nothing.
3. **Read the two stop counters and the timeout counter.** Each transmit pair counts how often the driver stopped it, how often it woke it, and how many watchdog timeouts it saw; the stop and wake counters are exported as per-queue statistics and the timeout counter through the ethtool statistics block. A stopped pair whose wake counter never advances while its stop counter does is the stall, before you read any log line.
4. **Then read the log.** The kernel's critical watchdog line names the transmit queue number and the age in milliseconds; the driver line under it names its queue and how long ago the queue last transmitted. Both are printed once per timeout, so the counter, not the log, is what tells you how often it happened.
5. **Reproduce it deliberately.** On a QEMU host the device model defaults both features off and can be given one without the other, with the queue count coming from the backend's multiqueue setting, so an RSS-only device with several pairs is one command line away: a tap backend with several queues and a device with `mq=off,rss=on`. Attach XDP on a guest with fewer CPUs than pairs and watch the counters; the fix is what keeps the watchdog quiet under transmit, redirect, and ordinary traffic load.
6. **Do not use the indirection table as a witness.** A user-set receive-hash table makes the driver take a different branch in the same call, so a configuration that has ever run `ethtool -X` exercises the multiqueue command path rather than the RSS one.

## Limitation

The answer above describes the driver as it stands today plus the fix as proposed. The series is at its third revision and nothing in the window shows a maintainer reply, so nothing here describes a fixed kernel, and the earlier revision drew only the automated reviewer's per-patch notes rather than an acknowledgment. Three further bounds. First, the boundary is per driver: virtio-net's split of regular and XDP transmit pairs is its own design, and a wrong counter in another driver has its own mechanism and its own counters. Second, fixing the counters does not make dedicated queues appear on a device that has too few pairs in total — XDP then runs in the locked shared mode on purpose, and its cost is real, so "watchdog quiet, throughput lower" is a correct outcome, not a new bug. Third, the queue count is not the whole story about a queue's health: a separate patch posted the same day shows the XDP transmit path and the deferred kick still using a transmit ring that a ring resize or an address-translation bind has already reallocated, because the flag that guards the receive-side cleanup does not guard them, and the sanitizer report for that one is a use-after-free rather than a stall.

## References

- [The fix series cover letter](https://lore.kernel.org/bpf/20261231195354.463712-1-omermetekaya0@gmail.com/T/#t) — the three patches, why they must be backported together, and what changed between revisions.
- [The queue-count patch](https://lore.kernel.org/bpf/20261231195354.463712-2-omermetekaya0@gmail.com/T/#u) — the predicate for what can change the count, the error instead of a silent success, the RSS path, and the QEMU configuration used to test it.
- [The suspend patch](https://lore.kernel.org/bpf/20261231195354.463712-3-omermetekaya0@gmail.com/T/#u) — the pairs kept across suspend, the watchdog reproduction, and the fixes tag it carries.
- [The queue-selection patch](https://lore.kernel.org/bpf/20261231195354.463712-4-omermetekaya0@gmail.com/T/#u) — the out-of-bounds index, the missing lock, and the sanitizer report.
- [The driver source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/net/virtio_net.c) — the pair fields and their comment, the raw-buffer predicate, the queue-selection macro and its lock-free branch, the receive and transmit polls, the stop and wake counters, the suspend path, and the timeout handler.
- [The virtio network header](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/virtio_net.h) — the feature bit numbers, the queue-count and RSS commands and their payloads, and the transmit queue count carried inside the RSS configuration.
- [The generic transmit watchdog](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/sched/sch_generic.c) — which queues the watchdog examines, its default timeout, the critical line it prints, and the driver handler it calls.
- [The transmit lock helpers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/netdevice.h) — the real lock, the annotation-only acquire, and the queue-count setters that publish a new count.
- [The virtio feature sysfs file](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/virtio/virtio.c) — how the negotiated bits are rendered as a positional string.
- [The host device model](https://github.com/qemu/qemu/blob/master/hw/net/virtio-net.c) — the two features defaulting off and independently switchable, the queue maximum derived from the backend, and the rejection of a queue-count command the negotiated features do not allow.
- [The same-day reset race fix](https://lore.kernel.org/bpf/20261231104504.299749-1-omermetekaya0@gmail.com/T/#u) — the guard that covers only the receive-side cleanup, the two paths it misses, and the sanitizer report.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope. The two archive-backed chat workspaces — three allowlisted channels — were read through the approved read-only archive and were genuinely empty: the snapshot returned zero messages for the bounded seven-day window on all three, so they are reported as quiet rather than unread. The two chat workspaces without an archive (ten allowlisted channels) could not be read at all this run: the container's browser is refused past the sign-in screen for that client, so their activity is a coverage gap, not silence. The public subreddit was read as an ordinary public page and carried no post inside the daily window — its newest post is several days old, and those older posts are project introductions rather than questions. The kernel networking and BPF lists were read through their public archives and were the substantive source for this run: the list front page showed 29 threads dated today, whose listings report at least 145 messages between them. The main question above came from that list, from a three-patch fix in the window.

**A counter that stands in for a fact, twice in one driver.** The main question is also the day's clearest pattern. One driver decides two things from a number that is merely correlated with the truth: whether the device granted dedicated transmit queues, and whether a queue-count request succeeded. The device feature combination that separates the two — RSS without multiqueue — is rare enough that the approximation survived a decade, and it produces a stall rather than an error. A second patch the same day finds the same family of problem in the same driver from the other side: a flag that guards one cleanup path does not guard two others, so a resize frees a ring the transmit path is still using. Both items are worth reading as a general lesson about kernel counters that are used as proxies. See [the series](https://lore.kernel.org/bpf/20261231195354.463712-1-omermetekaya0@gmail.com/T/#t) and [the reset race](https://lore.kernel.org/bpf/20261231104504.299749-1-omermetekaya0@gmail.com/T/#u).

**Who owns a socket that a packet points at.** Two fixes and a long thread agree on one hazard: a received frame can carry a pointer to a socket the receiver only borrowed, and if that frame is redirected, forwarded, or merged into another buffer, something downstream will drop a reference nobody took. The reported symptom is an address-sanitizer report on a socket, and the reproduction is a crafted packet on a bridge or a redirect. The design question in the window is genuinely open and was stated plainly in a reply: one approach drops the reference on purpose to keep the socket-assignment helper off a reference-count path and then patches each escape one by one; the other takes the reference always, so no escape can be missed, and pays one reference on assigned packets. The thread lists the places that have to be covered in the first design — two redirect cases, a mirror action in both directions, the forward path, and several receive-merge and connection-state corners where the pointer is cleared instead. Both authors have reproducers; the maintainer's reply prefers the simpler shape and hands the work over. The practical advice today is unchanged: if a program assigns a socket to a packet and then redirects it, treat the reference question as unresolved on your kernel and test it with the sanitizer enabled. [The bridge thread](https://lore.kernel.org/bpf/CAPHwvGPzKRy1Rhwb=VTj0gdO72jBB=D11BAF_BmhnvjUrFczLA@mail.gmail.com/) makes the trade-off readable.

**A loader's own repair can invalidate the buffer it repaired.** A pair of patches fixes the loader library's habit of rewriting a verifier log: when a program fails on a relocation, a missing map, or an unresolved helper, the loader replaces the terse kernel line with a longer explanation, and if the explanation no longer fits the caller's buffer it cut the string and dropped the terminating byte. A caller that then prints the log with a plain string function also prints whatever follows the buffer in memory. The reason the existing selftest missed it is instructive for anyone writing a truncation test: it passes a slice of a larger zeroed array, so a zero always sat behind the buffer. The kernel by contrast always terminates what it wrote into a fixed log buffer, and the fix copies that behaviour. Read alongside the loader's growth-on-overflow retry, this is a boundary that matters for any loader that hands a caller's buffer to the kernel: the retry that enlarges the buffer runs only when the loader allocated it, so a caller-supplied buffer is truncated once and returned. A second patch in the same pair makes the matching selftest pass a buffer that is not zeroed behind it. [The patch](https://lore.kernel.org/bpf/20261231160020.264536-2-anantasrikar@pm.me/T/#u) states the mechanism and the reproduction.

**Verifier work is measured in program load rate.** A performance report in the window is the useful kind: an earlier change that made the verifier's stack-liveness bookkeeping cheaper showed up as a 61.9 percent improvement in a stress test's BPF operations per second on a two-socket machine, measured over a one-minute run. It is a reminder that verifier cost is a load-time tax, so the metric to watch when verifier internals change is programs loaded per second, not packet throughput. In the same class, an automated crash report filed today describes a panic under a memory-initialization checker whose proposed root cause is an uninitialised local in the verifier's map-field access path — a value that is passed by value and never read on the reported path, so it is a checker finding rather than a wrong result, and the report explicitly carries no reproducer and warns that its own bisection may be wrong. [The performance report](https://lore.kernel.org/bpf/20261231035107.feeb9abb-lkp@intel.com/T/#u) is a good example of the shape to ask for.

**Header promises do not travel with a redirect.** A reply in a mirror-action thread is the most transferable technical content in the window. The question was whether a packet that arrives without an Ethernet header is legitimate; the answer separates the two devices cleanly. On a layer-3 device such a packet is normal — an IP packet simply starts with its header — so that device must not drop it, and it becomes wrong only when something moves it to an Ethernet device. The author reports having sent one-byte-to-forty-byte frames into six kinds of tunnel and tap device and finding that all of them drop anything shorter than an Ethernet header, and notes the asymmetry that matters: the two forwarding and duplicate operations in the packet-filter path do not validate, while the BPF redirect operation does exactly that check at that point. The consequence for a program that redirects between device kinds is that the header has to exist before the redirect, not hoped for after it, and the thread is now weighing a simpler shape — always drop, and never add an empty header — that would break the tun-to-Ethernet use cases the current series exists for. [The reply](https://lore.kernel.org/bpf/20261231041222.1193-1-sbfmt06@gmail.com/T/#u) contains both the device list and the trade-off. Two related items in the same window push the same theme: a receive-merge change that avoids inflating a buffer's accounted size for a socket-owned packet, where the reviewer's objection is that the numbers quoted in the change log do not match the packet described beside them, and a bound on how many times one packet's header offset may be advanced, after a report that an unbounded count could wrap a sixteen-bit offset and make the length cover uninitialised memory.

**A tracing layer under repair, and a helper on a half-built socket.** A twenty-six-patch third revision of the function-probe layer — the machinery several hook types rest on — fixes registration, module teardown, locking and argument parsing, and the revision notes are specific: an exit handler that ran even though its entry probe had been skipped, an out-of-line copy of a handler the compiler was free to make probeable, a lookup that could match a same-named tracepoint in a different module and shadow a live one, an address that had to be re-verified after a module was pinned because the text address could be reused, and a hash function that had to be kept off the probe blacklist so the lookup never calls an un-blacklisted library function from a probe context. The symptom classes behind those are what practitioners actually hit: a hook that fires asymmetrically, a module that cannot be unloaded, and a crash whose report points into a helper rather than the caller. Separately, a reply on a two-patch BPF security-module fix for a socket option helper called on a child socket that is still being built is positive and carries a tested-by tag, which is the signal that the third revision is converging; it is the same family as last week's question about a helper that accepts a socket the verifier cannot yet trust. [The series cover letter](https://lore.kernel.org/bpf/20261231121228.93954-1-mhiramat@kernel.org/T/#t) lists the fixes; [the thread on the helper](https://lore.kernel.org/bpf/46e45123-a45f-4418-8a03-efdaed7c5f10@kernel.org/T/#t) shows where the review stands.

**Build-time BPF, and the loader's architecture table.** Two smaller items concern people who ship BPF rather than write it. A two-patch build-system change makes a module's embedded type information be regenerated when the link command changes rather than only when an input file is newer, which is the difference between a rebuilt module carrying stale type data and one carrying current data — the automated reviewer's only objection is stylistic, asking whether the public build macro should be used instead of an internal helper that has no other callers. And a one-line loader change adds the multiarch library directory for one more architecture, after a user-space probe program failed to resolve a shared library path with a "not found" error on a distribution that installs that library under an architecture-suffixed directory; the loader keeps an explicit per-architecture table, so a new port fails at load time rather than build time. [The build patch](https://lore.kernel.org/bpf/sashiko-outbox-294012@kernel.org/T/#t) and [the loader patch](https://lore.kernel.org/bpf/20261231010214.653391-1-lijun01@kylinos.cn/T/#u).

**What remains open at the close of the window.** The queue-selection series has no maintainer reply, so the backport order it proposes is unconfirmed. The socket-reference thread has two candidate designs and an explicit request to choose one. The verifier-log fix is unreviewed. The function-probe series is at its third revision with per-patch review replies but no applied tag, and the crash report with the uninitialised local has no reproducer, so nothing says whether it will be fixed as a checker finding or dismissed. The archive-backed chat workspaces again reported an empty bounded seven-day window for the sessions this run covered, so the second consecutive window gives no chat signal to compare the list against.
