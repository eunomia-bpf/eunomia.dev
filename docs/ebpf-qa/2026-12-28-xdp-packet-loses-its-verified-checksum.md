# Why does a packet that passes through an XDP program on a virtual device arrive with a checksum nobody verified, and which of the three checksum states did it lose?

**Short answer:** because an XDP program runs on a data structure that has no room
for a checksum state, and the virtual device's transmit path advertises a
checksum offload it does not physically need. Three different states are in play.
`CHECKSUM_PARTIAL` says "somebody still owes this checksum"; the receive path
counts such a checksum as already verified. `CHECKSUM_UNNECESSARY` says "a device
verified it"; the receive path trusts that too. `CHECKSUM_NONE` says "nothing has
been done"; the receive path then computes the checksum and drops the packet if it
is wrong. An `XDP_TX` or `XDP_REDIRECT` turns the buffer into an
`xdp_frame`, which stores length, headroom, metasize, memory type and flags — and
no checksum — and the skb rebuilt from it at the peer comes back as
`CHECKSUM_NONE`. A program that changed the packet has therefore invalidated a
promise nobody can keep afterwards. A patch series posted today fixes this on one
virtual driver by switching the peer's checksum offload off while a program is
attached, and by resetting a verified state whenever a program changes the header
length.

## The three states, and what each one promises

The whole page turns on one asymmetry in the socket-buffer contract: two of the
four checksum states are accepted on receive without any computation. The
predicate is one line wide:

```c
static inline int skb_csum_unnecessary(const struct sk_buff *skb)
{
	return ((skb->ip_summed == CHECKSUM_UNNECESSARY) ||
		skb->csum_valid ||
		(skb->ip_summed == CHECKSUM_PARTIAL &&
		 skb_checksum_start_offset(skb) >= 0));
}
```

The header that documents these values states the consequence for
`CHECKSUM_PARTIAL` explicitly: for the purposes of checksum verification, the
checksum referred to by the recorded start and offset "and any preceding checksums
in the packet are considered verified". So a packet that crosses a virtual link
still carrying a partial-checksum request is **accepted unchecked**, and the bytes
of the checksum field are never looked at. That is why a wrong or empty checksum
can travel a long way quietly.

`CHECKSUM_UNNECESSARY` is the receive-side twin: a device parsed the headers,
found the checksum acceptable, and said so. It is valid only for a short list of
protocols, and it carries a depth counter, `csum_level`, meaning "this many
consecutive encapsulated checksums were verified, minus one". A device that can
produce a running checksum must use `CHECKSUM_COMPLETE` instead, never this one.

`CHECKSUM_NONE` is the only state that costs something. The receive path calls
into the software checksum routine, and a bad result is a dropped segment with a
documented drop reason and a counter. Nothing is repaired; the packet is gone.

## Where the state is lost

An XDP program receives an `xdp_buff`: pointers into one contiguous frame plus a
flags word. When it returns `XDP_TX` or `XDP_REDIRECT`, the buffer is converted in
place into an `xdp_frame` written at the head of the frame:

```c
struct xdp_frame {
	void *data;
	u32 len;
	u32 headroom;
	u32 metasize; /* uses lower 8-bits */
	enum xdp_mem_type mem_type:32;
	struct net_device *dev_rx; /* used by cpumap */
	u32 frame_sz;
	u32 flags; /* supported values defined in xdp_buff_flags */
};
```

There is no checksum field, and the flags word only carries fragment and memory
properties. The conversion does not invent one. At the receiving end, an skb is
rebuilt around that frame, and the function that does it says so in a comment:
the essential fields it sets are the protocol and the incoming device, and under
"Optional SKB info, currently missing" the first entry is the hardware checksum
state. Because the skb heads come from a per-CPU cache of zeroed heads, that field
is `CHECKSUM_NONE` (zero), not a leftover value. The same is true of the generic
transmit route in that driver: an skb is turned into an `xdp_buff` for the program
and back, and the driver never touches the checksum state in either direction.

So after a redirect the receiving stack holds an ordinary packet whose checksum was
never verified and whose bytes may be stale. For TCP that means the segment is
discarded with a checksum error; a connection attempt simply never completes. This
is what the report behind today's series describes: locally sent packets that
arrive with an incomplete checksum and are dropped.

## Why the unmodified case looks fine until it is not

Today, without the patch, the usual path hides all of this. The driver advertises a
generic transmit checksum offload, so the sender's transmit path leaves the
partial-checksum request alone, and the receive path counts that request as
verified. A packet nothing touched is accepted — not because its checksum is
right, but because the stack was told someone would finish it. There is no device
to do the work, and none is needed, because no one checks.

Turn the offload off, or attach a program that changes bytes, and the promise
breaks in one of two directions.

- **The state survives, the content does not.** With a partial request or a
  verified flag still set, a program that removes an outer header leaves the old
  promise in place. The stack then accepts an inner checksum it never checked. The
  same hole exists in the generic, skb-based XDP path, and other drivers still have
  it.
- **The state is lost, and the content is wrong.** Through a redirect, the state
  becomes `CHECKSUM_NONE` while the bytes still hold the sender's unfinished or now
  incorrect value. The receiver computes and drops.

The existing in-BPF repair only covers the verified-flag case. The room-adjusting
helper resets that flag by default, precisely because the author of the change knew
that shrinking a header invalidates a promise about it:

```c
	ret = shrink ? bpf_skb_net_shrink(skb, off, len_diff_abs, flags) :
		       bpf_skb_net_grow(skb, off, len_diff_abs, flags);
	if (!ret && !(flags & BPF_F_ADJ_ROOM_NO_CSUM_RESET))
		__skb_reset_checksum_unnecessary(skb);
```

And the reset is narrower than it looks — it only acts when the state *is* the
verified flag:

```c
static inline void __skb_reset_checksum_unnecessary(struct sk_buff *skb)
{
	if (skb->ip_summed == CHECKSUM_UNNECESSARY) {
		skb->ip_summed = CHECKSUM_NONE;
		skb->csum_level = 0;
	}
}
```

A partial request and a `CHECKSUM_COMPLETE` running sum both pass through it
untouched. A header replaced by another of exactly the same length is not even
noticed: the code that would have caught it compares the old and new data
pointers, and a same-size replacement moves neither.

The helper that can repair the depth counter directly is `bpf_csum_level`, with
increment, decrement, reset, and query operations. Two boundaries matter for
practitioners. It is granted to the traffic-control and lightweight-tunnel program
types, not to XDP — an XDP program gets the raw checksum-difference helper but not
this one. And its query form returns an error unless the state really is the
verified flag, which makes it the cheapest in-program probe of what your packet is
carrying.

## What the submitted fix does, and what it costs

The series takes the second failure mode away by making the promise true instead of
hoping nobody checks it. While a program is attached to one end, the peer's
checksum offload is switched off, exactly as that driver already switches off
segmentation offload, and the reset on a changed header length is added on the
receive side. The driver is not inventing a policy here either: the submission cites
precedent for turning an offload off while a program runs — one virtual driver that
disables the guest checksum when a program is set, one hardware driver that avoids
its running-checksum mode while a program is loaded, and a selftest that already
does the same thing by hand.

The honest cost is CPU, and it is measured: in one virtualized guest a bulk send
path lost about forty percent and a smaller write path up to twenty, because the
sender's stack now computes the transport checksum for every packet instead of
delegating it. Completing the checksum inside the driver instead was considered and
rejected as worse for the smaller writes. The consequence for a program author is
the sentence in the report worth pinning above an XDP data path: **a program that
changes a packet now has to update the checksum, as on a physical NIC.** Two
residual cases get worse rather than better, and the report says so. On a second
pair of virtual devices, after large-receive-offload has run, a program that
replaces an outer header with one of the same length still hides a wrong inner
checksum, because nothing notices the change. And a transmit-side program that
strips only the IP and UDP headers can damage the packet, which is what happens on
any device with no checksum offload. On kernels older than the 6.12 line, two
additional upstream commits about software segmentation and non-segmented
checksums are prerequisites for the same behaviour.

## Verification path

1. **Read the feature word at both ends, and expect a surprise.** The peer's
   transmit checksum flag is the one that matters, and it is a *peer* property:
   attaching a program to one end changes the other end's advertised features.
   Ask the device for its feature list and look for the generic transmit checksum
   and the receive checksum entry; both are toggleable only because they sit in the
   hardware-features set. Compare before and after attaching a program rather than
   trusting the current value.
2. **Prove the state your program sees, from inside the program.** Where the
   helper is available, call the query form of the level helper: a negative result
   means the packet is not carrying a verified flag, so your change invalidated
   nothing that needed repair there. In an XDP program, where that helper is not
   granted, the practical substitute is a deliberate experiment: return the packet
   unchanged with `XDP_TX` and watch whether the peer's connection still
   establishes.
3. **Watch the counter, not the application.** Checksum failures are counted, not
   logged. Read the TCP and UDP checksum-error counters before and after enabling a
   data path that redirects; a step change there with no application-visible error
   message is the signature. A tracepoint exists for the TCP case if you need the
   packet rather than the number.
4. **Reproduce the drop deliberately.** Attach a program that only returns
   `XDP_TX` on the receiving end of a virtual pair, turn off the peer's transmit
   checksum offload, and open a TCP connection across it. Then make the program
   return the packet unchanged. If the connection works with one and not the
   other, the difference is exactly the state this page is about.
5. **Check the helper you used, not the one you meant.** If your program changes
   headers through the room-adjusting helper, confirm whether you passed the flag
   that keeps the verified state. Passing it is correct only when the bytes under
   the verified checksum are unchanged — a decapsulation that exposes an inner
   header is not that.
6. **Check your kernel.** The two driver changes are posted, not merged: the reset
   and the offload change carry fix tags against the commits that added the
   driver's XDP support, and no maintainer reply in today's window says they are
   accepted. So on a released kernel the honest expectation is the current
   behaviour: a wrong inner checksum accepted in one case, a dropped packet in the
   other.

## Limitation

This answer stops at "the checksum state is a promise, and one of the three states
is destroyed by the conversion a redirect performs". It does not say which state
your kernel will show, because that depends on whether large-receive-offload has
merged your packet and on whether the peer's segmentation path handed over a
partial request — and the software segmentation path itself can *create* a verified
flag after finishing a checksum in software. It also does not say that a program
can always repair the value it broke: of the checksum helpers, an XDP program is
granted only the difference one — the two in-place replace helpers and the level
helper are given to the traffic-control and lightweight-tunnel types — so a program
that changes a packet in an XDP hook has to compute the corrected value itself and
write it back through the store helper. And nothing
here applies to a physical NIC, where the checksum is resolved by the device after
the program has run, which is why the same program can be correct on hardware and
wrong across a virtual link.

## References

- [The patch series and its measured cost](https://lore.kernel.org/bpf/20261228224107.3297441-1-valentin@devling.xyz/) — the cover message for the four-patch fix, with the regression numbers and the two residual cases.
- [The reset on a changed header length](https://lore.kernel.org/bpf/20261228224107.3297441-2-valentin@devling.xyz/) — the one-line receive-side fix, the same-length blind spot, and the earlier review that identified it.
- [Turning the peer offload off while a program is attached](https://lore.kernel.org/bpf/20261228224107.3297441-4-valentin@devling.xyz/) — the feature mask, the alternatives considered, and the two older commits needed on stable kernels.
- [An earlier review on invalidating a verified checksum](https://lore.kernel.org/all/20260721183256.6f49d6e1@kernel.org/) — the review message that named the same-size-header blind spot.
- [The virtual driver source](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/net/veth.c) — the feature mask today, the skb-to-buffer and buffer-to-skb conversions, and the receive path that never touches the checksum state.
- [The frame structure and the buffer conversions](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/xdp.h) — the frame fields, the in-place conversion, and the frame-to-skb builder that documents the missing checksum state.
- [The socket buffer header](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/skbuff.h) — the checksum-state documentation, the trust predicate, and the three reset helpers quoted above.
- [The transmit validation path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/dev.c) — where a partial request is resolved in software when the device cannot take it, and the loopback case that sets a verified flag.
- [The helper that resizes room](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — the reset after a resize, the level helper and its query error, and which program types receive which checksum helper.
- [The kernel's checksum-offload documentation](https://www.kernel.org/doc/html/latest/networking/checksum-offloads.html) — the state machine as the networking side documents it.
- [The generated helper reference](https://www.kernel.org/doc/html/latest/bpf/helpers.html) — the room helper's reset flag and the level helper's documented semantics.
- [The checksum-error counters](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/proc.c) — where the TCP and UDP checksum counters a loader should watch are defined.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope, and content was readable
from two of them. The kernel BPF mailing list was fully readable and supplied every
item below: ninety-two messages in ninety-two distinct postings across
seventy-seven threads, covering everything the archive's own date-bounded index
held for the run date at the time of this run. The two
archive-backed chat workspaces (three allowlisted channels) were read through the
approved read-only archive and reported zero messages in the 24-hour window and
zero in the bounded seven-day window — genuinely empty, and reported as empty
rather than as unread. Their public invitation pages resolve to a join screen whose
channel views need a signed-in session, so they add nothing this run. The two chat
workspaces with no archive (ten allowlisted channels) have no visible-browser
session available on this host and are reported as inaccessible, not as quiet. The
practitioner forum was readable and had no new content in the window; its most
recent post predates the window by three days and is a tool announcement rather
than a question.

**A state that a fast path forgets to carry.** The day's largest cluster was about
checksum state crossing a boundary that has no field for it, and the Q&A above is
drawn from it. Three items were the same shape: an intermediate structure that
drops a promise, a receive path that trusts a promise it cannot check, and a fix
that makes the promise true rather than hoping. The general lesson, which applies
well beyond this driver, is that a verified-checksum flag is a statement about
specific bytes; anything that changes those bytes without noticing — a header of
the same length, a redirect through a stateless structure — leaves a true flag
over false content. The diagnostic is a checksum counter, not a log line, because
both failure directions are silent to the application: one accepts a bad packet,
the other discards a good one without a message.

**A frame size that lies by an offset.** A one-line driver fix reports a receive
buffer as larger than it is: the length handed to the buffer initializer includes
a leading pad and the device header, while the data pointer starts past them. A
program that grows the packet then writes into the shared-info area that lives at
the end of the frame, and the crash appears later, in the buffer builder, as a
failed bounds assertion. A reply in the window agrees the bug is real and the
change correct. This is the general hazard of the tail-growing helper: the space it
thinks it is growing into is defined by a number the driver sets, and only the
driver knows what is inside it. The cheap check is a program that grows by a few
bytes on the driver you actually deploy, on the receive mode you actually use — the
small-buffer mode here was the affected one, and a driver's other receive modes were
fine.

**A queue index chosen by the wrong predicate.** A second driver fix in the same
family picks a send queue by comparing the current queue count against the CPU
count, when the question it should ask is whether dedicated queues for the fast
path exist at all. When they do not, the arithmetic runs past the end of the array,
and it does so without the lock that would have made the access at least orderly. A
memory-safety detector names the free path rather than the selection, which is what
makes this class hard to read in a report. The reproducer given in the window is
small and cheap — a fixed queue count, two CPUs, and a transmit-side redirect —
which is the useful pattern: pick the configuration that makes the predicate
disagree with reality, not the one with the most traffic.

**A bulk queue that remembers the first frame.** The most transferable correctness
item of the day is in a redirect map: two map entries may point at the same output
device with different attached programs, and the deferred send queue is keyed by
device, not by entry. The program recorded with a queue is the one carried by the
first frame queued after a flush, and every frame added to that queue afterwards
runs it. The visible symptom is exactly the one the report gives: traffic leaving
with another tenant's tag, intermittently, because it depends only on which frame
happened to arrive first. The fix flushes before switching programs. The reading
for anyone writing a per-device bulk path is that a bulk queue may cache per-caller
state it cannot vary per item, and the contract has to be either "one caller per
queue" or "flush at the switch" — a silent merge is never correct. An automated
review of the same message put its finger on the cost of the second choice: the
flush flag is how a deferred batch tells the consumer to wake up, so flushing on
every program switch turns one doorbell per poll into one per switch, and on a
virtualized
egress device each doorbell carries an exit's worth of overhead. That is the
question worth asking in your own code: a deferred item that is only correct when
it stays together needs a reason for how often it breaks the batch, not a default.

**A buffer leak on the path that fails.** A three-patch set for a cloud driver
fixes two leaks that only appear when a fast-path transmit or redirect fails, and a
second revision was posted in the window after review. These are the leaks a load
test never finds, because they need an allocation failure or a full ring at the
exact moment a converted buffer exists. The general shape to remember: a convert
call that succeeds transfers ownership, and every error branch after it must undo
that transfer explicitly. The verification path is the same one the fixes use — an
error-injection or a forced-full ring plus a check that the buffer pool returns to
its baseline — not a longer soak.

**A failed open whose wreckage the next open inherits.** A two-patch set in the
window is the mirror image of that leak, and its symptom is something a loader can
see without any memory-safety tooling. An accelerated queue can be enabled on an
already-open channel, so when the enable fails the channel stays open, and the next
enable on that same queue runs on whatever the failed one left behind. Two distinct
faults follow from that one omission: a registration that no path ever unwinds on
the failure branch prints its own complaint — a warning whose text is addressed to
the driver, not the user — and a struct that still points at a freed helper object
produces a use-after-free in a statistics routine and a double-free on the way out.
The fix zeroes the queue structs on the failure path and unwinds the registration
explicitly in the common error branch. The reading for anyone writing a queue setup
that can be retried: an error path must leave the object in the state a fresh one
would have, because a retry cannot tell the difference between a new queue and a
half-finished one. Failure injection at the exact allocation that failed is how
both halves of this pair were found, and it costs minutes, not a soak.

**Where a new cost lands.** A longer thread in the window argued about a proposal
to record every program load into a measurement log, and the objection that closed
it was about placement rather than purpose. The first was architectural: a
security hook should not re-derive a program's identity by walking the program's own
instructions, because that duplicates a computation that already belongs to the
loader and will drift from it. The second was about who pays: a default that
measures this for every load puts hashing and record-keeping on hosts that never
asked for it, and a policy that records before the verifier has accepted the program
lets one unprivileged tenant grow a host-wide log without bound. There is a third
point in the same reply that any loader author should recognise: a digest taken over
the instruction stream before relocation does not identify the program, because a
relocating loader patches machine-specific offsets into those same instructions, so
the same program yields a different digest on another kernel, and two different
programs can share one digest. Cost that lands in a hook runs for everyone; a
digest that does not survive relocation cannot be a fingerprint.

**A header assumed to exist.** A crash report shows the local-bridge path treating
whatever follows a redirect as an Ethernet header without checking that it is long
enough, and a packet from a device with no link layer header can be shorter than
the header being written. The write then lands in the shared-info area at the end of
the buffer, and one of the bytes it overwrites is a fragment count, so the crash
surfaces in buffer release with a null dereference and a call trace that names no
BPF code at all. A reply in the window asks the right follow-up question: whether
the fix belongs in the bridge or in the caller that produced a packet without a
header. Any program that invents or rewrites a link header on a device whose header
may be absent is in the same class — the buffer's end is a fixed distance away, and
the fields living there belong to the buffer, not to your packet.

**A headroom number accepted without a bound.** A review thread in the window is
about a netlink attribute that lets a caller ask for arbitrarily large headroom and
tailroom on a virtual device, and the reviewer's point is that a policy limit
belongs in the attribute parser rather than in each user of the value. It is the
same family as the previous item approached from the other end: these reservations
are inputs to arithmetic, and that arithmetic has a width and a budget of its own,
so a value that is merely absurd is a bug even when no single computation overflows.
The cheap defence is the one the thread settled on — reject at parse time, where the
error can name the attribute and quote a bound, rather than observing a wrong offset
later, and doing it once in the parser rather than once per user of the value. The
revision in the window adopted that shape and carried an approval.

**A pointer that outlives its purpose.** A fix in the packet-socket timestamp path
was reviewed with a concrete alternative in the window. A kernel address is stored
in a shared buffer area that overlaps the hardware-timestamp field, and a packet
that reaches a packet socket or crosses a virtual device brings that address along
as a timestamp value. The report's own observation is the security-relevant one: an
unprivileged user then learns where a memory region they control is mapped. The
suggestion on the list avoids the extra allocation by keeping one bit and deriving
the address in the completion path instead. Both shapes are worth knowing: shared
buffer areas are visible to anything that later clones or forwards the buffer, and
the cheapest audit is to ask what an unrelated reader of that area would see.

**A loader cost, measured twice in one day, and shrinking.** A bug-and-performance
report on the loader library's type-deduplication step claims quadratic behaviour on
one class of input plus a fixed cost in debug output that is compiled in but
discarded. The trigger is a language whose generated type names collide, because the
hash that buckets structures deliberately excludes the identifiers that would tell
them apart. The measurements behind the original claim were taken against a revision
some weeks old, so a follow-up in the same window brought numbers from a real
program instead: a large Rust binary, and on it the deduplication step accounted for
under four percent of the profile while the debug-information parsing took about
forty. Grouping the emitted types by the same bucket key gave a few thousand distinct
buckets whose largest held a few hundred entries, which is why the report itself
calls the quadratic term quiet at that size — while noting it grows fast if several
large crates end up in one image. The same message simulated a cheap fix: fold a one
hop of each member's referenced type into the hash key, deliberately grouping the
forward-declaration, structure and union cases together so equivalence is not broken,
and the largest bucket fell by roughly two orders of magnitude, along with the pair
comparisons. The practical reading for a slow build is unchanged and now better
supported: profile where the time actually goes before blaming the deduplication
step, and count colliding type names in the debug information you ship, which is one
pass over a file.

**JIT correctness, two architectures, one day.** Three independent fixes in the
window were JIT miscompilations on 32-bit architectures, and each is a rule one of
the emitters forgot. The strongest is an instruction merge that looks only at
opcodes and destination registers and misses three conditions — among them that the
merged instruction may be a branch target, in which case a branch that skips the
first instruction leaves the register holding the wrong value while the verifier
still believes its tracked range holds. The second is a shift whose count is taken
raw from a register where the instruction set masks it to the low five bits, so a
count of 32 yields zero in the compiled program and one in the interpreter, and a
range the verifier proved no longer holds at run time. Third, a set of hazard and
register-choice fixes on another architecture, including a delay-slot assumption and
the use of a register that holds something someone else needs. The common
verification path is the one the reports use: build with the interpreter still
available and run the same small programs through both engines, which turns
miscompilation into a list of differing cases rather than a mystery. This is also
why a claim about JIT behaviour belongs to an architecture, and this run's own
question above is a data-path question, not a JIT one.

**Two items whose lesson is a call site.** A five-patch series about keeping a
packet's running checksum correct when a partial request is updated drew nitpicks in
the window that are worth stealing: a checksum-adjustment call made unconditionally
on the fast path, when the code already knows the length and port did not change, is
one comparison away from being skipped, and the reviewer asked for the gate rather
than the call. The same thread pressed on a condition that tested whether a checksum
field was zero while ignoring a second, related state that also means "nothing to
compute here" — the shape to notice is a test that copies the obvious half of a rule
and forgets the half that a different subsystem set. Separately, a sixth revision of
a fix that keeps an attached program across a device suspend was posted in the
window. Its lesson is not BPF-specific but shows up in every BPF deployment on
laptops and virtual machines: a suspend resets the hardware, and anything a program
installed on that hardware must be reinstalled by the resume path or it silently
stops being in force — which reads as "my policy worked until the machine slept".

**What remains open across the day.** The driver fix above has no maintainer reply
and its measured regression is unargued, so the trade between CPU and correctness is
still a proposal. The two frame-size and queue-index fixes were confirmed as real
bugs by a reply but carry no ack, and both are marked as fixes rather than
cleanups, so their stable routing is unresolved. The redirect-map bulk-queue fix has
only automated review, and its flush-on-switch choice is argued against correctness
but not against the doorbell cost it adds. The bridge fix was accepted as a real
crash but its placement is contested — the reviewer wants one central check rather
than a guard repeated at each caller — and that disagreement is unresolved. The
timestamp fix has a competing implementation that needs no extra memory. The loader
performance report ends the day with a proposed direction — widen the structure hash
with one hop of the referenced types — and the open question is whether the extra
hashing cost is worth it on the images that actually matter, since on the binary
measured in the window the step was not where the time went. And the proposal to record
program loads into a measurement log took a flat objection on placement grounds and
no counter-proposal, so as of this run it has no path forward.
