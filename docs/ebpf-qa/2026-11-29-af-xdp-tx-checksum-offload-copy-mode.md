# Why does an AF-XDP TX checksum offload request end up computed in software in copy mode?

**Short answer:** because the copy-mode transmit path builds an ordinary skb and
fills in only the checksum triple — checksum start, checksum offset, and
`CHECKSUM_PARTIAL`. It never sets the frame's ethertype, and it never moves the
network or transport header onto the real headers. The transmit path in
`validate_xmit_skb()` decides whether a device may keep a partial checksum by
asking the skb two questions: what protocol is this, and where do your headers
start. With the ethertype at 0 and the header offsets unset, both answers are
"unknown", so the stack strips every checksum feature from the device for that
frame and folds the checksum in software with `skb_checksum_help()`. The packet
is still correct. The offload request is simply ignored, and the CPU work the
metadata asked the device to do comes back to your thread.

## What the copy-mode metadata path actually sets

An AF_XDP TX descriptor can carry metadata: 16 to 255 bytes reserved in front of
the frame, pointed to by `tx_metadata_len`, with a fixed layout in
`struct xsk_tx_metadata`. One flag asks the device for an L4 checksum:

```c
#define XDP_TXMD_FLAGS_CHECKSUM          (1 << 1)
```

`request.csum_start` is the offset from `desc->addr` where checksumming starts,
and `request.csum_offset` is where the result goes.

When the socket is bound in copy mode, `__xsk_sendmsg()` routes to
`__xsk_generic_xmit()`, which builds a real skb per descriptor and sends it with
`__dev_direct_xmit()`. `xsk_skb_metadata()` translates the metadata into skb
fields, and the translation is three assignments:

```c
skb->csum_start = hr + csum_start;
skb->csum_offset = csum_offset;
skb->ip_summed = CHECKSUM_PARTIAL;
```

`hr` is the headroom reserved before the frame, so `csum_start` becomes an
absolute offset inside `skb->head`. That is all. Compare it with a normal
socket's egress, which by this point has `skb->protocol` set to the ethertype,
`skb->network_header` on the L3 header, `skb->transport_header` on the L4
header, and `skb->mac_header` on the L2 header. The XSK path has none of those:

- `skb->protocol` stays 0 — `net/xdp/xsk.c` never writes it.
- `skb->mac_header` keeps the sentinel `~0U` that `__finalize_skb_around()`
  installs at allocation.
- `skb->network_header` is reset to `skb->data` by `xsk_skb_init_misc()`, which
  makes the *offset* 0 but leaves it pointing at the start of the frame, not at
  the IP header behind the Ethernet (and VLAN) header.
- `skb->transport_header` is still the `~0U` sentinel, even though
  `skb->csum_start` already names the exact L4 position.

The `CHECKSUM_PARTIAL` flag alone is a promise of the form "checksum me from
`csum_start`"; it says nothing about which protocol that is or where the header
boundaries are. The rest of the transmit stack has to reconstruct that from
fields the XSK path left empty.

## Why the stack then falls back

`__dev_direct_xmit()` calls `validate_xmit_skb_list()`, which for each skb calls
`netif_skb_features()`. That intersects the device features with what the driver
accepts, and then runs `harmonize_features()`:

```c
type = skb_network_protocol(skb, NULL);
...
if (skb->ip_summed != CHECKSUM_NONE &&
    !can_checksum_protocol(features, type)) {
	features &= ~(NETIF_F_CSUM_MASK | NETIF_F_GSO_MASK);
}
```

`skb_network_protocol()` starts from `skb->protocol`. For an XSK frame that is
0; `vlan_get_protocol_and_depth()` returns it unchanged because 0 is not a VLAN
ethertype. `can_checksum_protocol()` then takes its `default:` arm, which
returns false for anything that is not `ETH_P_IP`, `ETH_P_IPV6`, `ETH_P_FCOE`,
or a device with `NETIF_F_HW_CSUM`. So for a device that advertises only the
protocol-specific checksum bits — `NETIF_F_IP_CSUM` and `NETIF_F_IPV6_CSUM` are
what `ice` and most drivers advertise — every checksum feature is removed from
`features` for this frame.

Later in the same function, the partial-checksum branch moves the transport
header to `csum_start` and calls the checksum-offload helper. With no checksum
bit left in `features`, that helper reaches its software label and calls
`skb_checksum_help()`, which computes the checksum over the frame and
sets `ip_summed = CHECKSUM_NONE`. The frame leaves with a correct checksum and
no offload.

`ice` adds a second, independent veto. Its `ndo_features_check` callback runs
inside `__netif_skb_features()` and, for a `CHECKSUM_PARTIAL` frame, measures
the header distances the descriptor can encode:

```c
len = skb_network_offset(skb);
if (len > ICE_TXD_MACLEN_MAX || len & 0x1)
	goto out_rm_features;

len = skb_network_header_len(skb);
if (len > ICE_TXD_IPLEN_MAX || len & 0x1)
	goto out_rm_features;
```

`skb_network_header_len()` is the difference between the transport and network
header offsets. With the transport header still at the `~0U` sentinel and the
network header at the start of the frame, that difference is a huge unsigned
value, far past the descriptor's 7-bit L3 length field.
The function jumps to `out_rm_features` and masks off both the checksum and GSO
feature masks itself. So on `ice` the frame is stripped twice: once by the
protocol-agnostic check, once by the driver's own header-distance check.

Nothing in this path is reachable by the AF_XDP application as an error. The
send completes; the only observable difference is CPU time in
`skb_checksum_help()` and a frame that arrives with `CHECKSUM_NONE` semantics.

## The L2 header is unanchored too

The same generic path is the only transmit gate that does not reset the MAC
header. `__dev_queue_xmit()` begins with `skb_reset_mac_header(skb)`;
`__dev_direct_xmit()` does not, so `skb_mac_header()` on an XSK frame returns
`skb->head + 0xFFFF`, 64 KiB past the frame. A driver that reads the Ethernet
header through `skb_mac_header()` reads unrelated memory. `ice` does exactly
that on its ordinary transmit path, to test for LLDP:

```c
eth = (struct ethhdr *)skb_mac_header(skb);
...
eth->h_proto == htons(ETH_P_LLDP)
```

On a KFENCE kernel this is reported as a use-after-free read of whatever object
happens to live at that offset. The AF_PACKET transmit path was given its own
reset for the same reason; the XSK path had none.

## What a frame that can be offloaded carries

The fix shape follows from the two failures. Anchor the MAC header once, in the
shared transmit gate, exactly as the qdisc path does:

```c
int __dev_direct_xmit(struct sk_buff *skb, u16 queue_id)
{
	...
	skb_reset_mac_header(skb);
	skb = validate_xmit_skb_list(skb, dev, &again);
```

Then, in the XSK path, reconstruct from the frame itself what the metadata
cannot supply. The L4 position is already known — `request.csum_start` is the
offset of the L4 header from the start of the frame — so only the L2 length has
to be found, by parsing the Ethernet header and, when present, the VLAN tag
stack. Reading through `skb_header_pointer()` keeps that working when the data
is in frags rather than the linear part, which is the normal case for the
zero-copy-shaped build of the generic path:

```c
eth = skb_header_pointer(skb, 0, sizeof(*eth), &eth_buf);
proto = eth->h_proto;
if (eth_type_vlan(proto))
	proto = __vlan_get_protocol(skb, proto, &nhoff);
...
skb->protocol = eth->h_proto;
skb_set_network_header(skb, nhoff);
skb_set_transport_header(skb, skb_checksum_start_offset(skb));
```

Two details matter. `skb->protocol` is set to the *outer* ethertype, which is
what the rest of the stack expects for in-band VLAN tags, so
`skb_vlan_tagged()` and the multi-tag feature mask keep seeing the tags, while
`can_checksum_protocol()` and the driver get the L3 type through
`vlan_get_protocol()`. And the transport header is set from the checksum start
rather than derived from the IP header length, because the application, not the
kernel, chose that offset.

## How to check it yourself

1. **Count the fallback, do not infer it.** Attach a kprobe to
   `skb_checksum_help` and run the copy-mode transmit loop. A steady count while
   frames carry `XDP_TXMD_FLAGS_CHECKSUM` means the offload request is being
   converted, not honoured. Compare with the same loop without the checksum
   flag; a clean run should show the counter flat.

2. **Read the frame, not the API return.** Capture on the wire and let the
   dissector validate the checksum. A correct checksum proves only that
   *someone* computed it; combined with step 1 it tells you who. On a
   zero-copy-capable driver, compare the same capture against a run bound with
   `XDP_ZEROCOPY`, where the descriptor goes to the driver and
   `xsk_tx_metadata_request()` hands `csum_start` and `csum_offset` to the
   device's `tmo_request_checksum` callback.

3. **Check the negotiated features.** `ethtool -k <dev>` shows whether the
   device advertises `tx-checksum-ip-generic` (the `NETIF_F_HW_CSUM` bit) or
   only the protocol-specific bits. A device with only the specific bits
   depends entirely on `skb->protocol` being correct, so it is the one that
   exposes this bug immediately.

4. **Separate the deliberate software path.** `XDP_UMEM_TX_SW_CSUM` at UMEM
   registration asks for a CPU checksum on purpose, and it is only accepted for
   copy-mode sockets: binding such a pool over a device with
   `IFF_TX_SKB_NO_LINEAR` fails with `-EOPNOTSUPP`. If that flag is set, the
   software checksum is the contract, not a fallback. Note also that the kernel
   validates `tx_metadata_len` at registration — a multiple of 8, at least 16
   and below 256 — so a rejected length fails the UMEM registration rather than
   the send.

5. **Watch the sentinel if you suspect the L2 read.** A `DEBUG_NET` kernel warns
   in `skb_mac_header()` when the header was never set, and a KFENCE or KASAN
   kernel reports the driver's read of `eth->h_proto` as an out-of-bounds or
   use-after-free read in the transmit path, with `__xsk_generic_xmit()` in the
   stack.

## Where the answer stops

- **This is the copy-mode path.** With a zero-copy binding the payload is not
  turned into an skb at all; the driver takes the descriptor and evaluates the
  metadata through `xsk_tx_metadata_request()`. Whether the offload happens
  there is a per-driver question, and a driver with no
  `tmo_request_checksum` callback ignores the request for free.
- **The reconstruction only covers what it can parse.** The fix described above
  parses Ethernet, follows VLAN tags, and accepts IPv4 and IPv6 as L3. A frame
  on a non-Ethernet device, a non-IP ethertype, or a `csum_start` that leaves no
  room for an L3 header is deliberately left untouched — the ethertype stays 0
  and `validate_xmit_skb()` decides between hardware and software exactly as it
  did before. In those cases the software fallback is still the outcome, and it
  is still correct.
- **Correctness was never at stake, only cost.** Every version of this path
  produces a valid checksum; what changes is which CPU computes it. On a
  transmit path already bounded by per-`sendto` copies of 32 descriptors, adding
  a full-frame checksum per packet moves the wall rather than the ceiling.
- **The header anchoring is a core change with a deprecation plan.** Resetting
  the MAC header in `__dev_direct_xmit()` restores the guarantee that
  `ndo_start_xmit()` sees an anchored header; the longer-term direction
  discussed on the list is to make drivers stop relying on that guarantee and
  then remove it, which means the driver-side reads have to be fixed either way.

## References

- [AF_XDP TX metadata documentation](https://docs.kernel.org/networking/xsk-tx-metadata.html) — the metadata layout, the three flags, and the `XDP_UMEM_TX_SW_CSUM` contract.
- [Patch: reset the MAC header in the direct transmit path](https://lore.kernel.org/bpf/20261129111056.11124-2-kerneljasonxing@gmail.com/) — the two-line anchor and why the qdisc path already had it.
- [Patch: fill in header offsets for TX checksum offload](https://lore.kernel.org/bpf/20261129111056.11124-3-kerneljasonxing@gmail.com/) — the VLAN walk, the ethertype and header assignments, and the three cases left untouched.
- [Series cover letter](https://lore.kernel.org/bpf/20261129111056.11124-1-kerneljasonxing@gmail.com/) — the harmonize and driver feature-check failures stated as the trigger.
- [Bug report: AF_XDP frames reach the driver with the MAC header sentinel](https://lore.kernel.org/bpf/20260817153957.3177627-1-poros@redhat.com/) — the KFENCE report, the measured frame counts, and the driver read that hits it.
- [Review reply on anchoring the network header](https://lore.kernel.org/bpf/arKm5gCaERk6MaGA@boxer/) — why the L2 anchor belongs in the core path and the network header is a separate question.
- [Kernel net/xdp/xsk.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/xdp/xsk.c) — `xsk_skb_metadata`, `xsk_skb_sw_csum`, `xsk_skb_init_misc`, `xsk_build_skb`, and `__xsk_generic_xmit`.
- [Kernel net/core/dev.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/dev.c) — `__dev_direct_xmit`, `validate_xmit_skb`, `__netif_skb_features`, `harmonize_features`, and `skb_csum_hwoffload_help`.
- [Kernel include/linux/netdevice.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/netdevice.h) — `can_checksum_protocol` and its default arm.
- [Kernel net/core/skbuff.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/skbuff.c) — `__finalize_skb_around` and the header sentinels it installs.
- [Kernel drivers/net/ethernet/intel/ice/ice_main.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/net/ethernet/intel/ice/ice_main.c) — `ice_features_check` and the L2 length limits it enforces.
- [UAPI include/uapi/linux/if_xdp.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/if_xdp.h) — `struct xsk_tx_metadata`, the flag bits, and the UMEM flags.

## Community discussion today

Coverage for this run: two archive-opted Slack workspaces, three allowlisted
channels in total, were read through the approved read-only archive and held no
message in either the 24-hour or the 7-day window, so that side is quiet rather
than unread. The two allowlisted Discord workspaces, ten channels, could not be
read — the web client stopped at its login screen — so their activity is a
coverage gap, not silence. The public r/eBPF listing was read in a visible
browser; its newest threads are several days old, so it carries no in-window
discussion. The in-window material below comes from the public bpf mailing-list
archive, which was busy: 12 threads had new messages on the day itself, and 51
threads appear across the three days that the list index covers.

**An AF_XDP frame that reaches the driver without its headers.** The anchor
thread is the one the question above comes from. A copy-mode transmit sets the
checksum triple from the descriptor metadata and stops there, so the frame
arrives at `validate_xmit_skb()` with no ethertype and no header offsets, and at
the driver with the MAC header sentinel. Two independent mechanisms then undo
the offload request: the protocol-agnostic feature harmonisation cannot match a
checksum type to a protocol of 0, and the driver's own feature check cannot
compute an L3 length from a transport header that was never set. The diagnostic
worth keeping is that a partial checksum is a promise about *where*, never about
*what*: any producer of `CHECKSUM_PARTIAL` owes the stack an ethertype and real
header pointers, and a driver that reads the L2 header owes the core an anchored
MAC header. What remains open is the longer-term shape — whether the core keeps
the anchor forever or drivers take over the obligation.

**A request socket that outlives its listener.** A second thread is a
use-after-free in the SYN-cookie path. Assigning a TCP request socket to an skb
stores the listener in `req->rsk_listener` without a reference and attaches the
skb with a destructor that never pins it, so the pointer is valid only inside
the ingress RCU section. Netfilter queueing breaks exactly that assumption: the
skb waits for a userspace verdict outside the section, and the queue's
prefetched-socket guard does not cover a request socket because such a socket is
not a full socket. If the listener closes and its grace period passes, the
reinject path returns freed memory into the TCP receive path. The proposed fix
refuses to queue such a frame at the queue hook and lets it be dropped, and the
thread explains why the obvious alternative — orphaning the skb — is worse: it
discards the validated request socket, the cookie check then fails on
reinjection, and the peer gets a spurious reset. The transferable rule is that a
shortcut which stores an unrefcounted pointer into an skb is only as long-lived
as the skb's stay inside one RCU section.

**A verifier that let an extension return any pointer.** A third series closes a
gap in modify-return programs. The verifier already allowed attaching such a
program to a function that returns a pointer, and it let the program return any
value at all; the caller then dereferences it. A function on the error-injection
list that returns a successfully created object is the motivating case. The
series restricts the return range for pointer-returning targets to 0 and the
negative errno range, requires a JIT for 64-bit returns because the interpreter
truncates them, and teaches the tag generator to mark functions that return an
error pointer — 1380 more tagged functions in one arm64 build. The generalisable
point: a return-value range is only meaningful relative to what the caller does
with the value, so a range check copied from integer-returning targets does not
carry over to pointers.

**A sleepable program on a callback that runs in softirq.** A patch applied
during the window rejects sleepable struct_ops programs for types that provide no
member check. Several of those types call their members from softirq, under a
spinlock, or under an RCU read lock, and a sleepable program is entered through
the sleepable trampoline, so lockdep reports an invalid wait context at the first
sleep. The rule the kernel settles on is that the ability to load a program as
sleepable is a property of the attach point, not of the program: a type that
cannot describe which of its members allow sleeping must refuse sleepable
programs outright rather than trust the author not to sleep.

**Two leaks in an XDP setup failure path.** A driver patch fixes an error path in
XDP ring allocation. When the per-ring statistics allocation fails, the ring has
not yet been published in the interface's ring array, and the helper used to
free it releases only the resources the ring owns, not the ring itself, so the
allocation leaks. If descriptor allocation for an earlier ring fails, the
unwind loop skips that ring because its descriptor pointer is still empty, and
its statistics allocation leaks instead. The fix frees the unpublished ring
directly and unwinds every published ring regardless of how far its
initialisation got. The pattern is familiar: an unwind loop that keys on
"initialised" rather than "published" silently skips the partially initialised
case, which is the case error paths are built for.

**A GSO flag that describes the wrong IP header.** A fourth series fixes a
flag-placement bug rather than a crash. GRO marks a TCP flow whose IPv4 IDs do
not change, and since an earlier change that flag describes the outermost
header. Any path that adds or removes an encapsulation header would have to move
the flag, and none does, so a stream that GRO merged and that then crosses a
tunnel boundary is segmented with the fixed-ID state of the wrong header. The
observable effect is repeated or needlessly changing IPv4 IDs, not memory
corruption; the series gives the inner flag a matching outer one and clears or
copies it at each header transition, and the interim workaround on a host that
forwards into such a tunnel is to disable GRO on the ingress device. The
generalisable diagnostic: when a per-packet flag names a header by position, any
code that inserts a header in front of it owns the flag too, and a flag with no
owner at that transition will be wrong for exactly the flows that traverse it.

**What practitioners were asking, outside the window.** The most concrete
practitioner question in the readable public material was on r/eBPF: an AF_XDP
transmit socket in copy mode plateauing near 24k small frames per second
regardless of offered rate, and the ask for whether one socket per queue with a
shared UMEM would help or whether copy-mode transmit is simply the wrong tool
next to raw sockets. That matches the mechanism above from the other direction:
copy-mode transmit is a per-descriptor skb build and copy, plus, in this case, a
software checksum nobody asked for, so the useful comparison is descriptor cost
against packet cost and not offload capability alone. It is also the reason the
header-metadata work matters beyond correctness of the wire: it decides whether
the expensive half of that path stays on the CPU.