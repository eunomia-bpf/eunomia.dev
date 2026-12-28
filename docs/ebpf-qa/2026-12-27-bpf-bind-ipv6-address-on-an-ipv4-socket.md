# Why does one BPF bind helper crash the kernel when it is handed an IPv6 address, and which of the two families should the program have checked?

**Short answer:** because that helper chooses its implementation from the *address* you hand it and never looks at the socket you passed with it. `bpf_bind()` dispatches on `addr->sa_family`: `AF_INET` goes to the IPv4 bind, `AF_INET6` goes straight to the IPv6 bind. The IPv6 bind then reads the socket's IPv6 private area, which exists only on an IPv6 socket, and dereferences it. A connect-time cgroup program attached for `BPF_CGROUP_INET4_CONNECT` runs on an IPv4 socket, and the helper is granted to that attach type, so one program with an all-zero `sockaddr_in6` is enough to make the kernel write sixteen bytes at address zero. A bug report posted today shows the crash and fixes it with six lines in the helper: refuse a family mismatch with an error instead of binding it.

## The boundary the helper sits on

The helper is three lines of dispatch inside a length check:

```c
	if (addr->sa_family == AF_INET) {
		if (addr_len < sizeof(struct sockaddr_in))
			return err;
		if (((struct sockaddr_in *)addr)->sin_port == htons(0))
			flags |= BIND_FORCE_ADDRESS_NO_PORT;
		return __inet_bind(sk, (struct sockaddr_unsized *)addr, addr_len, flags);
	} else if (addr->sa_family == AF_INET6) {
		if (addr_len < SIN6_LEN_RFC2133)   /* 24 */
			return err;
		if (((struct sockaddr_in6 *)addr)->sin6_port == htons(0))
			flags |= BIND_FORCE_ADDRESS_NO_PORT;
		return __inet6_bind(sk, (struct sockaddr_unsized *)addr, addr_len, flags);
	}
	return -EAFNOSUPPORT;
```

Every `return err` above is `-EINVAL`, for an address that is too short. So the helper validates two things about the *address* — its family and its length — and one thing about the *port*. Nothing checks the socket. Note which side `-EAFNOSUPPORT` protects: a program that passes `AF_PACKET` gets an error, while a program that passes a valid `sockaddr_in6` for an IPv4 socket gets all the way into the IPv6 bind.

Which programs may call the helper is decided at load time, by attach type:

```c
	case BPF_FUNC_bind:
		switch (prog->expected_attach_type) {
		case BPF_CGROUP_INET4_CONNECT:
		case BPF_CGROUP_INET6_CONNECT:
			return &bpf_bind_proto;
		default:
			return NULL;
		}
```

That switch is the whole asymmetry. The bind hooks do not get the helper at all, because on the bind path the user's own `bind()` call is about to be checked anyway; the two connect hooks get it, and they cover both families. So the verifier already knows the program's attach type, but the attach type does not constrain the *contents* of the buffer the program passes. The verifier checks that the pointer is readable memory of a claimed size; the size is not a type and the family inside it is runtime data.

And the socket itself is visible to the program. The context field `family` is a read-only four-byte value that the verifier rewrites into a load of `sk->sk_family`; the separate field `user_family` resolves to the `sa_family` of the address the application actually passed to `connect()`. Both are readable in a sock-addr program. So the information needed to avoid the crash is right there in the context, and the helper does not use it.

## Why an empty socket is a bad argument for the IPv6 bind

The IPv6 bind starts by taking that private area, before it looks at anything:

```c
	struct inet_sock *inet = inet_sk(sk);
	struct ipv6_pinfo *np = inet6_sk(sk);
```

`inet6_sk()` returns `inet_sk(sk)->pinet6` for a full socket, and `pinet6` is assigned in the IPv6 socket-creation path only. On an `AF_INET` socket it is NULL, and every socket reached from `connect()` is a full socket, so the NULL is returned, not a fallback.

The first check inside the function is on the address, not the socket:

```c
	if (addr->sin6_family != AF_INET6)
		return -EAFNOSUPPORT;

	addr_type = ipv6_addr_type(&addr->sin6_addr);
```

Then the address work is split into two branches: a mapped address goes through the IPv4-style validation, and anything that is not the unspecified address goes through the IPv6 address check. An all-zero `sin6_addr` — the unspecified address — matches neither, so both branches are skipped and the function falls through to the stores:

```c
	sk->sk_v6_rcv_saddr = addr->sin6_addr;

	if (!(addr_type & IPV6_ADDR_MULTICAST))
		np->saddr = addr->sin6_addr;
```

`sk_v6_rcv_saddr` is fine: unlike the rest, it lives in the common part of the socket, so an IPv4 socket has it. `np->saddr` is not. It is the first member of the IPv6 private structure, which makes the assignment a sixteen-byte store at offset zero of a NULL pointer, and the guard in front of it only excludes the multicast case. The reported fault is a null-pointer dereference in the range starting at address zero, with the instruction pointer inside the IPv6 bind, reached from the helper, from the program, from the connect hook, from `connect()` on a TCP socket.

The two facts combine in the worst possible way. The address most likely to appear in a program that forces a source address — "unspecified, I only care about the port" — is exactly the one that skips the checks that would have failed earlier. And the family check at the top compares the address with itself, so it can never fire for a well-formed `sockaddr_in6`.

## What a working IPv6 bind on an IPv4 socket would have to write

It is tempting to say the crash is the whole bug. It is not: a silent wrong bind would be worse. Compare what the IPv4 bind stores, once its own checks pass:

```c
	inet->inet_rcv_saddr = inet->inet_saddr = addr->sin_addr.s_addr;
```

Both of those are four-byte IPv4 addresses in the shared IPv4 part of the socket. The IPv6 bind, in the same position, stores:

```c
	inet->inet_rcv_saddr = v4addr;
	inet->inet_saddr = v4addr;
```

where `v4addr` is either the embedded address of a mapped IPv6 address, or zero for the unspecified one. So on an IPv4 socket, the two address fields that decide the source address of an outgoing connection would be written from an address family that socket does not speak. Then the private-structure stores: `sk->sk_v6_rcv_saddr` and `np->saddr` are the receive-address and source-address records the IPv6 route lookup reads. The first would set an IPv6 address on an IPv4 socket; the second is the one that faults. A "fixed" version that only guarded the pointer would leave the socket holding an IPv6 receive address that its family never consults, which is not a bind — it is stale state with a success code.

That is why the patch under review refuses instead of adapting:

```c
		/* __inet6_bind() dereferences inet6_sk(sk), which is only
		 * valid on an AF_INET6 socket; refuse instead of binding an
		 * IPv6 address onto a socket of another family.
		 */
		if (sk->sk_family != AF_INET6)
			return -EAFNOSUPPORT;
```

The report confirms what the loader then sees: the helper returns that error, a program that ignores the return value still lets `connect()` proceed over the normal IPv4 path, and the connection fails with the expected refusal from the peer instead of faulting the machine.

The history in the report is worth one paragraph. The helper used to reach the IPv6 bind through an indirection table whose entry could not be NULL, with a comment reasoning that the table was always loaded because only the IPv6 connect hook called it. That comment overlooked the IPv4 connect hook, and the indirection was replaced by a direct call earlier this year — which removed the "cannot be NULL" argument and kept the code. The crash itself is older than both changes: the helper has dispatched on the address family since it was introduced.

## Verification path

1. **Pair the two families in the program, and do not ignore the return code.** Before calling the helper, read the socket family from the context and only pass an `AF_INET6` address when it says `AF_INET6`; otherwise pass the IPv4 form, or return your verdict without binding. A program that treats the helper's return value as ignorable turns a refusal into a silent policy miss, so read it and count how often it is negative.
2. **Reproduce it deliberately.** Attach a connect-time program whose body binds an all-zero IPv6 socket address, put a shell in the cgroup, and connect an IPv4 stream socket to a port nothing listens on. The fault is in the bind function, not in the program, which is why the crash looks unrelated to BPF until the call trace names the program.
3. **Pick the address knowing which check you are routing around.** The unspecified address is the shortest path: it fails nothing. A global address the host does not own is rejected by the address check before the store, and a link-local one without a scope id is rejected outright, so either of those "realistic" choices hides the bug instead of showing it. A global address the host does own passes the check and reaches the same store — it crashes too. And a multicast address is the one case that skips that store, so it survives on a UDP socket and cannot reach the fault on a stream socket at all, because a stream socket with a multicast address is refused at the top of the function.
4. **Confirm which hook you are on.** List the programs attached to the cgroup with the inspection tool and read the attach type. Both connect hooks accept this helper, so the two attach types behave the same in your test harness and differ only in the socket they receive.
5. **Check your kernel.** The guard is a patch under review, not merged: the thread has had automated review and an automated test run and no maintainer reply yet, and the report carries no `Fixes:` tag, no request for stable, and no sign-off trailer — which is one of the things the automated review asked for. The mismatch has behaved this way since the helper existed, so a released kernel is expected to crash, and a kernel that returns the error is a kernel with that patch applied. If you need a fix before that lands, the guard is one comparison inside the helper, and the check on the program side costs one read of a context field you already have.
6. **If you need a real cross-family bind, write the test the patch does not.** Refusing the mismatch is the safe half. Binding an IPv6 address onto an IPv4 socket — what a future change would have to do — needs the receive-address record, the source-address record and the route lookup to agree about one family, and today nothing in the tree does that.

## Limitation

The answer stops at "the helper cannot bind an address of a family the socket does not speak". It does not say that `AF_INET` on an IPv6 socket is safe: the IPv4 bind does not dereference IPv6-only state, so that direction binds rather than crashing, and whether binding an IPv4 address on an IPv6 socket means what the program intends is a separate question. The helper's own documentation says it works for IPv4 and IPv6, TCP and UDP sockets, and that the address family must be one of the two; it never promises that the two must match, which is precisely the sentence this report is about.

Two more boundaries. The connect-time hooks run for both families from one program type, so a program written generically can be attached to either — a loader that reuses one object for both hooks should carry the family check with it. And nothing in this path involves the bind hooks: an `AF_INET6` address on a socket bound from a bind-hook program is not reachable through this helper, because the bind hooks are not granted it.

## References

- [The bug report, its reproducer, and the fix](https://lore.kernel.org/bpf/20261227193857.311091553-1-junzheyu1@gmail.com/) — the call trace, the address-family reasoning, the history, and the six-line guard quoted above.
- [The helper and its load-time grant](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — the dispatch on the address family, the switch that grants the helper to both connect hooks, and the context-field rewrites behind the socket family and the user family.
- [The IPv6 bind](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv6/af_inet6.c) — the private-area pointer taken first, the address-only family check, the two branches an unspecified address skips, and the store that faults.
- [The IPv4 bind](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/af_inet.c) — what a bind on an IPv4 socket actually writes, and the address checks the IPv4 path does have.
- [The IPv6 private structure and the accessor](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/ipv6.h) — `ipv6_pinfo` with its source address first, `inet6_sk()` returning the pointer a full socket may not have, and where the private area is assigned.
- [The socket structure's shared fields](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/sock.h) — the IPv6 receive address that lives in the common part, which is why one store succeeds and the next one faults.
- [The commit that removed the indirection](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=ad84b1eefe28cee96c572b84bfa4f0fbfd425b68) — the direct call, and the comment it deleted that assumed only the IPv6 hook reached this code.
- [The user-space helper documentation](https://www.kernel.org/doc/html/latest/bpf/helpers.html) — the generated reference for the bind helper, whose text is generated from the same UAPI comment quoted above.
- [The inspection tool's cgroup manual page](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/bpf/bpftool/Documentation/bpftool-cgroup.rst) — how to list the attach types a cgroup actually has.

- [The network driver in the tree](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/net/virtio_net.c) — the feature toggle that refuses while its own program flag is set, and the suspend teardown that releases the program today.
- [The map type that pins programs](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/arraymap.c) — the release callback that takes a reference and queues work, and the work that drops exactly one.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope, and content was readable from two of them. The kernel BPF mailing list was fully readable and supplied every item below: forty-eight messages in the day window. The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive and reported zero messages in the 24-hour window and zero in the bounded seven-day window — genuinely empty, and reported as empty rather than as unread. Reading that archive is the sanctioned path for those two workspaces; one of their invitation pages does still resolve and shows the workspace itself, but every channel view behind it needs a signed-in session. The two chat workspaces with no archive (ten allowlisted channels) stayed **inaccessible**: both of their public invitation addresses answer that the invite is invalid or expired, so no channel content is reachable at all — a coverage gap, not a quiet day. The public practitioner forum was readable: no new post landed inside the window, and the one recent thread there still holds an unanswered question.

**Device state that does not survive a reset.** The largest item of the day was the sixth revision of a three-patch networking fix whose subject touches every XDP deployment on virtualized hardware. Suspend resets the device, and the driver's suspend path freed the queue arrays that hold the attached program and the zero-copy packet pools, then allocated fresh ones without them. Three distinct symptoms follow from that one act: an attached drop-everything program stops dropping after resume; the driver reports the device as busy when a receive-offload flag is turned off, because its own "is a program loaded here" flag was never cleared; and closing a zero-copy socket faults in the DMA unmap, because that unmap went through a queue that no longer exists. The fix keeps the arrays and deletes only the queues, doing so under the lock that detaches the device, so the device is present exactly while it has queues — with a read-ordering barrier on both sides, so a transmit that sees a present device also sees the new queues, and a transmit that does not is refused. Offload flags need attention too: the reset turns the receive offloads back on, and an XDP program requires them off, so the restore path has to re-apply that. The diagnostic shape for any driver with this bug is the pair "program silently inert, feature toggle says busy" — the two symptoms are one stale state seen from two directions. What remains open: a second suspend after a *failed* restore still hangs, and that is a different patch, ported on top of this one and tested together. The revision notes carry their own bound on the evidence: testing was done with one QEMU device model, and the driver's own selftest passed on the unfixed kernel, which is the honest way of saying that the selftest never runs a suspend cycle.

**A blocking receive that never blocks.** A one-file fix for a socket map on the local-socket transport lists violations of a wait contract, and each one arrives at user space as the same wrong error code. The predicate that decides whether data is present counts an ingress queue that this receive path cannot consume, so a stalled redirect makes a blocking receive return "would block" immediately instead of waiting. The wait itself is a single conditional sleep rather than a loop, so an unrelated write-space wakeup ends the call early. And the shutdown check runs only before sleeping, so a peer close that lands while waiting is reported as "would block" instead of as end-of-stream, and a signal is reported the same way instead of as interrupted. The patch stops counting the queue the receive path cannot drain — matching what the two older transports of the same kind already do — loops until one of the four exits holds, and returns the matching code. That is the right model for reviewing any wait loop behind a socket map: data present, no more data coming, interrupted, timed out. Each exit needs its own distinguishable answer, and a loop that cannot produce all four will be reported as a wrong error code by an application that only wanted to block. The unresolved part is deliberate rather than open: the counted queue stays in place, this path simply stops pretending it can consume it, so a redirect that stalls there is still a redirect that nothing drains.

**A stale route, and where to pay for noticing.** The day's most instructive review exchange is about a networking bug whose reports number in the dozens, spread over fourteen subsystems: a path that changes a packet's protocol can leave the packet holding a cached route of the other family, and the next cast of that route to the wrong family reads or writes the wrong shape. The submitted fix drops a route whose family does not match, once for every received packet, in the receive path. The reply does not dispute the bug; it disputes the location — that path is the hottest in the stack, and a test paid by every packet is the wrong price for a rare mismatch — and names the three concrete families of cause instead: tunnels that decapsulate without dropping the cached route, packet-editing actions that rewrite headers, and BPF programs that do the same. Those should drop the route themselves. Two cheaper places to keep the check are offered: a debug-only warning behind the networking debug option, and a check inside the cast helpers that already exist at each read site, so the mismatch is caught where the wrong shape is assumed. The exchange is worth copying into any review of a defensive check: name the cause, then price the guard, and prefer a build-time or debug-build guard to a hot-path branch. What is unresolved is exactly the part the reviewer called hard to establish — how many such rewrite sites there are in total, and therefore whether one central check is a stopgap or the actual fix.

**A socket filter that frees the header it is filtering.** A kernel-address-sanitizer report shows a use-after-free read in a packet-filter match, with a call trace that never enters BPF: a connection-reuse port selector runs a classic BPF filter over a packet, and the pull that advances the data pointer can reallocate the buffer even when nothing else shares it. Any match that cached a header pointer across a match therefore reads freed memory. The trigger is narrow and reproducible — a non-linear packet, a filter that rejects, and a later match in the same rule walk — which is why it survived as long as it did, and the fix avoids the reallocation on this path. The general lesson is about the pull helper: it may or may not move the buffer, so any pointer held across it is a candidate, and the debug path is to force the non-linear case rather than to reason from a linear one.

**A link whose teardown coalesces.** A one-line analysis of the program-array map's release path shows a reference leak with a loader-visible symptom. Release of the last user reference takes a map reference and queues deferred cleanup, but queuing an already-pending work item does nothing; the single pending execution drops exactly one reference. Repeated close cycles while the cleanup is pending therefore raise the program's reference count without any holder. The debug path is the inspection tool's program list: a program still present, with a reference count that grows, after every loader has exited, points at a map that pins programs rather than at a loader that forgot to unload. The fix has not been through review yet, so the honest version of this item is "reproduced and explained, not decided".

**Two build bugs that decide whether loading works.** Both are one-day-old patches marked for stable, and both fail silently at build time and loudly at load time. In one, a module is relinked when the link command changes, but the type-information step that follows the link only looks for newer inputs — so an innocent linker flag, or a configuration change that alters only the link line, leaves the module with no type information at all and the build says nothing; every compile-once-run-everywhere loader then reports a relocation or annotation error far from the cause, and the fix makes that step follow the same rebuild condition as the link. In the other, a JIT that no longer depends on the module-loading option still guards its early page-table setup on that option, so a configuration with the just-in-time compiler on and modules off panics the first process that loads a program, faulting on a page-table entry created only in the initial address space; the fix switches the condition to the option both users select. The debug path for the first is the module object itself — check the section exists before debugging the loader. For the second it is a QEMU configuration matrix: fuzzing found it, and a build nobody ships is exactly the case a maintainer will ask about, so a normal-config reproducer matters.

**Who owns a privileged flag, and where code comes from.** A long thread about new entry points into a task's user memory turned on ownership today: the flag these paths use was built for core mechanisms, and the argument against reusing it is that new callers land on mappings the careful machinery around the flag exists to constrain — including read-only private mappings. The proposal in the window is to keep executable code out of that path: a program maps a page, fills it, and then flips it to read-execute. The reply points out two consequences of doing that through the ordinary protection change instead of at map time: any address can be reached, so text can still be edited unless the change is limited to the tool's own mappings, and a process with write-execute-deny policy will refuse the flip, whereas mapping read-execute from the start is fine. The underlying design point is still unresolved, and it is the recurring one for privileged BPF entry points: the same capability is either a debugging escape hatch or a general feature, and the two want different interfaces.

**Two teardown and policy items worth copying.** In a driver, a synchronize call sits inside a loop over transmit rings, so tearing down an XDP configuration pays one grace period per ring — dozens of sequential grace periods on a server-class card with over a hundred queues. The fix hoists the call out of the loop, which is the general shape: a barrier per item where one barrier after the batch suffices, found by counting, not by profiling a hot path. Separately, a device-driver replacement used heavily with XDP accepts any sixteen-bit headroom and tailroom from configuration, and the report shows the arithmetic that follows: a large reservation pushes the reserved-space total past the width of the field that stores a header offset, the offset truncates, the network offset becomes negative, and a pull converts that into a pointer about four gigabytes past the buffer before the link-layer header is written out of bounds. The fix caps both attributes in the policy. It is a good reminder that an attribute that is merely a number in a netlink policy is a budget in the packet layout, and that the cheapest place to enforce it is at parse time.

**Loader cost, measured.** A performance report on the loader library's type-deduplication step shows it approaching quadratic behavior on one class of input: names, sizes and field offsets that collide by design, because the hash deliberately excludes referenced type identifiers. The corpus numbers are the useful part — quadrupling the debug-information count produced roughly twelve times the cycles and wall time, with the flat profile concentrated in a bucket scan — and the trigger is a language whose monomorphized variants reuse the same short field names. The honest caveat in the report is that the measurements were taken against a library revision a few weeks old, so it is a lead, not a verdict. The debug path for a slow build of this kind is to count types and name classes in the output before optimizing: the report's own case had almost ninety thousand structures in the result.

**Smaller threads with a real boundary in them.** A scheduler sample documents a stall that appears when a synchronous wakeup is handled by a scheduler that is not running on the current CPU, and frees a per-cgroup node it had stashed, because a value-recycle rule otherwise stops the scheduler with an explicit error on reuse; the reproducer for the second is to turn a controller off and on while the scheduler is loaded, which is cheaper than the directory churn first reported. A request to make one netfilter entry point's program replaceable drew a reply asking to pick it up: the interface still reports "not supported", and the reply names two bugs the original series has against the current tree — a dump path that reads the program from the wrong place and no check of the replacement program's type. A six-patch cleanup of the memory-region locking API landed today and its fifth patch is BPF's: a helper that tries to take the next region's lock is split out so the task-region iterator can use it, and the helper gains an explicit end address, because a caller scanning a bounded range was locking a region past the end of that range and immediately unlocking it. A bounded scan that stops at the right place is the whole point — the same reasoning that makes an iterator's resume position a correctness question rather than an optimization. The previous day's request to publish a program's expected attach type with its record moved no further in this window than automated review, so a loader that reopens a pinned program still cannot tell a regular probe from a multi-probe by program type alone. A fourth revision of a shutdown-tracing patch is the day's clearest BPF-interface detail: a named tracepoint's argument annotation marks the parent device pointer nullable so a verifier knows the probe must check it, but when the named template cannot be resolved, tracing falls back to an unnamed type definition and the annotation is lost — so the event has to be listed in a second table as well. The maintainer's reply to that fourth revision is its own kind of review: there is no rush here, take a few weeks before resending again.

**One question from the practitioner forum.** The only recent thread outside the mailing list asks why a small tracing tool that speaks the familiar one-liner tracing language deviates slightly from the tool it imitates. The thread itself contains the useful facts and no answer to that question. The tool exists because of a deployment constraint: the released predecessor does ship a static binary now, but this use case must leave nothing on disk, and staging one in a temporary filesystem costs memory the host does not have, so the tool is created and run from an anonymous in-memory file and never exists on disk. The deviation is described by its author as an experiment rather than a compatibility break: latency between an entry probe and its matching return probe is made a named construct — a pair built from two probe sets, whose aggregate is histogrammed on exit — instead of the hand-written start-timestamp-plus-subtraction idiom. The open question is the one the thread asks and nobody has answered: how much syntax drift a clone can absorb before a script stops being portable to the tool it imitates, which is the whole value of speaking that language.

**What remains open across the day.** The bind helper's family guard has had only automated replies and asks for nothing to be backported, so the crash reproduces on released kernels and nobody has yet said the guard is the right shape. The resume fix keeps the day's other unresolved item visible: a suspend after a failed restore still hangs, on a patch that touches the same code. The wait-loop fix restores the error codes but deliberately leaves a redirect stranded in the queue this path no longer counts. The build fixes are marked for stable and unreviewed. The privileged-flag question needs either a narrower interface or a flag of its own. And the quadratic loader report asks a question nobody has answered in the window: whether the collision is a bug to fix in the hash or a cost of a language whose names are supposed to repeat.
