# Why can a successful write of 1 fail to lock the unprivileged BPF switch, and what does that lock actually guarantee?

**Short answer:** because the lock is a decision the kernel makes from a value it read *before* it parsed your input, and the store that follows that decision is not serialised against anybody else. The handler behind `unprivileged_bpf_disabled` snapshots the current value, remembers whether that snapshot was the locked one, parses what you wrote into a local copy, tests the remembered answer, and only then stores the local copy — with no lock held at any point in between. Two privileged writers can both snapshot the unlocked value, both conclude "not locked yet", and the later store wins. The writer whose write returned success then re-reads the file and finds the switch enabled again. The documented promise that a 1 can never be cleared from a running kernel holds one writer at a time; it is not a guarantee against a concurrent one.

## What the three values actually mean

The switch is one integer with three legal values, and the kernel documentation is precise about which of them is the lock:

```text
0  Unprivileged calls to bpf() are enabled
1  Unprivileged calls to bpf() are disabled without recovery
2  Unprivileged calls to bpf() are disabled
```

Only 1 is irreversible. From 2 an administrator may write 0 or 1 whenever they like — that recoverability is the whole reason 2 exists, and it is why the default is 2: the build option `BPF_UNPRIV_DEFAULT_OFF` defaults to `y`, and a kernel built with it boots with the switch at 2 rather than 0. Enforcing the transition rule is left entirely to the sysctl handler, in process context, from a flag it computed before it looked at your input.

## The handler reads once, decides, then writes last

This is the whole handler in today's source:

```c
static int bpf_unpriv_handler(const struct ctl_table *table, int write,
                              void *buffer, size_t *lenp, loff_t *ppos)
{
        int ret, unpriv_enable = *(int *)table->data;
        bool locked_state = unpriv_enable == 1;
        struct ctl_table tmp = *table;

        if (write && !capable(CAP_SYS_ADMIN))
                return -EPERM;

        tmp.data = &unpriv_enable;
        ret = proc_dointvec_minmax(&tmp, write, buffer, lenp, ppos);
        if (write && !ret) {
                if (locked_state && unpriv_enable != 1)
                        return -EPERM;
                *(int *)table->data = unpriv_enable;
        }

        if (write)
                unpriv_ebpf_notify(unpriv_enable);

        return ret;
}
```

Read the first two lines as a single moment: the shared variable is read once, and the answer to "is it locked?" is frozen there. Then `proc_dointvec_minmax()` is pointed at the *local* copy, so the range check runs against the local and the real variable is never touched during parsing. The verdict is checked against the frozen flag, and the store is a plain assignment. Nothing between the first read and the last write is serialised, so the sequence is a textbook read-modify-write with the lock missing.

Nor does the filesystem layer do it for you. The procfs write path for a sysctl entry takes a short spinlock-protected reference to the table so that it cannot be unregistered while the write is in flight, checks the file mode, and calls the handler; it holds no lock across the handler call, and neither does the generic write path above it. Two `write()` calls against the same knob really do run the handler at the same time, possibly on two CPUs.

So the losing interleaving needs no exotic timing. Both writers start while the switch is at 2, so both compute "not locked":

```text
writer A                       writer B
  reads 2 -> locked = false
  parses "0"                     reads 2 -> locked = false
                                 parses "1"
                                 stores 1, returns success
  check: locked = false -> pass
  stores 0, returns success
```

Both writes succeeded. The second store in time is the one that survives, and it happens to be the one that was rejected a microsecond later by the same rule. A concurrency-sanitizer kernel reports exactly this pair of program counters racing on one address, with the observed value going from the "disabled" state back to "enabled". The report posted today measured the lost update on one of five concurrent boots while a serialised control run showed no bypass, which is the expected shape: the window is a handful of instructions, so a single hand-written pair of writes will rarely hit it, and concurrent boot is where it shows up.

## Why both writers have to hold the capability

The capability check is the first statement in the handler, before the read and before the parse. A writer without `CAP_SYS_ADMIN` returns `-EPERM` immediately and touches nothing, so it can neither lose the race nor cause it. That has two consequences worth holding on to.

The first is diagnostic: this failure cannot be blamed on an unprivileged process or on a container that tried to harden itself. Both writers in the losing pair are privileged.

The second is that the losing write is not an illegal write. Writing 0 or 1 is legal from 2 — that is the recoverable state. What makes the loser's store wrong is only that another store had already moved the switch into the state where writes other than 1 are refused. Nothing in the interface tells the loser, or you, that its accepted write was applied to a state that no longer existed.

## What a lost lock costs you

Nothing is logged as an error and nothing fails. The `bpf()` system call consults the variable each time, at map creation and at program creation, and refuses an unprivileged caller with `-EPERM` when it is non-zero. So the effect tracks whatever value is in memory right now, not the last write that returned success. When a store lands back at 0, unprivileged program and map creation is accepted again until somebody writes 1 once more — and the point of locking it is to close the speculative side-channel surface that unprivileged BPF exposes, which is exactly the kind of hardening you do not want to re-open silently at boot.

There is one log line involved, and it is easy to misread. After the store, the handler always calls the notification hook on a write, and on x86 that hook prints the warning about unprivileged eBPF being enabled with a particular Spectre v2 mitigation — but only when the value it is handed is 0. The call is guarded only by "this was a write", so it also runs for a write that the parser or the range check rejected, and it passes the local copy rather than the shared variable. In other words: the warning can appear without the switch changing, and the winning write of 1 prints nothing at all. It is a fingerprint of a write, not proof of a state.

## Verification path

1. **Read the value back; do not trust the return code.** After writing 1, open the file again and read it. On an idle machine that tells you the truth. Against a concurrent writer it is still not a proof, but it is the only check that reflects the knob, because a successful return value explicitly does not.
2. **Reproduce with many writers, from 2.** Start from the recoverable disabled state, run several privileged writers that alternate 0 and 1, and read the result; repeat. A sanitizer kernel makes the same race report itself with both program counters. If you want a single deterministic observation, serialize the writers and the failure disappears — that asymmetry is the diagnosis.
3. **Test the property you actually depend on, not the file.** The switch exists to make `bpf()` refuse unprivileged object creation. Drop the capabilities in a test process and assert that a program load and a map creation come back `-EPERM`. The in-tree selftest for this switch does precisely that, and it also shows the two facts an automated check has to accept: a load attempt returns `-EPERM` as the *pass* condition, and a switch that is already locked is a legitimate starting state, so writing to it and getting `-EPERM` is not a failure.
4. **Remember what locking does not remove.** Locking the switch stops new unprivileged creation; pinned maps and already-loaded programs stay reachable to an unprivileged process, which the same selftest verifies as its positive case. A check that asserts "unprivileged BPF can do nothing" will fail for the right reason.
5. **Check whether your writer can write at all.** In many containers `/proc/sys` is mounted read-only, and there the write fails in the filesystem layer, not in this handler, so no return code from a hardening script implies anything about the state.

## Limitation

This is about one handler and one interleaving. The report is a report: no patch for it appeared in the window, so nothing here describes a fixed kernel, and the shape of a fix is an open question — the neighbouring handler in the very same file is the existing in-tree answer to the same problem, a mutex around a read-modify-write into a local, and nothing posted says whether that pattern will be reused here or whether the value will simply be written under a lock. It also does not say the lock is wrong in principle: single-threaded, a 1 really is forever, and this is a lost update rather than a way to unlock a state anybody observed. And the switch is not the whole boundary for unprivileged BPF — capability checks and a narrowed BPF token decide most of what an unprivileged loader can do regardless of this value, so a knob reading 0 does not by itself mean your workload is unprivileged-permitted, and a knob reading 1 does not mean a token cannot still grant access.

## References

- [The bug report on the kernel BPF list](https://lore.kernel.org/bpf/6b3529f6.7c78b52d.2de4e7.10ec@mx.google.com/) — the interleaving, the concurrency-sanitizer finding, and the one-in-five concurrent-boot measurement.
- [The sysctl handler and the two bpf() checks](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/syscall.c) — `bpf_unpriv_handler()`, the read-then-decide-then-store order, the notification call, and the neighbouring handler that does use a mutex.
- [The sysctl documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/Documentation/admin-guide/sysctl/kernel.rst) — the three values, which one is irreversible, and the default driven by the build option.
- [The build option that sets the default](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/Kconfig) — `BPF_UNPRIV_DEFAULT_OFF`, default `y`, and its description of the three transitions.
- [The integer parsing helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/sysctl.c) — `proc_dointvec_minmax()` and the range check against the caller's buffer, which here is a local.
- [The procfs write path for a sysctl entry](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/fs/proc/proc_sysctl.c) — the table reference that keeps the table alive across a write, and the absence of a lock around the handler.
- [The generic write path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/fs/read_write.c) — `vfs_write()` and `new_sync_write()`, with no lock held across the file operation.
- [The notification hook's declaration](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/bpf.h) and [its x86 implementation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/kernel/cpu/bugs.c) — a weak hook, overridden to print the Spectre v2 warning only for state 0.
- [The selftest for this switch](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/testing/selftests/bpf/prog_tests/unpriv_bpf_disabled.c) — the `-EPERM` pass conditions, the accepted locked start, and the pinned objects that remain usable.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope. The two archive-backed chat workspaces — three allowlisted channels — were read through the approved read-only archive and were genuinely empty: zero messages in the previous 24 hours and zero in the bounded seven-day window, on all three channels, so they are reported as quiet rather than unread. The two chat workspaces with no archive (ten allowlisted channels) could not be read at all this run: the container's browser has no session for that client, and one workspace's public invitation page resolves to an expired-invite screen, so their activity is a coverage gap, not silence. The public subreddit was read as an ordinary public page and carried no new post inside the daily window — its newest item was five days old, and only three posts had appeared in the previous twelve days, all of them project announcements rather than questions. The kernel BPF mailing list was fully readable and supplied everything below: 157 messages stamped on the run date, 123 of them inside the daily window.

**A shared buffer that several owners can still write.** The clearest correctness item in the window is a three-patch fix for a class of helper functions that write into a packet in place. An earlier change had taught the verifier to make a program own its copy of a shared buffer before a fixed list of writers ran, keyed on those writers taking the buffer as their *first* argument. Three more writers write through a *later* argument: the two symmetric-cryptography calls put their output in the third argument and, for one chaining mode, the next initialisation vector in the fourth, and the cgroup extended-attribute read puts its value in the third. A traffic-control program that calls only those still mutates data that every other holder of the same buffer can see. The fix adds a second set of writers and treats a call that passes a packet-derived buffer as destination or vector like a direct write, with selftests that check the prologue appears in the translated program. The diagnostic in the report is the one to copy: attach a packet socket to the same interface and read what the program wrote — without the fix the raw socket sees the modified bytes, with it the bytes that were actually sent. The only reply the series drew inside the window was the author's answer to the automated reviewer, agreeing to fold a copied test block into a macro shared by all five cases, so no human review had landed on it by the close of the day.

**Verifier arithmetic, and a comment that no longer matches it.** A small core fix tightens how the verifier bounds a memory access taken through a pointer that can be moved backwards: the largest reachable offset is now computed from the signed maximum rather than the unsigned one, because a negative bound makes the unsigned reading too large. The cover letter is unusually honest about the cost — most selftests programs verify unchanged, two move in opposite directions by a few thousand instructions, and the reason given is that a pass that used to stop early now continues and collects precision in a different order. The one reply in the window is a comment-only note from the list's automated reviewer: the code is fine, because the two bounds coincide whenever the lower bound is non-negative and the condition that gives the range up is conservative, but two comments in the caller still describe the range in the old terms. That exchange is a fair picture of the day — the automated reviewer answered a large share of the patches posted, on subjects from a hash-function choice to a documentation update, and its replies are useful as a second pair of eyes and not as a review verdict. The lesson for a program author is the same either way: a verifier bound taken from a signed maximum makes "a pointer I moved backwards" a different question from "a pointer I moved forwards", and a verifier-cost tool that compares two revisions is what tells you which of your own programs the difference touches.

**Ring buffers you may read while the kernel overwrites them.** A third revision of a ring-buffer series arrived in the window: a record-at-a-time consumer interface in the loader library, a constructor and destructor pair so a ring can be tracked without the older batch-only setup, a wait call, support for the overwritable form of the ring, and a documentation patch for overwrite mode. The kernel side of the same effort orders record data after the producer position in overwrite mode so a reader cannot be shown a half-written record. For anyone consuming such a map the practical rule is unchanged and worth repeating: copy the record bytes first, then ask whether the record was invalidated while you read, and use the copy only if that check comes back clean. What stays unquantified is the cost of that second check on a busy ring, and this revision drew only automated review comments rather than a maintainer reply.

**Attach order and link-time relocation, both from the tooling.** Two loader and tool items appeared. The command-line tool gained the ability to insert one traffic-control extension program before or after a named program, plus a selftest and a first patch that rejects empty options and stray arguments — a reminder that argument parsing in that tool is user-visible behaviour, and that silently ignoring a typo is how an attach ends up not happening. Separately, a patch pair makes the loader library fix jump-table entries when it links objects, with a matching selftest and a companion change that skips that selftest when the kernel has no indirect-jump support. Both are the same underlying fact: linking rewrites offsets inside already-compiled programs, and any structure that stores a target address — not just a call instruction — has to be relocated too, so a program that loads standalone can still fail once it is linked.

**BPF as a build-time dependency of non-BPF code.** Three patches in the window exist only to compile a piece of kernel code when BPF is enabled: the branch-stack snapshot machinery, the extended-register sampling path, and a string-copy helper. They are small, but they change what a distribution kernel contains, and they are the practical version of today's main question: features are increasingly conditional on a BPF option, so a configuration change moves code in and out of the image rather than changing runtime behaviour. A related resent patch adds an architecture-specific path to the loader library's symbol resolution.

**Teardown races, twice, on the two layers you attach to.** A twenty-six-patch second revision of the function-probe layer — the machinery several hook types sit on — fixes registration, module teardown, locking and argument parsing, including one patch whose whole reason is that an exit handler still ran after its matching entry probe had been skipped, and one that honours the shared-kprobe flag in the exit path. A separate driver batch in the same window prevents a receive-side offload from using channels that have already been removed, which is the same shape seen from the network side: an offload holding a reference to a queue that teardown has freed. Both are worth knowing about because their symptom is not a BPF error: the function-probe races surface as module-removal failures, and the queue lifetime bug as a receive-path fault with no hint of an attach.

**Packets, headers, and the promises a redirect does not carry.** Several items agree on one theme. A traffic-control mirror action was fixed to add an Ethernet header for Ethernet devices, a bridge was made to drop frames that arrive without one, and an eleven-patch driver series is being corrected so that a buffer a program shortened is honoured on transmit, a zero-copy buffer is not released twice when a redirect fails, and a test grows fragments back after a run. A related applied change set the receive buffer length for AF-XDP rings. Read together they describe a boundary that bites anyone writing at more than one hook: a redirect passes a buffer, not the device's promises about framing or buffer length, so each step has to re-establish what it needs, and a program that assumes the ingress header survived is the bug. This is the same class as the checksum-state question covered earlier in the month, now with the header instead of the checksum field.

**Two backend fixes in the interpreter-versus-compiler class.** The window opened with a tail-call patch for one more 32-bit compiler — the same empty-slot budget covered the day before, this time on the backend that had not yet had its own fix. Two further items concern one architecture's compilers. A third revision adds signed byte, half-word and word loads to that just-in-time compiler, because the sign-extending load instruction was not implemented there at all, so a program using it silently ran interpreted; it arrived already carrying an acknowledgment and a tested-by tag, which is what a backend patch needs in order to move. The other item is a reply rather than a patch: a tester reported that an earlier change to the same architecture's 32-bit compiler, which stops it borrowing a register its own calling convention reserves, does fix the subtests it should, while eleven subtests of the same suite still fail for the reasons the first item addresses — a clean measurement of how much of one backend's gap is which bug. A stable-tree reply carried an already-merged compiler change into a maintenance branch. Together with the batch of backend corrections from the previous day, the practical rule is unchanged: differential testing against the interpreter under an emulator is what finds these, and a program that behaves correctly on your build machine's architecture proves nothing about the one you deploy to.

**What remains open at the close of the window.** The lost-lock report has no reply and no patch, so nothing says which fix shape the maintainers want. The packet-buffer ownership series is unreviewed. The verifier bound fix has only the automated reviewer's comment-nit, and whether its stale comments get updated in the same submission is unanswered. The tracing-permission pair across tail calls was resent as a second revision and still has no maintainer acknowledgment. The ring-buffer record interface is at its third revision with review comments still open, and the function-probe series is at its second revision with per-patch review replies but no applied tag. And both archive-backed chat workspaces reported an empty bounded seven-day window for the second run in a row, which is itself worth tracking: once that window stays empty across consecutive runs, the archive is no longer telling us what practitioners are asking.
