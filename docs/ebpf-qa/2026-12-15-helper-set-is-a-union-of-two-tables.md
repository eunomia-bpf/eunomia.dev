# Why can a stable point release silently remove a BPF helper from a program type, and what must you compare to see which types may call it?

**Short answer:** because the set of helpers a program type may call is computed at
load time from two switch statements — the type's own helper table and a shared base
table — and nothing in the user API freezes that set. A stable backport that deletes
"redundant" cases from one table is only redundant if the other table already serves
them on that branch. On 6.12.122 the pairing broke for exactly one helper: a cleanup
patch deleted the perf-event counter read from the tracing-family table, while the
change that had added it to the base table upstream was never backported to 6.12.y. The
report saw a uprobe program rejected on two architectures with `program of this type
cannot use helper`, and because no lookup in that tree serves the helper at all, the
same rejection is what every program type gives. The stable queue orders patches by each
patch's own dependency tags, not by what the resulting helper tables must look like, and
a pure cleanup can therefore subtract a helper.

## The mechanism

### 1. What the verifier actually asks

When the verifier reaches a call instruction it looks the helper id up through the
program type's own prototype lookup. If the id is not known to the kernel at all it
prints `invalid func` or `unknown func`; if the id is known but the lookup returns no
prototype, it prints the message from the report — `program of this type cannot use
helper` — and rejects the load. Those two failures mean different things, and only
the second one is about program types. The number after the name is the helper id,
which the UAPI id map in the user API header names for you; id 55 is the perf-event
counter read in both the 6.12 branch and current mainline, so the number in the
report is not a coincidence of version.

### 2. Two tables, and gates between their segments

For a tracing-family program (kprobe, uprobe, tracepoint, raw tracepoint, the
tracing flavor, and by extension LSM, struct_ops and extension programs, whose
lookups fall through to the same function) the lookup on the 6.12 branch runs in
this order:

1. the tracing table's own switch, which keeps only the cases specific to that
   family;
2. a call into the shared base lookup, and if it returns a prototype, that is the
   answer;
3. a final segment holding the one case that needs `CAP_SYS_ADMIN`.

The base lookup is itself segmented by capability: a first block is behind `CAP_BPF`,
a second behind `CAP_PERFMON`, and a program type that needs those privileges is
rejected earlier, at load time, by a program-type list in the load path. So
availability for one helper is the union of several switch statements in two files
plus the capability gates between their segments. That union is what a patch edits,
and it is not a documented per-type contract.

### 3. The cleanup and the missing half of its pairing

The commit that landed in 6.12.122 deleted thirty-five cases from the tracing table,
on the argument that they are redundant with the base lookup. The arithmetic holds
for thirty-four of them on that branch. One does not: the base lookup in 6.12.y has
no case for the perf-event counter read at all — the name does not appear anywhere in
that file. In 6.12.121 the tracing table still had the case, so the program loaded;
in 6.12.122 neither table has it, so no program type can call the helper. That last
conclusion needs one more check rather than an assumption: a program type is free to
serve a helper from its own lookup without going through the base one, so the socket
filter lookup and the core verifier lookup have to be grepped as well. Neither offers
this helper, which is why the report's failure across every type it tried is the
expected result and not a coincidence of the types chosen. The implementation and its
prototype object are still compiled into the kernel, but nothing in the tree references
the prototype any more, which is why the failure is quiet: nothing is broken, one entry
is simply absent.

Upstream the change happened in the other order. A March 2025 commit moved that
helper's prototype into the base lookup, exported through a weak getter because the
base file cannot see the tracing implementation. In the 6.12 backport the cleanup
carried a `Stable-dep-of:` tag for the later feature that needed it, so stable
backported the dependency; the pairing commit itself was never submitted to 6.12.y,
and it is not in the release's changelog. A dependency tag describes what one patch
needs, not what the union of helper tables has to look like, and that is the whole
gap.

### 4. Why mainline never had the hole

Reading the released tags makes the ordering visible. In 6.14 the base lookup has no
case for this helper and the tracing table still has both perf counter reads, so the
helper is reachable. In 6.15 the base case exists while the tracing table still lists both perf counter
reads, so the counter read is served twice. In 6.16 the tracing table no longer lists
either perf counter read and the base lookup serves both, which is where the cleanup
took effect. Current mainline matches 6.16: the tracing table has neither case, the
base lookup has both. On a single branch the pairing shipped before the cleanup, so
the union was never empty. A stable branch reaches the same final text by a different
route, and only one of the two commits arrives.

### 5. It is not a capability problem

Because the base lookup's second segment sits behind `CAP_PERFMON`, the natural guess
is a missing privilege. It is not. The program types in the report are on the list
the load path requires `CAP_PERFMON` for, so a program that lacks it never reaches
the verifier; a program that has it reaches the lookup and still finds no case.
Granting more privilege cannot help, and the message names the helper rather than
`EPERM` for exactly that reason.

## Verification and debugging path

1. **Read which of the two failures you have.** `unknown func` or `invalid func`
   means the kernel does not know that id. `program of this type cannot use helper`
   means it does, and the type's lookup returned nothing. Then grep the helper id in
   the UAPI header of that exact source tree to name it.
2. **Test whether any type can reach it.** Probe-load the two-instruction program
   that emits the call and exits, once per program type, and read the verifier log.
   If every type is rejected, suspect a missing base-lookup case rather than a
   per-type policy: on 6.12.122 no type can call this helper, not one family.
3. **Let a tool do the probing.** This is precisely what the libbpf helper probe and
   the bpftool feature probe do, and both treat that message as "not available". Two
   limits matter: the libbpf probe refuses the tracing, extension, LSM and struct_ops
   program types outright, because they need an attach target, so a kprobe program is
   the practical stand-in for the whole tracing family; and both probes answer under
   the privileges of the running user, so an unprivileged run can report a helper
   missing that root gets.
4. **Diff the two tables in your own tree.** Grep the helper name in the tracing
   lookup and in the base lookup of the source you are building. Neither present
   means unavailable, whatever the configuration or the capabilities.
5. **For a distribution or stable kernel, read the changelog both ways.** Look for
   the cleanup commit and for the commit that would pair with it. Here the report
   asked for that backport and the stable maintainer replied that it is queued for
   6.12, so the affected window is this released build and the ones after it will
   carry the pairing.
6. **Do not pin a series.** "Any 6.12.x" is wrong in both directions: the helper
   works on 6.12.121, is gone in 6.12.122, and at the time of writing no later 6.12.y
   build exists. Pin the exact build, or probe at program start and choose a path.

## Limitations

- Per-type helper availability is not a stable ABI. The helper ids and their argument
  contracts are fixed; which types may call which helper moves with releases, in both
  directions. The feature-probe machinery exists because of this.
- A probe answer is contextual. It reflects the user's capabilities, any BPF token in
  use, and the loaded configuration (`CONFIG_` options gate several cases in both
  tables). Record the environment with the result.
- The workaround on an affected build is not free. The older perf-event read helper
  stayed in the tracing table and works, but its documented interface shares one
  return value between error and counter, and the counter-read variant exists precisely
  to separate them; the other option is to read the event from user space instead.
- The cleanup itself is correct and desirable: duplicating base cases in a family
  table is how the two drift apart. The lesson is about backport pairing, not about
  the patch.
- This concerns a helper the base table serves. Kernel functions reached through BTF
  have their own availability rules, and a kfunc can disappear from the kernel's BTF
  without its C prototype changing, which is a different failure with a different
  check.

## References

- [The regression report and its reply](https://lore.kernel.org/bpf/CAJ-ks9k6jhiK4f=EvuMV1y=2mOFE3T=P-j-kqSaQSr=veLchhw@mail.gmail.com/T/) — the failing load log with the helper id, the two commits named, the request for a backport, and the stable maintainer's reply that it is queued.
- [The cleanup in the 6.12 branch](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/commit/?id=182d92b1cad2a45cc1957b4d94cf027b260de251) — the deleted tracing cases, the reasoning about redundancy with the base lookup, and the dependency tag that pulled it into 6.12.y.
- [The same change upstream](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=6aca583f90b0eb159cfd79c1b7f28d7c0108aed6) — the mainline commit the stable patch came from.
- [The pairing change upstream](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=ae0a457f5d33c336f3c4259a258f8b537531a04b) — the base-lookup case, the weak getter, and why the helper was moved there.
- [The tracing helper table in 6.12.122](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/trace/bpf_trace.c?h=v6.12.122) — what is left after the cleanup, and the unreferenced prototype object.
- [The same table one build earlier](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/trace/bpf_trace.c?h=v6.12.121) — the case that made the program load.
- [The base helper lookup in 6.12.122](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/helpers.c?h=v6.12.122) — the segmented blocks, their capability gates, and the absence of the paired case.
- [The load-path privilege rule in 6.12.122](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/syscall.c?h=v6.12.122) — the program-type list that requires the profiling capability before the verifier runs.
- [The verifier messages in 6.12.122](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/verifier.c?h=v6.12.122) — where the two distinct rejections are printed.
- [The helper id map in 6.12.122](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/include/uapi/linux/bpf.h?h=v6.12.122) — the numbered helper list that names id 55, and the documented interface of both perf counter helpers.
- [The release changelog](https://cdn.kernel.org/pub/linux/kernel/v6.x/ChangeLog-6.12.122) — the commit as it shipped, with its dependency tag, and the absence of the pairing commit.
- The libbpf helper probe: [tools/lib/bpf/libbpf_probes.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/lib/bpf/libbpf_probes.c) — the probe-load, the message it treats as unavailable, and the program types it refuses.
- The bpftool feature probe: [tools/bpf/bpftool/feature.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/bpf/bpftool/feature.c) — the same probe per program type, the compile-time guard it can emit, and its privileges caveat.
- The mainline base helper lookup: [kernel/bpf/helpers.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/helpers.c), and the mainline tracing table: [kernel/trace/bpf_trace.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/trace/bpf_trace.c) — the paired state that released kernels from 6.15 onward share.

## Community discussion today

Coverage: the two archive-opted Slack workspaces (three allowlisted channels) were
read through the approved read-only archive. Its 24-hour window held no messages at
all; its bounded seven-day window held forty-nine messages, every one of them in a
single one of the two opted-in workspaces — a real change from the handful of messages
the previous pages reported, so this week the archive side did carry substance. That is
a fact about the window, not a change in those communities' activity. The two
allowlisted Discord workspaces (ten channels) remain inaccessible: the visible web
client lands on its sign-in page and this host holds no session, so their activity is
a coverage gap, not silence. The public subreddit was read in the
visible browser and is quiet on questions — its newest item is a same-day project
post, and the one open technical thread is two days old with no replies (covered
below). The public mailing-list archive supplied this page's question and most of the
themes below: fifty-eight thread roots carried traffic in the daily window, and their
own message counters sum to just over three hundred messages, nearly all of it patch
review.

**This page's subject, resolved within the day.** The regression report quoted above
drew the reply practitioners want from a stable maintainer: the missing pairing commit
is queued for 6.12. The exchange is short, but the shape is worth keeping: a report
that names both commits — the one that subtracted and the one that should have been
there — lets the maintainer act in one step, and it carried the standard regression
tag naming the release range in which it was introduced. The open boundary moves from
"why does this fail" to "which point release carries the fix", which is what a loader
that must start on an arbitrary fleet actually needs.

**Feature detection can be undone by the privileges of the loader, not the kernel.**
The day's most directly usable series for anyone running BPF inside a container or a
restricted sandbox is a four-patch fix for feature probing under a narrow BPF token.
The reported symptom is concrete and silent: the loader probes a kernel feature by
loading a probe program of some fixed program type, and if the token does not allow
that program type or attach type, the kernel rejects the probe, the loader records the
feature as missing, and the kernel really does have it. Two consequences in the
submission: with a token that allows only the socket-buffer program type, the
egress attach-type probe fails, so the loader treats egress programs as ingress and
the verifier then rejects every program that returns the two egress verdicts; and if
unprivileged BPF is disabled, the global and per-CPU data probes fail as well, so the
loader stops creating the data sections and every program that uses them fails to
load. The proposed direction is to stop probing for features older than BPF tokens and
to consult the kernel's own feature enumeration when a probe fails with a permission
error, plus tests. The practical rule for anyone deploying today: when a program that
works as root fails in a sandbox, compare the probe failures against the token's
allowed program and attach types before concluding the kernel lacks the feature — and
expect a probe error of `EPERM` to be the tell.
[The series](https://lore.kernel.org/bpf/20261215-token_narrow-v1-0-be792d64622b@meta.com/T/)

**Breakpoints a child process inherits but never uses.** A three-patch fix reported a
cost that is easy to mistake for a slow hook: a multi-uprobe link attached to a
process installs breakpoints that the process's forked children inherit, and although
the BPF program never runs in the child, every call to the probed function still
traps. The measured difference is a factor of about four hundred — seventy-five
milliseconds against 188 microseconds for one hundred thousand calls in a child on an
arm64 virtual machine. The same series fixes a second, quieter problem: once a
thread-group leader exits, the pid filter stops accepting the target's own address
space, so the target gets no new breakpoints at all. Both changes need each other,
because removing inherited breakpoints is only safe when the filter still accepts the
parent. What remains open is stated plainly by the author: links carrying only return
probes still trap in children, because they have no entry handler from which to
signal removal, and adding one would turn them into session-uprobe links. For a
loader, the diagnostic is to compare trap counts, not program runtime counts: a child
with many traps and no program invocations is this bug.
[The series](https://lore.kernel.org/bpf/20261215215837.43356-1-od.bjerke@gmail.com/T/)

**A build-id offset that truncates only on 32-bit kernels.** A one-line fix today
reported wrong symbolization rather than a crash: the offset of a stack frame within
its file, computed for the build-id form of a stack trace, shifts a page-offset field
before widening it, so on a 32-bit kernel the shift is done in 32 bits and any mapping
whose file offset is at or above 4 GiB loses its high bits. The report gives the
before-and-after values for the same frame — a wrong small offset, then the correct
one — reproduced with a user-stack trace map that records build-id and offset while a
child runs code mapped that far into a file. The general lesson for anyone whose
symbolizer consumes stack traces from mixed fleets: the failure is silent and only
affects 32-bit builds, so a test suite running on amd64 or arm64 cannot see it, and a
large mmap'd data or text segment is enough to reach the range.
[The patch](https://lore.kernel.org/bpf/20261215221700.111-1-ndokutovich@gmail.com/T/)

**The same teardown, still being shaped.** The thread this week's previous page
described continued today with the exchange that usually precedes a merge. The
reporter accepted a maintainer's smaller alternative, noting its concrete advantage:
no extra field in the ring's context, and rings that had already detached their BPF
operations skip the control mutex entirely. The bug itself is a lock-lifetime race —
an unregister path can still be inside the unlock of the ring's mutex when the ring's
teardown frees the ring, which is only reachable on kernels without full preemption —
and the disagreement was over shape, not cause. Uncertainty now is limited to which
version is committed and whether a selftest accompanies it; on affected kernels the
symptom stays a crash during ring close rather than a lost registration, so a loader
that survived the earlier silent case is the one most likely to hit this.
[The thread](https://lore.kernel.org/bpf/f7dd9113-b500-43ea-8543-0804d4f8bb81@kernel.dk/T/)

**A second example of backport asymmetry, this time a security fix.** A report today
noted that one long-term branch still lacks the follow-up to a verifier backtracking
fix that other branches received, and names the release numbers in which the follow-up
did land; the reason is mechanical — that branch has no separate backtracking file, no
subprog-enter marker, and no per-frame backtracking masks, so the patch simply does not
apply. The stable maintainer's answer is the useful part: correct, so send the
adaptation. For an operator tracking a security fix this is the practical rule: a
published fix and an assigned identifier say nothing about a specific branch, and a
missing backport because of file-level rework is not a rare exception. Read the
branch's own changelog for the commit subject, and if it is absent, expect to file or
carry the adaptation.
[The thread](https://lore.kernel.org/bpf/2026121549-eclair-swear-0013@gregkh/T/)

**Attaching is easy; auditing is not.** A four-patch series today closes a visibility
gap that grows as more subsystems gain per-cgroup structure: attached per-cgroup
operations can be installed and shown in general listings, but there is no way to see
from the command line which control groups a given one is attached to, nor to list a
group's attached operations. The series adds both views, and to do it lets the query
syscall return all operations attached to a group when no type identifier is given,
with a selftest for that case. The author notes the first user is one transport-related
case and more are expected from other subsystems, and that nothing in the design is
specific to it. The audit habit to take from this: when a subsystem gains a second
policy surface, check that the tooling enumerates it, because an installed policy that
no listing shows is invisible during an incident.
[The series](https://lore.kernel.org/bpf/20261215101923.12874-1-jiayuan.chen@linux.dev/T/)

**A practitioner question on the public forum that stayed open.** The one unanswered
technical thread on the monitored subreddit is a per-group signaling policy built on
six Linux-security-module hooks — the ptrace and task signal and scheduler hooks —
whose author found that a file's I/O signals escape it: pointing them at another task
with the file-ownership call delivers through the I/O signal hook rather than the task
signal hook, so that rule is never consulted for it. Two questions were asked: whether
anyone has attached to the I/O signal or owner-setting hooks and what is surprising
about the context, and whether a simpler way to stop cross-group I/O signals exists.
Both have decisive answers from current source, which is why the thread is worth
reading even unanswered. The I/O signal hook takes the *target* task as its first
argument, not the current one, and it is documented as sometimes running from
interrupt context; the permission check around it holds a read lock and the
reference-reclaim lock, so a sleepable program is out. For a group-attached program the
kernel picks the policy from the current task's group, and the chooser only recognizes
a socket as the first argument, so this hook lands on the current-task path: the
program that runs is the one attached where the I/O happened to be noticed, not on the
receiver and not on whoever set the owner. To decide on the receiver the program has to
read the target task from its own argument, and to know which file it concerns the
kernel documents the back-pointer from the ownership structure to the file, which was
added for exactly this kind of security use. The owner-setting hook returns void:
attaching to it works and it is the natural place to save that record, but its return
value is ignored, so it can note a fact and cannot veto one. Two further details from
that post match the source and are worth repeating to anyone writing this policy: a
device identifier has two packed forms, the one user space hands out and the one the
kernel stores with the inode's superblock, so a lookup that mixes them misses every
time, and a miss against a deny list simply looks like a policy that does nothing; and
an explicit null test written on a security hook's pointer argument can disappear from
the verified instruction stream, because the verifier takes that argument to be always
valid. Whether the
maintainers would prefer the global flavor attached to these hooks or a per-group
approach with recorded ownership is the open question the thread does not settle.
[The thread](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/)

**Small cleanups that change what a loader can copy.** Two housekeeping items landed
today and both affect anyone who lifts example code. The perf-related example programs
under the samples directory were dropped after their coverage was ported to the
in-tree selftest framework, as the first step of a stated plan to retire that whole
directory in favor of the framework — so a snippet found in an old post may reference a
program that no longer builds. And a proposal to let uprobes read
a user-space floating-point register reached its third revision the same day, now
described as a sleepable kernel function that copies the same register set a debugger
reads, with the register layout spelled out for the common 64-bit architecture and an
explicit note that on two architectures the existing getters do not save the live
floating-point state first, so values there can be stale; asynchronous callbacks get a
permission error, because the copy must run in the probed task. This continues the
subject of a previous page, and the revision itself states where the answer stops: a
program that needs the copy from an asynchronous context has to arrange it inside a
sleepable uprobe program, and two architectures need care until their register getters
save the live state.
[The applied cleanup](https://lore.kernel.org/bpf/179735280690.535670.1368456377962687275.git-patchwork-notify@kernel.org/T/),
[the third revision](https://lore.kernel.org/bpf/20261215160747.3000160-1-deparker@redhat.com/T/)

**What the private archive carried, and what it did not.** The seven-day window's
substance was one release-blocker discussion in an instrumentation project. A
downstream collector release was blocked by a dependency change: the project had
switched glob-matching libraries, and because a Go module resolves a module path to a
single version, a consumer that upgraded and still used the older library's interface
failed to compile with an undefined type — a case the reporter demonstrated by building
the same consumer against the released version and against the candidate. The first
fix attempt restored a legacy type alias, was rejected in review as the wrong shape,
and a superseding change kept the new library and redefined only the one exposed
interface, since Go's structural typing lets any type matching the interface keep
compiling. Because the release train needed a patch rather than the planned next minor
version, the team cut a backport on the previous release branch and then found the
release process needed a tag for that subdirectory that the earlier release had never
carried. Two practical points follow for anyone vendoring an eBPF instrumentation
library: a dependency swap inside a library is an interface change for consumers of a
Go module, and a subdirectory release line needs its tag names decided before the
first release. The discussion also reopened whether an instrumentation library should
be embedded as a library at all, since the packaging problems that motivated the
thread were solved by running it as a subprocess elsewhere; the maintainers noted a
long-standing preference in the collector project against components that spawn
subprocesses and would take the question to that project rather than decide it here,
which leaves it genuinely open.
[The blocking issue](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/issues/4540),
[the superseding change](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/pull/4548),
[the accepted fix](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/pull/4541)
The window's other archive-visible item is the continuing attempt to give reasoning-token
usage one meaning across model providers in the generative-AI attribute conventions; the conformance work has been taken as far as
one contributor can and now waits on a maintainer pick-up, so no technical boundary
changed this week.

**Sources for this section.**

- [The regression thread](https://lore.kernel.org/bpf/CAJ-ks9k6jhiK4f=EvuMV1y=2mOFE3T=P-j-kqSaQSr=veLchhw@mail.gmail.com/T/)
- [The narrow-token feature-detection series](https://lore.kernel.org/bpf/20261215-token_narrow-v1-0-be792d64622b@meta.com/T/)
- [The inherited-breakpoint series](https://lore.kernel.org/bpf/20261215215837.43356-1-od.bjerke@gmail.com/T/)
- [The offset-truncation patch](https://lore.kernel.org/bpf/20261215221700.111-1-ndokutovich@gmail.com/T/)
- [The teardown thread](https://lore.kernel.org/bpf/f7dd9113-b500-43ea-8543-0804d4f8bb81@kernel.dk/T/)
- [The missing-backport thread](https://lore.kernel.org/bpf/2026121549-eclair-swear-0013@gregkh/T/)
- [The visibility series](https://lore.kernel.org/bpf/20261215101923.12874-1-jiayuan.chen@linux.dev/T/)
- [The unanswered forum question](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/)
- [The I/O signal hook and its permission check](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/lsm_hook_defs.h), [the ownership call and delivery path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/fs/fcntl.c), [the hook documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/security/security.c)
- [The group-attach shim chooser](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lsm.c) and [the current-task shim](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/cgroup.c)
- [The samples cleanup notice](https://lore.kernel.org/bpf/179735280690.535670.1368456377962687275.git-patchwork-notify@kernel.org/T/) and [the floating-point uprobe revision](https://lore.kernel.org/bpf/20261215160747.3000160-1-deparker@redhat.com/T/)
