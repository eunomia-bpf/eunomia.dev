# Why does the BPF verifier accept a tracepoint read before the start of its own context, and which comparison lets it through?

**Short answer:** one comparison. The tracepoint program type decides whether a
direct context access is legal in a single callback, and that callback's lower
bound is written as an unsigned comparison: the offset is compared against the
size of a pointer, and a size is unsigned, so a negative offset — say `-8` — is
converted to four billion something and sails past the check. The access then
survives because of a second, unrelated check: for an 8-byte load, an offset of
`-8` is a multiple of the access size, so the alignment rule agrees with it.
Shrink the load to 4 bytes — which is exactly what a compiler is entitled to do
when the program returns the value as a narrower integer — and the verifier
accepts the read as well. A patch series posted to the BPF mailing list today
changes that one bound to a signed comparison and adds both cases as verifier
tests. The access it lets through reads the memory next to the trace record, and
the report behind it read a kernel text address out of it.

Whether you fall into it is not entirely your choice either. There is a second
check for the same mistake, and it does test the sign — but it inspects the
context *register*, and it never sees an offset that the compiler folded into the
load instruction, which is what the ordinary way of writing this program compiles
to.

## The mechanism

### 1. One callback, and the bound inside it

For a tracepoint program every direct access to the context pointer goes through
one function. Its whole body, as it stands in the current kernel:

```c
static bool tp_prog_is_valid_access(int off, int size, enum bpf_access_type type,
                                   const struct bpf_prog *prog,
                                   struct bpf_insn_access_aux *info)
{
        if (off < sizeof(void *) || off >= PERF_MAX_TRACE_SIZE)
                return false;
        if (type != BPF_READ)
                return false;
        if (off % size != 0)
                return false;

        BUILD_BUG_ON(PERF_MAX_TRACE_SIZE % sizeof(__u64));
        return true;
}
```

Three conditions, and the first is the interesting one. `off` is an `int`;
`sizeof(void *)` is `size_t`, so the comparison happens in the unsigned type and
the negative offset is converted first. Measured on a 64-bit build, with
`off = -8`:

| expression | value |
| --- | --- |
| `off < sizeof(void *)` | false — `-8` becomes 4294967288 |
| `off < (int)sizeof(void *)` | true |
| `off % 8 == 0` | true |
| `off % 4 == 0` | true |

So the lower bound never rejects anything negative, and the upper bound does not
either: the same conversion makes `-612` a huge unsigned value, which is not
below 8192, so it passes. What stops a negative offset today is only the third
condition, and it stops only some of them. Lining up the four combinations that
matter:

| context offset | 8-byte load | 4-byte load |
| --- | --- | --- |
| `-8` | accepted | accepted |
| `-16` | accepted | accepted |
| `-612` | rejected: misaligned | **accepted** |
| `-4` | rejected: misaligned | **accepted** |

`-612` is the offset in the existing selftest, which expects a rejection. With an
8-byte load it is rejected — by the alignment rule, not by the bound. A 4-byte
load at the same offset is accepted. That is why the same source file can produce
a passing and a failing program depending on which compiler built it: one
compiler loads 8 bytes for a value the program returns as an `int`, another folds
the sign extension into the load and emits a 4-byte access. Both are correct code
for the source, and only one of them trips the accidental backstop.

### 2. Why the bug hides behind a compiler decision

There is a second, correct check for the same mistake, and it is why this went
unnoticed for a decade. Before the callback is consulted, the verifier inspects
the context *register*, and that check does test the sign:

```c
if (reg_smin(reg) < 0) {
        verbose(env, "negative offset %s ptr %s off=%lld disallowed\n", ...);
        return -EACCES;
}
```

So a program that moves the pointer and then loads at zero is rejected — with a
different message, from a different function, and by code that is not this
program type's own. The callback is only reached when the negative offset never
becomes the register's offset at all: when the load instruction itself carries
it.

Which of the two forms a program gets is usually not the author's choice. The C
source `p = ctx - 612; return *(u64 *)p;` compiles today to a single load with
the constant folded into its immediate offset, so the register never holds a
negative offset and only the callback is asked:

| compiler | emitted instruction | verdict today |
| --- | --- | --- |
| one compiler | 8-byte load at offset -612 | rejected, by the alignment rule |
| another, with a pending change folded in | 4-byte sign-extending load at the same offset | **accepted** |

Both are correct code for the source. The existing selftest that expects the
rejection therefore passes on one build and fails on the other, which is how the
difference was found, and it is also why the new tests in the fix are written in
naked assembly: they have to pin the instruction, not the C.

Compare the neighbouring types, which both write the bound correctly:

- the raw tracepoint type shares one helper whose first line is
  `off < 0 || off >= sizeof(__u64) * MAX_BPF_FUNC_ARGS`, a signed zero test
  before the size bound;
- the perf-event context callback starts with `off < 0 ||` before comparing
  against the size of its context structure.

The tracepoint callback is the odd one out, and it has been this way since the
commit that registered the program type in 2015, which is the commit the fix
tags.

### 3. What such a read actually touches

The context of a tracepoint program is a perf trace record, not a structure the
program may index from byte zero. Offsets 0 through 7 of it hold a pointer to the
saved registers that the run path stores just before calling the program, which
is why the callback starts at one pointer size and not at zero: the program is
not allowed to see that hidden word. Above the start, the record is a small
header plus the tracepoint's own fields — for a syscall tracepoint, an event
header, the syscall number, and six argument words.

The record is allocated from a per-CPU buffer of 8192 bytes per recursion
context, and the allocation returns the start of that buffer. It does not clear
it: the only thing zeroed is a padding word at the end of the requested size. So
the 8 bytes immediately below the context are whatever sits below the record in
that per-CPU buffer, and the bytes above the tracepoint's real fields are
whatever older, longer records left there.

That upper half has a safety net, and it is worth naming because it is exactly
what the lower half lacks. The verifier records, per program, the furthest byte
of context any access reaches. When a tracepoint program is attached to a perf
event for a specific tracepoint, that recorded maximum is compared against the
real record size for that tracepoint, and an over-large maximum rejects the
attach. So a read at offset 1000 in a 24-byte record loads fine and then cannot
be attached. A negative read has no equivalent: the recorded maximum is an upper
bound, and an access at `-8` with size 8 records a maximum of zero, which is
below any record size. For the accepted 4-byte read at `-612` the recorded
maximum is computed in the same unsigned arithmetic and comes out as a huge
number, so that program loads and then cannot attach to anything at all — a load
that succeeds and an attach that always fails, from the same one-line cause.

The report that started this attached a program with a load at `-8` to a syscall
tracepoint and stored the word into a map. It held an address that resolved, via
the running kernel's symbol table, to a text address inside the function that
calls BPF from a tracepoint. Nothing crashed, because the memory is mapped; the
point is narrower than that. The verifier is the component that decides which
bytes a program may touch through its context pointer, and here it approved a
byte range outside the context the program was given.

### 4. Why the capability story does not make this harmless

A tracepoint program cannot be loaded by an ordinary user today: the program type
is in the group that requires the performance-monitoring capability on top of the
BPF capability. A holder of that capability can also read arbitrary kernel memory
through the probe-read helper, so as a confidentiality question this is not a new
leak.

Two things keep it real anyway. First, the two paths are gated differently. The
helper that reads kernel memory is refused when the kernel is locked down, while
a direct context load is verified and executed without consulting that check, so
on a locked-down kernel the unchecked direct read is the path that keeps working.
Second, the verifier's job is not to describe what the process is allowed to know;
it is to describe what the program is allowed to touch. A type whose callback
accepts an offset outside the object it documents is a hole in that description —
and the same unsigned-comparison shape is the reason this class of bug keeps
recurring in verifier code, which is also why the fix is a cast plus two tests
rather than a rework.

## Verification and debugging path

1. **Tell the two shapes apart.** Write a tracepoint program that dereferences the
   context at a negative offset held in the load instruction, and a second one
   that adds the negative constant to the pointer and then loads at zero. Today
   they get different verdicts, and the messages differ: the pointer form is
   rejected by the generic negative-offset rule, the instruction form is accepted.
   On a kernel with the fix both are rejected by the same context-access message,
   which names the offset and the access size — the clearest sign that you are
   looking at the patched behaviour.
2. **Do not trust one compiler's verdict.** The same C source can produce an
   8-byte and a 4-byte access. Read the generated instructions for the load — the
   width is what decides whether you hit the alignment backstop — and, for a
   program that seems to verify for no reason, check whether the value it loads is
   returned or stored as a narrower integer.
3. **Read the verifier log, not just the return code.** A rejected context access
   prints the exact offset and size it rejected. A load that succeeds with a
   negative context offset and then fails to attach, with a permission error and
   no useful message, is this same bug seen from the attach side: the recorded
   maximum context offset is garbage, and the attach check compares against it.
4. **Confirm what the read returns.** Store the loaded word into an array map,
   trigger the tracepoint, read the map from user space, and resolve the word
   against the kernel symbol table. A text address or a heap address next to the
   record is proof that you are outside it. This works without any patch and is
   the shortest path from suspicion to fact.
5. **Check whether your kernel has the fix.** Grep the callback in the tracing
   source for a cast on the lower bound. The fix is one character of intent — the
   bound compared as a signed integer — and the two selftests that accompany it
   are an 8-byte load at `-8` and a 4-byte load at `-612`, both written as naked
   assembly so the compiler cannot widen or narrow them.
6. **Write the form you mean.** Since the compiler decides whether a negative
   constant lands in the register or in the instruction, a program whose verdict
   matters should pin the instruction — a naked-assembly program does that, which
   is what the new selftests do. In ordinary code, keep context offsets positive
   and derived from the record's real fields, and reach anything outside the
   record with the probe-read helper, which is at least subject to the lockdown
   check.

## Limitations

- The fix discussed here is a proposal posted today. The bound has behaved this
  way since the program type existed in 2015, so every shipped kernel has it, and
  nothing in this answer changes once the patch merges except the verdict on the
  two new tests.
- Only some negative offsets were ever rejected by this callback, and the ones that
  were rejected depended on the access width, not on the bound. Do not infer from a
  rejection that the check was correct: the same source can be rejected for being
  misaligned by one compiler and accepted by another.
- The upper side of the same context is guarded by a different mechanism, at
  attach time and per target tracepoint. A read inside the range but past the
  record is a separate question with a separate answer, and the two failures look
  nothing alike.
- This is a story about the tracepoint program type's context callback. Raw
  tracepoints, perf-event contexts, and the types whose callbacks rewrite accesses
  on the way in are not affected by this comparison.
- This is not an unprivileged information leak: the program type cannot be loaded
  without the performance-monitoring capability. What is broken is the verifier's
  account of the program's reachable bytes, not a boundary between users.

## References

- [The thread on the BPF list](https://lore.kernel.org/bpf/20261218190737.622110-1-vineet.gupta@linux.dev/T/) — the two-patch series posted today: the compiler-dependent symptom, the one-line fix, the new verifier tests, and the report it credits.
- [The bound fix](https://lore.kernel.org/bpf/20261218190737.622110-2-vineet.gupta@linux.dev/) and [the new tests](https://lore.kernel.org/bpf/20261218190737.622110-3-vineet.gupta@linux.dev/) — the change itself with its `Fixes:` tag, and the two naked-assembly programs that pin both widths.
- [The original report](https://lore.kernel.org/bpf/CAPUfTJPd27eD4=CjG9-1oCnVCYrUXiRrrcpPFz2K86W1e+Ytmw@mail.gmail.com/) — the 8-byte read at `-8`, the value it observed, the resolution against the kernel symbol table, and the same proposed condition.
- [The tracing source file](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/trace/bpf_trace.c) — the tracepoint callback quoted above, the raw-tracepoint and perf-event callbacks for contrast, and the place where the register pointer is stored into the record before the program runs.
- [The verifier](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) — the context-access path, the signed negative-offset test on the pointer, the rule that lets constant offsets through for types that do not rewrite accesses, the alignment check, and the record of the furthest context byte touched.
- [The perf core](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/events/core.c) — the record handoff into BPF and the attach-time comparison of the recorded maximum against the target's real record size.
- [The trace record allocation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/trace/trace_event_perf.c) — the per-CPU buffer, its size, and the padding word that is the only thing cleared.
- [The record size bound](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/trace_events.h) — the 8192-byte limit the callback's upper bound refers to, and the accessor that reports a tracepoint's real offsets.
- [The generic context-access helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/bpf.h) — the signed bound the raw tracepoint type uses, and the capability predicates that decide which helpers a program may call.
- [The program load path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/syscall.c) — the capability requirement that applies to this program type, and the syscall-type callback that shows the signed comparison written correctly.
- [The commit that introduced the check](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=9fd82b610ba3351f05a59c3e9117cfefe82f7751) — the 2015 registration of the program type, which the fix names as the source.
- [The compiler bug behind the differing verdicts](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=124419) — the change that makes a narrower load the emitted code, and so turns a passing test into a failing one.
- [The capability documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/capability.h) — what the performance-monitoring capability grants to BPF, including the kernel-memory read that the direct path bypasses.

## Community discussion today

**Coverage.** Two archive-opted chat workspaces (three allowlisted channels) were
read through the approved read-only archive. Its 24-hour window held **zero**
messages and its bounded seven-day window also held **zero**, so the archive
contributed nothing today and says so. The two allowlisted chat workspaces with no
archive (ten channels) stayed **inaccessible**: their web client redirects to a
sign-in page and this host holds no session, re-confirmed in the visible browser
during this run rather than assumed. Two public sources were reviewed in full: the
kernel BPF mailing list, whose front page carried 30 active threads, and one public
practitioner forum, whose newest listing today was a project showcase while a
carried technical question from earlier in the week still had no reply. Today's
question came from the mailing-list review.

**Context validity, from two directions.** The thread behind this page argued that
a verified context access can land outside the object it belongs to. A second
thread, at its second version, argued the mirror image: several security-hook
arguments can legitimately be NULL, and unless the type information marks them as
nullable the verifier tells a program that its pointer is always valid, so the
program's own NULL test is removed as dead code and the first real call dereferences
nothing. The reviewer's remaining ask on that second thread was documentation rather
than code — the commit message should say where the NULL comes from, and should note
that once the annotation lands, an unchecked dereference of those arguments is
rejected at load time. That is a real compatibility edge for anyone whose programs
already read those arguments unguarded. The practitioner forum carried the same
boundary from the other side this week: a policy program's guard on a security-hook
pointer argument was silently optimized away, and only a privileged test run showed
it. Read together, the two threads are the same lesson — the verifier's notion of
"this pointer is fine" is a property of the type description, and it can be wrong in
either direction. Reference: [the annotation thread](https://lore.kernel.org/bpf/28d68d8a522f3f05e71bcaeee050832dfbdbd4917acf2e3f767dc0138587f2bb@mail.kernel.org/T/).

**Uprobes: fork cost, and a probe left in an unrecognized state.** A second-version
series of four patches returns to a scheduling-adjacent complaint: attaching or
detaching a uprobe can make an unrelated `fork()` wait on the address-space lock,
so a process that is only cloning itself pays for someone else's instrumentation.
Two x86 fixes were split out of that series today because they do not depend on the
rest: one handles a probe whose optimized form could not be written back, which left
it in a state no path recognized, and the other removes two kernel warnings that an
ordinary user could trigger. The live review questions are about where the patches
land rather than what they do — which tree, which merge window, and whether the
fixes should be backported, which the author now agrees they should. Reference:
[the fork series](https://lore.kernel.org/bpf/8a28bfcb-8404-459b-8ccb-c145b13b754c@linux.dev/T/)
and [the split-out x86 fixes](https://lore.kernel.org/bpf/20261218211831.137350-1-jp.kobryn@linux.dev/T/).

**Zero-copy packet paths keep finding boundary mistakes.** Four threads today were
zero-copy correctness, all in the same family: a buffer that is handed to the
network card and to the stack, with lifetime rules neither owner fully owns. A
nine-patch third version fixes leaks and transmit cleanup when a packet is
reflected back through a zero-copy transmit path, touching four drivers plus the
AF_XDP rings, and a second version of the same series also appeared the same day —
the review is at the level of which driver frees the frame copy on which error
path. A single-patch fix adds room for the shared-info area when an skb is built
from a zero-copy buffer, and the automated review on it raised the next boundary:
the fragment copy can write past the tail of the destination. A driver fix stops
asking the kernel for the backing page of user-mode memory region storage, where
that query was never meaningful. A separate driver fix unmaps the fragments of a
redirected frame that were never unmapped at all. The pattern for anyone running
XDP in production: the failure is not the fast path, it is the error path and the
buffer that crosses ownership. References: [the zero-copy leak series](https://lore.kernel.org/bpf/20261218202953.3275-11-gsmecher@t0.technology/T/),
[the record-layout fix](https://lore.kernel.org/bpf/179763578148.3147.6585555328964728132@kernel.org/T/).

**Tail calls run inside the caller's frame, and that frame can be too small.** A
seventh version of a two-patch fix makes a program that can tail call size its stack
frame for the worst case, because a tail-call target executes in the caller's frame
in the interpreter and in some just-in-time compilers, and the target may write
deeper than the caller ever did. The evidence is measured rather than argued: a
kernel sanitizer reports an out-of-bounds write in the interpreter path on one
architecture, and the same shape is an outright oops on a 32-bit one, including when
the just-in-time compiler fails and both programs fall back to the interpreter. The
remaining work is architecture-specific: one platform's compilers gave every such
caller the maximum stack unconditionally, which is correct but wasteful, so the
second patch sizes it from the program instead. Seven versions and a per-platform
test strategy are the honest cost of a fix that lives in the calling convention.
Reference: [the tail-call stack series](https://lore.kernel.org/bpf/20261218212936.2353958-1-langston@galois.com/T/).

**Loading programs on kernels that have no type information.** A third-version
libbpf series fixes a case that bites on older distribution kernels: a program may
declare an optional kernel symbol weak and call it only where it exists, but if the
kernel was built without type information, a *typed* weak symbol still makes the
loader require kernel type data, and the object load fails outright even though every
such symbol is optional. The discussion has moved to a second failure found along the
way — a weak typed symbol being relocated with an identifier of zero when the same
object also uses a typeless symbol, which the verifier then rejects. For anyone
shipping one binary across a fleet with heterogeneous kernels, this is the difference
between "feature absent" and "instrumentation refuses to start". Reference:
[the weak symbol series](https://lore.kernel.org/bpf/p20xt-95Gb4U144cYVA8D2bTF44Y9xgecAcxfaJVL3Ivb55jGdmW_0W5Cuo1Jq7Qrq_wcVMVi69fzsapbpKaouVtS2tRQ1yG1xrlJ5XUNIQ=@condado.dev/T/).

**Example schedulers, sync wakeups, and what an example owes you.** A small patch
proposed clearing the synchronous-wakeup flag in the two example schedulers that ship
with the kernel, on the reasoning that the helper they call returns a processor that
was idle and has now been claimed for the task, so inserting on that processor's
local queue cannot land behind the waking task. The reviewer's answer is a design
point rather than a correction: these files are examples, they are not required to be
fully correct, and a sync wakeup is exactly the thing a reader should see demonstrated
— while a real scheduler that relies on it has to track the tasks that can only run on
a given processor but are not on its local queue. Whether a comment is the right fix
is open. It is a small instance of a recurring question in this project's documentation:
is the example code normative? Reference: [the scheduler flag thread](https://lore.kernel.org/bpf/623c31de3a0cb08bbb168a2a44009b9a@kernel.org/T/).

**Tooling and housekeeping.** Three items were worth noting. A series that removes
the duplicated kprobe-based example programs, on the grounds that the selftests now
cover them, was applied — the practical consequence is that the example directory is
shrinking in favour of the test suite as the place to look for a minimal program. A
fourth version of an architecture fix stops the arm64 callchain from reporting the
caller twice when the registers were synthesized rather than taken by a real
exception, with the selftests riding along in the same tree so the test infrastructure
covers it; the history of that thread is a good illustration of why such fixes are
awkward, since the first two attempts marked the synthesized registers in ways that
used architecturally meaningful bits as a flag. A fifth version of a symbol-lookup
series proposes a query interface for kernel symbols instead of forcing tools to parse
the whole symbol list, which matters to loaders and profilers that resolve a handful of
names at startup. References: [the example cleanup](https://lore.kernel.org/bpf/179761080649.1314114.6444018424363245028.git-patchwork-notify@kernel.org/T/),
[the arm64 callchain series](https://lore.kernel.org/bpf/20261214202049.2647021-1-andrii@kernel.org/T/),
[the symbol query series](https://lore.kernel.org/bpf/DNNZXDNUC1BF.HHNHER7BQFBM@gmail.com/T/).

**What remains unresolved.** The security-hook annotation thread has its code agreed
and its commit message still under discussion, and nobody has recorded what happens to
programs that already dereference those arguments without checking. The uprobe fork
series has no agreed tree or merge window, and its backport request is unanswered. The
tail-call frame series is at its seventh version with review still running. The
scheduler example question is open. The public forum's carried question — how to police
a signal that a file's owner change directs at a task in another control group, since
that delivery path is not the one the usual signal hook sees — still has no reply,
even though both hooks it needs are present in the current hook list, which is the
answer the thread is missing. And the subject of today's page is a proposal: until the
cast merges, the correct-looking program is still the one that loads.
