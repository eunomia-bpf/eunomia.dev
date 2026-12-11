# Why can a uprobe program never read a floating point argument that lives only in a register, and what would a kernel path have to borrow?

**Short answer:** because the only register state an uprobe hands a BPF
program is `pt_regs`, and on x86-64 `pt_regs` contains no vector register at
all — its saved frame is 168 bytes of general-purpose registers, program
counter and flags. A floating-point argument that the C, Rust, or Go calling
convention passes in an XMM register has no copy the program can reach unless
the compiler happened to spill it, so there is no address to pass to
`bpf_probe_read_user()`. The fix under review does not extend `pt_regs`; it
reaches for the mechanism ptrace and core dumps already use — the task's
`NT_PRFPREG` regset — and exposes it as a new sleepable kfunc,
`bpf_get_user_fpregs()`. That borrowing is what decides the shape of the
whole feature: sleepable because the regset getters may sleep, and the
uprobe-only restriction because a uprobe is the only context that runs them
inside the instrumented task.

## The mechanism

### 1. What a uprobe actually sees

A uprobe's BPF program is run with the `pt_regs` of the interrupted user
context. On x86-64 that structure is a fixed list of general-purpose
registers ending at `FRAME_SIZE 168` (see the x86 UAPI header that defines
the ptrace register frame): `R15` down through `RAX`,
`RIP`, `RSP`, flags, segment selectors. No XMM or YMM register appears, and
none is saved on entry — the kernel does not touch the FPU state on the
fast paths. The calling conventions make this the common case rather than an
edge case: the x86-64 psABI passes the first eight floating-point arguments
in XMM registers, and the Go compiler documents X0–X14 as its floating-point
argument and result sequence for amd64. Optimized code frequently never
spills a `float` or `double` to the stack, so there is no memory location
that holds the value. Reading the stack — which is what every BPF user-memory
helper does — is simply the wrong address space for a value that only ever
lived in a register.

### 2. The kernel already has a uniform way to read those registers

Every architecture that supports ptrace exports its floating-point state as
a *regset* under the note type `NT_PRFPREG`, which is exactly what
`PTRACE_GETREGSET` fetches. The generic accessor `regset_get()` in
`kernel/regset.c` looks the regset up and runs the architecture's getter into
a buffer; `regset_get_alloc()` is the variant that allocates a properly sized
buffer itself. On x86-64, the 64-bit `NT_PRFPREG` regset is defined with
`sizeof(struct fxregs_state)` as its extent and the getter `xfpregs_get()`,
so the returned layout is the standard FXSAVE area: `st_space` (the eight
x87 registers) followed by `xmm_space`, 16 bytes per register — which is why
a reader computes a value's position as the offset of `xmm_space` inside
`struct fxregs_state` plus 16 times the register number. `xfpregs_get()` also
shows the part everyone forgets: before copying, it synchronizes the memory
image of the FPU state when the target is the current task, because the live
registers may not have been saved yet. Architectures differ underneath — on
x86 the regset is filled from the FPU save area, while RISC-V stores from a
thread-local save area after explicitly saving live state, and its getter
uses typed stores for the tail fields.

### 3. Why the new kfunc must be sleepable, and why only a uprobe can use it

The kfunc under review is registered with the sleepable flag (`KF_SLEEPABLE`)
and, because it exposes user register contents, with `KF_PERFMON` — the
capability flag documented in `include/linux/btf.h`, the same mechanism as
the perfmon-gated kfuncs. Sleepable is not a preference: the generic regset
path may sleep, so the caller has to be able to sleep. The verifier's
eligibility rule for sleepable programs, `can_be_sleepable()` in
`kernel/bpf/verifier.c`, allows `BPF_PROG_TYPE_KPROBE` with the comment
"only for uprobes" — a kprobe cannot sleep because it runs with a lock held,
while the uprobe run path in `kernel/trace/bpf_trace.c` takes a sleepable
read-side critical section and runs the program on the instrumented task
itself, with the task's own memory and FPU state current. That is also why
the kfunc returns `-EPERM` when it is called from a deferred callback such as
`bpf_wq` or task work: those callbacks are sleepable too, but they run in a
different task — often a kernel worker that has no user FPU state to read at
all.

### 4. The boundary that came out in review: who owns the destination alignment

The interesting review exchange on the series is not about the feature but
about a single pointer. In v2, the kfunc copied the regset straight into the
BPF program's destination buffer. An architecture getter is allowed to write
with a *typed* store — the `membuf_store()` helper performs a C assignment
through the buffer pointer — and a typed store assumes the destination is
aligned for that type. A BPF program can pass a byte-aligned buffer, and
then such a store can fault. ptrace never has this problem because it fills
a buffer `regset_get_alloc()` allocated, and the kernel controls that
alignment. The RFC had an aligned bounce buffer; v2 dropped it to save a
copy; the review restored it by moving to `regset_get_alloc()`. The general
rule for kfunc authors is visible here: a helper that takes an arbitrary
caller-supplied buffer cannot assume the alignment the in-kernel caller
implicitly provided, because an "aligned by construction" invariant is
exactly the kind of thing that is true only for the original caller.

### 5. Where the values can still be stale

Borrowing the regset interface borrows its per-architecture behavior, and
that is not uniform. Some architectures' getters make sure live FPU state is
saved into memory before reading it — the x86 getter synchronizes, and the
RISC-V getter calls its save routine when the target is the current task.
Others read a thread field that only reflects the last time state was saved
to memory, which is why a core dump on those architectures can carry stale
floating-point values — and a regset read from a uprobe inherits the same
staleness. The series states this for MIPS and C-SKY by name: their
`NT_PRFPREG` getters do not save the current task's live FPU state first, so
the read can return old values.

## Verification and debugging path

1. **Prove the register-vs-stack boundary before believing any workaround.**
   On x86-64, attach a sleepable uprobe (`BPF_F_UPROBE` with the sleepable
   program flag, or `uprobe/` with `sleepable` in the loader of your choice)
   to a function taking a `double`, and read the general-purpose argument
   registers through the context: the floating-point argument is absent. Then
   compile the same function with optimization off; a compiler spill makes
   the value appear on the stack, which is exactly the fragile behavior to
   avoid depending on.
2. **Check what your loader can attach at all.** A sleepable program is
   refused on kprobe and kprobe-multi attach paths; only the uprobe run path
   supports the sleepable context, and the multi-kprobe attach rejects a
   sleepable program outright in `link_create`.
3. **Verify the layout on the machine you run on, not on paper.** Read the
   regset once from the same task via `PTRACE_GETREGSET` with `NT_PRFPREG`
   and compare it byte-for-byte with what the BPF side captures; the kfunc
   promises the ptrace layout, and a mismatch means you are reading past the
   getter's supported extent (a kernel without FXSR support, for instance,
   fills the older layout instead).
4. **Give the destination buffer a natural alignment.** Whatever the review
   outcome, passing a 16-byte-aligned buffer removes the fault risk that the
   v2 exchange surfaced, and it costs nothing in BPF: stack slots are already
   8-byte units.
5. **Expect a capability requirement.** With the perfmon flag on the kfunc,
   a program that calls it needs the perfmon capability, like other kfuncs
   that read task state; a load that fails with a permission error while
   loading the program should be checked against the process capabilities,
   not against the verifier log.

## Limitations

- The kfunc described here is a patch series under review at the time of
  writing, not merged behavior; today's kernels have no supported way to read
  a vector register from a uprobe, and the v2 review already announced a v3
  with the aligned-buffer fix.
- The interface returns the whole register area, not "argument N". Mapping a
  source-level argument to a register number is the tool's job and is
  calling-convention and optimization dependent; neither the SysV psABI
  sequence nor the Go sequence in the internal ABI document is stable across
  compiler versions.
- Staleness is per architecture, not a general property of the kfunc, and a
  program that treats one architecture's behavior as universal will be wrong
  on MIPS and C-SKY.
- This is about the *user* task's vector registers at a uprobe. Kernel-side
  vector state is a different question and is not exposed by this regset.
- Sources are public but unnamed here: the boundary comes from a mailing-list
  review thread and the mainline code the thread cites; this page quotes the
  code, not the participants.

## References

- [The v2 series on the BPF mailing list](https://lore.kernel.org/bpf/20261210223553.2612208-1-deparker@redhat.com/T/) — the cover letter, the kfunc implementation with its capability and sleepable flags, and the review replies on destination alignment and deferred-callback behavior.
- [The general-purpose register layout a uprobe sees](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/include/uapi/asm/ptrace-abi.h) — the x86-64 saved register frame with no vector register and its 168-byte extent.
- [The generic regset accessors](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/regset.c) — `regset_get()` and `regset_get_alloc()`, the latter allocating the aligned buffer ptrace relies on.
- [The x86 floating-point regset getters](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/kernel/fpu/regset.c) — `xfpregs_get()` synchronizing live state and the FXSAVE-shaped copy.
- [The x86 regset tables](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/kernel/ptrace.c) — the 64-bit FP regset declared with the FXSAVE structure as its extent.
- [The FPU save-area layout](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/include/asm/fpu/types.h) — the FXSAVE state with the vector register area after the x87 area.
- [The typed store used by regset getters](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/uaccess.h) — the buffer-store macro that performs a typed assignment through the destination pointer.
- [A getter that saves live state first](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/riscv/kernel/ptrace.c) — the RISC-V floating-point getter calling its save routine and then writing through the buffer.
- [A getter that does not](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/mips/kernel/ptrace.c) — the MIPS floating-point getter reading the thread's saved register fields directly.
- [The sleepable-eligibility rule](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — `can_be_sleepable()` allowing the kprobe program type only for uprobes.
- [The uprobe run path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/trace/bpf_trace.c) — the sleepable uprobe running on the instrumented task, and the multi-kprobe attach refusing a sleepable program.
- [The kfunc flag definitions](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/btf.h) — the sleepable and perfmon capability flags a kfunc registration can carry.
- [The ptrace request that reads a regset](https://man7.org/linux/man-pages/man2/ptrace.2.html) — the request whose layout the kfunc promises, and the note type it names.
- [Kernel functions documentation](https://docs.kernel.org/bpf/kfuncs.html) — the kfunc documentation format the series adds a section to.
- [Go internal ABI document](https://raw.githubusercontent.com/golang/go/master/src/cmd/compile/abi-internal.md) — the amd64 register sequences for integer and floating-point arguments and results.
- [The x86-64 psABI project](https://gitlab.com/x86-psABIs/x86-64-ABI/-/wikis/home) — the System V amd64 calling convention that passes vector arguments in registers.

## Community discussion today

Coverage: two archive-opted Slack workspaces (three allowlisted channels)
were read through the approved read-only archive; the seven-day window the
snapshot tool is bounded to held four short messages, all on one thread of
instrumentation-convention work, so the archive side supplied a lead rather
than this page's question. The two allowlisted Discord workspaces (ten
channels) could not be read — the visible web client lands on a sign-in page
with no active session — so their activity is a coverage gap, not silence.
The public r/eBPF page was read through the visible browser and held project
posts and links rather than an answerable question in the window. The bpf
mailing-list archive, read as a public web page, supplied the question above
and most of the themes below; its daily window held on the order of two dozen
thread roots, most of them patch series in review.

**The floating-point uprobe thread (this page's anchor).** The day's clearest
new idea for tracing tools, and the reason it exists is concrete: a Go
debugger's eBPF backend cannot trace `float` values at all. The review
traffic it drew is worth reading on its own, because the sharpest objection
was about buffer alignment rather than about the design — a sign that the
mechanism itself was accepted quickly. The maintainers' practical constraint
is the one this page's boundary section covers: the kfunc has to be sleepable,
which confines it to uprobes, and the deferred work-queue callbacks have to be
refused because they run outside the probed task.

**A compiler backend and the verifier disagree about a stack slot.** An RFC
series proposes that the verifier track four-byte spills into the half of an
eight-byte stack slot nearer the frame pointer. The motivating case is a
compiler-explorer-grade experiment: a backend spilled a 32-bit loop counter
next to another 32-bit value, the emitted program touched two addresses that
share one verifier slot, and a reload that lost track of the counter made the
bounded loop look unbounded. A reply with real weight for anyone doing this
work: the stack limit on the two major architectures is 2 kilobytes, the
"infinite loop detected" diagnostic they were reasoning about no longer
exists in the development branch — an unbounded loop now gets the
unbounded-loop instruction added — and analysis should be repeated on the
current branch, because the failure they reported and the failure the code
now produces are different. The open part is the design, not the symptom:
half-slot tracking is proposed as a verifier change, and the author's own
alternative — give each 32-bit spill its own aligned slot in the backend —
already made the test program pass, at a stack cost worth measuring before
the verifier carries the complexity.

**False sharing inside a packet pool, measured with cache-line counters.** An
eight-patch series reorganizes the XDP socket buffer pool so that fields are
laid out by who reads and who writes them rather than in the order they were
added. The evidence is a cache-line profiling run: one line carrying both the
completion-queue lock taken on every transmitted packet on the polling CPU
and the read-mostly geometry fields read on the sending CPU showed up as the
hottest shared line of a transmit-only benchmark run, with most of the local
hits-to-modify loads attributed to the two hottest reads, and with remote
hits costing hundreds of cycles when the application thread was pinned to
another memory controller. After the series the pool no longer appears in the
profiling table in either mode. The transferable lesson for anyone tuning
AF_XDP or any other two-CPU shared structure: the fix here is purely
reordering plus one lock moved to its own line, no algorithm change, and the
diagnosis came from a hardware counter table, not from guesswork.

**A livepatch of the interpreter that loads and then never runs.** A bug
report with a reproducer shows the trap of patching a function that dispatches
through a computed-goto jump table: the livepatch build tool correlates a
changed function's static locals to the original kernel's copies unless the
name is on an exemption list, and the dispatch table is not on it. The module
reports success, lists the function as patched, and its new handlers never
execute, because every dispatch lands on the original table's entries. The
setup matters: it reproduces only on a configuration without the BPF just-in-time
compiler, so every program runs interpreted — the same configuration this
site covered from the other direction (a required-JIT policy versus the
interpreter fallback). The report ships a test proposal for jump-table
correlation, which is the fix direction that makes the failure visible at
build time instead of at load time.

**Trace a guest kernel with BPF from the host, nothing in guest userspace.**
An RFC proposes a vsock protocol in which the host sends `bpf()` commands to
a loader built into the guest kernel, which runs them the way the light
skeletons do, hands over the page frames backing a ring buffer, and lets the
host read events straight out of guest memory — no exits and no copies in the
guest. It is early (a boot-time enabled kernel thread answering requests on a
fixed vsock port), and the day's thread is the design conversation rather
than review of a merged interface. It is the same architectural question
eBPF-based agent infrastructure keeps arriving at from different directions:
where the collection boundary sits relative to the workload, and what the
workload pays for crossing it.

**Two CO-RE type-matching patches, and a signedness caveat.** A libbpf patch
proposes ignoring the *name* of an integer type when CO-RE matches types,
because compilers spell the same integer differently; an automated review bot
pointed out that a name-based rule can still misjudge `char`, which BPF's
compiler treats as signed and the kernel treats as unsigned, and noted that
the change duplicates an earlier posted patch. This is the third CO-RE
relocation edge the community has surfaced in about six weeks (after the
enum-value width and relocation-target cases covered earlier on this site),
and the same practical advice keeps applying: CO-RE's equivalence rules are
a contract between a compiler and a loader, and any match that "works by
luck" deserves a test on the exact loader and toolchain you ship.

**Cross-tree ordering is a real dependency, not a formality.** A ten-patch
series that adds two kallsyms query interfaces learned that its two
filesystem-side patches cannot go through the BPF tree: a separate
conversion branch has already given that procfs file its own operation table
and removed the compatibility hook the series' patches build on, and the
relevant commits sit in the middle of that conversion, so there is no small
stable branch to rebase onto. The resolution — split the series, take the
filesystem half through the filesystem tree, the BPF half once the kernel
side is in mainline — is a reminder for out-of-tree loader authors too: an
interface whose user-visible half lives in procfs inherits that tree's
sequence.

**Device-memory fragments keep needing explicit handling.** A third revision
of a networking series fixes the paths where a receive fragment that the CPU
cannot map or read is mishandled: the readability flag was lost across
generic-receive-offload reuse and fragment reassembly, and paths that copy or
parse such fragments — including the stream parser and the TLS layer above it
— were not rejecting them. The thread is a good read for anyone running
device-memory TCP or zero-copy receive: the bug class is that every helper
that assumes it can read a fragment must now be told it sometimes cannot, and
each revision is finding another one.

**The instrumentation-convention thread the archive carried.** The four
archive messages were one practitioner's push to make reasoning-token usage
consistent across providers: mapping a provider's thinking-token count onto
the reasoning-output-tokens attribute in the GenAI semantic conventions, so
the field means the same thing for every model vendor, plus a conformance
check against a newly tightened rule in the same registry. The attribute
exists in the published registry today, which makes this the usual shape of
that work: a provider-specific counter becomes a registry attribute, and the
hard part is not the mapping but the semantics behind it — whether a
provider's count includes or excludes what the attribute promises. The
unresolved boundary, which the conventions do not settle: whether reasoning
tokens are a subset of output tokens or a separately reported quantity is a
vendor-visible difference that a single attribute name cannot express.
