---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: We compile every C function of Linux 7.1.8 into eBPF components so a running kernel can swap code per service without rebooting. Across four configurations (up to 31,692 functions), 66% to 70% verify, up to 91.8% replace live with no pre-wired hook, and baseline execution costs 1.014x to 1.142x native.
---

# We Compile All of Linux Into eBPF, and Replace Any Function Live

Put nginx, PostgreSQL, and Redis on the same Linux machine, and they share one kernel image. Any subsystem upgrade hits every service at once. When we swapped a newer upstream `ext4` implementation into a running test guest, static HTTP throughput rose by 1.3%, while PostgreSQL dropped by 5.8% and Redis dropped by 3.4% to 4.0% on the exact same machine. Operators either absorb the regression across the host or reject the update for everyone. Standard eBPF hooks such as `sched_ext`, `struct_ops`, and cgroup programs scope changes per workload only where kernel maintainers wired an extension point in advance. Kernel livepatching reaches arbitrary functions, yet applies machine-wide and runs unverified C.

[eBPFOS](https://github.com/eunomia-bpf/ebpfos) inverts that arrangement. Rather than attaching small eBPF programs to fixed hooks around a monolithic C kernel, eBPFOS compiles Linux's own C source straight into eBPF components, runs the in-kernel verifier and JIT at build time, links the emitted machine code into the boot image, and lets the running kernel publish a new version of almost any function for one machine, process tree, cgroup, kernel object, or request while neighboring workloads keep their existing version.

Across four Linux 7.1.8 configurations covering 22,217 to 31,692 C functions, every function compiles to an eBPF program, 66.2% to 70.0% pass the in-kernel verifier, and 91.5% to 91.8% replace and roll back live with no prepared hook. The baseline cost is concrete: running the unspecialized kernel as linked eBPF costs 1.014x (Redis GET) to 1.142x (nginx) of native Linux, and roughly a third of the kernel still falls back to an unverified trusted tier. Below we unpack what runs in the booted image, which functions stay out of live replacement and why, where the verifier rejects kernel C, how concurrent versions avoid corrupting shared state, and what the numbers cost.

<!-- more -->

## What a component looks like, and what runs from boot

A component in eBPFOS does not register against a pre-wired hook macro. It writes the target kernel function directly with its own C signature. The entire source of the `hello` example (`examples/hello/syscall.c`) replaces `__x64_sys_getpgid`:

```c
#ifndef HELLO_RESULT
#define HELLO_RESULT 63001
#endif

struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return HELLO_RESULT;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

To build the whole kernel the same way without freezing on a hand-rewritten fork, eBPFOS starts from the upstream Clang LTO build of Linux 7.1.8, preserving struct layouts and kernel semantics from the original source. A component compiler turns each C function into an eBPF program and groups entry functions with their private helpers and storage into components keyed by BTF types. Figure 1 traces the pipeline from build-time compilation to concurrent scoped versions inside one running kernel.

![Build-time compilation of Linux 7.1.8 into eBPF components and run-time version selection per scope](imgs/ebpfos-overview.svg)

Hardware entry paths, control registers, TLB flushes, and inline assembly sit outside standard eBPF instructions. eBPFOS models those individual machine instructions as KOperations: each pairs one native instruction with an eBPF proof sequence stating its effect, so the verifier checks the proof sequence before the JIT emits the native instruction in its place.

Verification and JIT compilation run ahead of time during the build, and the generated machine code links directly into the boot image. Ordinary calls therefore execute native machine code directly, with no bytecode interpreter and no dispatch check on unpatched paths. In the largest configuration (`04-isolation`), 31,691 of 31,692 C definitions run as linked eBPF from boot. The sole definition left native is `bpf_ebpfos_x86_wbnoinvd`, which failed loading with `-524` (`ENOTSUPP`). The relinked AOT `bzImage` grows from 5,006,336 bytes (5.0 MB native) to 6,685,696 bytes (6.7 MB), and `vmlinux` grows from 153 MB to 177 MB.

Once booted, `ebpfos publish` loads a new version beside the running code and attaches it to a scope: the whole machine (`global`), a process or process tree (`pid`), a cgroup (`cgroup`), a kernel object (`object`), or selected requests inside one application. Calls inside a component remain direct BPF calls; calls across components bind at publication time by symbol, BTF type, and type version. Detaching the publication with `ebpfos rollback` restores the earlier selection for new calls while applications stay up.

## Why 91.8% replace live, and where the verifier stops

Compiling unmodified kernel C to eBPF bytecode succeeds across the whole tree; getting every function through the in-kernel verifier and live transaction draws two sharper boundaries.

| Kernel configuration | C functions | Compiled to eBPF | Passed verifier | Replaced and restored live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

Every function records its verification tier explicitly: **verified** means the in-kernel verifier accepted the program under its load contracts, while **trusted** means checking was skipped and recorded as skipped in both the catalog and load output. In `04-isolation`, the 29,094 live-replaceable definitions divide into 19,094 verified functions and 10,000 trusted functions.

The remaining 2,598 functions (8.2%) that stay outside live replacement are mostly not patching failures. In the [04-isolation census](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md), 1,967 of them are `retired_init_text` (`__init` routines that Linux frees right after boot, leaving no live code in `.text` to patch). Another 21 sit outside core `.text`, 6 caused a runtime hang when replaced, 1 failed loading (`bpf_ebpfos_x86_wbnoinvd`, `-524`), and 609 belonged to a batch without a completed per-definition publication receipt.

The verifier refusal histogram in the same census breaks a common assumption about kernel C. Most engineers expect unbounded loops to dominate rejections. Across the 8,165 definitions with a recorded verifier refusal diagnostic in `04-isolation`, `loop_bound` rejected only 17 functions (such as `tracing_wait_pipe` and `update_tracer_options`). Three memory-tracking classes account for nearly four fifths of recorded refusals instead:

- `pointer_provenance` (3,684 definitions): most frequently `R1 invalid mem access 'rcu_ptr_or_null_'`, on functions such as `page_fault_oops` and `perf_trace_task_prctl_unknown`.
- `offset_bounds` (1,367 definitions): such as `value -17179869184 makes rdonly_mem pointer be out of bounds`, on functions like `phys_pud_init` and `add_sysfs_param`.
- `memory_bounds` (1,358 definitions): such as `invalid access to memory, mem_size=1 off=1 size=1`, on functions like `set_memory_x` and `process_scheduled_works`.

Smaller buckets follow for sleepable context mismatches (`program_context`, 342, such as calling sleepable `_copy_from_user` from `__x64_sys_rt_sigtimedwait`), genuine C recursion (`call_structure`, 208, such as `__nla_validate_parse` calling itself), stack spill widths (`stack`, 87), and reference ownership (`ownership`, 75, such as `do_syslog` and `lru_activate`). That breakdown explains why we are porting the kernel integration to Linux 7.5: upstream 7.5 replaces path-enumeration checking with a dataflow fixpoint verifier, addressing pointer and bound tracking directly rather than stacking ad-hoc workarounds onto 7.1.8.

## What scoped replacement unlocks

All measurements below come from recorded 4-vCPU KVM guest runs indexed in [paper-numbers.md](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

One use case is scoping a verified fast-path component strictly to a single network service while an unchanged nginx instance shares the same kernel under load. The neighbor stays on the stock path while the selected service runs its verified component:

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes from record |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Scoped to BIND only |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency in single-guest run |
| Apache (static HTTP) | **11.0x** | 13.45x when running alone |
| Memcached GET | **2.9x** | Scoped to Memcached only |
| Redis GET | **2.5x** | p99 dropped from 2.6 to 2.9 ms down to 0.58 to 0.85 ms |

Scoping works even inside a single process. In a per-request HTTP run inside one nginx instance, routing only matching requests through a specialized component served 994,872 byte-checked responses and lifted throughput on selected requests by 296.6%.

A second use case replaces internal kernel subsystems where upstream offers no hook. Compiling an upstream `ext4` into 692 components replaced 800 entries and 36 operations tables of the running file system with zero errors, letting static HTTP take the +1.3% gain while PostgreSQL (-5.8%) and Redis (-3.4% to -4.0%) remain on the original `ext4`. Replacing the running v7.1.8 `virtio-net` driver with Linux v7.2-rc1's `virtio-net` (101 programs) raised HTTP throughput by 4.4% and reduced p99 latency by 4.6%. Publishing 12 upstream fixes sequentially under active PostgreSQL load completed 200,179 transactions with zero failures and an 87 ms median publication pause.

Targeted single-function changes show the same split between winners and losers. Returning `false` from `ttwu_queue_wakelist` inside the PostgreSQL cgroup (`0::/postgres-point-read`) selects direct activation instead of wakelist queueing; in a single paired pgbench 16.4 run, throughput moved from 34,113.83 to 40,502.67 TPS and mean latency fell from 0.469 ms to 0.395 ms with zero failed transactions (a recorded functional example rather than a multi-run benchmark claim). Scoping a `mmap_min_addr` change allowed page-zero mapping in 7 of 7 boots for the chosen process and 0 of 7 for its peer. When a workload modified the BPF map ID allocator strictly inside its own scope, an LLVM build finished 40.9 s faster and a kernel build finished 1.57 s faster, whereas `npm test` slowed down by 19.2 s, illustrating why per-scope rollout and fast rollback matter.

Containers can also request a view restricted to verified code along their paths. In that run, 1,368 of 2,218 path definitions verified, nginx retained 69.9% and PostgreSQL retained 93.3% of native throughput (compared with 7.3% for nginx on gVisor), and publishing a fixed `clone_mnt` inside the view made an upstream test pass 6/6 inside the container while remaining 1/6 outside.

## The baseline cost

Specialized fast paths only tell half the story; baseline overhead on stock workloads decides when the design makes sense. Over ten alternating pairs of native Linux 7.1.8 and the linked-eBPF AOT image on 4-vCPU KVM guests, unspecialized workloads paid 1.4% to 14.2%:

| Workload | Linked eBPF (AOT) vs. native |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching itself has measurable latency. Across 4,000 high-frequency live switches, the AOT kernel completed 656,769 operations compared with 816,749 on native. Across 100 live `virtio-net` switches spaced two seconds apart, the median packet gap was 26.4 ms and the maximum gap was 51.9 ms; across the 12-patch PostgreSQL stream, the median publication pause was 87 ms. A host running one uniform workload that never needs live per-service kernel changes gains nothing from paying up to 14.2% on nginx.

## Keeping two versions coherent over shared memory

Running two versions of `ext4` or a syscall side by side on one kernel means both versions touch the same inodes, sockets, and page tables. If an operation started under version A and jumped mid-flight into version B, or if rollback freed old code while a callback still pointed to it, shared kernel state would corrupt quickly.

eBPFOS binds version selection to operation entry. In the standalone Lean 4 model ([`formal/Core/PaperClaims.lean`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/Core/PaperClaims.lean)), a publication commit updates the controller bindings, increments the epoch, and installs the new dispatch rule in one atomic model step:

```lean
def publish {Context} (scopeOf : Context → Scope) (s : State Context)
    (id : Nat) (request : SwitchRequest) : State Context :=
  let bindings := applyPatch request.patch s.switches.bindings
  ⟨{s.tasks with epoch := s.tasks.epoch + 1, rule := dispatch scopeOf bindings},
    ⟨bindings, put s.switches.requests id (some {request with outcome := some true})⟩⟩
```

Active and queued operations keep the `choice` captured when they entered, so a live switch never splits a single operation across two versions; rollback detaches the rule for new entries while in-flight work drains on the old code before reclamation.

Across [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) (164 files, about 30,000 lines, 1,704 theorems and lemmas, zero `sorry`, no external proof libraries), top-level theorems such as `PaperClaims.claim_1_configuration` and `PaperClaims.claim_2_scope_system` prove four properties over this controller, logical-thread scheduler, and shared TSO memory: every logical operation runs under one configuration, every scope behaves as its own consistent system, scopes interact only through declared shared data, and detaching a publication restores the prior selection cleanly. Those proofs cover the model rather than compiled C and JIT output; [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) states the exact implementation assumptions connecting the running kernel to the model.

## Current limits

eBPFOS is a research prototype with four clear boundaries today.

Roughly 30% to 34% of the kernel still runs in the trusted tier rather than passing the verifier. A container asking for a verified view gets static guarantees only on verified paths, so operators must read actual load output and verifier logs rather than relying on catalog annotations.

Scoped version selection shares kernel memory and data structures across all processes on the host. Running different code versions per cgroup or process tree isolates code selection while leaving hardware and hypervisor isolation to VMs.

Detaching a publication with `ebpfos rollback` restores code selection for subsequent calls without rewinding file writes or other committed application state. Detached code stays resident until in-flight operations and callbacks drain.

The current prebuilt release targets x86-64 on a pinned Linux 7.1.8 kernel, and every component compiles against the BTF and catalog of a matching kernel build. Porting the kernel integration to Linux 7.5 is underway to cut verifier refusals on unmodified C, while non-x86 architectures remain future work.

## Try it

On an x86-64 Linux host with Python 3.12+, LLVM 18, QEMU, and `/dev/kvm`, you can boot the prebuilt release bundle and run the `hello` cgroup example without compiling Linux from source:

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/eunomia-bpf/ebpfos.git
cd ebpfos
git sparse-checkout set configs docs examples runtime tools
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -e .

export BUNDLE="$HOME/.local/share/ebpfos/bundle"
ebpfos --bundle "$BUNDLE" fetch

cd examples/hello
ebpfos --bundle "$BUNDLE" component build syscall.c:__x64_sys_getpgid \
  --catalog catalog.json --out syscall.component
OUT=$(mktemp -d)
ebpfos --bundle "$BUNDLE" vm --image aot --out "$OUT" --command 'python3 run.py'
```

During the run, the worker inside the fresh cgroup observes `getpgid(0)` change `0 -> 63001 -> 0` across publication and rollback, while a peer process outside the cgroup observes `0` throughout on the same kernel. Inside a running guest, the lifecycle commands are `ebpfos publish` and `ebpfos rollback`, and `ebpfos mcp` exposes those same operations as MCP tools.

Source code, prebuilt images, Lean proofs, and per-experiment records live at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).