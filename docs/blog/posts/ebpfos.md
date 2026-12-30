---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: We compile every C function of Linux 7.1.8 into eBPF components so a running kernel can swap code per service without rebooting. Across four configurations (up to 31,692 functions), 66% to 70% verify, up to 91.8% replace live with no pre-wired hook, and baseline execution costs 1.014x to 1.142x native.
---

# We Compile All of Linux Into eBPF, and Replace Any Function Live

Put a web server, PostgreSQL, and Redis on the same Linux machine, and they share one kernel image. When you upgrade a subsystem, every tenant takes the change together. In our test runs, swapping a newer upstream `ext4` implementation into a running guest raised static HTTP throughput by 1.3%, while PostgreSQL dropped by 5.8% and Redis dropped by 3.4% to 4.0% on the exact same machine. Operators must either accept the regression everywhere or refuse the upgrade everywhere. Standard eBPF hooks such as `sched_ext`, `struct_ops`, and cgroup programs customize behavior per workload only where kernel maintainers wired an extension point in advance. Kernel livepatching reaches arbitrary functions, yet applies machine-wide and runs unverified C.

[eBPFOS](https://github.com/eunomia-bpf/ebpfos) inverts that model. Instead of attaching small eBPF programs around a monolithic C kernel, eBPFOS compiles Linux's own C source straight into eBPF components, runs the in-kernel verifier and JIT at build time, links the resulting machine code into the boot image, and lets the running kernel publish a new version of almost any function for a single machine, process tree, cgroup, object, or request while neighboring workloads keep their existing version.

Across four Linux 7.1.8 configurations covering 22,217 to 31,692 C functions, every function compiles to an eBPF program, 66.2% to 70.0% pass the in-kernel verifier, and 91.5% to 91.8% replace and roll back live with no prepared hook. The capability carries a clear cost: running the unspecialized kernel as linked eBPF costs 1.014x (Redis GET) to 1.142x (nginx) of native Linux, and about a third of the kernel still falls back to an unverified trusted tier today. The rest of this post walks through how the booted image runs, where the verifier stops, when scoped replacement earns back its baseline tax, and where the current limits sit.

<!-- more -->

## How Linux runs as linked eBPF

Hand-rewriting a Linux kernel in restricted eBPF C would freeze it on one release. eBPFOS starts from the upstream Clang LTO build of Linux 7.1.8, keeping struct layouts and kernel semantics identical to the original source. A component compiler turns each C function into an eBPF program and groups entry functions with their private helpers and storage into components keyed by BTF types. Figure 1 outlines the path from build-time compilation to concurrent scoped versions inside one running kernel.

![Build-time compilation of Linux 7.1.8 into eBPF components and run-time version selection per scope](imgs/ebpfos-overview.svg)

Hardware entry paths, privileged control registers, TLB flushes, and inline assembly fall outside standard eBPF instructions. Rather than leaving whole subsystems in plain C, eBPFOS models those individual machine instructions as KOperations. Each KOperation pairs one native instruction with an eBPF proof sequence that states its effect so the verifier checks it before the JIT emits the machine instruction in its place.

Verification and JIT compilation finish during the kernel build, and the emitted code links directly into the boot image. Ordinary execution paths run native machine code directly, free of bytecode interpretation and extra dispatch checks on unpatched calls. On the largest configuration (`04-isolation`), 31,691 of 31,692 C definitions run as linked eBPF from boot, leaving one native function; the resulting `bzImage` grows from 5.0 MB (`native`) to 6.5 MB (`aot`), and `vmlinux` grows from 153 MB to 177 MB.

After boot, `ebpfos publish` loads a newly built component beside the running code and binds it to a scope: the whole machine (`global`), a process or process tree (`pid`), a cgroup (`cgroup`), a kernel object (`object`), or selected requests inside one application. Calls inside a component remain direct BPF calls, and cross-component calls bind at publication time by symbol, BTF type, and type version. Detaching the publication with `ebpfos rollback` restores the earlier selection for new calls while applications keep running.

## Where the verifier stops

Compiling unmodified kernel C to eBPF bytecode is the easy half; getting the in-kernel verifier to accept it draws the real boundary. eBPFOS records that boundary per function. A function that passes the verifier under its load contracts enters the verified tier; one that falls short enters the trusted tier, with skipped checking recorded explicitly in both the catalog and load logs.

| Kernel configuration | C functions | Compiled to eBPF | Passed verifier | Replaced and restored live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In `04-isolation`, the 29,094 live-replaceable definitions split into 19,094 verified functions and 10,000 trusted functions. Every one of them replaces and restores inside a live transaction with no pre-existing hook.

The refusal histogram from the [04-isolation census](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md) reveals more than the headline share. Most engineers expect unbounded kernel loops to dominate eBPF rejections. Across the 8,165 definitions with a recorded verifier refusal diagnostic in `04-isolation`, loop bounds rejected only 17. Failures cluster in three memory-tracking classes instead: pointer provenance lost across casts or nullable RCU pointers accounts for 3,684 refusals (`R1 invalid mem access 'rcu_ptr_or_null_'`), offset bounds on read-only memory account for 1,367, and tight memory-size bounds account for 1,358. Smaller buckets cover sleepable versus non-sleepable context mismatches (342, such as calling `_copy_from_user`), C recursion (208, such as `__nla_validate_parse`), stack spills (87), and reference ownership (75).

That breakdown shows why compiler lowering and stronger verifier pointer analysis matter far more than annotating loops by hand, and why we are porting the kernel integration to Linux 7.5 to build directly on upstream's new dataflow fixpoint verifier instead of layering workarounds onto 7.1.8.

## What scoped replacement unlocks

Once nearly any function swaps per scope, two distinct classes of kernel change become practical on a shared host. All measurements below come from 4-vCPU KVM guest runs linked from the [public records](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

The first class is a verified fast path scoped strictly to one network service while an unchanged nginx instance shares the same kernel under load. Because the component binds only to the target service and passes verification at load time, the neighbor keeps its stock kernel path untouched.

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes from record |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Scoped to BIND only |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency in single-guest run |
| Apache (static HTTP) | **11.0x** | 13.45x when running alone |
| Memcached GET | **2.9x** | Scoped to Memcached only |
| Redis GET | **2.5x** | p99 dropped from 2.6 to 2.9 ms down to 0.58 to 0.85 ms |

Scoping reaches inside a single process as well. In an nginx per-request experiment, selecting a specialized kernel path only for matching requests served 994,872 byte-checked responses and lifted throughput on selected requests by 296.6%.

The second class replaces internal kernel code where upstream provides no hook. Compiling an upstream `ext4` into 692 components replaced 800 entries and 36 operations tables of the running file system with zero errors, letting HTTP adopt the newer version (+1.3%) while PostgreSQL (-5.8%) and Redis (-3.4% to -4.0%) stay on the old one. Swapping in Linux v7.2-rc1's `virtio-net` (101 programs) over a running v7.1.8 driver raised HTTP throughput by 4.4% and trimmed p99 latency by 4.6%. Publishing 12 upstream fixes sequentially under live PostgreSQL traffic completed 200,179 transactions with zero failures and an 87 ms median publication pause.

Scoping also pays off whenever a change helps one workload and hurts another. A PostgreSQL-only scheduler wakeup component moved throughput from 34,113.83 to 40,502.67 TPS, and a per-process `mmap_min_addr` component allowed page-zero mapping for the chosen process in 7 of 7 boots while its peer stayed blocked in 0 of 7. In a self-tuning experiment where a workload modified the BPF map ID allocator strictly inside its own scope, an LLVM build finished 40.9 s faster and a Linux kernel build finished 1.57 s faster, whereas an `npm test` run slowed down by 19.2 s. Scoped publication keeps the change where it wins and rolls it back where it loses.

Containers can request a view restricted to verified code along their paths. In that run, 1,368 of 2,218 path definitions verified, nginx retained 69.9% and PostgreSQL retained 93.3% of native throughput (compared with 7.3% for nginx on gVisor), and publishing a fixed `clone_mnt` inside the view made an upstream test pass 6/6 inside the container while remaining 1/6 outside.

## The baseline cost

Specialized fast paths tell only half the story; the baseline cost on unspecialized workloads decides whether the tradeoff makes sense. Across ten alternating pairs of native Linux 7.1.8 and the linked-eBPF AOT image on 4-vCPU KVM guests, stock workloads paid between 1.4% and 14.2%:

| Workload | Linked eBPF (AOT) vs. native |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching itself leaves a measurable footprint. Under a stress run of 4,000 live switches, the AOT kernel completed 656,769 operations compared to 816,749 on native. Across 100 live `virtio-net` switches spaced two seconds apart, the median packet gap was 26.4 ms and the maximum gap was 51.9 ms; in the 12-patch PostgreSQL update stream, the median publication pause was 87 ms. A host running one homogeneous workload with no need for per-service kernel changes gains nothing from paying up to 14.2% on nginx. The design pays off only when live replacement or per-tenant specialization outweighs that baseline tax.

## Keeping two versions coherent over shared memory

Running two versions of `ext4` or a syscall side by side on one kernel creates a direct hazard: both versions touch the same inodes, sockets, and page tables. If an operation entered under version A and jumped midway into version B, or if rollback freed old code while a callback still pointed to it, shared kernel state would corrupt quickly.

eBPFOS ties version selection to operation boundaries. A commit updates the controller's bindings and selector rule in one step, while operations already in flight or queued retain the selection captured when they entered. Rollback detaches the publication for future entries and lets active operations drain on the old code before reclamation.

To check that mechanism independently of runtime tests, the repository ships a standalone Lean 4 model in [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) (164 files, about 30,000 lines, 1,704 theorems and lemmas, zero `sorry`, and no external proof dependencies). Over the modeled switch controller, migrating logical threads, and shared TSO memory, the proofs establish four properties: each logical operation executes under one consistent configuration, each scope behaves as its own consistent system, scopes interact only through declared shared data, and detaching a publication restores the prior selection cleanly. Those theorems cover the model rather than the C and JIT binaries themselves; [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) lists the exact implementation assumptions bridging the two.

## Current limits

eBPFOS is a research prototype with four clear boundaries today.

Roughly 30% to 34% of the kernel still runs in the trusted tier rather than passing the verifier. A container asking for a verified view benefits only along verified paths, so operators should inspect actual load output and verifier logs rather than relying on catalog annotations.

Scoped version selection shares kernel memory and objects across all processes on the host. Running different code versions per cgroup or process tree isolates code selection while leaving hardware and hypervisor isolation to VMs.

Detaching a publication with `ebpfos rollback` restores code selection for subsequent calls, leaving already-committed file writes and application state intact. Old code stays resident until in-flight operations and callbacks drain.

The current prebuilt release targets x86-64 on a pinned Linux 7.1.8 kernel, and every component compiles against the BTF and catalog of a matching kernel build. Porting the kernel integration to Linux 7.5 is underway to cut verifier refusals on unmodified C, while non-x86 architectures remain future work.

## Try it

On an x86-64 Linux machine with Python 3.12+, LLVM 18, QEMU, and `/dev/kvm`, you can boot the prebuilt release bundle and run the minimal cgroup example without compiling Linux from source:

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

The `hello` example changes `__x64_sys_getpgid` for one worker inside a fresh cgroup so `getpgid(0)` returns `63001`, then rolls the publication back. The worker inside the cgroup sees `0 -> 63001 -> 0`, while a peer process outside the cgroup sees `0` throughout on the same kernel. Inside a running guest, the same lifecycle is `ebpfos publish` and `ebpfos rollback`, and `ebpfos mcp` exposes those commands as MCP tools.

All source code, prebuilt images, Lean proofs, and per-experiment records live at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).