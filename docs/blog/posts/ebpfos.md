---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: What happens when you compile every C function of Linux into an eBPF component so a running kernel can swap code per service? Measurements on Linux 7.1.8 show 66% to 70% verify, 91.8% replace live with no pre-wired hook, and baseline execution costs 1.014x to 1.142x native.
---

# Can You Compile All of Linux Into eBPF, and Replace Any Function Live?

Put a web server, PostgreSQL, and Redis on the same Linux machine, and they share one kernel image. When you upgrade a subsystem, every tenant takes the change together. In our test runs, swapping a newer upstream `ext4` implementation into a running guest raised static HTTP throughput by 1.3%, while PostgreSQL dropped by 5.8% and Redis dropped by 3.4% to 4.0% on the exact same machine. Today you either accept the regression everywhere or refuse the upgrade everywhere. Standard eBPF hooks such as `sched_ext`, `struct_ops`, and cgroup programs let you customize behavior per workload only where kernel maintainers wired an extension point in advance. Kernel livepatching can reach arbitrary functions, but it applies machine-wide and runs unverified C.

We built [eBPFOS](https://github.com/eunomia-bpf/ebpfos) to test what happens when you invert that model. Instead of attaching small eBPF programs around a monolithic C kernel, eBPFOS compiles Linux's own C source straight into eBPF components, runs the in-kernel verifier and JIT at build time, links the resulting machine code into the boot image, and lets the running kernel publish a new version of almost any function for a single machine, process tree, cgroup, object, or request while neighboring workloads keep the old version.

Across four Linux 7.1.8 configurations covering 22,217 to 31,692 C functions, every function compiles to an eBPF program, 66.2% to 70.0% pass the in-kernel verifier, and 91.5% to 91.8% can be replaced and rolled back live with no prepared hook. The capability is not free. Running the unspecialized kernel as linked eBPF costs 1.014x (Redis GET) to 1.142x (nginx) of native Linux, and about a third of the kernel still falls back to an unverified trusted tier today. The rest of this post walks through what actually runs in the booted image, where the verifier stops, when scoped replacement earns back its baseline tax, and where the limits sit.

<!-- more -->

## What actually runs in the booted kernel

Hand-rewriting a Linux kernel in restricted eBPF C would freeze it on one release. eBPFOS instead starts from the upstream Clang LTO build of Linux 7.1.8, so struct layouts and kernel behavior match the original source. A component compiler turns each C function into an eBPF program and groups entry functions with their private helpers and storage into components keyed by BTF types. Figure 1 outlines the flow from build-time compilation to concurrent scoped versions inside one running kernel.

![Build-time compilation of Linux 7.1.8 into eBPF components and run-time version selection per scope](imgs/ebpfos-overview.svg)

Parts of a kernel cannot be expressed in standard eBPF instructions: hardware entry paths, privileged control registers, TLB flushes, and inline assembly. Rather than leaving whole subsystems in plain C, eBPFOS represents those individual machine instructions as KOperations. Each KOperation pairs one native instruction with an eBPF proof sequence that describes its effect so the verifier can check it before the JIT emits the machine instruction in its place.

Verification and JIT compilation happen ahead of time during the kernel build, and the emitted code is linked directly into the boot image. Ordinary execution paths therefore run native machine code with no bytecode interpreter and no dispatch check on unpatched calls. On the largest configuration (`04-isolation`), 31,691 of 31,692 C definitions run as linked eBPF from boot, leaving one native function; the resulting `bzImage` grows from 5.0 MB (`native`) to 6.5 MB (`aot`), and `vmlinux` grows from 153 MB to 177 MB.

After boot, `ebpfos publish` loads a newly built component beside the running code and binds it to a scope: the whole machine (`global`), a process or process tree (`pid`), a cgroup (`cgroup`), a kernel object (`object`), or selected requests inside one application. Calls inside a component remain direct BPF calls, and cross-component calls bind at publication time by symbol, BTF type, and type version. Detaching the publication with `ebpfos rollback` restores the earlier selection for new calls while applications stay up.

## Where the verifier actually stops

Compiling unmodified kernel C to eBPF bytecode is the easy half; getting the in-kernel verifier to accept it is where the real boundary appears. eBPFOS tracks that boundary explicitly per function instead of hiding it. A function that passes the verifier under its load contracts enters the verified tier; one that does not is marked trusted, meaning verification was skipped and recorded as skipped in both the catalog and load logs.

| Kernel configuration | C functions | Compiled to eBPF | Passed verifier | Replaced and restored live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In `04-isolation`, the 29,094 live-replaceable definitions split cleanly into 19,094 verified functions and 10,000 trusted functions. Every one of them can be replaced and restored in a live transaction without a pre-existing hook.

The refusal histogram from the [04-isolation census](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md) is more revealing than the headline percentage. Most engineers assume unbounded kernel loops are what break eBPF verification. In practice, loop bounds rejected only 17 definitions across all 31,692 functions. The failures pile up in three memory-tracking classes instead: pointer provenance lost across casts or nullable RCU pointers accounts for 3,684 refusals (`R1 invalid mem access 'rcu_ptr_or_null_'`), offset bounds on read-only memory account for 1,367, and tight memory-size bounds account for 1,358. Smaller buckets follow for sleepable versus non-sleepable context mismatches (342, such as calling `_copy_from_user`), genuine C recursion (208, such as `__nla_validate_parse`), stack spills (87), and reference ownership (75).

That distribution explains why compiler lowering and verifier improvements matter far more than hand-annotating loops, and why we are currently porting the kernel integration to Linux 7.5 to sit on top of upstream's new dataflow fixpoint verifier rather than stacking workarounds onto 7.1.8.

## When scoped replacement pays back the cost

Once any function can be swapped per scope, two very different kinds of changes become practical on a shared host. All measurements below come from 4-vCPU KVM guest runs linked from the [public records](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

The first kind is a verified fast path scoped strictly to one network service while an unchanged nginx instance shares the same kernel under load. Because the component is scoped to the target service and verified at load time, the neighbor keeps its stock kernel path untouched.

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes from record |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Scoped to BIND only |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency in single-guest run |
| Apache (static HTTP) | **11.0x** | 13.45x when running alone |
| Memcached GET | **2.9x** | Scoped to Memcached only |
| Redis GET | **2.5x** | p99 dropped from 2.6-2.9 ms to 0.58-0.85 ms |

Scoping also reaches inside a single process. In an nginx per-request experiment, selecting a specialized kernel path only for matching requests served 994,872 byte-checked responses and lifted throughput on selected requests by 296.6%.

The second kind is replacing internal kernel code where no upstream hook exists at all. Compiling an upstream `ext4` into 692 components replaced 800 entries and 36 operations tables of the running file system with zero errors, letting HTTP adopt the newer version (+1.3%) while PostgreSQL (-5.8%) and Redis (-3.4% to -4.0%) stay on the old one. Swapping in Linux v7.2-rc1's `virtio-net` (101 programs) over a running v7.1.8 driver improved HTTP throughput by 4.4% and trimmed p99 latency by 4.6%. Publishing 12 upstream fixes one after another under live PostgreSQL traffic completed 200,179 transactions with zero failures and an 87 ms median publication pause.

Scoping is equally useful when a change helps one workload and hurts another. A PostgreSQL-only scheduler wakeup component moved throughput from 34,113.83 to 40,502.67 TPS, and a per-process `mmap_min_addr` component let the chosen process map page zero in 7 of 7 boots while its peer stayed blocked in 0 of 7. In a self-tuning experiment where a workload modified the BPF map ID allocator strictly inside its own scope, an LLVM build finished 40.9 s faster and a Linux kernel build finished 1.57 s faster, whereas an `npm test` run slowed down by 19.2 s. Scoped publication lets you keep the change where it wins and roll it back where it loses.

Containers can also ask for a view restricted to verified code along their paths. In that experiment, 1,368 of 2,218 path definitions verified, nginx kept 69.9% and PostgreSQL kept 93.3% of native throughput (compared with 7.3% for nginx on gVisor), and publishing a fixed `clone_mnt` inside the view made an upstream test pass 6/6 inside the container while remaining 1/6 outside.

## The baseline bill

You only know whether a mechanism is worth using once you see what it costs when you are not running a specialized fast path. Across ten alternating pairs of native Linux 7.1.8 and the linked-eBPF AOT image on 4-vCPU KVM guests, stock workloads paid between 1.4% and 14.2%:

| Workload | Linked eBPF (AOT) vs. native |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching itself also has a measurable footprint. Under a stress run of 4,000 live switches, the AOT kernel completed 656,769 operations compared to 816,749 on native. Across 100 live `virtio-net` switches spaced two seconds apart, the median packet gap was 26.4 ms and the maximum gap was 51.9 ms; in the 12-patch PostgreSQL update stream, the median publication pause was 87 ms. If a machine runs one homogeneous workload and never needs per-service kernel changes, paying up to 14.2% on nginx makes no sense. The tradeoff only works when live replacement or per-tenant specialization is worth more than that baseline cost.

## Keeping two versions over shared memory from colliding

Running two versions of `ext4` or a syscall side by side on one kernel raises an obvious hazard: both versions touch the same inodes, sockets, and page tables. If an operation entered under version A and jumped midway into version B, or if rollback freed old code while a callback still pointed to it, shared kernel state would corrupt quickly.

eBPFOS ties version selection to operation boundaries. A commit updates the controller's bindings and selector rule in one step, while operations already in flight or queued retain the selection captured when they entered. Rollback detaches the publication for future entries and lets active operations drain on the old code before reclamation.

To check that design independently of test runs, the repository includes a standalone Lean 4 model in [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) (164 files, about 30,000 lines, 1,704 theorems and lemmas, zero `sorry`, and no external proof dependencies). Over the modeled switch controller, migrating logical threads, and shared TSO memory, the proofs establish four properties: each logical operation executes under one consistent configuration, each scope behaves as its own consistent system, scopes interact only through declared shared data, and detaching a publication restores the prior selection cleanly. Those theorems cover the model rather than the C and JIT binaries themselves; [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) lists the exact implementation assumptions that bridge the two.

## Where this stops applying

eBPFOS is a research prototype, and its limits are concrete.

Roughly 30% to 34% of the kernel still runs in the trusted tier rather than passing the verifier. A container asking for a verified view benefits only along verified paths, so operators need to inspect actual load output and verifier logs instead of assuming every loaded component passed static checks.

Scoped version selection shares kernel memory and objects across all processes on the host. Running different code versions per cgroup or process tree does not create a virtual machine or a hardware isolation boundary.

Detaching a publication with `ebpfos rollback` restores code selection for subsequent calls, without rewinding file writes or other application state already committed. Old code remains in memory until in-flight operations and callbacks drain.

The current prebuilt release targets x86-64 on a pinned Linux 7.1.8 kernel, and every component compiles against the BTF and catalog of a matching kernel build. Porting the kernel integration to Linux 7.5 is underway to reduce verifier refusals on unmodified C, while non-x86 architectures remain future work.

## Try it and inspect the records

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