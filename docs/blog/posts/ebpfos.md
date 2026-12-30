---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: Linux serves every process on a host from one kernel image, forcing machine-wide tradeoffs whenever a subsystem changes. eBPFOS compiles unmodified Linux C functions into verifiable eBPF components so a running kernel can replace any function for one cgroup, process tree, object, or request and roll it back without rebooting.
---

# eBPFOS: Turning All of Linux into Dynamically Composable eBPF Components

Every container, database, web server, and background job on a Linux host shares a single kernel image. That architecture keeps the operating system coherent, yet it forces an all-or-nothing choice whenever kernel behavior needs to change. When we replaced the running `ext4` implementation on a test guest with a newer upstream version, static HTTP throughput rose by 1.3%, while PostgreSQL dropped by 5.8% and Redis dropped by 3.4% to 4.0% on the exact same machine. A kernel change that helps one tenant often hurts its neighbor, and standard Linux only allows per-workload customization at extension points prepared in advance, such as `sched_ext`, `struct_ops`, or cgroup BPF hooks.

[eBPFOS](https://github.com/eunomia-bpf/ebpfos) explores a different structure. Instead of attaching small eBPF programs to fixed hooks around a monolithic C kernel, eBPFOS compiles Linux's own C source into eBPF components, checks them with the in-kernel verifier, links the JIT-compiled code into the boot image, and lets the running kernel publish a new version of any component for a single machine, process tree, cgroup, object, or request while every other workload keeps its existing version.

Across four full Linux 7.1.8 configurations ranging from 22,217 to 31,692 C functions, every function compiles to an eBPF program, 66.2% to 70.0% pass the in-kernel verifier, and 91.5% to 91.8% can be replaced and restored live with no pre-wired hook. Running the full kernel as linked eBPF costs 1.014x (Redis GET) to 1.142x (nginx) of a native build, while targeted verified components can accelerate a single service by 2.5x to 14.0x beside an unchanged neighbor.

<!-- more -->

## Why hooks and livepatch leave a gap

Engineers already have two ways to change kernel behavior on a running Linux machine, and each solves only half of the problem.

The first is traditional eBPF extensibility. Hooks like `xdp`, `tc`, `cgroup`, `struct_ops`, and `sched_ext` provide strong static safety through the in-kernel verifier and can sometimes be scoped to an interface or cgroup. Their limit is coverage: a hook only exists where kernel maintainers explicitly designed, reviewed, and plumbed an interface. If the behavior you want to specialize sits inside `ext4`, `virtio-net`, `clone_mnt`, a syscall entry, or an internal ID allocator, no hook is waiting there.

The second is kernel livepatching (`ftrace` or `klp`) and loadable kernel modules. They can reach arbitrary kernel functions, including functions nobody expected to customize. Their limit is both scope and safety: a livepatch changes code for the entire machine at once, and a module runs unverified C inside ring 0.

The missing capability sits at the intersection of the two: **arbitrary function coverage** combined with **in-kernel verification** and **per-scope version selection** on one shared kernel.

## How eBPFOS turns Linux into composable eBPF components

eBPFOS splits the work into a build-time compilation pipeline and a runtime scoped publication mechanism. Figure 1 summarizes the end-to-end flow from unmodified Linux C source to concurrent scoped versions inside one running kernel.

![eBPFOS build-time compilation to eBPF components and run-time scoped version selection across one Linux kernel](imgs/ebpfos-overview.svg)

### 1. Compiling unmodified Linux C to eBPF components

A kernel repository has tens of thousands of C functions written for GCC or Clang, not for the eBPF verifier. Hand-rewriting them would lock the project to a frozen fork. eBPFOS therefore compiles Linux 7.1.8 C source as written through a whole-program LTO pipeline. Each C function becomes an eBPF program, and the component compiler groups entry functions with their private helpers and storage into self-contained components keyed by BTF types.

Hardware entry paths, inline assembly, and privileged instructions that have no direct eBPF equivalent are handled through **KOperations**: single machine instructions paired with an eBPF proof sequence that states their semantics. The verifier checks the proof sequence, and the JIT emits the corresponding native instruction in its place.

### 2. Build-time verification, JIT linking, and explicit tiers

Every compiled program goes through the in-kernel eBPF verifier and JIT compiler at build time, and the resulting native code is linked directly into the boot image. Because verification and code generation finish ahead of time, ordinary execution paths pay zero runtime interpreter or dispatch checks.

Not every kernel function passes static verification today, and eBPFOS records that boundary explicitly instead of hiding it behind a single label. Every component entry carries one of three tiers:

- **Verified**: the in-kernel verifier accepted the program under its load contracts.
- **Trusted**: proof checking was skipped and recorded as skipped in the component catalog and load output.
- **Native**: the original machine-code implementation remains in use.

The table below shows build, verification, and live-replacement coverage across four Linux 7.1.8 configurations from the public [eBPFOS measurement records](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

| Kernel configuration | C functions | Compiled to eBPF | Passed in-kernel verifier | Replaced and restored live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In the largest configuration (`04-isolation`), 31,691 of 31,692 functions run as linked eBPF in the booted kernel, 20,980 pass the verifier, and 29,094 (91.8%) can be replaced and rolled back while the kernel is live.

### 3. Scoped publication and rollback without rebooting

Once the kernel is running, `ebpfos publish` loads a new version of a component alongside the existing one and attaches it to a selector rule. Calls inside a component remain direct BPF calls; calls across components bind at publication time by BTF type and version.

Supported scopes cover five granularities:

- **Whole machine (`global`)**: every process uses the published version.
- **Process or process tree (`pid`)**: one process or its descendants select the new code.
- **Cgroup (`cgroup`)**: one container or service group adopts the change while sibling cgroups keep the original version.
- **Kernel object (`object`)**: an object-aware component binds a version to a specific kernel object.
- **Per request**: a single application can route selected requests through a specialized component version while serving ordinary traffic on the default path.

Detaching a publication with `ebpfos rollback` restores the previous selection immediately while applications continue serving requests.

## Keeping concurrent kernel versions coherent

Running two versions of a file system, network driver, or syscall side by side on one machine raises an obvious systems question: both versions still share the same kernel memory, inodes, sockets, and page tables. What prevents an operation that started under version A from jumping mid-flight into version B, or leaking uncoordinated private state across scopes?

eBPFOS models scoped live replacement in a standalone Lean 4 development ([`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal), 164 files, roughly 30,000 lines, 1,704 theorems and lemmas, zero `sorry`, and no external proof dependencies). In that model, a commit updates the controller bindings and selector rule in a single step while active and queued operations retain the configuration captured when they entered. From that mechanism, the Lean model proves four operational guarantees:

1. **One configuration per logical operation**: once an operation enters, it completes under one consistent version instead of straddling an upgrade boundary.
2. **Each scope behaves as its own system**: within a scope, calls observe a coherent set of component bindings.
3. **Cross-scope interaction stays on declared shared data**: one scope only affects another through explicit shared kernel state, not accidental code coupling.
4. **Clean rollback of selection**: detaching a publication restores the earlier binding for subsequent operations while in-flight work drains safely.

The Lean proof establishes these guarantees for the formal model of the switch controller, selector, and shared TSO memory; its documentation explicitly lists the implementation assumptions that connect the running kernel to the model.

## What becomes possible when any kernel function is replaceable

All measurements below come from recorded 4-vCPU KVM guest runs linked from the [eBPFOS repository](https://github.com/eunomia-bpf/ebpfos#use-cases).

### Verified per-service fast paths

When a network server runs beside an unchanged nginx neighbor under load, publishing a verified kernel fast-path component strictly for that service's scope produces large throughput and tail-latency gains without touching the neighbor's kernel path:

| Service (verified component, co-located with nginx) | Throughput vs. native Linux | Additional recorded metric |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Verified path scoped to BIND |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency in single-guest example |
| Apache (static HTTP) | **11.0x** | **13.45x** when running alone |
| Memcached GET | **2.9x** | Verified path scoped to Memcached |
| Redis GET | **2.5x** | p99 latency reduced from 2.6-2.9 ms to 0.58-0.85 ms |

Fine-grained selection works even inside one process. In a per-request HTTP experiment inside a single nginx instance, eBPFOS served 994,872 byte-checked responses while increasing throughput on selected requests by **296.6%**.

### Live subsystem upgrades, rolling fixes, and verified views

Several capabilities depend on replacing arbitrary internal kernel functions rather than calling pre-existing hooks:

- **Whole upstream file system swap**: An upstream-sourced `ext4` built as 692 components replaced 800 entries and 36 operations tables in the running `ext4` with zero errors. Because HTTP gained 1.3% while PostgreSQL lost 5.8% and Redis lost 3.4% to 4.0%, scoping lets each service choose its preferred `ext4` version on the same host.
- **Whole upstream driver swap**: Loading `virtio-net` from Linux v7.2-rc1 (101 programs) over the running v7.1.8 driver improved HTTP throughput by 4.4% and reduced p99 latency by 4.6%.
- **Continuous stream of upstream fixes**: Twelve upstream fixes were published sequentially under active PostgreSQL traffic across 200,179 transactions with zero failures and an **87 ms** median publication pause.
- **Verified view for a container**: Restricting a container's view to verified paths verified 1,368 of 2,218 definitions along its execution paths. Inside the view, nginx reached 69.9% and PostgreSQL reached 93.3% of native throughput (compared with 7.3% for nginx on gVisor). Publishing a fixed `clone_mnt` inside the view made an upstream test pass 6/6 inside the container while remaining 1/6 outside.
- **Per-process policy and scheduler tuning**: Scoping a `mmap_min_addr` change allowed page-zero mapping for the selected process in 7 of 7 boots and 0 of 7 for its peer. Scoping a PostgreSQL scheduler wakeup component raised throughput from 34,113.83 to 40,502.67 TPS.
- **Self-tuning workload scope**: Giving an automated workload permission to modify the BPF map ID allocator inside its own scope cut an LLVM build by 40.9 s and a kernel build by 1.57 s, while slowing an `npm test` workload by 19.2 s, illustrating why per-scope rollout and fast rollback matter.

## What it costs

Compiling an entire Linux kernel into linked eBPF components is not free, so it helps to look at the baseline overhead directly rather than only at specialized fast paths.

Over ten alternating native-vs-AOT pairs on 4-vCPU KVM guests, running the stock kernel as linked eBPF cost:

| Workload | Linked eBPF (AOT) relative cost vs. native |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching overhead is similarly concrete. Under a high-frequency stress test of 4,000 live switches, the AOT kernel completed 656,769 operations compared to 816,749 on native; across 100 live `virtio-net` switches spaced two seconds apart, the median packet gap was 26.4 ms and the maximum gap was 51.9 ms. For an unspecialized workload that never needs live replacement, you pay a 1.4% to 14.2% baseline tax for the ability to replace almost any function on demand.

## Try it in five minutes

You can boot a prebuilt eBPFOS image and test scoped publication and rollback on any x86-64 Linux host with Python 3.12+, LLVM 18, QEMU, and `/dev/kvm`, without compiling the kernel from source:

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

The `hello` example replaces `__x64_sys_getpgid` for a worker inside a fresh cgroup so `getpgid(0)` returns `63001`, then rolls the publication back. Across the run, the scoped worker observes `0 -> 63001 -> 0` while a peer process outside the cgroup observes `0` throughout on the exact same kernel.

Inside a running eBPFOS guest, the day-to-day lifecycle is two commands:

```sh
ebpfos publish change.component --scope cgroup --cgroup /sys/fs/cgroup/demo
ebpfos rollback PUBLICATION_ID
```

The same lifecycle (`fetch`, `component build`, `list`, `publish`, and `rollback`) is also exposed via `ebpfos mcp` for tool-driven automation workflows.

## Honest limits and what comes next

eBPFOS is an open-source research prototype, and knowing where its guarantees stop is just as important as knowing what it unlocks:

- **Architecture and kernel base**: Current release bundles target x86-64 on Linux 7.1.8, and components must be built against the BTF and catalog of a matching kernel build. Work is underway to rebase the kernel integration onto Linux 7.5 to take advantage of its dataflow fixpoint verifier rewrite.
- **Verified vs. trusted boundary**: Roughly 30% to 34% of functions in the full configuration still run in the trusted tier today because unmodified kernel C idioms (complex pointer arithmetic, custom loops, and lock patterns) still exceed what the 7.1.8 verifier can prove. Always check actual load logs rather than assuming every loaded component is verified.
- **Shared state, not a virtual machine**: Scopes select code versions over shared kernel memory. Selecting a component is not an isolation boundary equivalent to a hypervisor or VM.
- **Rollback semantics**: `ebpfos rollback` restores code selection for new calls. It does not rewind file writes or other application state already committed, and detached code remains in memory until in-flight operations complete.

If you want to explore the code, boot the prebuilt release image, inspect the Lean proofs, or test a scoped component of your own, start at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).