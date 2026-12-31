---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: We compile every C function of Linux 7.1.8 into eBPF components so a running kernel can swap code per service without rebooting. Across four configurations (up to 31,692 functions), 66% to 70% verify, up to 91.8% replace live with no pre-wired hook, and baseline execution costs 1.014x to 1.142x native.
---

# We Compile All of Linux Into eBPF, and Replace Any Function Live

Put a web server, PostgreSQL, and Redis on the same Linux machine, and they share one kernel image. Any kernel change reaches every process at once. When we replaced `ext4` on a test guest with a newer upstream version, static HTTP sped up by 1.3%, while PostgreSQL dropped by 5.8% and Redis dropped by 3.4% to 4.0% on the exact same machine. Today an operator has to accept the regression everywhere or refuse the upgrade everywhere. Standard eBPF hooks like `sched_ext` and `struct_ops` scope changes per workload only where maintainers wired an extension point in advance. Kernel livepatching can reach arbitrary functions, yet changes the whole machine at once without verifying the code.

We built [eBPFOS](https://github.com/eunomia-bpf/ebpfos) to try the opposite design. Instead of attaching small eBPF programs to fixed hooks around a monolithic C kernel, eBPFOS compiles Linux's own C source into eBPF components, verifies and JIT-compiles them at build time into the boot image, and lets the running kernel publish a new version of almost any function for one machine, process tree, cgroup, object, or request while neighboring services keep their version.

Across four Linux 7.1.8 configurations covering 22,217 to 31,692 C functions, every function compiles to eBPF, 66.2% to 70.0% pass the in-kernel verifier, and 91.5% to 91.8% replace and roll back live with no prepared hook. The tradeoff is plain: running the unspecialized kernel this way costs 1.014x (Redis GET) to 1.142x (nginx) of native Linux, and roughly a third of the kernel still falls back to an unverified trusted tier today.

<!-- more -->

## How the kernel builds and switches

Hand-rewriting Linux in restricted eBPF C would strand it on one frozen fork. eBPFOS starts from the upstream Clang LTO build of Linux 7.1.8, keeping struct layouts and kernel behavior identical to the original source. A component compiler turns each C function into an eBPF program and groups entry functions with their private helpers and storage into components keyed by BTF types. Figure 1 shows the path from build-time compilation to multiple scoped versions running side by side.

![Build-time compilation of Linux 7.1.8 into eBPF components and run-time version selection per scope](imgs/ebpfos-overview.svg)

Parts of a kernel cannot be written in standard eBPF instructions, including hardware entry paths, control registers, TLB flushes, and inline assembly. Rather than leaving whole subsystems in plain C, eBPFOS wraps those individual machine instructions as KOperations: each pairs one native instruction with a short eBPF proof sequence stating its effect, so the verifier checks it before the JIT emits the machine instruction in its place.

Verification and JIT compilation finish at build time, and the emitted code links directly into the boot image. Ordinary calls run native machine code with no bytecode interpreter and no extra dispatch check on unpatched paths. On the largest configuration (`04-isolation`), 31,691 of 31,692 functions run as linked eBPF from boot, while `bzImage` grows from 5.0 MB to 6.7 MB.

Once booted, writing a replacement component requires no hook macro, just the target kernel function's own C signature. The `hello` example replaces `__x64_sys_getpgid` in five lines of C:

```c
struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return 63001;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

Running `ebpfos publish` loads a new version beside the existing code and attaches it to a scope: the whole machine, a process tree, a cgroup, a kernel object, or selected requests inside one application. Calls inside a component remain direct BPF calls, and cross-component calls bind at publication time by BTF type and version. Detaching with `ebpfos rollback` restores the previous selection for new calls while services stay up.

## What passes the verifier, and what stops it

Compiling unmodified kernel C to eBPF bytecode succeeds across the whole tree. Getting the in-kernel verifier to accept it is where the real boundary sits, and eBPFOS records that boundary explicitly per function: programs that pass enter the verified tier, while programs that do not enter the trusted tier with skipped checking recorded in both the catalog and load logs.

| Kernel configuration | C functions | Compiled to eBPF | Passed verifier | Replaced and restored live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In `04-isolation`, the 29,094 live-replaceable functions divide into 19,094 verified functions and 10,000 trusted functions. Most of the remaining 8.2% are not live-patching failures: 1,967 of them are `__init` functions that Linux already freed after boot, leaving nothing in memory to patch.

The verifier refusal breakdown in the [04-isolation census](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md) is more surprising than the headline share. Most people expect unbounded loops to dominate kernel verification failures. Across the 8,165 definitions with a recorded verifier refusal diagnostic, loop bounds rejected only 17 functions. Almost four fifths of rejections instead come from memory and pointer tracking: lost pointer provenance across casts or nullable RCU pointers (3,684), offset bounds on read-only memory (1,367), and tight memory-size bounds (1,358), followed by smaller buckets for sleepable context mismatches (342) and C recursion (208). That is why we are porting the kernel integration to Linux 7.5: upstream's new dataflow fixpoint verifier addresses pointer and bound tracking directly instead of layering workarounds onto 7.1.8.

## Where per-service replacement pays off

All measurements below come from 4-vCPU KVM guest runs recorded in [paper-numbers.md](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

One immediate win is publishing a verified kernel fast path strictly for one network service while an unchanged nginx neighbor shares the same kernel under load. The neighbor keeps the stock kernel path untouched while the chosen service runs its verified component:

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Scoped to BIND only |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency alone |
| Apache (static HTTP) | **11.0x** | 13.45x when running alone |
| Memcached GET | **2.9x** | Scoped to Memcached only |
| Redis GET | **2.5x** | p99 latency 2.6 to 2.9 ms down to 0.58 to 0.85 ms |

Scoping reaches inside a single process too. In a per-request nginx test, routing only selected requests through a specialized component served 994,872 byte-checked responses and lifted throughput on those requests by 296.6%.

The other win is changing internal kernel code where no upstream hook exists. Compiling an upstream `ext4` into 692 components replaced 800 entries and 36 operations tables live with zero errors, letting static HTTP take the +1.3% gain while PostgreSQL (-5.8%) and Redis (-3.4% to -4.0%) stay on the original version. Swapping in Linux v7.2-rc1's `virtio-net` (101 programs) over a running v7.1.8 driver improved HTTP throughput by 4.4% and trimmed p99 latency by 4.6%. Publishing 12 upstream fixes one after another under live PostgreSQL traffic completed 200,179 transactions with zero failures and an 87 ms median pause.

Scoping matters most when a change helps one workload and hurts another. In a test where a workload modified the BPF map ID allocator strictly inside its own scope, an LLVM build finished 40.9 s faster and a kernel build finished 1.57 s faster, whereas `npm test` slowed down by 19.2 s. Similarly, a container restricted to a verified view verified 1,368 of 2,218 path definitions while retaining 69.9% of native nginx throughput and 93.3% of native PostgreSQL throughput (compared with 7.3% for nginx on gVisor), and an isolated `clone_mnt` fix passed an upstream test 6/6 inside the view while staying 1/6 outside.

## The cost on ordinary workloads

Specialized fast paths only show one side of the ledger. Across ten alternating pairs of native Linux 7.1.8 and the linked-eBPF image on 4-vCPU KVM guests, unspecialized workloads paid 1.4% to 14.2%:

| Workload | Linked eBPF (AOT) vs. native |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Live switching also carries measurable pauses. Under 4,000 rapid switches, the AOT kernel completed 656,769 operations versus 816,749 on native; across 100 live `virtio-net` switches spaced two seconds apart, the median packet gap was 26.4 ms and the maximum was 51.9 ms. For a host running one uniform workload that never needs per-service kernel changes, paying up to 14.2% on nginx makes no sense. The tradeoff works only when live replacement or per-service specialization outweighs that baseline tax.

## Shared state and current limits

Running two versions of a file system or syscall over the same inodes, sockets, and page tables works only if an operation never splits mid-flight across versions. eBPFOS ties version selection to operation entry: a commit updates bindings and the selector rule in one step, while operations already in flight finish on the version they entered with. Rollback restores the earlier rule for new entries and lets active calls drain before freeing old code.

To check that switching logic independently of runtime tests, [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) contains a standalone Lean 4 model (164 files, about 30,000 lines, 1,704 theorems and lemmas, zero `sorry`, no external proof dependencies). The proofs show that each logical operation runs under one configuration, each scope behaves as its own consistent system, scopes interact only through declared shared data, and rollback restores the earlier selection. Those proofs cover the formal model rather than the C and JIT binaries themselves, and [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) records the assumptions bridging the two.

Four practical limits remain. About 30% to 34% of the full kernel still runs in the trusted tier rather than passing the verifier, so operators must read actual load logs instead of assuming every component is verified. Scopes isolate code versions over shared kernel memory and do not substitute for a VM's hardware security boundary. Rollback restores code selection for future calls without undoing file writes already committed. Finally, current prebuilt images target x86-64 on Linux 7.1.8, and components must match the running kernel's BTF and catalog while the Linux 7.5 port continues.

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

During the run, a worker inside the new cgroup sees `getpgid(0)` change `0 -> 63001 -> 0` across publication and rollback, while a sibling process outside the cgroup sees `0` throughout on the same kernel. Inside a running guest, the lifecycle commands are `ebpfos publish` and `ebpfos rollback`, and `ebpfos mcp` exposes them as MCP tools.

All code, prebuilt images, Lean proofs, and experiment records are at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).