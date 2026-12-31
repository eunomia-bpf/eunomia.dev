---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: Every service on a Linux machine shares one kernel, so a change that helps one workload can slow down another. We compiled all of Linux 7.1.8 into eBPF components so a running kernel can swap almost any function for a single container or process without rebooting, and measured both the gains and the baseline cost.
---

# We Compile All of Linux Into eBPF, and Replace Any Function Live

Every web server, database, and cache on a Linux machine runs on the same kernel. When you upgrade a part of that kernel, every service takes the change together. On a test machine running three workloads side by side, upgrading the `ext4` file system to a newer upstream version made static HTTP 1.3% faster, while PostgreSQL slowed down by 5.8% and Redis slowed down by 3.4% to 4.0%. With one kernel image, you either live with the slowdown on your databases or give up the upgrade for the web server.

Linux already lets you run small, safety-checked eBPF programs inside the kernel, and some hooks can target a single container or network interface. The catch is that a hook only exists where kernel maintainers built one in advance. If the code you want to change sits inside `ext4`, a network driver, or a syscall handler, no hook is waiting there. Kernel livepatching can replace almost any function, but it switches the whole machine at once and does not check the new code for safety.

We built [eBPFOS](https://github.com/eunomia-bpf/ebpfos) to see what happens when you flip this around. Instead of plugging small eBPF scripts into a few fixed hooks, eBPFOS compiles Linux's own C functions into eBPF programs, checks and compiles them into machine code when building the kernel image, and lets the running kernel swap a new version of almost any function for one container, process, or request while everything else keeps running the old code.

Across four full Linux 7.1.8 builds ranging from 22,217 to 31,692 C functions, every function compiles to eBPF, 66% to 70% pass the kernel's safety checker (the verifier), and up to 91.8% can be replaced and rolled back while the machine is running. The catch is just as concrete: running an ordinary Linux kernel built this way adds 1.4% to 14.2% overhead on everyday workloads, and about a third of the kernel still cannot pass the verifier yet.

<!-- more -->

## Turning Linux functions into replaceable pieces

Rewriting Linux by hand in restricted eBPF C would be hopeless, and the fork would immediately fall behind upstream. eBPFOS starts from a normal Clang build of unmodified Linux 7.1.8. A compiler pass turns each C function into its own eBPF program and packs related helper functions and private data together into a component. Figure 1 shows how code moves from the build into multiple versions running side by side on one kernel.

![How eBPFOS compiles Linux 7.1.8 at build time and runs different component versions per container or process on one kernel](imgs/ebpfos-overview.svg)

Some low-level hardware operations, such as flush instructions, control registers, and inline assembly, cannot be written as ordinary eBPF instructions. Rather than leaving whole subsystems in plain C, eBPFOS wraps each of those single machine instructions with a tiny eBPF check that describes what it touches. The safety checker verifies that description, and the code generator then emits the real hardware instruction in its place.

All of this checking and machine-code generation happens ahead of time during the kernel build, and the result is linked straight into the boot image. When the machine boots, normal code paths execute regular CPU instructions with no interpreter and no extra checks slowing them down. On the largest configuration (31,692 functions), 31,691 functions run as eBPF from boot, and the compressed kernel image grows from 5.0 MB to 6.7 MB.

Once the kernel is running, writing a replacement does not require any special hook boilerplate. You write the target kernel function with its normal C signature. For example, our minimal `hello` demo replaces Linux's `getpgid` syscall handler in five lines of C:

```c
struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return 63001;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

One command (`ebpfos publish`) loads that new version next to the old one and applies it only to a chosen target, such as one cgroup, one process tree, or even specific requests inside a single app. Another command (`ebpfos rollback`) detaches it so new calls return to the old version immediately, without restarting any service.

## How much of Linux passes the safety checker

Compiling unmodified kernel C into eBPF bytecode works across the whole kernel. Getting the kernel's verifier to prove each function safe is the harder half. eBPFOS tracks that split openly for every function: functions that pass are marked verified, and functions that fail are marked trusted, meaning safety checking was skipped and logged as skipped.

| Kernel build | C functions | Compiled to eBPF | Passed verifier | Replaced and rolled back live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In the largest build (`04-isolation`), the 29,094 functions that replace and restore live consist of 19,094 verified functions and 10,000 trusted functions. Most of the remaining 8.2% are not failures of live replacement: 1,967 of them are boot-only setup functions (`__init`) that Linux deletes from memory as soon as the machine finishes starting, so there is nothing left in RAM to replace.

Looking at why the remaining functions fail the verifier turns up a surprise. Most people assume unbounded loops in kernel C are what break eBPF verification. Across the 8,165 functions with a recorded verifier refusal in `04-isolation`, loop bounds rejected only 17. Nearly four fifths of the failures come from pointer and bounds tracking instead: kernel C casts pointers, follows nullable links, and computes offsets in ways the Linux 7.1.8 verifier loses track of (3,684 failures from lost pointer origin, 1,367 from offset bounds, and 1,358 from memory-size bounds). That is why we are currently porting eBPFOS to Linux 7.5, which replaced the old verifier with a much stronger dataflow analyzer.

## What becomes possible when one service can swap its own kernel code

All numbers below come from 4-vCPU KVM guests in our [public test records](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

Return to the `ext4` upgrade from the opening. We compiled a newer upstream `ext4` into 692 eBPF components and swapped 800 function entries and 36 operation tables into a running kernel with zero errors. Because the swap can target one cgroup, the web server can take the 1.3% speedup while PostgreSQL and Redis stay on the original `ext4` and avoid their 3.4% to 5.8% regressions.

The same mechanism lets a single busy network server add a verified fast path inside the kernel while an unchanged nginx instance runs right next to it under load:

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Only BIND uses the new path |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency when run alone |
| Apache (static HTTP) | **11.0x** | 13.45x when run alone |
| Memcached GET | **2.9x** | Only Memcached uses the new path |
| Redis GET | **2.5x** | p99 latency drops from 2.6 to 2.9 ms down to 0.58 to 0.85 ms |

Selection can even narrow down to individual requests inside one nginx process: routing only selected requests through a specialized kernel path served 994,872 byte-checked responses and increased throughput on those requests by 296.6%.

Live replacement also reaches drivers, rolling bug fixes, and risky tuning experiments. Swapping Linux 7.2-rc1's `virtio-net` driver (101 programs) over a running 7.1.8 driver raised HTTP throughput by 4.4% and trimmed p99 latency by 4.6%. Publishing 12 upstream fixes one after another while PostgreSQL ran 200,179 transactions produced zero failures, with an 87 ms median pause per publish. And when an automated job tuned a kernel ID allocator strictly inside its own process scope, an LLVM build finished 40.9 seconds faster and a kernel build finished 1.57 seconds faster, while an `npm test` run slowed down by 19.2 seconds. Being able to keep a kernel tweak for one workload and roll it back for another turns a risky machine-wide bet into a safe local experiment.

Containers can also ask for a kernel view limited to verified code on their paths. In our test, 1,368 of 2,218 path functions verified, nginx kept 69.9% and PostgreSQL kept 93.3% of native speed (compared with 7.3% for nginx inside gVisor), and an isolated `clone_mnt` bug fix passed an upstream test 6/6 inside that container while staying 1/6 outside.

## What it costs on everyday workloads

Fast paths are only half the bill. Running the stock kernel itself as linked eBPF is slower than native C, and you need to know how much slower before deciding whether live replacement is worth it. Across ten alternating runs on 4-vCPU KVM guests:

| Workload | eBPFOS kernel vs. native Linux |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching code live also creates short pauses: across 100 live `virtio-net` switches spaced two seconds apart, packet delivery paused for a median of 26.4 ms (51.9 ms max), and under 4,000 rapid switches the eBPF kernel completed 656,769 operations versus 816,749 on native. If a server runs one uniform workload and never needs per-service kernel changes, paying up to 14.2% extra CPU on nginx is a bad deal. The tradeoff only makes sense when live updates or per-service speedups are worth more than that baseline cost.

## Keeping shared memory safe, and where this stops

Running two versions of a file system on one machine means both versions read and write the exact same in-memory files, sockets, and page tables. If a request entered the kernel under the old version and jumped mid-way into the new one, shared state could break quickly.

eBPFOS avoids that split by locking a version to each operation when it starts. Publishing a change updates the selection rule in one step for new calls, while calls already in flight finish on the version they started with. Rolling back works the same way: new calls return to the old version right away, and old code is freed only after active calls drain. To check this switching logic carefully, we wrote a standalone Lean 4 model in [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) (164 files, 1,704 proved theorems, zero `sorry`) proving that each operation runs under one consistent version, each container or process sees a coherent view, and rollback restores the earlier choice cleanly. Those proofs check the design model rather than the compiled C and machine code itself; [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) spells out the assumptions between the two.

Four clear limits still apply. Roughly a third of the kernel remains in the unverified trusted tier today, so you must check real load logs rather than assuming every loaded component passed the verifier. Swapping code per container is not a virtual machine: all processes still share the same kernel memory, so it does not replace VM security isolation. Rolling back restores old code for future calls without undoing file writes that already happened. Finally, the prebuilt images today only support x86-64 on Linux 7.1.8, while the move to Linux 7.5 is still in progress.

## Try it in five minutes

If you have an x86-64 Linux host with Python 3.12+, LLVM 18, QEMU, and `/dev/kvm`, you can boot a prebuilt image and watch a single cgroup swap and roll back `getpgid(0)` without compiling Linux from source:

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

During the run, the worker inside the new cgroup sees `getpgid(0)` change from `0` to `63001` and back to `0` after rollback, while a second process outside the cgroup sees `0` the entire time on the same kernel. Everything, including the source code, prebuilt images, Lean proofs, and raw benchmark logs, is open source at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).