---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: Every service on a Linux machine shares one kernel, so a change that helps one workload can slow down another. We compiled all of Linux 7.1.8 into eBPF components so a running kernel can swap almost any function for a single container or process without rebooting, and measured both the gains and the baseline cost.
---

# We Compile All of Linux Into eBPF, and Replace Any Function Live

A Linux server often runs a web server, a database, and a cache side by side, all sharing one kernel. Upgrade one subsystem, and every service on the box takes the change together.

On a test machine running those three workloads together, upgrading `ext4` to a newer upstream version made static HTTP 1.3% faster, while PostgreSQL slowed down by 5.8% and Redis slowed down by 3.4% to 4.0%. With one kernel image, you either live with the slowdown on your databases or give up the upgrade for the web server.

Linux's built-in eBPF can load safety-checked programs inside the kernel, and some hooks apply to a single container or network interface, but only where kernel maintainers built a hook in advance. If the code you want to change lives inside a file system, a network driver, or a syscall handler, no hook is waiting there. Kernel livepatching can replace arbitrary functions, but it switches the whole machine at once and does not check the new code for safety.

We built [eBPFOS](https://github.com/eunomia-bpf/ebpfos) to flip that model around. Instead of plugging small scripts into fixed hooks, it compiles all of Linux 7.1.8's own C functions into eBPF components so a running kernel can replace almost any function for one container, one process, or selected requests. Across four complete builds (22,217 to 31,692 functions), 66% to 70% pass the kernel's safety checker and up to 91.8% can be replaced and rolled back without rebooting. The tradeoff is equally concrete: unmodified workloads run 1.4% to 14.2% slower on this kernel, and about a third of the kernel still cannot pass the checker yet.

<!-- more -->

## Turning Linux functions into replaceable pieces

Rewriting Linux by hand in restricted eBPF C would be hopeless, and the fork would fall behind upstream right away. eBPFOS starts from unmodified Linux 7.1.8 source. During a normal Clang build, a compiler pass turns each C function into its own eBPF program and packs its private helper functions and data together into a component. Figure 1 shows how code moves from the build into multiple versions running side by side on one kernel.

![How eBPFOS compiles Linux 7.1.8 at build time and runs different component versions per container or process on one kernel](imgs/ebpfos-overview.svg)

Some low-level hardware operations, such as cache flushes, control-register access, and inline assembly, cannot be written as plain eBPF instructions. Rather than giving up on whole subsystems, eBPFOS wraps each machine instruction behind a tiny safety stub: the verifier checks what memory the stub declares it will touch, and the code generator then emits the real CPU instruction in that spot.

All of this checking and machine-code generation happens ahead of time during the kernel build, and the result is linked straight into the boot image. When the machine boots, normal code paths execute regular CPU instructions with no interpreter and no extra indirection on unmodified functions. On the largest configuration (31,692 functions), 31,691 functions run as eBPF from boot, and the compressed kernel image grows from 5.0 MB to 6.7 MB.

Once the kernel is running, writing a replacement does not require any special hook boilerplate. You write the target kernel function with its normal C signature. For example, our minimal `hello` demo replaces Linux's `getpgid` syscall handler in five lines of C:

```c
struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return 63001;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

One command (`ebpfos publish`) loads that new version next to the old one and applies it only to a chosen target, such as one cgroup, one process tree, or specific requests inside a single app. Another command (`ebpfos rollback`) detaches it so new calls return to the old version right away, without restarting any service.

## How much of Linux passes the safety checker

Compiling unmodified kernel C into eBPF bytecode works across the whole kernel. Getting the kernel's verifier to prove each function safe is the harder half. eBPFOS tracks that split openly for every function: functions that pass are marked verified, and functions that fail are marked trusted, meaning safety checking was skipped and logged as skipped.

| Kernel build | C functions | Compiled to eBPF | Passed verifier | Replaced and rolled back live |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540 (69.9%) | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794 (70.0%) | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539 (66.8%) | 28,132 (91.5%) |
| `04-isolation` | 31,692 | 31,692 | 20,980 (66.2%) | 29,094 (91.8%) |

In the largest build (`04-isolation`), the 29,094 functions that replace and restore live consist of 19,094 verified functions and 10,000 trusted functions. Most of the remaining 8.2% are not failures of live replacement: 1,967 of them are boot-only setup functions (`__init`) that Linux frees from memory as soon as startup finishes, so there is nothing left in RAM to replace.

Looking at why the remaining functions fail the verifier turns up a surprise. Most people assume unbounded loops in kernel C are what break eBPF verification. Across the 8,165 functions with a recorded verifier refusal in [`04-isolation`](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md), loop bounds rejected only 17.

Nearly four fifths of the failures come from pointer and bounds tracking instead. Kernel C regularly casts pointers across types, follows nullable links, and computes offsets in ways the Linux 7.1.8 verifier loses track of, leaving it unable to tell which memory block a pointer belongs to or how many bytes remain safe to read. Lost pointer origin accounts for 3,684 refusals, offset bounds for 1,367, and memory-size bounds for 1,358. That is why we are currently porting eBPFOS to Linux 7.5, which replaced the old verifier with a much stronger dataflow analyzer.

## What becomes possible when one service can swap its own kernel code

All numbers below come from 4-vCPU KVM guests in our [public test records](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md).

Return to the `ext4` upgrade from the opening. We compiled a newer upstream `ext4` into 692 eBPF components and swapped 800 function entries and 36 operation tables into a running kernel with zero errors. Because the swap can target one container, the web server can take the 1.3% speedup while PostgreSQL and Redis stay on the original `ext4` and avoid their 3.4% to 5.8% regressions.

The same mechanism lets a single busy network server add a verified fast path inside the kernel while an unchanged nginx instance runs right next to it under load:

| Service (verified component, beside loaded nginx) | Throughput vs. native Linux | Notes |
|---|---:|---|
| BIND (DNS over TCP) | **14.0x** | Only BIND uses the new path |
| Unbound (DNS over TCP) | **11.6x** | 3x lower mean latency when run alone |
| Apache (static HTTP) | **11.0x** | 13.45x when run alone |
| Memcached GET | **2.9x** | Only Memcached uses the new path |
| Redis GET | **2.5x** | p99 latency drops from 2.6 to 2.9 ms down to 0.58 to 0.85 ms |

Selection can even narrow down to individual requests inside one nginx process. Routing only selected requests through a specialized kernel path raised their throughput by 296.6% while leaving other requests on the standard kernel, with all 994,872 responses checked byte for byte.

Driver upgrades and rolling bug fixes work under live traffic as well. Swapping Linux 7.2-rc1's `virtio-net` driver (101 programs) over a running 7.1.8 driver raised HTTP throughput by 4.4% and trimmed p99 latency by 4.6%. Applying 12 upstream fixes one after another while PostgreSQL ran 200,179 transactions produced zero failures, with an 87 ms median pause per publish.

Scoping changes to one process also makes speculative kernel tuning much safer. When an automated job tuned a kernel ID allocator strictly inside its own process scope, an LLVM build finished 40.9 seconds faster and a kernel build finished 1.57 seconds faster, while an `npm test` run slowed down by 19.2 seconds. Keeping a tweak where it helps and rolling it back where it hurts turns a risky machine-wide bet into a safe local experiment.

A container that wants tighter kernel safety can also ask to run on verified paths wherever possible. Unlike user-space sandboxes such as gVisor, where intercepting syscalls cut nginx to 7.3% of native speed on the same setup, running verified components inside the kernel keeps most of the speed: 1,368 of 2,218 functions on the container's path passed the verifier, and nginx and PostgreSQL kept 69.9% and 93.3% of native throughput. Publishing an upstream mount fix (`clone_mnt`) strictly to that container made all 6 regression tests pass inside it while processes outside stayed at 1/6.

## What it costs on everyday workloads

Fast paths are only half the bill. Running the stock kernel itself as linked eBPF is slower than native C, and you need to know how much slower before deciding whether live replacement is worth it. Across ten alternating runs on 4-vCPU KVM guests:

| Workload | eBPFOS kernel vs. native Linux |
|---|---:|
| Redis GET | **1.014x** |
| Kernel compilation | **1.030x** |
| PostgreSQL | **1.058x** |
| Redis SET | **1.067x** |
| nginx | **1.142x** |

Switching code live also creates short pauses. Across 100 live `virtio-net` switches spaced two seconds apart, packet delivery paused for a median of 26.4 ms (51.9 ms max). Under a stress test of 4,000 rapid switches in a row, overall throughput dropped by about a fifth (656,769 operations versus 816,749 on native Linux). If a server runs one uniform workload and never needs per-service kernel changes, paying up to 14.2% extra CPU on nginx is a bad deal. The tradeoff only makes sense when live updates or per-service speedups are worth more than that baseline cost.

## Keeping shared memory safe, and where this stops

Running two versions of a file system on one machine means both versions read and write the exact same in-memory files, sockets, and page tables. If a request entered the kernel under the old version and jumped mid-way into the new one, shared state could break quickly.

eBPFOS avoids that split by locking a version to each operation when it starts. Publishing a change updates the selection rule in one step for new calls, while calls already in flight finish on the version they started with. Rolling back works the same way: new calls return to the old version right away, and old code is freed only after active calls drain.

To check this switching logic carefully, we wrote a standalone Lean 4 model in [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) (164 files, 1,704 proved theorems, zero `sorry`) proving that each operation runs under one consistent version, each container sees a coherent view, and rollback restores the earlier choice cleanly. Those proofs check the switching model rather than the compiled C and machine code itself; [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md) spells out the assumptions between the two.

Four clear limits still apply:

- Roughly a third of the kernel remains in the unverified trusted tier today, so you must check real load logs rather than assuming every loaded component passed the verifier.
- Swapping code per container isolates code versions, not kernel memory, so it does not replace virtual machines for security isolation.
- Rolling back restores old code for future calls without undoing file writes that already happened.
- The prebuilt images today only support x86-64 on Linux 7.1.8, while the move to Linux 7.5 is still in progress.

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
ebpfos --bundle "$BUNDLE" component build syscall.c:__x64_sys_getpgid   --catalog catalog.json --out syscall.component
OUT=$(mktemp -d)
ebpfos --bundle "$BUNDLE" vm --image aot --out "$OUT" --command 'python3 run.py'
```

During the run, the worker inside the new cgroup sees `getpgid(0)` change from `0` to `63001` and back to `0` after rollback, while a second process outside the cgroup sees `0` the entire time on the same kernel. Everything, including the source code, prebuilt images, Lean proofs, and raw benchmark logs, is open source at [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos).
