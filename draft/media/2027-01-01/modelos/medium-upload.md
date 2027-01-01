---
date: 2026-12-30
slug: modelos
description: Dedicated GPU hosts serve large language models through processes, CUDA contexts, and a driver that knows nothing about models. ModelOS is a standalone Rust operating system that makes the model itself the unit the kernel manages, so parking and waking a 27B model becomes a page-table operation instead of a process restart. This post explains where Linux serving loses time and memory, how ModelOS is built, and where the design stops applying.
---

# ModelOS: what if the operating system managed models instead of processes?

# ModelOS: what if the operating system managed models instead of processes?

> **TL;DR:** [ModelOS](https://github.com/yunwei37/modelos) ([arXiv:2612.35986](https://arxiv.org/abs/2612.35986)) is a standalone Rust operating system that drives an NVIDIA GPU directly from ring 0 and makes the model itself the kernel's unit of management. On a 32 GiB RTX 5090, parking and waking a 27B model from host RAM drops to 0.98 s round trip (12.5x faster than vLLM Sleep Level 1), and six oversubscribed models hit 83.7% SLO attainment on bursty traffic. The tradeoff is a single trust domain that relies on an outer VM for multi-tenancy, per-board GPU boot tapes, and per-family model bindings.

Picture one host with a single 32 GiB GPU serving six models whose weights add up to 34.9 GiB, or a coding agent pausing for several seconds between turns while its KV cache stays pinned in VRAM (95.4% idle across 393 production sessions we measured).

Serving engines have improved scheduling and KV paging, yet the OS underneath still manages processes, anonymous pages, and files behind a vendor driver. ModelOS removes that split by booting straight into the model and treating weights, KV state, and relocatable GPU programs as kernel objects.

<!-- more -->

## Two layers that cannot see each other

Today, resource management on a serving host is split between two layers.

The OS and the GPU kernel driver own the hardware that matters: physical memory, GPU page tables, replayable page faults, access counters, copy engines, and NVMe queues. They have no idea what any of that memory means. A page holding a KV block for an idle agent session looks the same as a page holding the weights of the model that is decoding right now.

The serving framework knows exactly what each tensor is. It understands KV blocks, prefix trees, and which MoE experts a token will route to. It cannot touch the hardware directly, though. It works through a per-process CUDA context and through CUDA graphs whose kernels are bound to fixed virtual addresses.

Many costs follow from that split. Each process carries its own CUDA context, driver arenas, and allocator state, which together consumed more than 2.5 GiB of VRAM in our measurements, memory that could have held KV for a longer context. Linux unified memory can oversubscribe VRAM, but the driver migrates pages without knowing which tensors are hot, and in our tests blind migration ran 10.7 to 12.8 times slower than explicit pinned DMA of the same data. Sleep modes park a model inside its own process, so the parked state is tied to that CUDA context, and a captured graph has to be recaptured or patched when the memory layout changes. Static reservations waste memory as well: when we replayed 32 Azure Functions traces as models with fixed per-process reservations, the reserved VRAM sat idle 99.1% of the time on average.

![Left: driver-managed unified memory versus explicit DMA. Right: the share of reserved VRAM and agent KV memory that sits idle](https://eunomia.dev/_content-assets/docs/blog/posts/imgs/modelos-motivation.png)

None of these is a bug in a particular engine. The engine is asking the OS for things the OS was never designed to understand.

## Why a model can be an OS abstraction

Making the model a kernel object would be a bad idea for an arbitrary program. Programs have unpredictable control flow, and the kernel has to isolate them from each other. A large model is different in a useful way. It runs a fixed compute graph over compiled GPU kernels, and everything else it touches, including weights, prompts, and KV blocks, is passive data.

That property lets ModelOS check a model once, at load time, instead of policing it at every step. When a model is loaded, the kernel verifies the package structure, the digests of the compiled operator binaries, and the memory layout. A corrupted weight file or a hostile prompt can then only change the numbers the model produces. It cannot make the kernel jump somewhere new. ModelOS runs as a single trust domain, and tenants that do not trust each other are separated by an outer virtual machine.

## The abstractions

ModelOS replaces processes and address-pinned graphs with five objects. They are easier to understand as the model-serving versions of familiar OS ideas.

- A Model Image is the verified package on disk: weights, compiled GPU operators, and a declared memory layout. It plays the role of an executable file.
- A Model Instance is a running copy of an image with its own KV state. It plays the role of a process, and it can be parked and woken.
- A Model Object is a typed region of memory, such as a weight tensor, a KV region, an expert, or a prefix snapshot. The kernel can place each one in VRAM, host RAM, or NVMe, and it knows what each one is.
- A Step is one unit of GPU work, for example one prefill chunk or one decode iteration for a batch.
- A Relocatable Canonical Program is the compiled sequence of GPU launches for a Step. Its pointers are relocation sites that the kernel patches, so the program is not tied to fixed virtual addresses.

The relations between them form a graph: a Model Image instantiates a Model Instance; each Instance owns Model Objects and a Relocatable Canonical Program; Model Objects are placed across VRAM, host RAM, and NVMe behind 2 MiB GPU page tables; the Program executes as a sequence of Steps; and Step Policies drive both those Steps and that placement.

Two mechanisms come out of these objects.

The first is that parking becomes a model context switch. Because a program refers to memory through relocation sites, the kernel can tear down a model's GPU page tables to reclaim its VRAM while keeping the compiled program around. Waking the model maps memory back, patches pointers, and continues. Nothing is recaptured and no process is restarted.

The second is a single memory hierarchy owned by the kernel. VRAM, host RAM, and NVMe hold typed Model Objects behind GPU page tables with 2 MiB pages that ModelOS manages directly. When a KV write touches unmapped memory, the replayable fault handler allocates frames, updates the page table, and replays the faulting accesses in one batch. Access counters feed a heat score that decides what to migrate, and independent copy engines move data while compute continues. The policy that decides which model to wake, which instance to park, or which expert to keep resident lives in Step Policies. These are stateless, written in 907 lines of Rust in total, and loaded as dynamic ELF objects between Steps, so serving policy can change without rebuilding the kernel.

## Booting without the vendor runtime

The obvious question is how a hobby-sized OS drives a modern NVIDIA GPU without `libcuda`. ModelOS records the GPU initialization sequence once, offline, for each board and firmware version. The result is a boot tape protected by CRC32. At boot, the kernel replays the PCI and MMIO register writes, VRAM setup, clock configuration, and the firmware RPCs to the GPU System Processor, patching timer values and reading channel allocation replies as it goes. After that the kernel manages the GPU page tables itself, uploads compiled CUDA binaries, rings the command-ring doorbells, and drives the copy engines.

The rest of the host runs from one owner core in a lock-free polling loop. That loop serves the NIC rings with an in-kernel TCP stack, HTTP and server-sent events, and the tokenizer. It also streams weights from polled NVMe queues straight into physical memory, watches GPU completion words and fault buffers, and hands CPU MoE expert work to dedicated worker cores. Step submission never blocks, so the owner keeps parsing requests and issuing I/O while the GPU computes. When every queue is quiet, cores sleep on memory words with `UMWAIT` and `MWAIT`, and the system delivered zero hardware interrupts during active serving windows.

The implementation in the paper is 67,328 lines of Rust that compile to a 4.27 MiB text image. About three quarters is the kernel substrate and drivers, a quarter is bindings for three model families (dense Qwen3 models, the hybrid recurrent and attention Qwen3.8-27B in NVFP4 using the `qwen3_5` architecture, checkpoint `RadixArk/Qwen3.8-27B-NVFP4`, referred to by its architecture family name Qwen3.5-27B in the paper, and the 512-expert Qwen3.8-Flash-Next MoE), and the policies are the 907 lines mentioned above.

## What the measurements show

All experiments ran on a 32 GiB RTX 5090 passed through with KVM VFIO into a matched 32 GiB virtual machine with pinned host cores, so ModelOS and the Linux baselines saw the same hardware.

Switching models is the clearest win. With 19.6 GiB of 27B weights mirrored in host RAM, ModelOS parks the model by tearing down page tables in 54 to 63 ms and wakes it in 627 ms, with the first token at 0.92 s. A full park and wake round trip took 0.98 s, compared with 12.27 s for vLLM Sleep Level 1, which keeps weights in the same host-RAM tier, so the round trip is 12.5 times faster at equal footing. The 512-expert MoE parks in 29 ms and wakes in 88 ms because only the dense part of the model and the program state are restored eagerly, while cold experts stream in on demand.

![Cold activation and park/wake latency for ModelOS versus vLLM sleep levels, CRIU, and SGLang (log scale)](https://eunomia.dev/_content-assets/docs/blog/posts/imgs/modelos-switch.png)

Fast switching matters most when models do not fit. On the six-model workload from the opening (four 0.6B chat models, an 8B assistant, and an 8B safety classifier, 34.9 GiB total), ModelOS completed all 300 of 300 requests in a bursty trace with 83.7% of them inside the server SLO (2 s to first token, 100 ms per output token). Under continuous overload, its SLO attainment was 2.8 to 4.5 times that of vLLM Sleep Level 2, whose median time to first token grew to 18.5 s. kvcached and Sleep Level 1 ran out of memory on this workload.

![Multi-model serving on one 32 GiB GPU: SLO attainment beyond the VRAM limit, and median time to first token](https://eunomia.dev/_content-assets/docs/blog/posts/imgs/modelos-multimodel.png)

The steady-state comparisons answer a different question: does giving up Linux cost speed when nothing is switching? It does not. Short 64-token requests on the 0.6B model completed end to end 2.4 times faster than on SGLang, because one polling core removes socket, threading, and driver submission jitter. The 512-expert MoE decoded 1.75 times faster than Strata with vLLM when colocated with a small model. Reclaiming the CUDA context and allocator overhead exposes 31.44 of the 32 GiB of VRAM, which lets a single 27B request use a context 3.05 times longer than SGLang's preallocated KV pool (48,064 versus 15,760 tokens).

To separate the OS from the engine, we also ran the identical 27B Model Image on Linux. There, explicit allocation of the 33.04 GiB virtual layout ran out of memory on the 32 GiB card. ModelOS committed VRAM lazily, ran the same layout in 21.66 GiB, and cut 48K-token prefill latency by 11.7% compared with Linux unified memory, with zero interrupts and no TLB shootdowns during decode.

Cold start benefits as well, because weights stream from NVMe directly into physical memory. The 27B model cold-starts in 9.24 s, 3.92 times faster than llama.cpp, 3.19 to 4.08 times faster than CRIU restores, and up to 73.4 times faster than a cold vLLM start.

## Where it stops applying

ModelOS is built for dedicated AI hosts, and several of its choices only make sense there.

It runs one trust domain. Load-time verification limits what a bad model or a bad prompt can do, but tenants who do not trust each other still need an outer virtual machine, which is how every experiment was run.

The GPU boot tape is captured per board and firmware version. A new GPU model or a driver firmware update requires a new capture. When the GPU hits an unrecoverable fault, recovery means resetting the virtual machine rather than recovering the device in place, which a production deployment has to plan for.

Each model family needs a binding to the kernel's abstractions. The three families above took about 16,700 lines together. ModelOS is not a drop-in replacement for the breadth of models and features in vLLM or SGLang.

Finally, the numbers come from one GPU type in one VM configuration. Some headline ratios compare different situations, and we report them that way on purpose. The 73.4x cold-start figure compares against a cold vLLM start that includes its own initialization. The fair comparison for park and wake is against Sleep Level 1 in the same host-RAM tier, which is why we lead with 12.5x rather than with larger ratios against Sleep Level 2.

## Takeaway

The idea worth keeping is simple. When a host exists only to serve models, the model is a better unit of OS management than the process. Once the kernel knows which memory is weights, which is KV, and which program a model runs, switching models reduces to page-table updates and DMA, and memory can be shared across models with policies that understand what they are moving.

Read the full design and evaluation in the [arXiv paper](https://arxiv.org/abs/2612.35986), and find the source, [artifact guide](https://github.com/yunwei37/modelos/blob/main/ARTIFACT.md), and [structured benchmark provenance ledger](https://github.com/yunwei37/modelos/blob/main/results/arxiv-2612.35986-summary.json) at [github.com/yunwei37/modelos](https://github.com/yunwei37/modelos) (where `main` also adds Qwen4-35B-A3B serving and online reversible tuning).
