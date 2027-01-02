---
date: 2027-01-02
slug: rupti-formally-verified-cupti-replacement
description: Replacing proprietary libcupti.so with a formally verified no_std Rust drop-in profiler and direct OpenRM collector, cutting profiling overhead by 2.2x to 28x on RTX 5090 with 3,259 Lean 4 theorems.
---

# rupti: A Formally Verified Drop-In CUPTI Replacement That Cuts GPU Profiling Overhead by 2.2x to 28x

> **TL;DR:** [rupti](https://github.com/eunomia-bpf/rupti) is an open-source, `no_std` Rust drop-in replacement for `libcupti.so.12` and `libcupti.so.13` plus a standalone OpenRM hardware collector (`librupti.so`), verified in Lean 4 with `3,259` theorems across `31,717` declarations (`675/675` core functions extracted, `48/48` production Rust files control-flow checked, `0` proof holes). On an RTX 5090 running PyTorch 2.13 and CUDA 13.0 with zero environment variables, it cuts dense eager profiling overhead from `+42.2%` to `+18.9%` (and post-stop overhead from `+32.4%` to `0.0%`), drops 8-node CUDA Graph overhead from `+22.7%` to `+9.8%` with per-node QMD timestamps (`+4.2%` with PTX shadow stamps), and cuts Qwen2.5-0.5B graph decode throughput loss 28x (`-0.24%` versus `-6.75%`). Tradeoffs include a documented native TCB (a 218-line C11 ABI shim, FFI code, and the OpenRM driver) and several multi-pass PM counter exclusions tracked openly in issue `#86`.

Turn on `torch.profiler` during a short training step or an LLM decode loop, and the profiler often distorts the very bottleneck you are trying to measure. In our RTX 5090 measurements with PyTorch 2.13 and official NVIDIA `libcupti.so.13`, dense eager kernel profiling added `+42.2%` latency, and even after profiling stopped the process still ran `+32.4%` slower than baseline. Repeated start/stop cycles leaked `+26.7 MiB` of RSS and five file descriptors, while CUDA Graph decode on Qwen2.5-0.5B lost `6.75%` throughput and consumed an extra `2.58 GiB` of host memory.

Those costs are not fundamental to the GPU hardware. They come from a closed-source C++ instrumentation stack sitting inside every launch path, maintaining heavy internal buffers, and forcing heavyweight per-node graph hooks. `rupti` rebuilds both halves from scratch in `no_std` Rust: an `LD_PRELOAD` (or late `dlopen`) drop-in `libcupti.so.{12,13}` that depends only on `libc.so.6`, paired with a direct Linux OpenRM hardware collector for out-of-process clock calibration, FECS context-switch tracing, PMM counters, and live Blackwell warp PC sampling.

<!-- more -->

## Two profiling paths built on one verified core

Profiling a modern GPU workload requires two distinct capabilities: low-overhead in-process correlation for frameworks like PyTorch Kineto, and out-of-process hardware telemetry that reads OpenRM performance streams without touching the application's CUDA runtime. Figure 1 shows how `rupti` connects both paths over one shared `#![forbid(unsafe_code)]` Rust core.

![rupti architecture showing the in-process drop-in libcupti.so.12/13 path with cuGetExportTable hooks and three CUDA Graph timing modes above the out-of-process OpenRM hardware collector](imgs/rupti-architecture.svg)

### Drop-in `libcupti.so.12` and `libcupti.so.13` with zero post-stop drag

The drop-in libraries expose `87` versioned CUPTI entry points per profile behind a `218`-line C11 ABI and TLS shim (`cupti/c/shim.c`), using `66` bytes of `PT_TLS`, `26,624` bytes of `.data`, zero C++ runtime dependencies, and zero link-time dependency on CUDA or CUPTI. Existing `torch.profiler.profile(...)` and native CUPTI tools run unmodified via `LD_PRELOAD` or `LD_LIBRARY_PATH`.

Two design details explain most of the overhead drop:

- **Zero-cost idle forwarding:** When collection is inactive, each intercepted wrapper loads a cached forwarding pointer and tail-calls straight into the real CUDA driver or runtime. Enabling collection invalidates that pointer; stopping restores it, bringing post-stop eager latency back to `0.0%` overhead instead of CUPTI's `+32.4%`.
- **Private export-table parity without bloated per-launch work:** Intercepting `cuGetExportTable` alongside public runtime and driver APIs captures 100% of private-table launches (including `libcublasLt.so` GEMMs) and populates full kernel resource and occupancy attributes (`registersPerThread`, shared/local memory, cluster dimensions, and official chip names like `GB202`). Up to 64 per-stream timelines share consecutive end/start events in a `16,384`-slot FIFO, avoiding per-kernel event queries during normal submission.

For **CUDA Graphs**, `rupti` provides three timing tiers instead of forcing one heavy path:

1. **Per-node QMD hardware timestamps (default on `sm_70` to `sm_121`):** A clean-room multi-architecture QMD graph trampoline instruments up to `16,384` nodes across Volta through Blackwell, including pre-captured, multi-stream, and in-place-updated graphs (`cuGraphExecUpdate*`, `cuGraphExec*NodeSetParams`), preserving exact kernel and memset parity with CUPTI while cutting overhead roughly in half.
2. **Dynamic PTX `%globaltimer` HBM shadow stamps (`sm_61`+ or `RUPTI_FORCE_PTX_GRAPH=1`):** Clones the graph with lightweight single-thread PTX timestamp nodes, extending per-node timing back to Pascal (`sm_61`) and cutting 8-node graph overhead to `+4.2%` on RTX 5090.
3. **Whole-replay timing (`RUPTI_GRAPH_TIMING=whole`):** Emits one correlated interval per graph replay at two event records regardless of graph depth, dropping 143-node Transformer graph overhead to `+0.10%` and Qwen2.5-0.5B decode throughput loss to `-0.24%`.

After `fork()`, a child process must never flush the parent's GPU activity buffers or join an inherited delivery thread. Both profiles request `MADV_WIPEONFORK` on a state marker page and register a child-only `pthread_atfork` handler so dispatch detects forked children in user space with zero syscalls and fails closed.

### Direct OpenRM hardware sampling (`librupti.so`)

Below the drop-in layer, `librupti.so` exports `62` C11 functions that talk straight to `/dev/nvidiactl` via raw Linux ioctls using wire layouts from NVIDIA's open kernel modules:

- **FECS context-switch tracing (`0x90CD`)** and **128-bit affine PTIMER-to-CPU clock calibration** that avoids intermediate integer overflow and clamps monotonically across recalibrations.
- **Hardware PMM and Blackwell warp PC sampling (`0xB1CC` / `0xB2CC`)** over PMA DMA rings: programs validated register batches, reassembles 32-byte PMA packets into 8-byte (Ampere through Hopper) or 9-byte (Blackwell) warp PC and stall records, tracks hot PCs with a Space-Saving table, and recovers cleanly from ring wrap or overflow gaps without fabricating cross-gap intervals.
- **Wait-free MPMC record ring:** Uses a single compare-and-exchange per reservation with acquire/release lap tags and a pointer-free `73,752`-byte shared-memory layout for cross-process readers.

## Real-GPU benchmarks across four NVIDIA architectures

All PyTorch 2.13 + CUDA 13.0 comparisons below come from [`docs/results.md`](https://github.com/eunomia-bpf/rupti/blob/main/docs/results.md) on an NVIDIA GeForce RTX 5090 (`sm_120`, OpenRM `610.57.04`) against official `libcupti.so.13`.

| Workload (RTX 5090, CUDA 13.0) | Baseline | NVIDIA CUPTI | `rupti` (`LD_PRELOAD`) | Overhead & parity |
| :--- | ---: | ---: | ---: | :--- |
| Dense eager (25,800 kernels + 400 memcpy) | 3.983 ms | 5.664 ms (+42.2%) | **4.736 ms (+18.9%)** | 2.23x lower; post-stop **0.0%** vs. +32.4% |
| Eager training 1B (CUDA-only, 4L, 30 steps) | 4.720 ms | 5.967 ms (+26.4%) | **5.209 ms (+10.4%)** | 2.55x lower; exact 8,310 k / 360 mc / 360 ms |
| 8-node CUDA Graph (default per-node QMD) | 37.9 us | 46.5 us (+22.7%) | **41.6 us (+9.8%)** | 2.32x lower; exact 400/400 kernels (0.14% GPU match) |
| 8-node CUDA Graph (per-node PTX HBM) | 38.0 us | 46.2 us (+21.6%) | **39.6 us (+4.2%)** | 5.1x lower; exact 400/400 kernels (1.1% GPU match) |
| 143-node Transformer Graph (per-node QMD) | 1.7383 ms | 1.7924 ms (+3.11%) | **1.7764 ms (+2.19%)** | 1.42x lower; exact 5,240 k / 480 ms + resource attrs |
| 143-node Transformer Graph (whole-replay) | 1.7548 ms | 1.7975 ms (+2.43%) | **1.7566 ms (+0.10%)** | 23.7x lower; +9.0 MiB vs. +60.0 MiB RSS |
| Qwen2.5-0.5B BF16 Graph Decode (whole) | 435.84 tok/s | 406.43 tok/s (-6.75%) | **434.78 tok/s (-0.24%)** | 28x lower throughput loss; +0.39 vs. +2.58 GiB RSS |
| 3-stream compute + 60 start/stop cycles | 1.0388 ms | 2.8660 ms (+175.9%) | **1.5298 ms (+47.3%)** | 3.7x lower; +0.88 vs. +26.7 MiB drift; **0** vs. +5 FDs |

Hardware testing also covers three additional GPU architectures across x86-64 and AArch64 (including 64 KiB pages):

- **RTX 5090 (`sm_120`, GB202, x86-64):** Live OpenRM warp PC streaming decoded `392.5 MB` of DMA (`12.27M` packets, `37.9M` warp PCs).
- **NVIDIA GB300 (`sm_103`, GB100/110, AArch64 64 KiB pages, unprivileged):** 8-kernel native graph PTX timing ran in `21.82 us` versus `26.59 us` for CUPTI (`2.06x` lower overhead over a `17.31 us` baseline), and live OpenRM PC sampling decoded `244.0 MB` of DMA (`23.4M` warp PCs).
- **NVIDIA GB10 (`sm_121`, GB20B, AArch64):** Verified `cu12` and `cu13` drop-ins plus 48/48 SMs and `1.17 MB` active PMA DMA (standalone `PM_TRIGGER` is unsupported on the SoC FIFO).
- **NVIDIA Tesla P40 (`sm_61`, GP102, x86-64):** Verified dynamic PTX graph stamps (`3,200/3,200` records on `.target sm_60`) and clean `-ENOTSUP` (`-95`) for pre-Ampere OpenRM PM/PC calls.

## Dual-layer Lean 4 verification across 48 Rust files

Writing raw OpenRM ioctls, PMA DMA cursor wrap logic, and `LD_PRELOAD` activity rings makes subtle off-by-one bugs catastrophic: a bad cursor modulo or missing generation check silently corrupts traces or crashes a running training job. `rupti` uses the same two-layer Lean 4 verification methodology as `verihook`, illustrated in Figure 2.

![rupti two-layer Lean 4 verification pipeline combining Aeneas value proofs for 675/675 core functions, Charon MIR dominance plus FlowLean CI over 48/48 Rust files, and the explicit C shim and OpenRM TCB](imgs/rupti-verification.svg)

Across the repository, `./verification/check.sh` verifies `3,259` theorems across `31,717` audited declarations in Lean 4.36 with zero proof holes (`0 sorry`, `0 admit`, `0 axiom`, `0 opaque`, `0 native_decide`, `0 bv_decide`, only `[propext, Classical.choice, Quot.sound]`):

- **Layer 1 (Aeneas executable value semantics):** Covers `11,725` production SLOC across `17` `#![forbid(unsafe_code)]` modules in `src/core/`, extracting `675/675` production functions (`945/945` including `270` loop definitions and bodies). Proofs establish `NonDestruction.universal_non_destruction`, wait-free MPMC ring ticket and slot disjointness, 128-bit affine PTIMER calibration bounds, OpenRM register and batch validation for Ada, Hopper, and Blackwell (`AD102/AD103`, `GH100`, `GB100/GB110`, `GB202`, `GB20B`), PMA ring wrap and overflow recovery, Blackwell 8/9-byte PC packet reassembly, Space-Saving error bounds, 32-bit DRAM and 4x-burst LTS wrap guards, and graph stamp slot bounds.
- **Layer 2 (whole-crate Charon MIR dominance + FlowLean CI):** Spans all `48/48` production Rust files (`2,968` MIR bodies, `39,413` blocks), proving `1,297` kernel-checked `Requires` claims in `1,295` theorems at OS, FFI, ioctl, atomic, DMA, and CUPTI boundaries, backed by `17` declarative [FlowLean](https://github.com/eunomia-bpf/flowlean) contracts in `verification/flowlean.toml` and `3/3` fault-injection mutation tests that the Lean kernel rejects.

The native runtime carries `0` `transmute` uses, a maximum production Rust cyclomatic complexity of `20`, Miri coverage on the core crate, and `883/883` negative C ABI, DMA, and CUPTI host tests (including 128-signal reentry storms and `fork()` safety).

## Current boundaries and open work

Several explicit limits remain and are tracked directly in the repository:

- **Explicit native TCB (`69.41%` of SLOC):** The `218`-line C11 shim (`cupti/c/shim.c`), `113`-SLOC atomic adapter, non-extracted FFI/CUPTI internals, AArch64 syscall assembly, and the NVIDIA OpenRM kernel driver and GSP firmware remain outside Layer 1 value proofs.
- **Single-pass periodic PM exclusions ([#86](https://github.com/eunomia-bpf/rupti/issues/86)):** Periodic OpenRM PM sampling currently covers single-pass register groups verified against CUDA 13.0 `libnvperf_host.so` (`752/752` programming words across 7 chips), while L2 hit rate, separate NVLink RX/TX units, multi-pass stall percentages, multi-FBP unicast offsets, and live-transfer DRAM byte-versus-sector calibration remain open in `#86`.
- **Linux only, OpenRM for hardware PM/PC:** Drop-in CUPTI works across CUDA 12 and 13 on Linux x86-64 and AArch64; direct OpenRM PMM and warp PC sampling target Ampere through Blackwell Linux OpenRM drivers and return `-ENOTSUP` on pre-Ampere GPUs.

## Try it in five minutes

Build both `libcupti.so.12` and `libcupti.so.13` with Rust 1.98.1 and GCC, then run any existing PyTorch or CUDA profiler script with zero code changes:

```sh
git clone https://github.com/eunomia-bpf/rupti.git
cd rupti
./cupti/build.sh

# Default zero-env-var per-node QMD graph timing on CUDA 13
LD_PRELOAD="$PWD/target/release/libcupti.so.13" python3 train.py

# Optional whole-replay timing for minimal decode overhead
RUPTI_GRAPH_TIMING=whole LD_PRELOAD="$PWD/target/release/libcupti.so.13" python3 decode.py
```

To try direct OpenRM warp PC sampling on an Ampere, Hopper, or Blackwell GPU:

```sh
./benchmarks/build_probe.sh target/release/openrm_probe
LD_LIBRARY_PATH="$PWD/target/release" ./target/release/openrm_probe 2 --cuda-pc-stream
```

Source code, Lean 4 proofs, 4-GPU benchmark records, and release archives are MIT-licensed at [github.com/eunomia-bpf/rupti](https://github.com/eunomia-bpf/rupti).
