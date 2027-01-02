---
date: 2027-01-02
slug: verihook-formally-verified-inline-hooking
description: Replacing a 10.57 MiB C++ hooking runtime with a ~20 KiB no_std Rust engine verified in Lean 4, cutting fast-path override latency from 258 ns to 30.5 ns on x86-64 and 25.3 ns on Armv9.
---

# verihook: Formally Verified Userspace Inline Hooking in 20 KiB of `no_std` Rust

> **TL;DR:** [verihook](https://github.com/eunomia-bpf/verihook) is a zero-dependency `no_std` Rust inline and GOT hooking engine for Linux and macOS (`x86-64` and `AArch64`) with Lean 4 proofs covering `322/322` extracted safe-core functions (`2,875` theorems, `0 sorry`, 3 standard axioms) and `887/887` crate MIR control-flow bodies. Its stripped shared library is about `20 KiB` (versus `10.57 MiB` for Frida Gum), runs zero heap allocations, locks, or syscalls on the Linux hot path, and cuts fast-path override latency from `258.1 ns` to `30.6 ns` on x86-64 (`25.3 ns` entry on Armv9 Cortex-X925). The tradeoff is an explicit caller contract for cold-path serialization and quiescent reclamation, plus a documented TCB covering hardware ISA semantics, OS syscalls, and assembly adapters.

Attach a userspace probe to a hot allocator or TLS function in a busy service, and the hooking engine immediately becomes part of every critical path. Kernel `uprobe` avoids mutating process code, yet every hit crosses into the kernel and costs `1,500` to `4,000 ns`. General-purpose userspace instrumentation frameworks like Frida Gum avoid kernel traps, yet ship over `10 MiB` of GLib, Capstone, libffi, background threads, and internal allocators that can deadlock under async signals or `fork()`.

When we built the userspace eBPF runtime [bpftime](https://github.com/eunomia-bpf/bpftime), we needed an attach engine that behaved like a minimal kernel primitive: tiny footprint, signal-safe hot path, strict fail-closed instruction relocation, and machine-checked proofs for every state transition that touches live executable memory. That work grew into `verihook` (formerly `bpftime-inline-hook`).

<!-- more -->

## Why userspace hooking breaks in production

On paper, inline hooking looks like five easy steps: copy the first bytes of a target function into a trampoline, overwrite the entry with a relative jump, invoke a callback, execute the copied bytes, and jump back. In an earlier [5-minute C inline hook walkthrough](/blog/2024-04-11/implementing-an-inline-hook-in-c-in-5-minutes/), that toy sketch fits on one screen.

Real binaries break every assumption in that sketch. A 5-byte `JMP rel32` on x86-64 can cross an instruction boundary, corrupt a `RIP`-relative load, or overwrite the target of an internal backward jump inside a short function. On a multi-threaded server, another CPU core can be executing right inside those five bytes while you rewrite them, causing an illegal instruction fault or silent register corruption. Turning on return probes (`uretprobe`) replaces the caller's return address on the stack, which breaks C++ exceptions, `longjmp`, and DWARF-based eBPF stack unwinders unless unwind metadata stays intact. And if a callback runs inside a signal handler or after `fork()`, any hidden heap allocation or unbounded mutex inside the hooking library turns into a permanent hang.

## Cold-path safe publication and a zero-lock Linux hot path

`verihook` separates cold management operations (decoding, relocating, allocating near pages, and publishing code) from the execution hot path. Figure 1 shows how all three hooking primitives feed into one shared assembly dispatcher while keeping the Linux hit path free of heap allocations, locks, and system calls.

![verihook architecture showing the four-stage cold-path publication pipeline, three hooking primitives, three ABI speed tiers, and bounded return-probe modes](imgs/verihook-architecture.svg)

Every `ih_attach` starts by decoding the target prologue fail-closed inside pure `#![forbid(unsafe_code)]` Rust. On x86-64, the decoder rejects `LOCK`-prefixed instructions, indirect calls (`FF /2`, `FF /3`), and any decoded branch or `RIP`-relative reference that targets the stolen byte window. It then allocates a private near page within relative jump reach, relocates PC-relative operands, and transitions the trampoline strictly from `RW` to `RX` (`W^X`).

Because one patching strategy cannot fit every target binary, `verihook` exposes three primitives behind a 10-symbol C11 ABI (also usable directly as a `no_std` Rust crate, or through Python and Go bindings):

- **`ih_attach` (inline and hotpatch):** Supports idle `IH_QUIESCENT` patching (`RX -> RW -> RX`), x86-64 2-byte `IH_HOTPATCH` entries preceded by five `90` or `CC` padding bytes (accepting `66 90`, `89 FF`, `8B FF`, and other validated non-relative 2-byte instructions while rejecting prefixed `POPF`/`STI`), and cooperative live Linux publication. During cooperative publication, sibling threads park on a bounded private futex and check writer liveness with `tgkill(pid, tid, 0)` without ever opening `/proc` inside a signal handler; the writer enforces a `90 ms` pre-commit deadline and never holds an unbounded lock.
- **`ih_got_find` + `ih_got_attach` (GOT slot wrapping):** Hooks an eagerly bound (`-z now`) module import without patching any code page, keeping entry and override hooks compatible with x86 CET shadow stacks.
- **`ih_pointer_replace` (direct slot swap):** Atomically exchanges a resolved GOT or function-pointer slot with an ABI-compatible native function, bypassing the generic dispatcher entirely at `2.08 ns` per call (`+0.05 ns` over an unmodified call).

On the hot path, callers choose how much register state the assembly dispatcher (`x86_64.S` and `aarch64.S`) saves before entering a callback:

- **`Full` (default):** Saves the full documented register state, including a `2,688`-byte `XSAVE` region on x86-64 and full NEON/FP state on AArch64, for arbitrary instruction sites or nonstandard conventions.
- **`IH_FAST_ABI`:** Saves standard SysV or AAPCS64 integer and FP/SIMD argument and result registers (`XMM0-7` / `Q0-7`), cutting x86-64 entry and override latency by more than `70 ns` while still letting callbacks use SIMD freely.
- **`IH_INT_ONLY`:** Saves integer argument and result registers only when callbacks and callees leave vector registers untouched.

For return probes, each thread holds up to `22` nested pending return frames in `592` to `593` bytes of initial-exec TLS, preserves host `errno`, and routes callback-induced reentry straight to the original target. To keep eBPF DWARF stack-delta unwinders from truncating stacks at active return probes, `verihook` adds `IH_STACK_FRAME`: a standard 16-byte ABI frame with plain `CFA = sp + 16, FP = CFA - 16, RA = CFA - 8` `.eh_frame` entries and zero `DW_CFA_expression` or callee-saved carrier register dependence. When `IH_STACK_FRAME` is not explicitly specified, `ih_attach` runs a conservative `stack_args::register_only` static analyzer over the target prologue and body, enabling `IH_STACK_FRAME` automatically for register-only targets and falling back to the zero-delta TLS-carrier stub whenever stack arguments, direct calls, or escaped `SP`/`FP` may be present.

## What Lean 4 actually proves, and where the trust boundary sits

Calling a systems library "formally verified" is meaningless unless you spell out what is extracted, what is proved, and what stays trusted. `verihook` splits verification into two layers checked on every CI run, shown in Figure 2.

![verihook two-layer Lean 4 verification pipeline combining Aeneas value semantics for the 70.45% safe core, Charon MIR plus FlowLean control-flow checks for all 25 Rust files, byte-synced assembly, and the explicit TCB](imgs/verihook-verification.svg)

In **Layer 1**, `5,362` of the `7,611` production SLOC (`70.45%`) live in flat `#![forbid(unsafe_code)]` Rust modules (`src/arch/`, `src/hook/`, `src/runtime/`). Aeneas extracts these exact production functions into executable Lean 4 value semantics. The proof suite contains `2,875` named theorems across `15,225` declarations, reaching `322/322` extracted functions from the top-level `universal_non_destruction` theorem. CI enforces `0 sorry`, `0 admit`, `0 axiom`, and `0 bv_decide`, allowing only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Alongside the proofs, differential conformance checks match `3,731,063` native ELF instruction lengths against `iced-x86`, verify `16,075` concrete x86-64 and AArch64 execution steps (including `10,113/10,113` on physical Armv9 silicon without emulation), and check `6,400` upstream `x86lean` and `LNSym` branch vectors.

In **Layer 2**, the thin platform adapter (`src/sys/*.rs`, `1,582` SLOC) cannot be translated purely as safe values because it invokes raw Linux syscalls, Mach VM calls, and atomic operations. Instead, CI enforces strict code budgets (`unsafe fn <= 35`, `unsafe {} <= 114` with at most `123` inner SLOC, max FFI cyclomatic complexity `<= 10`, at most `1` `transmute`) and extracts the control-flow graph of all `25` Rust source files (`887/887` distinct MIR bodies) through Charon. `170` intraprocedural CFG theorems plus declarative [FlowLean](https://github.com/eunomia-bpf/flowlean) contracts (`verification/flowlean.toml`) prove call-order dominance, guard lifetimes (`MutexGuard`, `DirtyGuard`, `ReentrantLease`, signal masks), and path exclusions such as proving `quiesce::on_park` can never reach `/proc` file readers. A Python checker (`check_asm_proof_sync.py`) also byte-syncs `889` x86-64 assembly bytes, `258` AArch64 words, and `35` Linux ELF `.eh_frame` FDE ranges against the Lean specifications.

The irreducible TCB sits explicitly beneath both layers: the CPU ISA and hardware memory model, the Linux and macOS kernels and loaders, `libc` and `libSystem`, `rustc`/assembler/linker binary refinement, Aeneas/Charon extraction fidelity, and the caller contract.

## Measured latency and footprint versus Frida Gum

The measurements below come from [`docs/results.md`](https://github.com/eunomia-bpf/verihook/blob/main/docs/results.md) on Linux (`Intel Core Ultra 9 285K`, pinned CPU 0, 64 installed sites, median of 5 rounds of 1,000,000 calls; unmodified baseline call `2.04` to `2.15 ns`). Because later commits updated control-path ordering and introduced a 101-round benchmark runner, treat these as historical Round 8/9 baselines on the same machine and re-run `./benchmarks/run.sh --gum --hot` on your own target hardware.

| Path / Metric | `verihook` (`IH_FAST_ABI`) | `verihook` (`Full`) | Frida Gum 17.27.6 | Comparison vs. Frida |
| :--- | ---: | ---: | ---: | :--- |
| Inline override | **30.6 ns** | 103.6 to 115.0 ns | 258.1 ns | ~8.4x faster |
| GOT override | **31.1 ns** | 102.6 to 115.0 ns | 258.1 ns | ~8.5x faster |
| Direct slot (`ih_pointer_replace`) | **2.08 ns** | - | 258.1 ns | ~124x faster |
| Inline entry | **31.1 ns** | 103.4 to 115.1 ns | 108.8 ns | ~3.5x faster |
| Inline return (entry + leave) | **69.9 ns** | 212.1 to 234.7 ns | 177.2 ns | ~2.5x faster |
| Cold attach (per site) | - | **20.0 us** | 70.7 us | ~3.5x faster |
| Logical disable / restore | - | **42 to 55 ns** | 3,375 to 3,831 ns | ~65x to 85x faster |
| Stripped `.so` (`x86-64`) | - | **~18 to 25 KiB** | 10.57 MiB | ~400x to 600x smaller |
| RSS growth (64 sites) | - | **+576 to 655 KiB** | +2.38 to 2.51 MiB | ~4x lower RSS growth |

On a physical 20-core Armv9 Cortex-X925 running Linux 6.17 with hardware PAC and BTI (`baseline 2.14 to 2.18 ns`), inline entry measured `25.32 ns` (`IH_INT_ONLY`), `25.37 ns` (`IH_FAST_ABI`), and `56.26 ns` (`Full`), `ih_pointer_replace` took `1.80 ns`, and `160,000` live CMODX detach/enable cycles passed across 16 physical threads. Linux CI also verifies cross-language unwinding and interop across C, C++, Rust, Go, Python, Node.js, and OpenJDK JNI, while macOS CI validates arm64 and Rosetta x86-64 linking only `/usr/lib/libSystem.B.dylib`.

## Clear limits and caller obligations

`verihook` favors predictable failure over silent corruption, which brings four clear boundaries:

- **Caller-managed cold serialization and quiescence:** The library retains up to `16,384` sites per process. `ih_detach` disables callbacks in tens of nanoseconds without freeing slots; callers must serialize cold management calls and establish external quiescence before calling `ih_reclaim_quiescent`.
- **Fail-closed target restrictions:** Short functions under 5 bytes without a 5-byte hotpatch pad, functions containing `LOCK` or indirect calls in the prologue, or prologues with internal branches jumping into the overwritten bytes are rejected rather than patched unsafely.
- **No dynamic code-page mutation on restricted macOS arm64:** On Apple Silicon runners that deny live text writes (`-13`), quiescent text updates and live slot/GOT hooks work, while concurrent inline text writes fail closed without modifying original bytes.
- **Proof scope stops at the documented TCB:** CFG dominance proves call ordering and guard lifetimes inside Rust MIR, not arbitrary cross-core hardware reorderings or compiler binary refinement.

## Try it in five minutes

With Rust 1.98.1 and GCC on x86-64 or AArch64 Linux, you can build the C shared library and run the bundled inline, GOT, and return-probe example right away:

```sh
git clone https://github.com/eunomia-bpf/verihook.git
cd verihook
cargo build --release -p inline-hook
cc -std=c11 -O2 -fPIE -pie -fno-builtin-abs -Wl,-z,now,-z,relro \
  -Iinclude examples/hooks.c -Ltarget/release -linline_hook \
  -Wl,-rpath,"$PWD/target/release" -o target/inline_demo
./target/inline_demo
```

To run the full test and cross-language verification matrix, or reproduce the latency suites on your host:

```sh
./tests/suite.sh all
./benchmarks/run.sh --hot
```

Source code, Lean 4 proofs, C/Python/Go bindings, and benchmark records are MIT-licensed at [github.com/eunomia-bpf/verihook](https://github.com/eunomia-bpf/verihook).
