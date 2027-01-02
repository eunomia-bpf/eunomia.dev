---
date: 2027-01-02
slug: verihook-formally-verified-inline-hooking
description: 用约 20 KiB 的无依赖 no_std Rust 与 Lean 4 形式化证明替代 10.57 MiB 的 C++ 插桩运行时，将 x86-64 快路径改写延迟从 258 ns 压到 30.5 ns。
---

# verihook：20 KiB 无依赖、经 Lean 4 形式化验证的用户态内联插桩引擎

> **TL;DR：** [verihook](https://github.com/eunomia-bpf/verihook) 是面向 Linux 和 macOS（`x86-64` 与 `AArch64`）的零依赖 `no_std` Rust 内联与 GOT 插桩引擎。它用 Lean 4 对全部 `322/322` 个安全核心函数完成值语义证明（`2,875` 条定理、`0 sorry`、仅依赖 3 条标准公理），并对全库 `887/887` 个 MIR 函数体做控制流检查。裁剪后的动态库仅约 `20 KiB`（对比 Frida Gum `10.57 MiB`），Linux 热路径零堆分配、零锁、零系统调用，快路径返回值改写延迟从 `258.1 ns` 降到 `30.6 ns`（Armv9 物理机入口 `25.3 ns`）。边界在于冷路径串行化与静默回收由调用方负责，且硬件指令集、内核调用与汇编适配层位于显式可信基内。

只要给高并发服务里的内存分配器或 TLS 函数挂上用户态探针，插桩引擎就会立刻进入每一条关键热路径。Linux 内核 `uprobe` 不用改写进程代码，但每次触发都要陷入内核，单次开销在 `1,500` 到 `4,000 ns` 之间。通用用户态插桩框架（如 Frida Gum）避开了内核陷入，却会拉入超过 `10 MiB` 的 GLib、Capstone、libffi、后台线程与内部堆分配器，一旦遇到异步信号或 `fork()`，隐藏锁和内存分配很容易直接把业务进程卡死。

在开发用户态 eBPF 运行时 [bpftime](https://github.com/eunomia-bpf/bpftime) 时，我们需要一个像内核原语一样克制的插桩底座：体积小到可以静态嵌入、热路径完全信号安全、遇到危险指令一律保守拒绝，并且对所有改写可执行内存的关键状态机给出机器可核验的证明。这套引擎后来独立成开源项目 `verihook`（原 `bpftime-inline-hook`）。

<!-- more -->

## 为什么生产环境里的内联插桩经常翻车

单看原理，内联插桩似乎只有五步：拷贝目标函数开头的几条指令到跳板，在入口写一条相对跳转，执行回调，跑完拷贝出来的指令，再跳回原函数。我们在早年的 [五分钟 C 语言内联插桩教程](/zh/blog/2024-04-11/implementing-an-inline-hook-in-c-in-5-minutes/) 里，一屏代码就能跑通最小演示。

真正落到生产二进制上，每一步假设都会失效。x86-64 上的一条 5 字节 `JMP rel32` 可能截断多字节指令、破坏 `RIP` 相对寻址，或者正好盖住短函数内部往回跳的分支目标。多线程服务里，改写入口字节的瞬间，其他 CPU 核心可能正好执行到这几个字节中间，轻则寄存器错乱，重则触发非法指令崩溃。开启返回探针（`uretprobe`）需要改写栈上的返回地址，如果回栈元数据没同步维护好，C++ 异常、`longjmp` 和依赖 DWARF 栈增量的 eBPF 采样器都会直接断栈。只要热路径里藏着一次 `malloc` 或无界互斥锁，异步信号重入与 `fork()` 就会变成定时炸弹。

## 冷路径安全发布与零锁 Linux 热路径

`verihook` 把低频的管理操作（指令解码、重定位、近页分配与在线发布）和每次函数调用都会经过的热路径彻底分开。图 1 展示了冷路径的四步发布流程，以及三种插桩原语如何汇总到同一套汇编分发器，保证 Linux 命中路径零堆分配、零锁、零系统调用。

![verihook 架构图：冷路径四步安全发布流程、三种插桩原语、三档 ABI 寄存器保存模式与有界返回探针](imgs/verihook-architecture-zh.svg)

每次调用 `ih_attach`，引擎都会先在 `#![forbid(unsafe_code)]` 的纯安全 Rust 代码里对目标函数序言做保守解码。在 x86-64 上，解码器会直接拒绝 `LOCK` 前缀指令、间接调用（`FF /2`、`FF /3`）以及任何跳回或引用被覆写窗口的指令，随后在相对跳转可达范围内申请私有近页，重定位 PC 相对操作数，并严格按 `RW` 到 `RX`（`W^X`）的顺序发布跳板。

不同目标二进制的约束差异很大，`verihook` 通过 10 个 C11 导出符号（同时提供 `no_std` Rust crate 以及 Python、Go 绑定）给出三种互补原语：

- **`ih_attach`（内联与热补丁）：** 支持目标空闲时的 `IH_QUIESCENT` 静默更新（`RX -> RW -> RX`）、x86-64 带 5 字节 `90`/`CC` 前导填充的 2 字节热补丁入口（支持 `66 90`、`89 FF`、`8B FF` 等经校验的 2 字节首指令，同时拒绝带前缀的 `POPF`/`STI`），以及 Linux 协作在线发布。协作发布期间，停泊的兄弟线程在信号处理函数里绝不打开 `/proc` 或文件描述符，只通过有界私有 `futex` 等待并用 `tgkill(pid, tid, 0)` 检查写入线程存活；写入端在提交前强制检查 `90 ms` 截止时间，杜绝任何无界锁。
- **`ih_got_find` 与 `ih_got_attach`（GOT 槽位包装）：** 针对开启立即绑定（`-z now`）的模块直接替换 GOT 槽位，不修改任何代码页，入口探针与返回值改写均兼容 x86 CET 影子栈。
- **`ih_pointer_replace`（直接函数指针替换）：** 原子替换已解析的 GOT 或函数指针槽位，完全绕过通用汇编分发器，单次调用仅 `2.08 ns`（相对原生调用仅增加 `0.05 ns`）。

命中热路径时，调用方可以按回调实际需求选择三档汇编分发器（`x86_64.S` 与 `aarch64.S`）的寄存器保存范围：

- **`Full`（默认）：** 保存完整文档化寄存器状态（x86-64 包含 `2,688` 字节 `XSAVE`，AArch64 保存完整 NEON/浮点寄存器），适合任意指令位点或非标准调用约定。
- **`IH_FAST_ABI`：** 仅保存 SysV / AAPCS64 标准整数与浮点/SIMD 参数及返回值寄存器（`XMM0-7` / `Q0-7`），回调仍可自由使用向量指令，x86-64 入口和改写延迟直接下降超过 `70 ns`。
- **`IH_INT_ONLY`：** 当回调和目标函数都不碰浮点与向量寄存器时，只保存整数寄存器。

针对返回探针，每个线程在 `592` 到 `593` 字节的 initial-exec TLS 中维护最多 `22` 层有界嵌套返回帧，全程保持宿主 `errno` 不变，并将回调触发的重入直接转发到原函数。为了让只读 CFA/FP/RA 的 eBPF DWARF 回栈器在活跃返回探针处不断栈，`verihook` 实现了 `IH_STACK_FRAME` 模式：建立标准 16 字节栈帧与最简 `.eh_frame` 表项（`CFA = sp + 16, FP = CFA - 16, RA = CFA - 8`），不依赖 `DW_CFA_expression` 或载体寄存器。调用方未显式指定时，`ih_attach` 会自动运行保守的 `stack_args::register_only` 静态分析，对纯寄存器传参函数自动开启 `IH_STACK_FRAME`，遇到栈传参、直接子调用或栈指针逃逸则回退到零栈偏移 TLS 载体桩。

## Lean 4 到底证明了什么，可信基画在哪里

给系统库贴上“形式化验证”标签很容易，真正有用的是把“哪一层经过证明、哪一层仍是假设”交代清楚。`verihook` 在每次 CI 运行中执行图 2 所示的双层验证体系。

![verihook 双层 Lean 4 形式化验证架构：第一层覆盖 70.45% 安全核心的 Aeneas 值语义与真机指令核对，第二层覆盖全库 25 文件 MIR 控制流与汇编同步，底层显式列出可信基](imgs/verihook-verification-zh.svg)

在**第一层**，全部 `7,611` 行生产代码中有 `5,362` 行（`70.45%`）位于 `#![forbid(unsafe_code)]` 的安全核心（`src/arch/`、`src/hook/`、`src/runtime/`）。Aeneas 将这批生产 Rust 函数直接提取为 Lean 4 可执行值语义。当前证明库包含 `15,225` 条声明与 `2,875` 条命名定理，全部 `322/322` 个提取函数均出现在定理声明中并从顶层定理 `universal_non_destruction` 可达。CI 严格禁止 `sorry`、`admit`、`axiom` 与 `bv_decide`，全库仅依赖 Lean 4 的三条标准公理（`propext`、`Classical.choice`、`Quot.sound`）。同时，差分一致性测试将 `3,731,063` 条真实 ELF 指令长度与 `iced-x86` 逐条核对，并在 x86-64 与 AArch64 上验证了 `16,075` 步具体指令语义（含物理 Armv9 芯片上无模拟器的 `10,113/10,113` 步逐字节匹配）以及 `6,400` 条上游 `x86lean`/`LNSym` 分支测试向量。

在**第二层**，底层平台适配代码（`src/sys/*.rs`，`1,582` SLOC）涉及原始 Linux 系统调用、Mach VM 和原子操作，无法整体转为纯安全值。工程上先把这部分压到硬编码预算之内（`unsafe fn <= 35`、`unsafe {} <= 114` 且块内不超过 `123` SLOC、FFI 圈复杂度上限 `10`、全库至多 `1` 处 `transmute`），再通过 Charon 提取全部 `25` 个 Rust 文件的 `887/887` 个 MIR 控制流图。`170` 条过程内 CFG 定理加上声明式 [FlowLean](https://github.com/eunomia-bpf/flowlean) 规则（`verification/flowlean.toml`）负责证明调用支配顺序、锁与掩码守卫生命周期（`MutexGuard`、`DirtyGuard`、`ReentrantLease`）以及禁用路径隔离（例如证明 `quiesce::on_park` 永远不可达 `/proc` 文件读取）。独立脚本 `check_asm_proof_sync.py` 还会把 `889` 字节 x86-64 汇编、`258` 条 AArch64 指令字和 `35` 个 Linux ELF `.eh_frame` 区间与 Lean 规范逐字节同步核验。

两层证明之下的不可消减可信基全部显式记录在案：CPU 指令集与硬件内存序、Linux/macOS 内核与动态链接器 ABI、`libc`/`libSystem`、编译器与链接器的二进制精化、Aeneas/Charon 提取工具本身的正确性，以及调用方契约。

## 实测延迟与体积对比 Frida Gum

以下数据来自仓库公开记录 [`docs/results.md`](https://github.com/eunomia-bpf/verihook/blob/main/docs/results.md)，测于 Linux（`Intel Core Ultra 9 285K`，绑核 CPU 0，64 个已挂载站点，5 轮 × 100 万次调用中位数，未插桩基线 `2.04` 到 `2.15 ns`）。后续提交更新了控制路径顺序并新增 101 轮基准测试框架，在自有硬件上部署前建议运行 `./benchmarks/run.sh --gum --hot` 复测。

| 路径 / 指标 | `verihook`（`IH_FAST_ABI`） | `verihook`（`Full`） | Frida Gum 17.27.6 | 对比 Frida |
| :--- | ---: | ---: | ---: | :--- |
| 内联返回值改写 | **30.6 ns** | 103.6 至 115.0 ns | 258.1 ns | 快约 8.4 倍 |
| GOT 返回值改写 | **31.1 ns** | 102.6 至 115.0 ns | 258.1 ns | 快约 8.5 倍 |
| 直接槽位替换（`ih_pointer_replace`） | **2.08 ns** | - | 258.1 ns | 快约 124 倍 |
| 内联入口探针 | **31.1 ns** | 103.4 至 115.1 ns | 108.8 ns | 快约 3.5 倍 |
| 内联返回探针（入口 + 返回） | **69.9 ns** | 212.1 至 234.7 ns | 177.2 ns | 快约 2.5 倍 |
| 冷路径挂载（单站点） | - | **20.0 us** | 70.7 us | 快约 3.5 倍 |
| 逻辑停用 / 恢复 | - | **42 至 55 ns** | 3,375 至 3,831 ns | 快约 65 至 85 倍 |
| 裁剪后 `.so` 体积（`x86-64`） | - | **约 18 至 25 KiB** | 10.57 MiB | 小约 400 至 600 倍 |
| 64 站点内存增量（RSS） | - | **+576 至 655 KiB** | +2.38 至 2.51 MiB | 省约 4 倍 |

在开启硬件 PAC 与 BTI 的 20 核 Armv9 Cortex-X925 物理机（Linux 6.17，原生基线 `2.14` 到 `2.18 ns`）上，内联入口延迟低至 `25.32 ns`（`IH_INT_ONLY`）、`25.37 ns`（`IH_FAST_ABI`）和 `56.26 ns`（`Full`），`ih_pointer_replace` 为 `1.80 ns`，且 16 个物理线程上的 `160,000` 次在线热切换压测全部通过。Linux CI 同步覆盖 C、C++、Rust、Go、Python、Node.js 与 OpenJDK JNI 跨语言栈展开，macOS CI 覆盖 Apple Silicon 原生 arm64 与 Rosetta x86-64，动态库仅链接 `/usr/lib/libSystem.B.dylib`。

## 明确的使用边界与调用契约

为了把错误拦在编译期和挂载期，`verihook` 划定了四条清晰边界：

- **冷路径串行化与静默回收由调用方负责：** 单进程共享 `16,384` 个保留槽位。`ih_detach` 在数十纳秒内关闭回调但不释放映射；调用方必须串行化冷路径管理调用，并确保所有在途执行排空后再调用 `ih_reclaim_quiescent`。
- **高风险目标严格保守拒绝：** 少于 5 字节且没有 5 字节前导填充的短函数、序言含 `LOCK` 或间接调用的函数，以及内部跳转落入被覆写字节窗口的函数，都会直接返回错误，绝不强行打补丁。
- **macOS arm64 的在线代码页限制：** 在内核禁止运行期改写代码页（返回 `-13`）的 Apple Silicon 环境中，静默更新与在线 GOT/槽位挂钩可用，并发在线代码改写会保守失败并保持原字节不变。
- **形式化证明止步于公开文档中的可信基：** MIR 控制流证明覆盖调用顺序与守卫生命周期，不涵盖任意硬件乱序重排或编译器后端二进制精化。

## 五分钟本地跑起来

在装有 Rust 1.98.1 与 GCC 的 x86-64 或 AArch64 Linux 机器上，几条命令就能编译 C 动态库并运行自带的内联、GOT 与返回探针示例：

```sh
git clone https://github.com/eunomia-bpf/verihook.git
cd verihook
cargo build --release -p inline-hook
cc -std=c11 -O2 -fPIE -pie -fno-builtin-abs -Wl,-z,now,-z,relro \
  -Iinclude examples/hooks.c -Ltarget/release -linline_hook \
  -Wl,-rpath,"$PWD/target/release" -o target/inline_demo
./target/inline_demo
```

运行完整测试、跨语言回栈矩阵或本地性能对比：

```sh
./tests/suite.sh all
./benchmarks/run.sh --hot
```

全部源码、Lean 4 证明、C/Python/Go 绑定与实测基准数据均以 MIT 协议开源在 [github.com/eunomia-bpf/verihook](https://github.com/eunomia-bpf/verihook)。
