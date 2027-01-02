---
date: 2027-01-02
slug: rupti-formally-verified-cupti-replacement
description: 用经 Lean 4 形式化验证的 no_std Rust 替换闭源 libcupti.so，并直连 OpenRM 采集硬件 PC 采样与计数器，在 RTX 5090 上将性能剖析开销降低 2.2 到 28 倍。
---

# rupti：经 Lean 4 形式化验证的无侵入 CUPTI 替换层，将 GPU 剖析开销降低 2.2 至 28 倍

> **TL;DR：** [rupti](https://github.com/eunomia-bpf/rupti) 是用 `no_std` Rust 实现的开源 `libcupti.so.12` / `libcupti.so.13` 无侵入替换库与独立 OpenRM 硬件采集器（`librupti.so`）。它在 Lean 4 中完成 `3,259` 条定理证明（`31,717` 条声明、`675/675` 核心函数全量提取、`48/48` 生产 Rust 文件控制流检查、零证明漏洞）。在 RTX 5090 + PyTorch 2.13 + CUDA 13.0 的默认零环境变量模式下，它将高频 Eager 剖析开销从 `+42.2%` 压到 `+18.9%`（停止采样后从 `+32.4%` 降为 `0.0%`），8 节点 CUDA Graph 开销从 `+22.7%` 降到 `+9.8%`（PTX 影子戳降至 `+4.2%`），Qwen2.5-0.5B 解码吞吐损失减少 28 倍（`-0.24%` 对比 `-6.75%`）。边界在于 218 行 C11 垫片、FFI 与 OpenRM 驱动位于显式可信基内，且部分多趟 PM 计数器仍在 `#86` 中持续补齐。

在训练步或大模型解码循环里打开 `torch.profiler`，性能剖析工具本身经常先把被测瓶颈扭曲掉。我们在 RTX 5090 上用 PyTorch 2.13 实测官方 `libcupti.so.13` 时，高频 Eager 内核发射的剖析开销高达 `+42.2%`，更棘手的是停止采集之后，进程依然比基线慢 `+32.4%`。连续 60 轮启停会额外漂移 `+26.7 MiB` 内存并泄漏 5 个文件描述符；在 Qwen2.5-0.5B 的 CUDA Graph 解码负载上，官方 CUPTI 直接拉低 `6.75%` 吞吐并吃掉 `2.58 GiB` 额外主机内存。

这些代价并不是 GPU 硬件的固有成本，而是闭源 C++ 运行时在每条发射路径里叠加了厚重缓冲与重型图插桩的结果。`rupti` 用 `no_std` Rust 从头重建了整套链路：一面是仅依赖 `libc.so.6`、通过 `LD_PRELOAD` 或延迟 `dlopen` 无缝接管 PyTorch 的 `libcupti.so.{12,13}`，另一面是直连 Linux OpenRM 的独立硬件采集器，用来做进程外时钟校准、FECS 上下文切换追踪、PMM 性能计数器和 Blackwell 实时 Warp PC 采样。

<!-- more -->

## 共用一个验证核心的两条采集路径

面向现代 GPU 负载的可观测基础设施通常要同时满足两种场景：一是进程内超低开销的事件关联，直接对接 PyTorch Kineto 等现有生态；二是进程外直读硬件流，在不侵入业务 CUDA 运行时的前提下抓取上下文切换与 Warp 停顿样本。图 1 展示了 `rupti` 如何把两条路径架设在同一个 `#![forbid(unsafe_code)]` 核心之上。

![rupti 架构图：上半部分为 LD_PRELOAD 无侵入 libcupti.so.12/13 替换层与三档 CUDA Graph 计时路径，下半部分为直连 OpenRM 的硬件采集器](imgs/rupti-architecture-zh.svg)

### 零停止残余开销的无侵入 `libcupti.so.12` / `libcupti.so.13`

两个版本化的替换库各自导出 `87` 个带符号版本的 CUPTI 接口，底层只靠 `218` 行 C11 ABI 与 TLS 垫片（`cupti/c/shim.c`）衔接 Rust 运行时。每个测试版 x86-64 库仅占 `66` 字节 `PT_TLS` 与 `26,624` 字节 `.data`，不带 C++ 运行时，编译链接也不依赖任何 CUDA 或 CUPTI 头文件与动态库。现有 `torch.profiler.profile(...)` 与原生 CUPTI 程序直接挂上 `LD_PRELOAD` 即可运行。

开销大幅下降主要来自两项机制：

- **空闲尾调用直通：** 未开启采集时，被拦截的包装入口只读一个缓存的函数指针，直接尾调用转发到真实驱动或运行时。开启采集才失效该指针，停止后立即恢复，所以停止采集后的 Eager 延迟开销回落到 `0.0%`，彻底消除官方 CUPTI 残留的 `+32.4%` 拖累。
- **拦截私有导出表而不把发射路径做重：** 通过同时拦截 `cuGetExportTable` 与公开 API，`rupti` 完整捕获 `libcublasLt.so` 等库走私有表发射的 GEMM 内核，并自动补齐寄存器、共享内存、局部内存、Cluster 维度及官方芯片名（如 `GB202`）等占用率属性。最多 64 条时间线各自维护 `16,384` 槽 FIFO，同流相邻内核复用同一个结束/起始事件，正常提交路径完全不做多余事件查询。

针对 **CUDA Graph**，`rupti` 提供三档计时模式，而不是把所有场景硬塞进同一条高开销路径：

1. **逐节点 QMD 硬件时间戳（`sm_70` 至 `sm_121` 默认）：** 净室实现的多架构 QMD 图跳板覆盖 Volta 到 Blackwell，支持多达 `16,384` 个节点，兼容预先捕获、多流并发以及原地更新图（`cuGraphExecUpdate*`、`cuGraphExec*NodeSetParams`），内核与 memset 记录与官方 CUPTI 完全一致，延迟开销直接腰斩。
2. **动态 PTX `%globaltimer` 显存影子戳（`sm_61` 及以上或设置 `RUPTI_FORCE_PTX_GRAPH=1`）：** 克隆图并插入极轻的单线程 PTX 计时节点，将逐节点计时向下兼容到 Pascal（`sm_61`），在 RTX 5090 的 8 节点图上把额外延迟压到 `+4.2%`。
3. **整图回放计时（`RUPTI_GRAPH_TIMING=whole`）：** 无论图里有多少节点，每次回放只记一对事件，把 143 节点 Transformer 图的剖析开销压到 `+0.10%`，Qwen2.5-0.5B 解码吞吐损失降到 `-0.24%`。

面对 `fork()`，子进程绝不能去刷新父进程遗留的活动缓冲区，也不能去 `pthread_join` 父进程里已不存在的投递线程。两个版本库都会先为状态标记页申请 `MADV_WIPEONFORK`，再强制注册子进程清理回调 `pthread_atfork`，热路径无需系统调用即可在用户态识别子进程并保守停用采集。

### 直连 OpenRM 的硬件采集器（`librupti.so`）

在进程外一侧，`librupti.so` 提供 `62` 个 C11 导出接口，依据 NVIDIA 开源内核模块定义的协议布局直接通过 Linux 原生 ioctl 与 `/dev/nvidiactl` 对话：

- **FECS 上下文切换追踪（`0x90CD`）与 128 位时钟校准：** 用 128 位整数完成 GPU PTIMER 到 CPU 单调时钟的仿射映射，输入打满也不会中间溢出，并在重新校准时保持单调钳位。
- **硬件 PMM 与 Blackwell Warp PC 采样（`0xB1CC` / `0xB2CC`）：** 在校验过的寄存器批处理之上驱动 PMA DMA 环，将 32 字节分片重组为 8 字节（Ampere 至 Hopper）或 9 字节（Blackwell）Warp PC 与停顿记录，用 Space-Saving 表格统计热点 PC，遇到溢出或回绕缺口时自动断开区间而不伪造跨缺口数据。
- **无等待 MPMC 环形队列：** 单次 CAS 预留槽位并配合 Acquire/Release 轮次标记，`73,752` 字节的共享内存布局不含任何进程内指针，支持跨进程直接映射消费。

## 四款 NVIDIA 架构真机实测

下表对比来自仓库实测记录 [`docs/results.md`](https://github.com/eunomia-bpf/rupti/blob/main/docs/results.md)，平台为 NVIDIA GeForce RTX 5090（`sm_120`，OpenRM `610.57.04`），运行 PyTorch 2.13 与 CUDA 13.0，对比官方 `libcupti.so.13`。

| 负载（RTX 5090，CUDA 13.0） | 原生基线 | 官方 NVIDIA CUPTI | `rupti`（`LD_PRELOAD`） | 开销与记录一致性 |
| :--- | ---: | ---: | ---: | :--- |
| 高频 Eager（25,800 内核 + 400 拷贝） | 3.983 ms | 5.664 ms（+42.2%） | **4.736 ms（+18.9%）** | 开销降 2.23 倍；停止后 **0.0%** 对比 +32.4% |
| Eager 训练 1B（纯 CUDA，4 层 30 步） | 4.720 ms | 5.967 ms（+26.4%） | **5.209 ms（+10.4%）** | 开销降 2.55 倍；8,310 内核 / 360 拷贝完全一致 |
| 8 节点 CUDA Graph（默认逐节点 QMD） | 37.9 us | 46.5 us（+22.7%） | **41.6 us（+9.8%）** | 开销降 2.32 倍；400/400 内核（GPU 总耗时差 0.14%） |
| 8 节点 CUDA Graph（逐节点 PTX 影子戳） | 38.0 us | 46.2 us（+21.6%） | **39.6 us（+4.2%）** | 开销降 5.1 倍；400/400 内核（GPU 总耗时差 1.1%） |
| 143 节点 Transformer 图（逐节点 QMD） | 1.7383 ms | 1.7924 ms（+3.11%） | **1.7764 ms（+2.19%）** | 开销降 1.42 倍；5,240 内核 / 480 memset 全属性一致 |
| 143 节点 Transformer 图（整图模式） | 1.7548 ms | 1.7975 ms（+2.43%） | **1.7566 ms（+0.10%）** | 开销降 23.7 倍；RSS 增量 +9.0 MiB 对比 +60.0 MiB |
| Qwen2.5-0.5B BF16 图解码（整图模式） | 435.84 tok/s | 406.43 tok/s（-6.75%） | **434.78 tok/s（-0.24%）** | 吞吐损失降 28 倍；RSS +0.39 GiB 对比 +2.58 GiB |
| 三流并发 + 60 轮启停压测 | 1.0388 ms | 2.8660 ms（+175.9%） | **1.5298 ms（+47.3%）** | 开销降 3.7 倍；内存漂移 +0.88 对比 +26.7 MiB；**0** 对比 +5 FD |

跨架构硬件矩阵同时验证了四款 GPU，覆盖 x86-64 与 AArch64 以及 64 KiB 大页环境：

- **RTX 5090（`sm_120`，GB202，x86-64）：** 实时 OpenRM Warp PC 采样流式解码 `392.5 MB` DMA 数据（`1,227` 万包、`3,790` 万条 Warp PC）。
- **NVIDIA GB300（`sm_103`，GB100/110，AArch64 64 KiB 页，非特权）：** 8 核原生 CUDA Graph 的 PTX 计时为 `21.82 us` 对比官方 CUPTI `26.59 us`（相对 `17.31 us` 基线开销降 `2.06` 倍）；实时 PC 采样解码 `244.0 MB` DMA（`2,340` 万条 Warp PC）。
- **NVIDIA GB10（`sm_121`，GB20B，AArch64）：** 通过 `cu12`/`cu13` 替换库测试，并完成 48/48 SM 与 `1.17 MB` PMA DMA 实测（该 SoC FIFO 不支持独立 `PM_TRIGGER` 通道）。
- **NVIDIA Tesla P40（`sm_61`，GP102，x86-64）：** 通过动态 PTX 图影子戳测试（`.target sm_60` 上完整产出 `3,200/3,200` 条记录），对 Ampere 之前的 OpenRM 硬件采样返回清晰的 `-ENOTSUP`（`-95`）。

## 覆盖全部 48 个生产 Rust 文件的双层 Lean 4 验证

直写 OpenRM ioctl、PMA DMA 环回绕恢复和 `LD_PRELOAD` 异步活动缓冲容不得半点差一错误：一次游标取模失误或漏掉代际号校验，就可能在训练集群里静默污染指标甚至打挂训练进程。`rupti` 沿用了与 `verihook` 相同的双层 Lean 4 证明架构，如图 2 所示。

![rupti 双层 Lean 4 形式化验证架构：第一层覆盖 675/675 核心函数的 Aeneas 值语义，第二层覆盖全部 48 个 Rust 文件的 Charon MIR 支配与 FlowLean CI，底层显式列出可信基](imgs/rupti-verification-zh.svg)

每次 CI 运行 `./verification/check.sh` 都会在 Lean 4.36 中核验 `31,717` 条声明与 `3,259` 条定理，严格做到零证明漏洞（禁止 `sorry`、`admit`、`axiom`、`opaque`、`native_decide` 与 `bv_decide`，全库仅允许三条标准公理 `[propext, Classical.choice, Quot.sound]`）：

- **第一层（Aeneas 可执行值语义）：** 覆盖 `src/core/` 下 `17` 个 `#![forbid(unsafe_code)]` 模块（`11,725` SLOC），全量提取 `675/675` 个生产函数（含 `270` 个循环体共 `945/945` 项）。已证明的核心性质包括顶层 `NonDestruction.universal_non_destruction`、无等待 MPMC 队列槽位不重叠与发布顺序、128 位时钟仿射校准无溢出界、Ada/Hopper/Blackwell 七款芯片（`AD102/AD103`、`GH100`、`GB100/GB110`、`GB202`、`GB20B`）的 OpenRM 寄存器批处理合法性、PMA 环回绕与溢出区间、Blackwell 8/9 字节 PC 包重组、Space-Saving 误差界、32 位 DRAM 与 4 倍突发 LTS 防回绕窗口守卫，以及图时间戳槽位边界。
- **第二层（全库 Charon MIR 控制流支配 + FlowLean CI）：** 覆盖全部 `48/48` 个生产 Rust 文件的 `2,968` 个 MIR 函数体与 `39,413` 个基本块，在 OS、FFI、ioctl、原子操作、DMA 与 CUPTI 边界证明 `1,295` 条定理中的 `1,297` 条内核级 `Requires` 要求，同时接入 `17` 条声明式 [FlowLean](https://github.com/eunomia-bpf/flowlean) 契约（`verification/flowlean.toml`）和 `3/3` 项人工注入故障的变异测试，确保破坏控制流守卫的改动会被 Lean 内核直接拒绝。

整个生产 Rust 代码库保持零 `transmute`、圈复杂度上限 `20`，核心 crate 通过 Miri 检查，宿主机测试覆盖 `883/883` 项 C ABI、DMA 与双版本 CUPTI 负面用例（含 128 次并发信号重入风暴与 `fork()` 安全回归）。

## 当前边界与仍在推进的工作

仓库对现有边界与未覆盖范围做了明确标注：

- **显式原生可信基（占生产 SLOC 的 `69.41%`）：** `218` 行 C11 垫片（`cupti/c/shim.c`）、`113` 行原子适配层、未做值提取的 FFI/CUPTI 内部代码、AArch64 系统调用汇编，以及 NVIDIA OpenRM 内核驱动和 GSP 固件均位于第一层值语义证明之外。
- **单趟周期 PM 计数器的公开排除项（[#86](https://github.com/eunomia-bpf/rupti/issues/86)）：** 周期 OpenRM PM 采样已与 CUDA 13.0 `libnvperf_host.so` 在七款芯片上逐字对齐 `752/752` 个寄存器配置字；L2 命中率、独立 NVLink 收发单元、多趟停顿占比、多 FBP 单播偏移以及真机 DRAM 字节与扇区换算校准仍在 `#86` 中持续推进。
- **平台范围：** 无侵入 CUPTI 替换库面向 Linux x86-64 与 AArch64 的 CUDA 12/13；直连 OpenRM 硬件 PMM 与 Warp PC 采样面向 Ampere 至 Blackwell 的 Linux OpenRM 驱动，旧架构返回 `-ENOTSUP`。

## 五分钟上手实测

在装有 Rust 1.98.1 与 GCC 的 Linux 机器上构建 `libcupti.so.12` 与 `libcupti.so.13`，无需修改一行 PyTorch 或 CUDA 代码即可切换：

```sh
git clone https://github.com/eunomia-bpf/rupti.git
cd rupti
./cupti/build.sh

# CUDA 13 默认零环境变量，自动启用逐节点 QMD 图计时
LD_PRELOAD="$PWD/target/release/libcupti.so.13" python3 train.py

# 可选整图模式，把大模型解码剖析开销压到最低
RUPTI_GRAPH_TIMING=whole LD_PRELOAD="$PWD/target/release/libcupti.so.13" python3 decode.py
```

如果在 Ampere、Hopper 或 Blackwell GPU 上想直接试跑 OpenRM 实时 Warp PC 采样：

```sh
./benchmarks/build_probe.sh target/release/openrm_probe
LD_LIBRARY_PATH="$PWD/target/release" ./target/release/openrm_probe 2 --cuda-pc-stream
```

全部源码、Lean 4 证明、四款 GPU 真机基准数据与发布包均以 MIT 协议开源在 [github.com/eunomia-bpf/rupti](https://github.com/eunomia-bpf/rupti)。
