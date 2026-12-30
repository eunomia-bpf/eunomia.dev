---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: 我们把 Linux 7.1.8 的全部 C 函数编译为 eBPF 组件，让运行中的内核能够按服务在线替换代码并随时回滚。在四档配置（最多 31,692 个函数）上，66% 到 70% 通过验证器，最高 91.8% 无需预设钩子即可在线替换，基准开销为原生的 1.014× 到 1.142×。
---

# 我们把整个 Linux 编译成 eBPF，并在线替换任意函数

把 nginx、PostgreSQL 和 Redis 放在同一台 Linux 机器上，它们共用同一份内核镜像。只要升级子系统，整台机器上的服务就得一起承担结果。在我们的测试虚拟机上，把运行中的 `ext4` 换成更新的上游版本后，静态 HTTP 吞吐涨了 1.3%，但同一台机器上的 PostgreSQL 掉了 5.8%，Redis 掉了 3.4% 到 4.0%。面对这种分歧，运维只能二选一：全机承受回退，或者全机放弃升级。`sched_ext`、`struct_ops` 和 cgroup BPF 能按负载定制，但只在上游预先埋好钩子的位置生效；内核热补丁能改任意函数，却一改就是整机生效，且跳过静态验证。

[eBPFOS](https://github.com/eunomia-bpf/ebpfos) 把这套结构反过来做：不再往单体 C 内核的固定钩子上挂小段 eBPF，而是直接把 Linux 自己的 C 源码编译成 eBPF 组件，在构建期跑完内核验证器和 JIT，把生成的机器码链接进启动镜像；等机器跑起来，再按整机、进程树、cgroup、内核对象甚至单个请求，给几乎任意函数热发布新版本，让旁边其他服务继续跑旧版本。

在四档 Linux 7.1.8 配置（22,217 到 31,692 个 C 函数）上，所有函数都能编译成 eBPF，66.2% 到 70.0% 通过了内核验证器，91.5% 到 91.8% 无需预设钩子即可在线替换并回滚。代价同样具体：把未特化的默认内核整个跑成链接 eBPF，真实应用的基准开销是原生 Linux 的 1.014×（Redis GET）到 1.142×（nginx），今天也仍有大约三分之一的函数退回到未验证的可信层。下面我们直接拆开代码与测量记录：启动后的内核里实际跑着什么、剩下 8.2% 为什么不参与热替换、验证器具体卡在哪些报错、多版本共享内存如何保持一致，以及账单和边界在哪。

<!-- more -->

## 一个组件长什么样，开机后内核里跑着什么

在 eBPFOS 里写一个替换组件，不需要套任何预设钩子宏，直接按目标内核函数原本的 C 签名写即可。最小示例 `examples/hello/syscall.c` 替换 `__x64_sys_getpgid`，完整源码只有下面几行：

```c
#ifndef HELLO_RESULT
#define HELLO_RESULT 63001
#endif

struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return HELLO_RESULT;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

为了对整棵内核做同样的事而不锁死在手写分支上，eBPFOS 直接从上游 Linux 7.1.8 的 Clang LTO 构建产物出发，结构体布局和语义完全沿用原版源码。组件编译器把每个 C 函数编成一个 eBPF 程序，再把入口函数、私有辅助函数和私有状态按 BTF 类型打包成组件。图 1 是从构建期编译到运行期多版本并存的整体路径。

![eBPFOS 构建期将 Linux 7.1.8 编译为 eBPF 组件，运行期在单个内核内按作用域选择版本](imgs/ebpfos-overview-zh.svg)

硬件入口、控制寄存器读写、TLB 刷新和内联汇编超出了标准 eBPF 指令集的范围。eBPFOS 将这些单条机器指令建模为 KOperations：每条指令配一段描述语义的 eBPF 证明序列，先由验证器检查这段序列，再由 JIT 在对应位置直接发射原生机器指令。

验证和 JIT 编译全部在构建内核镜像时完成，生成的机器码直接链接进启动镜像。因此常规热路径由硬件直接执行原生机器码，省去字节码解释器和未替换路径上的额外分发检查。在最完整的 `04-isolation` 配置里，31,692 个 C 定义中有 31,691 个从开机起就以链接 eBPF 形态运行；唯一留在原生层的函数是 `bpf_ebpfos_x86_wbnoinvd`，它在加载时返回了 `-524`（`ENOTSUPP`）。重链接后的 AOT `bzImage` 从原生的 5,006,336 字节（5.0 MB）增至 6,685,696 字节（6.7 MB），`vmlinux` 从 153 MB 增至 177 MB。

内核跑起来之后，`ebpfos publish` 会把新编译的组件加载到旧版本旁边，再绑到指定作用域：整机（`global`）、进程或进程树（`pid`）、控制组（`cgroup`）、特定内核对象（`object`），或者单个应用里被选中的请求。组件内部保持直接 BPF 调用，跨组件调用在发布时按符号、BTF 类型和类型版本完成绑定。执行 `ebpfos rollback` 卸载该次发布后，后续调用立即回到旧版本，业务进程照常运行。

## 为什么 91.8% 能在线替换，以及验证器卡在哪些报错

把原版内核 C 编出 eBPF 字节码在整棵树上都能跑通，真正的边界划在“能否过验证器”和“能否进入在线替换事务”两步。

| 内核配置 | C 函数总数 | 编译为 eBPF | 通过验证器 | 在线替换并恢复 |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540（69.9%） | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794（70.0%） | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539（66.8%） | 28,132（91.5%） |
| `04-isolation` | 31,692 | 31,692 | 20,980（66.2%） | 29,094（91.8%） |

每个函数都显式记录自己的层级：**已验证层（verified）**表示程序在加载契约下通过了内核验证器；**可信层（trusted）**表示跳过了验证检查，且跳过状态同时写在目录和加载日志里。在 `04-isolation` 中，能够在线替换并恢复的 29,094 个定义由 19,094 个已验证函数和 10,000 个可信函数组成。

剩下没进在线替换的 2,598 个函数（8.2%），绝大多数并不是打补丁失败。在 [04-isolation 全量记录](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md) 里，有 1,967 个属于 `retired_init_text`（Linux 启动完毕后就已经释放掉的 `__init` 函数，内存里已无活代码可替）；其余包括 21 个位于核心 `.text` 之外的函数、6 个替换时触发运行时挂起的函数、1 个加载失败的 `bpf_ebpfos_x86_wbnoinvd`（`-524`），以及一批缺少逐函数发布回执的 609 个函数。

同一份记录里的验证器拒绝分布打破了常见直觉。很多人默认内核里的无界循环会让验证器大面积报错。但在 `04-isolation` 记录了验证器拒绝诊断的 8,165 个定义中，`loop_bound` 只拒绝了 17 个函数（例如 `tracing_wait_pipe` 和 `update_tracer_options`）。近八成的拒绝集中在三类内存追踪报错上：

- `pointer_provenance`（3,684 个）：最常见报错是 `R1 invalid mem access 'rcu_ptr_or_null_'`，典型如 `page_fault_oops` 和 `perf_trace_task_prctl_unknown`。
- `offset_bounds`（1,367 个）：典型报错为 `value -17179869184 makes rdonly_mem pointer be out of bounds`，如 `phys_pud_init` 和 `add_sysfs_param`。
- `memory_bounds`（1,358 个）：典型报错为 `invalid access to memory, mem_size=1 off=1 size=1`，如 `set_memory_x` 和 `process_scheduled_works`。

排在后面的是可睡眠上下文不匹配（`program_context`，342 个，例如在 `__x64_sys_rt_sigtimedwait` 里调用可睡眠的 `_copy_from_user`）、真实 C 递归（`call_structure`，208 个，如 `__nla_validate_parse` 自调用）、栈溢写宽度问题（`stack`，87 个）以及引用所有权（`ownership`，75 个，如 `do_syslog` 和 `lru_activate`）。这组分布直接解释了为什么我们正在把内核底座迁到 Linux 7.5：上游 7.5 用数据流不动点验证器取代了老的路径枚举分析，正好切中指针来源和边界追踪，比继续在 7.1.8 上打补丁更治本。

## 按作用域替换能做什么

下面所有测量均来自 4 vCPU KVM 虚拟机记录，原始数据索引在 [paper-numbers.md](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md)。

第一类用法，是在一台同时跑着常规 nginx 负载的机器上，只为某个网络服务发布通过验证的内核快速路径组件，让它提速而邻居保持原路径不变：

| 服务（已验证组件，与承压 nginx 同机混部） | 相对原生 Linux 吞吐 | 记录补充 |
|---|---:|---|
| BIND（DNS over TCP） | **14.0×** | 仅作用于 BIND 所在作用域 |
| Unbound（DNS over TCP） | **11.6×** | 单机示例平均延迟降至原生 1/3 |
| Apache（静态 HTTP） | **11.0×** | 单独运行时为 13.45× |
| Memcached GET | **2.9×** | 仅作用于 Memcached 所在作用域 |
| Redis GET | **2.5×** | p99 延迟从 2.6 到 2.9 ms 降至 0.58 到 0.85 ms |

粒度可以细到单个进程内部。在单个 nginx 实例的按请求选择测试中，只把特定请求切到定制内核路径，全程完成了 994,872 次逐字节校验的响应，被选中请求的吞吐提升了 296.6%。

第二类用法，是替换上游原本缺乏钩子的内部子系统。把上游新版 `ext4` 编成 692 个组件，在线替换运行中 `ext4` 的 800 个入口和 36 张操作表，全程零错误；同一台机器上 HTTP 可以享受新版带来的 +1.3%，PostgreSQL（−5.8%）和 Redis（−3.4% 到 −4.0%）则留在旧版。把 Linux v7.2-rc1 的 `virtio-net`（101 个程序）直接热替到运行中的 v7.1.8 上，HTTP 吞吐涨了 4.4%，p99 延迟降了 4.6%。在 PostgreSQL 持续承压期间连续发布 12 个上游修复，全程 200,179 次事务零失败，发布停顿中位数 87 ms。

单函数级别的微调同样能看到按作用域隔离的价值。在 PostgreSQL 所在 cgroup（`0::/postgres-point-read`）里让 `ttwu_queue_wakelist` 返回 `false`，直接走本地激活路径而非唤醒队列；在一组配对的 pgbench 16.4 实测中，吞吐从 34,113.83 升到 40,502.67 TPS，平均延迟从 0.469 ms 降到 0.395 ms 且零失败事务（这是一组功能示例记录，不作为多轮统计基准结论）。按进程作用域修改 `mmap_min_addr`，目标进程在 7 次启动里全部成功映射零页，同机对等进程 0/7 保持拦截。在一组让自动化负载只在自身作用域修改 BPF map ID 分配器的实验里，LLVM 编译快了 40.9 秒，内核编译快了 1.57 秒，但 `npm test` 慢了 19.2 秒；按作用域发布和回滚让赢的场景留下来、输的场景撤回去，不必拿整台机器下注。

容器还可以要求在执行路径上只使用已验证代码视图。在这组测试里，路径上 2,218 个定义有 1,368 个通过验证，视图内 nginx 保持原生的 69.9%，PostgreSQL 保持 93.3%（作为对照，gVisor 上的 nginx 是原生的 7.3%）；往这个视图里单独发布修复后的 `clone_mnt`，上游测试在容器内 6/6 全过，容器外仍是 1/6。

## 整棵内核编成 eBPF 的开销

只看快速路径的加速倍数容易忽略默认代价。在 4 vCPU KVM 虚拟机上，通过十组原生 Linux 7.1.8 与链接 eBPF 镜像（AOT）的交替对照，常规应用不加特化时的基准开销如下：

| 负载 | 链接 eBPF（AOT）相对原生开销 |
|---|---:|
| Redis GET | **1.014×** |
| Linux 内核编译 | **1.030×** |
| PostgreSQL | **1.058×** |
| Redis SET | **1.067×** |
| nginx | **1.142×** |

热切换本身也有可测的停顿。4,000 次高频切换压测下，AOT 内核完成 656,769 次操作，原生内核是 816,749 次；每隔 2 秒切换一次 `virtio-net`、连续切 100 次，数据包停顿中位数 26.4 ms，最大 51.9 ms；12 个补丁的 PostgreSQL 连续更新流里，发布停顿中位数 87 ms。如果一台机器只跑单一固定业务、从不需要按服务换内核代码，为 nginx 多付 14.2% 的基准开销显然不划算。

## 多版本共享内核内存时如何保持一致

在同一个内核里同时跑两个版本的 `ext4` 或系统调用，意味着两版代码共用同一批 inode、socket 和页表。如果一次操作按版本 A 进了内核，跑到一半切去执行版本 B，或者回滚时把旧代码收走了却还有回调指着它，共享状态很快就会损坏。

eBPFOS 把版本选择绑在逻辑操作入口。在独立的 Lean 4 形式化模型（[`formal/Core/PaperClaims.lean`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/Core/PaperClaims.lean)）里，一次发布提交在同一步内更新控制器绑定、递增代际号 `epoch` 并切入新的分发规则：

```lean
def publish {Context} (scopeOf : Context → Scope) (s : State Context)
    (id : Nat) (request : SwitchRequest) : State Context :=
  let bindings := applyPatch request.patch s.switches.bindings
  ⟨{s.tasks with epoch := s.tasks.epoch + 1, rule := dispatch scopeOf bindings},
    ⟨bindings, put s.switches.requests id (some {request with outcome := some true})⟩⟩
```

已经在执行或排队的在途操作沿用进入时捕获的 `choice`，因此在线切换不会把单次操作劈成两半；回滚卸载发布后，新请求立刻走回旧规则，旧代码则等全部在途操作排空后再回收。

整个 [`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) 目录包含 164 个文件、约 3 万行代码、1,704 条定理和引理（无 `sorry`，无第三方证明库依赖）。其中 `PaperClaims.claim_1_configuration`、`PaperClaims.claim_2_scope_system` 等顶层定理在切换控制器、可迁移逻辑线程和共享 TSO 内存模型上确立了四条性质：单次逻辑操作全程运行在一套一致的配置下，每个作用域表现为自洽的独立系统，不同作用域只通过声明的共享数据交互，以及卸载发布可干净恢复先前的代码选择。需要说明的是，证明针对形式化模型本身而非编译后的 C 与 JIT 二进制；模型与运行期内核之间的实现前提列在 [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md)。

## 目前的边界

eBPFOS 目前仍是研究原型，有四条明确的边界。

完整配置下，今天仍有 30% 到 34% 的函数落在可信层，跳过了验证器检查。容器启用已验证视图时，静态安全保证只覆盖真正过检的路径，判断某个组件是否通过验证应以实际加载日志为准，而非目录标注。

不同作用域运行不同版本的代码，但底层共享同一片内核内存和数据结构。按 cgroup 或进程树切换组件隔离的是代码版本，硬件和虚拟机级别的安全隔离仍由虚拟机负责。

执行 `ebpfos rollback` 会把后续调用切回旧版本代码，同时保留已经落盘的文件写入与应用状态；被卸载的旧版本代码也在全部在途调用和回调结束后才回收。

当前预构建发行包只面向 x86-64 上的固定 Linux 7.1.8 版本，组件必须对照匹配内核的 BTF 和目录来编译。向 Linux 7.5 的迁移正在推进，用于压低真实内核 C 的验证拒绝率，跨架构支持留待后续工作。

## 运行与复现

在一台装有 Python 3.12+、LLVM 18、QEMU 且打开 `/dev/kvm` 的 x86-64 Linux 主机上，可以直接拉取预构建包运行 `hello` cgroup 示例，无需从头编译内核：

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

运行过程中，新建 cgroup 里的进程在发布和回滚前后依次看到 `getpgid(0)` 返回 `0 -> 63001 -> 0`，同一内核上位于 cgroup 外的对等进程全程看到 `0`。在运行中的虚拟机内，对应的命令就是 `ebpfos publish` 和 `ebpfos rollback`；`ebpfos mcp` 也把这组命令暴露成了 MCP 工具。

完整源码、预构建镜像、Lean 证明和每组实验的原始记录都在 [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos)。