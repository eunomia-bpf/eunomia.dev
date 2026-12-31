---
date: 2026-12-30
slug: ebpfos-linux-as-composable-ebpf-components
description: 我们把 Linux 7.1.8 的全部 C 函数编译为 eBPF 组件，让运行中的内核能够按服务在线替换代码并随时回滚。在四档配置（最多 31,692 个函数）上，66% 到 70% 通过验证器，最高 91.8% 无需预设钩子即可在线替换，基准开销为原生的 1.014× 到 1.142×。
---

# 我们把整个 Linux 编译成 eBPF，并在线替换任意函数

把 Web 服务、PostgreSQL 和 Redis 放在同一台 Linux 机器上，它们共用同一份内核镜像。只要改内核，整台机器上的服务就得一起承担后果。我们在测试虚拟机上把 `ext4` 换成更新的上游版本后，静态 HTTP 吞吐涨了 1.3%，但同一台机器上的 PostgreSQL 掉了 5.8%，Redis 掉了 3.4% 到 4.0%。面对这种结果，运维只能二选一：全机扛下回退，或者全机放弃升级。`sched_ext` 和 `struct_ops` 这类标准 eBPF 钩子能按负载定制，但只在上游提前埋好接口的位置生效；内核热补丁能改任意函数，却一改就是整机生效，且跳过验证。

我们做了 [eBPFOS](https://github.com/eunomia-bpf/ebpfos) 来试另一条路。不再往单体 C 内核的固定钩子上挂小段 eBPF，而是直接把 Linux 自己的 C 源码编译成 eBPF 组件，在构建期跑完验证器和 JIT，把生成的机器码链接进启动镜像；等机器跑起来，再按整机、进程树、cgroup、内核对象甚至单个请求，给几乎任意函数热发布新版本，同时让旁边的服务继续跑旧版本。

在四档 Linux 7.1.8 配置（22,217 到 31,692 个 C 函数）上，所有函数都能编译成 eBPF，66.2% 到 70.0% 通过了内核验证器，91.5% 到 91.8% 无需预设钩子即可在线替换并回滚。代价同样摆在明面上：把未特化的默认内核这样跑起来，真实应用的基准开销是原生 Linux 的 1.014×（Redis GET）到 1.142×（nginx），今天也仍有大约三分之一的函数需要退回到未验证的可信层。

<!-- more -->

## 内核是怎么编出来、又是怎么切换的

如果靠人把 Linux 重写成受限 eBPF C，版本很快就会锁死在旧分支上。eBPFOS 直接从上游 Linux 7.1.8 的 Clang LTO 构建产物出发，结构体布局和语义沿用原版源码。组件编译器把每个 C 函数编成一个 eBPF 程序，再把入口函数、私有辅助函数和私有状态按 BTF 类型打包成组件。图 1 展示了从构建期编译到运行期多版本并存的完整路径。

![eBPFOS 构建期将 Linux 7.1.8 编译为 eBPF 组件，运行期在单个内核内按作用域选择版本](imgs/ebpfos-overview-zh.svg)

硬件入口、控制寄存器读写、TLB 刷新和内联汇编无法直接写成标准 eBPF 指令。eBPFOS 把这些单条机器指令封装为 KOperations：每条指令配一段简短的 eBPF 证明序列说明其语义，验证器先检查这段序列，再由 JIT 在对应位置直接发射原生机器指令。

验证和 JIT 编译全部在构建镜像时提前做完，生成的机器码直接链接进启动镜像。普通调用直接跑原生机器码，省去字节码解释器，也不会在未替换的路径上插额外分发检查。在最完整的 `04-isolation` 配置里，31,692 个函数里有 31,691 个从开机起就作为链接 eBPF 运行，`bzImage` 体积从 5.0 MB 增至 6.7 MB。

开机之后，写一个替换组件不用套任何钩子宏，直接按目标内核函数的 C 签名写即可。`hello` 示例替换 `__x64_sys_getpgid` 只有五行 C 代码：

```c
struct pt_regs;
__attribute__((noinline)) long __x64_sys_getpgid(const struct pt_regs *frame)
{
    return 63001;
}
char LICENSE[] __attribute__((section("license"),used)) = "GPL";
```

执行 `ebpfos publish` 会把新版本加载到旧代码旁边，绑到整机、进程树、cgroup、内核对象或单个应用的指定请求上。组件内部保持直接 BPF 调用，跨组件调用在发布时按 BTF 类型和版本绑定。用 `ebpfos rollback` 卸载这次发布后，新调用立刻切回旧版本，业务进程照常运行。

## 有多少代码能过验证器，剩下的卡在哪

把原版内核 C 编成 eBPF 字节码在整棵树上都能成功，真正的边界在内核验证器。eBPFOS 按函数把这条边界记清楚：通过验证器检查的归入已验证层（verified）；没过的归入可信层（trusted），目录和加载日志里都写明跳过了检查。

| 内核配置 | C 函数总数 | 编译为 eBPF | 通过验证器 | 在线替换并恢复 |
|---|---:|---:|---:|---:|
| `01-minimal` | 22,217 | 22,217 | 15,540（69.9%） | 20,117 |
| `02-network` | 26,867 | 26,867 | 18,794（70.0%） | 24,327 |
| `03-filesystems` | 30,738 | 30,738 | 20,539（66.8%） | 28,132（91.5%） |
| `04-isolation` | 31,692 | 31,692 | 20,980（66.2%） | 29,094（91.8%） |

在 `04-isolation` 中，能够在线替换并恢复的 29,094 个函数由 19,094 个已验证函数和 10,000 个可信函数组成。剩下 8.2% 里绝大多数也不是打补丁失败：其中 1,967 个是启动完毕后内核就已经释放掉的 `__init` 函数，内存里已经没有可替换的活代码。

[04-isolation 全量统计](https://github.com/eunomia-bpf/ebpfos/blob/main/experiments/measure/rungs/04-isolation/2026-11-20/analysis.md) 里的验证器拒绝分布比总通过率更有意思。多数人会猜内核里的无界循环是最大拦路虎，但在记录了验证器拒绝诊断的 8,165 个定义里，因循环上界被拒的只有 17 个。将近八成的拒绝集中在指针和内存边界追踪上：强转或可空 RCU 指针导致的指针来源丢失（3,684 个）、只读内存偏移越界（1,367 个）和内存边界尺寸不足（1,358 个），排在后面的是可睡眠上下文不匹配（342 个）和 C 递归（208 个）。这也是我们正在把内核底座迁向 Linux 7.5 的原因：上游新重写的数据流不动点验证器正好针对指针与边界分析，比在 7.1.8 上叠补丁更直接。

## 按服务替换，什么时候划算

以下数据全部来自 4 vCPU KVM 虚拟机记录，原始索引在 [paper-numbers.md](https://github.com/eunomia-bpf/ebpfos/blob/main/docs/evaluation/paper-numbers.md)。

最直接的收益来自在同机混部场景下，只为单个网络服务发布通过验证的内核快速路径。旁边跑着常规 nginx 负载保持原路径不变，目标服务跑自己的验证组件：

| 服务（已验证组件，与承压 nginx 同机混部） | 相对原生 Linux 吞吐 | 补充 |
|---|---:|---|
| BIND（DNS over TCP） | **14.0×** | 仅作用于 BIND 所在作用域 |
| Unbound（DNS over TCP） | **11.6×** | 单机平均延迟降至原生 1/3 |
| Apache（静态 HTTP） | **11.0×** | 单独运行时为 13.45× |
| Memcached GET | **2.9×** | 仅作用于 Memcached 所在作用域 |
| Redis GET | **2.5×** | p99 延迟从 2.6 到 2.9 ms 降至 0.58 到 0.85 ms |

粒度还能细到单个进程内的请求级。在单个 nginx 实例的按请求测试里，只把匹配请求切到定制路径，完成了 994,872 次逐字节校验的响应，选中请求的吞吐提升了 296.6%。

另一类场景是替换上游根本没留钩子的内部子系统。把上游新版 `ext4` 编成 692 个组件，在线替换运行中 `ext4` 的 800 个入口和 36 张操作表，全程零错误；同一台机器上静态 HTTP 可以拿走 +1.3%，PostgreSQL（−5.8%）和 Redis（−3.4% 到 −4.0%）继续跑旧版。把 Linux v7.2-rc1 的 `virtio-net`（101 个程序）热替到运行中的 v7.1.8 上，HTTP 吞吐涨了 4.4%，p99 延迟降了 4.6%。在 PostgreSQL 持续承压期间连续发布 12 个上游修复，完成 200,179 次事务零失败，发布停顿中位数 87 ms。

当一项改动对不同业务一正一负时，作用域的价值最清晰。在一组只允许负载修改自身作用域内 BPF map ID 分配器的实验里，LLVM 编译快了 40.9 秒，内核编译快了 1.57 秒，但 `npm test` 慢了 19.2 秒；有了作用域发布和回滚，赢的场景留下，输的场景直接撤回。容器还可以要求只运行已验证代码视图：路径上 2,218 个定义有 1,368 个通过验证，视图内 nginx 保持原生的 69.9%、PostgreSQL 保持 93.3%（作为对照，gVisor 上的 nginx 只有原生的 7.3%），往视图里单独发布修复后的 `clone_mnt`，上游测试在容器内 6/6 通过，容器外仍是 1/6。

## 常规路径的账单

快速路径的倍数只说明了一面，常规路径的基准开销才决定这笔账划不划算。在 4 vCPU KVM 虚拟机上，通过十组原生 Linux 7.1.8 与链接 eBPF 镜像（AOT）的交替对照，不做特化时的开销如下：

| 负载 | 链接 eBPF（AOT）相对原生开销 |
|---|---:|
| Redis GET | **1.014×** |
| Linux 内核编译 | **1.030×** |
| PostgreSQL | **1.058×** |
| Redis SET | **1.067×** |
| nginx | **1.142×** |

切换本身也有可测的停顿。4,000 次高频热切换压测下，AOT 内核完成 656,769 次操作，原生是 816,749 次；间隔 2 秒连续切 100 次 `virtio-net`，数据包停顿中位数 26.4 ms，最大 51.9 ms。如果一台机器只跑单一固定业务、从来不需要按服务换内核代码，为 nginx 多付 14.2% 的基准开销显然不划算；只有在线替换或按服务特化的收益超过这笔账单时，这套设计才成立。

## 共享状态与边界

两个版本的代码同时跑在同一批 inode、socket 和页表上，前提是一次操作不能在半途跨版本。eBPFOS 把版本选择绑在操作入口：提交发布在同一步原子更新绑定和选择规则，已经在途的操作继续用进入时的版本跑完；回滚只切回后续调用的规则，旧代码等在途调用排空后再回收。

为了独立检查这套切换逻辑，[`formal/`](https://github.com/eunomia-bpf/ebpfos/tree/main/formal) 提供了一套独立的 Lean 4 模型（164 个文件、约 3 万行代码、1,704 条定理和引理，无 `sorry`，无第三方证明库依赖）。证明确立了四件事：单次逻辑操作只运行在一套配置下，每个作用域表现为一致的独立系统，不同作用域只通过声明的共享数据交互，以及回滚能干净恢复旧选择。这些证明针对形式化模型而非 C 和 JIT 产物本身，两者的对接前提列在 [`formal/mapping.md`](https://github.com/eunomia-bpf/ebpfos/blob/main/formal/mapping.md)。

有四条实际边界需要记清。完整配置下今天仍有 30% 到 34% 的函数处于可信层，判断某个组件是否通过验证必须看实际加载日志。作用域隔离的是代码版本，底层内核内存依然共享，不能替代虚拟机的硬件安全边界。回滚只恢复后续调用的代码选择，不会撤销已经落盘的文件写入。最后，当前预构建发行包面向 x86-64 上的 Linux 7.1.8，组件需匹配运行中内核的 BTF 与目录，向 Linux 7.5 的迁移正在进行中。

## 代码与体验

在一台装有 Python 3.12+、LLVM 18、QEMU 且打开 `/dev/kvm` 的 x86-64 Linux 主机上，可以直接拉取预构建包运行 `hello` 示例，无需从头编内核：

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

运行中，新建 cgroup 里的进程在发布和回滚前后依次看到 `getpgid(0)` 返回 `0 -> 63001 -> 0`，同一内核上位于 cgroup 外的进程全程看到 `0`。在运行中的虚拟机内，对应命令是 `ebpfos publish` 和 `ebpfos rollback`，`ebpfos mcp` 也把它们暴露成了 MCP 工具。

完整源码、预构建镜像、Lean 证明和实验记录都在 [github.com/eunomia-bpf/ebpfos](https://github.com/eunomia-bpf/ebpfos)。