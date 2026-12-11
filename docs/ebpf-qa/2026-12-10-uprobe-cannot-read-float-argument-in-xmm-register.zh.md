# 为什么 uprobe 程序永远读不到只存在于寄存器里的浮点参数，而内核要补这条路得去借谁的机制？

**简答：** 因为 uprobe 交给 BPF 程序的寄存器状态只有 `pt_regs`，而在 x86-64 上
`pt_regs` 里根本没有任何向量寄存器——它保存的栈帧是 168 字节的通用寄存器、
程序计数器和标志位。按 C、Rust 或 Go 的调用约定，浮点参数走 XMM 寄存器；
如果编译器没有把它溢写到栈上，程序就没有任何可达的副本，也就没有任何地址
可以交给 `bpf_probe_read_user()`。正在评审的补丁并不是去扩展 `pt_regs`，
而是去借用 ptrace 和 core dump 早就在用的一套机制——任务的 `NT_PRFPREG`
regset——并把它作为一个新的可睡眠 kfunc `bpf_get_user_fpregs()` 暴露出来。
正是这次借用决定了这个特性的全部形状：必须可睡眠，因为 regset 的读取函数
可能睡眠；只能用于 uprobe，因为只有 uprobe 是在被探测任务自身上下文中运行
它们。

## 机制

### 1. uprobe 到底能看到什么

uprobe 的 BPF 程序是以被打断的用户上下文的 `pt_regs` 作为上下文运行的。
在 x86-64 上，这个结构就是一份固定的通用寄存器列表，直到 `FRAME_SIZE 168`
结束（见定义 ptrace 寄存器帧的 x86 UAPI 头文件）：从 `R15`
到 `RAX`，加上 `RIP`、`RSP`、标志位和段选择子。里面既没有 XMM 也没有 YMM
寄存器，入口路径也不会保存它们——内核在快速路径上根本不碰 FPU 状态。
而调用约定让这成为常态而非特例：x86-64 psABI 把前八个浮点参数放进 XMM
寄存器，Go 编译器在 amd64 的内部 ABI 文档里把 X0–X14 写成它的浮点参数与
返回值序列。优化后的代码经常根本不会把 `float` 或 `double` 溢写到栈上，
于是那个值从来没有对应的内存位置。而 BPF 读取用户内存的所有 helper 读的都是
内存——对一个只存在于寄存器里的值来说，那完全是错的地址空间。

### 2. 内核其实早就有了统一的读取方式

所有支持 ptrace 的架构都把浮点状态导出为一个 *regset*，note 类型是
`NT_PRFPREG`，也就是 `PTRACE_GETREGSET` 取的东西。`kernel/regset.c` 里的
通用访问函数 `regset_get()` 负责查表并调用架构的 getter 把内容写进缓冲区；
`regset_get_alloc()` 是另一个变体，它自己分配大小合适的缓冲区。在 x86-64
上，64 位的 `NT_PRFPREG` regset 的长度声明为 `sizeof(struct fxregs_state)`，
getter 是 `xfpregs_get()`，所以返回的布局就是标准 FXSAVE 区：先是
`st_space`（八个 x87 寄存器），随后是 `xmm_space`，每个寄存器 16 字节——
这就是为什么读取者把某个值的位置算成 `struct fxregs_state` 中 `xmm_space`
的偏移加上寄存器编号乘 16。`xfpregs_get()` 也顺带展示了所有人都容易漏掉
的一步：在拷贝之前，如果目标就是当前任务，它会先把 FPU 状态的内存镜像同步
到最新，因为活动寄存器里的内容可能还没保存过。各家架构底下差别很大——x86
从 FPU 保存区填充 regset，而 RISC-V 在显式保存活动状态之后从线程私有的
保存区写出，并且它的 getter 对尾部字段使用带类型的写入。

### 3. 为什么这个 kfunc 必须可睡眠，而且只有 uprobe 能用

评审中的 kfunc 注册时带上了可睡眠标志（`KF_SLEEPABLE`），并且因为它暴露了
用户寄存器内容，还带上了 `KF_PERFMON`——即 `include/linux/btf.h` 里文档化的
能力标志，与那些受 perfmon 门控的 kfunc 是同一套机制。可睡眠不是偏好问题：
通用 regset 路径可能睡眠，所以调用方必须能睡。校验器判断一个程序能否可睡眠
的规则是 `kernel/bpf/verifier.c` 里的 `can_be_sleepable()`，它允许
`BPF_PROG_TYPE_KPROBE` 类型，注释写着"only for uprobes"——kprobe 不能睡眠，
因为它在持锁状态下运行；而 `kernel/trace/bpf_trace.c` 中的 uprobe 运行路径
使用的是可睡眠的读侧临界区，并且就在被探测的任务上执行程序，此时该任务的
内存和 FPU 状态都是当前的。这也解释了为什么从 `bpf_wq` 或 task work 这类
延迟回调里调用它会返回 `-EPERM`：这些回调同样可睡眠，但它们运行在另一个任务
里——往往是一个根本没有用户 FPU 状态可读的内核工作线程。

### 4. 评审暴露出来的边界：谁负责目标缓冲区的对齐

这条系列里最有意思的评审往来，争的不是特性本身，而是一个指针。v2 把 regset
直接拷贝进 BPF 程序给的目标缓冲区。而架构 getter 是允许用*带类型*的存储来写的
——`membuf_store()` 这个 helper 就是通过缓冲区指针做一次 C 赋值——带类型的
存储隐含假设目标对该类型是对齐的。BPF 程序完全可以传一个只按字节对齐的
缓冲区，于是这样的存储可能触发异常。ptrace 从来没有这个问题，因为它填充的是
`regset_get_alloc()` 分配出来的缓冲区，对齐由内核掌控。RFC 版本里有一个对齐的
中转缓冲区，v2 为了省一次拷贝把它去掉了，评审又把它请了回来：改用
`regset_get_alloc()`。对 kfunc 作者来说，这里的通用规则很清楚：一个接受调用方
任意缓冲区的 helper，不能假设内核内原始调用方隐含提供的对齐性——"按构造天然
对齐"这类不变量，恰恰是只对原调用方成立的东西。

### 5. 值还可能读到过期的

借用 regset 接口也就借用了它的各家架构行为，而这一点并不统一。有些架构的
getter 会先把活动的 FPU 状态保存到内存再读——x86 的 getter 会做同步，RISC-V
的 getter 在目标是当前任务时会调用它的保存例程。另一些则直接读那个只反映
"上一次保存到内存"的线程字段，这也是为什么在这些架构上 core dump 可能带着
过期的浮点值——而从 uprobe 里读 regset 会继承同样的过期性。补丁系列明确点名
了 MIPS 与 C-SKY：它们的 `NT_PRFPREG` getter 不会先保存当前任务的活动 FPU
状态，所以读回来的可能是旧值。

## 验证与排查路径

1. **先证明"寄存器还是栈"这条边界，再相信任何变通办法。** 在 x86-64 上，
   给一个接收 `double` 的函数挂一个可睡眠 uprobe（用可睡眠程序标志，或者用
   你所用加载器的 sleepable 选项），然后从上下文读通用参数寄存器：浮点参数
   不在那里。再把同一个函数关掉优化编译一次，编译器的溢写会让值出现在栈上——
   这正是那种不该依赖的脆弱行为。
2. **确认你的加载器到底能挂什么。** kprobe 与 kprobe-multi 的挂载路径会拒绝
   可睡眠程序；只有 uprobe 运行路径支持这个可睡眠上下文，而 multi-kprobe 的
   `link_create` 会直接拒绝可睡眠程序。
3. **在你实际运行的机器上验证布局，而不是照文档推算。** 从同一个任务用
   `PTRACE_GETREGSET` 加 `NT_PRFPREG` 读一次 regset，与 BPF 侧抓到的内容逐
   字节比对：这个 kfunc 承诺的就是 ptrace 的布局；如果不一致，说明你读的范围
   超出了该 getter 支持的形态（例如不支持 FXSR 的内核填的是更旧的布局）。
4. **给目标缓冲区一个自然对齐。** 无论评审结论如何，传一个 16 字节对齐的
   缓冲区就能消掉 v2 那次往来暴露的异常风险，而在 BPF 里这几乎不花钱：栈槽
   本来就是 8 字节为单位。
5. **预期需要能力位。** 这个 kfunc 带 perfmon 标志，调用它的程序就需要
   perfmon 能力，和其他读取任务状态的 kfunc 一样；如果加载时报权限错误，应该
   去检查进程的能力位，而不是去翻校验器日志。

## 局限

- 这里描述的 kfunc 在写作时仍是评审中的补丁系列，不是已合并的行为；当前内核
  没有任何受支持的方式从 uprobe 读取向量寄存器，而且 v2 的评审里已经预告了
  带对齐修复的 v3。
- 接口返回的是整片寄存器区，不是"第 N 个参数"。把源码里的某个参数映射到某个
  寄存器编号是工具自己的工作，而且取决于调用约定和优化等级；System V psABI
  的序列与内部 ABI 文档里的 Go 序列都不随编译器版本保持稳定。
- 过期性是按架构成立的性质，不是这个 kfunc 的通用性质；把一个架构的行为当成
  普适规律的程序，在 MIPS 和 C-SKY 上就会错。
- 这里说的是 uprobe 处*用户*任务的向量寄存器。内核侧的向量状态是另一个问题，
  不由这个 regset 暴露。
- 来源是公开的，但本页不点名：这条边界来自一封邮件列表评审串以及该串引用的
  主线代码；本页引用的是代码，不是参与者。

## 参考

- [BPF 邮件列表上的 v2 系列](https://lore.kernel.org/bpf/20261210223553.2612208-1-deparker@redhat.com/T/) — 封面信、带能力与可睡眠标志的 kfunc 实现，以及关于目标缓冲区对齐和延迟回调行为的评审回复。
- [uprobe 看到的通用寄存器布局](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/include/uapi/asm/ptrace-abi.h) — x86-64 的保存寄存器帧，不含任何向量寄存器，长度 168 字节。
- [通用 regset 访问函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/regset.c) — `regset_get()` 与 `regset_get_alloc()`，后者分配 ptrace 所依赖的对齐缓冲区。
- [x86 浮点 regset 的读取函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/kernel/fpu/regset.c) — `xfpregs_get()` 同步活动状态并按 FXSAVE 形状拷贝。
- [x86 的 regset 表](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/kernel/ptrace.c) — 以 FXSAVE 结构为长度的 64 位浮点 regset 声明。
- [FPU 保存区的布局](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/x86/include/asm/fpu/types.h) — FXSAVE 状态，向量寄存器区在 x87 区之后。
- [regset 读取函数使用的带类型存储](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/uaccess.h) — 通过目标指针做带类型赋值的缓冲区写入宏。
- [会先保存活动状态的 getter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/riscv/kernel/ptrace.c) — RISC-V 浮点 getter 先调用保存例程再写缓冲区。
- [不会先保存的 getter](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/arch/mips/kernel/ptrace.c) — MIPS 浮点 getter 直接读线程里已保存的寄存器字段。
- [可睡眠资格的判定规则](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — `can_be_sleepable()` 只在 uprobe 情形下允许 kprobe 程序类型。
- [uprobe 的运行路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/trace/bpf_trace.c) — 可睡眠 uprobe 在被探测任务上运行，以及 multi-kprobe 挂载拒绝可睡眠程序。
- [kfunc 标志的定义](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/btf.h) — kfunc 注册可携带的可睡眠与 perfmon 能力标志。
- [读取 regset 的 ptrace 请求](https://man7.org/linux/man-pages/man2/ptrace.2.html) — 该 kfunc 承诺的布局所对应的请求，以及它点名的 note 类型。
- [Kernel functions 文档](https://docs.kernel.org/bpf/kfuncs.html) — 该系列新增小节所遵循的 kfunc 文档格式。
- [Go 内部 ABI 文档](https://raw.githubusercontent.com/golang/go/master/src/cmd/compile/abi-internal.md) — amd64 的整数与浮点参数、返回值寄存器序列。
- [x86-64 psABI 项目](https://gitlab.com/x86-psABIs/x86-64-ABI/-/wikis/home) — 用寄存器传递向量参数的 System V amd64 调用约定。

## 当日社区讨论

覆盖情况：两个已加入归档计划的 Slack 工作区（三个在允许列表中的频道）通过
批准的只读归档读取；快照工具受限的七天窗口内只有四条简短消息，全部属于同
一条关于埋点约定的讨论线，因此归档侧这次提供的是一条线索，而不是本页的
问题。两个允许列表中的 Discord 工作区（十个频道）无法读取——可见的网页
客户端停在登录页、没有活动会话——所以那部分活动是覆盖缺口，不是没有内容。
公开的 r/eBPF 页面通过可见浏览器读取，窗口内是项目帖和链接，没有一个当日
可回答的问题。bpf 邮件列表归档以公开网页形式读取，提供了上面的问题和下面
大部分主题；它的当日窗口大约有二十来个讨论串根，多数是评审中的补丁系列。

**浮点 uprobe 这条线（本页锚点）。** 当天对追踪工具最清晰的新想法，而它存在
的理由很具体：一个 Go 调试器的 eBPF 后端目前完全无法追踪 `float` 值。它引来
的评审本身值得单独一读，因为最尖锐的意见争的不是设计而是缓冲区对齐——这说
明机制本身很快就被接受了。维护者侧的现实约束正是本页边界那节讲的：这个
kfunc 必须可睡眠，于是它被限制在 uprobe 上；而延迟的工作队列回调必须被拒绝，
因为它们运行在被探测任务之外。

**编译器后端和校验器在一个栈槽上意见不一致。** 一个 RFC 系列提出让校验器
跟踪"写入靠近帧指针的那半个 8 字节栈槽"的 4 字节溢写。驱动它的例子是一次
编译器实验级的尝试：某个后端把一个 32 位循环计数器紧挨着另一个 32 位值溢写，
生成的程序访问了两个共享同一个校验器槽的地址，于是一次丢失计数器跟踪的 reload
让这个有界循环看起来是无界的。另一条回复对所有做这类工作的人都有分量：两大
主流架构的栈上限是 2 KB；他们用来推理的那个 "infinite loop detected" 诊断在
开发分支里已经不存在了——现在无界循环会被加上无界循环指令——分析应当在当前
分支重做一遍，因为他们报的失败和今天代码产生的失败已经不是同一个。仍未定的是
设计而不是症状：半槽跟踪被作为校验器改动提出，而作者自己给出的替代方案——在
后端里给每个 32 位溢写一个独立的对齐槽——已经能让那个测试程序通过，只是要付
栈空间代价，值得先量一量，再决定要不要把复杂度放进校验器。

**用缓存行计数测出的包缓冲区内部伪共享。** 一个八个补丁的系列重排了 XDP
socket 缓冲区池，让字段按"谁读谁写"排布，而不是按当初添加的顺序。证据来自
一次缓存行剖析：有一行同时携带完成队列锁（轮询 CPU 上每发一个包都要拿它）
和发送 CPU 读取的只读几何字段，结果在一个纯发送基准里成了最热的共享行，
本地 hits-to-modify 的加载大部分归因于其中两个最热的读；当应用线程被绑到
另一个内存控制器时，远程命中的代价是数百个周期。打完这组补丁后，两种模式下
剖析表里都不再出现这个池。对任何在调 AF_XDP 或其他双 CPU 共享结构的人来说，
可迁移的经验是：这里的修复纯粹是重排加上把一个锁挪到独立缓存行，没有任何
算法变化，而诊断来自硬件计数表，不是猜测。

**一个装上却永远不执行的解释器 livepatch。** 一份带复现步骤的问题报告展示了
给"通过计算 goto 跳转表分派"的函数打补丁的陷阱：livepatch 构建工具会把被改
函数的静态局部变量关联到原内核里的那份，除非名字在豁免清单里，而那张分派表
不在清单上。模块报告成功、把该函数列为已打补丁，但新处理分支一次都不执行，
因为每次分派都落到原表的条目上。这个前提很关键：它只在没有 BPF JIT 的配置下
复现，也就是所有程序都走解释——同一个配置，本站此前从另一个方向写过（强制
JIT 策略与解释器回退）。报告还附了一个针对跳转表关联的测试提案，而那正是让
这个失败在构建期而不是加载期就暴露出来的修复方向。

**从宿主机用 BPF 追踪客户机内核，客户机用户态什么都不跑。** 一个 RFC 提出
一种 vsock 协议：宿主机把 `bpf()` 命令发给内置在客户机内核里的加载器，加载器
像 light skeleton 那样执行它们，交还 ring buffer 背后的页框，让宿主机直接从
客户机内存里读事件——客户机侧既没有陷入也没有拷贝。它还很早（一个在启动时
按内核命令行开启、在固定 vsock 端口上应答的内核线程），当天的串是设计讨论，
而不是对已定接口的评审。这也是 eBPF 化的智能体基础设施不断从不同方向撞上的
同一个架构问题：采集边界相对于工作负载放在哪里，以及跨过它工作负载要付多少。

**两个 CO-RE 类型匹配补丁，以及一个符号性警告。** 一个 libbpf 补丁提出在
CO-RE 匹配类型时忽略整数类型的*名字*，因为编译器对同一个整数的拼法并不一致；
一个自动评审机器人指出，纯基于名字的规则仍可能误判 `char`——BPF 的编译器把
它当作有符号，而内核当作无符号——并提到这个改动与更早发出的一个补丁重复。
这大约是六周内社区第三次挖出 CO-RE 重定位的边界（前面两次——枚举值宽度与
重定位目标——本站都已写过），而可操作的建议始终是同一条：CO-RE 的等价规则是
编译器与加载器之间的契约，任何"靠运气成立"的匹配都值得在你实际交付的加载器
和工具链上测一次。

**跨子树的顺序是真实依赖，不是形式问题。** 一个十个补丁、为 kallsyms 增加两
个查询接口的系列发现，它那两枚文件系统侧的补丁不能走 BPF 子树：另一条转换
分支已经让那个 procfs 文件有了自己的操作表，并移除了这两枚补丁所依赖的兼容
钩子，而相关提交位于那次转换的中间，所以也没有一个小的稳定分支可以 rebase
上去。最终的解决办法是拆分——文件系统那一半走文件系统子树，BPF 那一半等内核
侧进了主线再走——这对树外加载器的作者也是个提醒：一个用户可见的那一半住在
procfs 里的接口，会继承那个子树的顺序。

**设备内存分片仍需要一路显式处理。** 某个网络系列的第三个版本修复了"CPU 既
无法映射也无法读取的接收分片"被各处误用的路径：可读性标志在通用接收合并
（GRO）复用和分片重组过程中被丢掉，而那些会拷贝或解析分片的路径——包括流解析器
以及它上面的 TLS 层——也没有拒绝这类分片。对任何在跑设备内存 TCP 或零拷贝接收
的人来说这条串值得一读：这类 bug 的形状是，每一个假定自己能读分片的 helper
现在都必须被告知其有时读不了，而每一次新版本都还在找出下一个。

**归档里那条埋点约定的讨论线。** 那四条归档消息来自同一个人推动的一件事：
让各提供商的推理 token 用量保持一致——把某提供商的 thinking token 计数映射到
GenAI 语义约定中的 reasoning-output-tokens 属性，使这个字段对各家模型供应商
含义相同，另外还针对同一注册表里新收紧的一条规则做一致性检查。该属性今天就
已存在于已发布的注册表中，所以这是这类工作的典型形状：一个提供商专属的计数
变成一个注册表属性，而难的部分不是映射本身，而是它背后的语义——某个提供商的
计数到底包不包括该属性所承诺的那部分。仍未划定的边界（约定本身也没有解决）：
推理 token 究竟是输出 token 的子集，还是一个单独上报的量，这是单个属性名无法
表达的供应商可见差异。
