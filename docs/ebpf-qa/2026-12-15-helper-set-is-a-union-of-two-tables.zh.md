# BPF 程序能调用的 helper 是由两张表拼出来的，为什么一个稳定的小版本更新就能悄悄把它删掉？

**简短回答：** 因为某个程序类型能调用的 helper 集合，是在加载时由两段 switch 语句拼出来的——
这个类型自己的 helper 表，加上一张所有类型共享的基础表——而用户态 API 里没有任何东西把这个集合
冻结成契约。一个稳定分支回合的补丁如果从其中一张表里删掉"冗余"的 case，只有当另一张表在这个分支
上已经提供它们时，才真的冗余。在 6.12.122 上，这个配对恰好在同一个 helper 上断掉了：一个清理补丁
把 perf 事件计数器读取从 tracing 系列表里删掉了，而上游早就把它加进基础表的那个改动从未被回合到
6.12.y。报告里看到的是一个 uprobe 程序在两种架构上都被拒，报 `program of this type cannot use
helper`；而由于这棵源码树里没有任何一处查找会提供这个 helper，同样的拒绝是所有程序类型都会得到的结果。
稳定队列给补丁排序靠的是每个补丁自己带的依赖标签，不是回合之后 helper 表必须长成什么样，所以一次纯粹的
清理完全有可能把某个 helper 整个减掉。

## 机制

### 1. 校验器到底在问什么

校验器走到一条调用指令时，会通过该程序类型自己的原型查找函数去查这个 helper id。如果内核根本不
认识这个 id，它打印 `invalid func` 或 `unknown func`；如果 id 认识、但查找没有返回任何原型，它打印
的就是报告里那句 `program of this type cannot use helper`，然后拒绝加载。这两种失败说的是完全不同的
事情，而只有第二种跟程序类型有关。helper 名字后面那个数字是 helper id，用户态 API 头文件里的 id
映射表会告诉你它是谁：在 6.12 分支和当前主线里，id 55 都是 perf 事件计数器读取，所以报告里的数字
并不是版本凑巧。

### 2. 两张表，以及各段之间的能力门

在 6.12 分支上，tracing 系列的程序（kprobe、uprobe、tracepoint、raw tracepoint、tracing 类型，
以及会一路落到同一个查找函数的 LSM、struct_ops 和 extension 程序）的查找顺序是这样的：

1. tracing 表自己的 switch，清理之后它只保留这个系列专有的那几个 case；
2. 调用共享的基础查找，如果它返回了原型，那就是答案；
3. 最后一段只留着一个需要 `CAP_SYS_ADMIN` 的 case。

基础查找本身又是按能力分段拼起来的：第一块在 `CAP_BPF` 之后，第二块在 `CAP_PERFMON` 之后；而需要
这些权限的程序类型更早、在加载入口就被一张程序类型清单挡掉。也就是说，一个 helper 是否可用，等于
两个文件里若干段 switch 的并集，再加上这些能力门。补丁改的就是这个并集，而它并不是一个有成文契约的
逐类型规定。

### 3. 这次清理，以及缺掉的那一半配对

进到 6.12.122 的那个 commit 从 tracing 表里删掉了三十五个 case，理由是它们与基础查找重复。在这个
分支上，三十四个成立，一个不成立：6.12.y 的基础查找根本没有 perf 事件计数器读取这一项——这个 helper
的名字在整个文件里一次都没出现。在 6.12.121 里，tracing 表还有这个 case，所以程序能加载；到
6.12.122，两张表都没有了，于是没有任何程序类型能调用它。最后这个结论需要再多查一步，而不是直接
假定：程序类型完全可以走自己的查找、不经过基础查找就服务某个 helper，所以 socket filter 的查找和
核心校验器的查找也得一并 grep。两处都没有提供这个 helper，这正是报告里"每种类型都失败"的预期结果，
而不是恰好挑中了那几种类型。helper 的实现和它的原型对象仍然会被编译进内核，但内核树里已经没有任何地方
引用那个原型，这正是故障如此安静的原因：什么都没坏，只是有一条表项不见了。

上游的次序是反过来的。2025 年 3 月的一个 commit 把这个 helper 的原型移进了基础查找，因为基础所在
的文件看不见 tracing 的实现，所以通过一个 weak getter 导出。在 6.12 的回合里，那个清理补丁带着一个
`Stable-dep-of:` 标签，指向后来需要它的特性补丁，于是稳定分支把这条依赖收了进来；而配对的那个 commit
本身从来没有提交给 6.12.y，这个版本的 changelog 里也没有它。依赖标签描述的是*一个补丁*需要什么，
而不是两张表拼起来的并集必须长什么样——整个缺口就出在这里。

### 4. 为什么主线从来没有这个洞

按发布 tag 读一遍，次序就清楚了。6.14 的基础查找没有这个 helper 的 case，而 tracing 表里两个 perf
计数器读取都还在，所以 helper 可达。6.15 里基础表项有了，tracing 表也仍然把两个 perf 计数器读取都留着，
于是计数器读取会被两张表同时服务。到 6.16，tracing 表里两个 perf 计数器读取都不再出现，改由基础查找同时服务两者，清理正是
在这里生效的。当前主线与 6.16 一致：tracing 表一个都不留，基础查找两个都有。在同一条分支上，配对改动
先于清理落地，并集从未变空。稳定分支走的是另一条路，最终文本相同，但两个 commit 只到了其中一个。

### 5. 这不是权限问题

因为基础查找的第二段坐在 `CAP_PERFMON` 后面，最自然的猜测就是少了权限。并不是。报告涉及的这些程序
类型都在"加载入口要求 `CAP_PERFMON`"的那张清单里，所以缺权限的程序根本进不到校验器；不缺权限的程序
进到了查找，照样找不到 case。多给权限救不了它，而报错信息点名 helper、并不是回一个 `EPERM`，原因
正在于此。

## 验证与排查路径

1. **先分清自己撞的是哪一种失败。** `unknown func` 或 `invalid func` 说明内核不认识那个 id；
   `program of this type cannot use helper` 说明内核认识，只是该类型的查找返回了空。然后在你这份确切的
   源码树里用 helper id 去查 UAPI 头文件，把它对应到名字。
2. **试试有没有任何类型能碰到它。** 用"一条调用指令加一条退出指令"的两条指令程序按程序类型逐个试探
   加载，读校验器日志。如果每种类型都被拒，该怀疑的是基础查找缺了 case，而不是某个类型的策略：在
   6.12.122 上没有任何类型能调用这个 helper，不是只有某一个系列不行。
3. **让工具替你做试探。** libbpf 的 helper 探测和 bpftool 的 feature 探测干的正是这件事，而且两者都把
   这句报错当作"不可用"。有两个限制必须知道：libbpf 的探测直接拒绝 tracing、extension、LSM、struct_ops
   这几种程序类型，因为它们需要 attach 目标，所以整个 tracing 系列实践上都用 kprobe 程序当替身；而且两种
   探测给出的答案都受运行用户的能力影响，非特权跑出来的结果可能报一个 root 能拿到的 helper 缺失。
4. **在自己的源码树里把两张表对一遍。** 在你要构建的那份源码里，分别在这个系列的查找函数和基础查找
   里 grep 这个 helper 的名字。两处都没有就是不可用，跟配置和能力无关。
5. **发行版内核或稳定内核，要两头查 changelog。** 既找那个清理 commit，也找本该与它配对的那个。这次
   报告里就明确要求了这条回合，稳定维护者回复说已经排进 6.12，所以受影响窗口就是这一个已发布的构建，
   它之后的构建会带上配对。
6. **不要把一整个系列写死。** "6.12.x 都可以"两个方向都错：6.12.121 上 helper 能用，6.12.122 上没了，
   而写作时还没有更晚的 6.12.y 构建。要么写死到具体构建号，要么在程序启动时探测一次再选路径。

## 边界

- 逐类型的 helper 可用性不是稳定 ABI。helper 的 id 和参数约定是固定的，哪个类型能调用哪个 helper 会随
  版本变，两个方向都会变。feature 探测这套机制存在正是因为如此。
- 探测结果是带上下文的。它反映运行用户的能力、正在使用的 BPF token、以及已加载的配置（两个表里都有
  若干 case 受 `CONFIG_` 开关控制）。记录结果时把环境一起记下来。
- 在受影响构建上的绕路并非没有代价。较老的 perf 事件读取 helper 还留在 tracing 表里、能用，但它成文的
  接口让错误码和计数值共用一个返回值，而计数器读取这个变体存在的意义正是把两者分开；另一个选择是把
  事件读取挪到用户态去做。
- 清理本身是正确且值得做的：把基础表的 case 在系列表里重复一份，正是两张表彼此漂移的开始。这里的教训
  关于回合配对，不是关于那个补丁。
- 这一篇讲的是由基础表服务的 helper。通过 BTF 访问的内核函数有自己的可用性规则，一个 kfunc 可以在 C
  原型毫无变化的情况下从内核 BTF 里消失，那是另一种故障、另一种查法。

## References

- [回归报告与回复](https://lore.kernel.org/bpf/CAJ-ks9k6jhiK4f=EvuMV1y=2mOFE3T=P-j-kqSaQSr=veLchhw@mail.gmail.com/T/) —— 带 helper id 的加载失败日志、点名的两个 commit、回合请求，以及稳定维护者"已排进 6.12"的回复。
- [6.12 分支上的清理](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/commit/?id=182d92b1cad2a45cc1957b4d94cf027b260de251) —— 被删掉的 tracing case、"与基础查找重复"的理由，以及把它拉进 6.12.y 的依赖标签。
- [上游的同一改动](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=6aca583f90b0eb159cfd79c1b7f28d7c0108aed6) —— 稳定补丁对应的主线 commit。
- [上游的配对改动](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=ae0a457f5d33c336f3c4259a258f8b537531a04b) —— 基础查找里的 case、weak getter，以及这个 helper 当初为什么要搬过去。
- [6.12.122 的 tracing helper 表](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/trace/bpf_trace.c?h=v6.12.122) —— 清理之后剩下的内容，以及那个再没人引用的原型对象。
- [同一个文件、上一个构建](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/trace/bpf_trace.c?h=v6.12.121) —— 让程序能加载的那个 case。
- [6.12.122 的基础 helper 查找](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/helpers.c?h=v6.12.122) —— 分段的各个块、它们之间的能力门，以及缺失的那条配对 case。
- [6.12.122 加载入口的权限规则](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/syscall.c?h=v6.12.122) —— 在校验器运行之前要求性能分析能力的那张程序类型清单。
- [6.12.122 的校验器报错](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/kernel/bpf/verifier.c?h=v6.12.122) —— 两处不同拒绝分别打印在哪里。
- [6.12.122 的 helper id 表](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/include/uapi/linux/bpf.h?h=v6.12.122) —— 给 id 55 命名的带编号 helper 清单，以及两个 perf 计数器 helper 的成文接口。
- [该版本的 changelog](https://cdn.kernel.org/pub/linux/kernel/v6.x/ChangeLog-6.12.122) —— 随发布落地的 commit 原文（含依赖标签），以及配对 commit 的缺席。
- libbpf 的 helper 探测：[tools/lib/bpf/libbpf_probes.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/lib/bpf/libbpf_probes.c) —— 试探加载、被当作"不可用"的那句报错，以及它直接拒绝的程序类型。
- bpftool 的 feature 探测：[tools/bpf/bpftool/feature.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/tools/bpf/bpftool/feature.c) —— 按程序类型的同一套探测、它能输出的编译期宏，以及权限带来的前提。
- 主线的基础 helper 查找：[kernel/bpf/helpers.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/helpers.c)，以及主线的 tracing 表：[kernel/trace/bpf_trace.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/trace/bpf_trace.c) —— 从 6.15 起的已发布内核共同处于的配对状态。

## 当日社区讨论

覆盖情况：两个已授权的 Slack 工作区（三个允许列表内的频道）通过批准的只读归档读取。它的 24 小时
窗口一条消息都没有；有界七天窗口里有四十九条，全部集中在两个授权工作区中的一个——相对前几篇记录的
寥寥几条是实打实的变化，所以这一周归档侧确实带来了内容。这是窗口的事实，不是这些社区活跃度变了。
两个允许列表内的 Discord 工作区（十个频道）仍然读不到：可见的网页客户端停在登录页，这台主机上没有
会话，所以它们的活动是覆盖缺口，而不是安静。公开的 Reddit 版面在可见浏览器里读过，提问方面很安静——
最新一条是当天发的项目帖，唯一还开着的新技术帖两天无人回复（下面有交代）。公开的邮件列表归档提供了
本篇回答的问题以及下面的大部分话题：当日窗口里有五十八个讨论根有新消息，它们自己标出的消息数合计
三百条出头，几乎全是补丁评审。

**本篇主题，当天就有了结论。** 上面引用的那份回归报告拿到了从业者最想从稳定维护者那里得到的那种
回复：缺的配对 commit 已经排进 6.12。这段交流很短，但形状值得记住：一份同时点名两个 commit 的报告
——减掉能力的那个，和本该在那儿的那个——让维护者能一步处理，而且它带着标准回归标记，写明了引入问题
的版本区间。于是悬而未决的边界从"为什么加载失败"变成了"哪个小版本带上修复"，而这正是要在任意机器
集群上启动的加载器真正需要的答案。

**探测能力可能被加载者的权限推翻，而不是内核。** 当天对容器或受限沙箱里跑 BPF 的人最直接有用的，
是一个四补丁的修复，针对窄 BPF token 下的特性探测。报告的症状既具体又安静：加载器靠加载一个固定程序
类型的探针程序来探测内核特性，如果 token 不允许那个程序类型或 attach 类型，内核会拒绝这次探测，加载器
就把特性记成缺失，而内核其实是有这个特性的。送审信里给了两个后果：token 只允许 socket buffer 程序类型
时，egress 的 attach 类型探测失败，于是加载器把 egress 程序当 ingress 用，接下来校验器会拒绝所有返回
那两个 egress 裁决的程序；如果非特权 BPF 被关掉，全局数据和 per-CPU 数据的探测也会失败，于是加载器不再
创建这些数据段，所有用到它们的程序都加载不了。提出的方向是：不再去探测比 BPF token 更早的特性，并且在
探测以权限错误失败时改去查内核自己的特性枚举表，同时补上测试。今天就能用的经验是：当一个 root 下正常、
在沙箱里失败的程序出现时，先把探测失败和 token 允许的程序类型、attach 类型对一遍，再下"内核没这特性"的
结论——而探测报 `EPERM` 就是那个信号。
[送审系列](https://lore.kernel.org/bpf/20261215-token_narrow-v1-0-be792d64622b@meta.com/T/)

**子进程继承了断点，却从来不用。** 一个三补丁的修复报了一个很容易被误当成"钩子太慢"的开销：挂在进程
上的多 uprobe link 装下的断点会被该进程 fork 出的子进程继承，尽管 BPF 程序在子进程里从不运行，子进程
每次调用被探测函数仍然要陷入一次。给出的差距约为四百倍——arm64 虚拟机上，子进程里十万次调用从七十五
毫秒降到 188 微秒。同一个系列还修了另一个更安静的问题：线程组 leader 退出之后，pid 过滤不再接受目标
自己的地址空间，于是目标进程再也拿不到新断点。这两个改动彼此依赖，因为只有父进程仍被过滤接受时，撤掉
继承来的断点才是安全的。作者自己写明了仍未解决的部分：只带返回探针的 link 在子进程里还是会陷入，因为
它们没有可以据此发出"移除"信号的入口处理函数，而给它们补一个入口处理函数就会把它们变成 session uprobe。
对加载器来说，判据是比较陷入次数而不是程序执行次数：一个子进程陷入很多、程序一次都没执行，就是这个
问题。[送审系列](https://lore.kernel.org/bpf/20261215215837.43356-1-od.bjerke@gmail.com/T/)

**只在 32 位内核上截断的 build-id 偏移。** 今天一个一行改动修的是符号化结果错误，而不是崩溃：为栈
回溯的 build-id 形式计算某个栈帧在文件内的偏移时，先把页偏移字段做位移、再拓宽，于是在 32 位内核上这次
位移按 32 位进行，任何文件偏移达到或超过 4 GiB 的映射都会丢掉高位。报告给出了同一帧前后两个值——先是
一个错误的小偏移，然后是正确的那个——复现方式是子进程运行在文件深处映射的代码上时，用一个记录 build-id
和偏移的用户栈回溯 map 去取栈。对消费混合机器集群栈回溯的符号化工具而言，通用教训是：这个故障是安静的，
只影响 32 位构建，跑在 amd64 或 arm64 上的测试套件根本看不见，而一个很大的 mmap 数据段或文本段就足以
进入那个区间。[补丁](https://lore.kernel.org/bpf/20261215221700.111-1-ndokutovich@gmail.com/T/)

**同一场 teardown 之争，仍在塑形。** 本周前几篇描述过的那条讨论今天出现了通常意味着即将合入的那轮
交流。提交者接受了维护者那个更小的方案，并说清了它的具体好处：不在环的上下文里加字段，而且已经摘掉
BPF 操作的环完全不经过那把控制互斥锁。故障本身是锁的生命周期竞态——unregister 路径可能还卡在环互斥锁的
unlock 里，环的 teardown 就已经把环释放了——而这只在非完全抢占的内核上可达；分歧只在形状，不在成因。
现在不确定的只是最终提交哪个版本、以及会不会带一个 selftest。在受影响内核上，症状仍然是关闭环时崩溃，
不是注册被丢掉，所以挺过上一个静默故障的加载器，恰恰是最可能撞上这个的。
[讨论串](https://lore.kernel.org/bpf/f7dd9113-b500-43ea-8543-0804d4f8bb81@kernel.dk/T/)

**回合不对称的第二个例子，这次是安全修复。** 今天一份报告指出某条长期维护分支仍缺一个校验器回溯修复
的后续补丁，而其他分支早就收了，还点名了后续补丁落地的那些版本号；原因是纯机械的——那条分支没有独立的
回溯文件、没有 subprog-enter 标记、也没有逐帧的回溯掩码，补丁根本套不上。稳定维护者的回答才是有用部分：
确实如此，那请把适配版本发出来。对追着某个安全修复的运维者，这里的实用规则是：一个已公布的修复和分配给
它的编号，都不能说明某一条分支的状态；因为文件级重构导致回合缺失也不是罕见例外。请到该分支自己的
changelog 里按 commit 标题去找，找不到就预期要自己提或自己带这份适配。
[讨论串](https://lore.kernel.org/bpf/2026121549-eclair-swear-0013@gregkh/T/)

**挂上去容易，审计难。** 今天有一个四补丁系列补的是可观测性缺口，而且随着更多子系统获得逐 cgroup 的
结构，这个缺口只会变大：逐 cgroup 的操作能安装、也能在通用列表里看到，但没法从命令行看出某一个究竟挂在
哪些 cgroup 上，也没法列出某个 cgroup 上挂着的这些操作。这个系列两个视图都补上了，为此让查询系统调用在
没有给类型 id 时返回该 cgroup 上所有已挂的操作，并为这个情形加了自测。作者提到第一个用户是某个传输相关的
例子、其他子系统还会跟进，而且整套设计对它没有任何特化。值得带走的审计习惯是：当一个子系统多出第二种
策略面时，顺手确认工具能把它枚举出来——一份装了却没有任何列表能显示的策略，在事故排查时是隐形的。
[送审系列](https://lore.kernel.org/bpf/20261215101923.12874-1-jiayuan.chen@linux.dev/T/)

**公开版面上一个没人回答的实践者问题。** 被监控的 subreddit 上唯一没人回复的技术帖，是一个基于六个
Linux 安全模块钩子做的逐 cgroup 信号策略。作者发现文件的 I/O 信号会漏出策略之外：用设置文件所有权的调用
把这些信号指向另一个任务时，投递走的是 I/O 信号钩子，不是任务 kill 钩子，于是规则根本看不到这次决定。
帖子里提了两个问题：有没有人往 I/O 信号钩子或设置所有者钩子上挂过、运行上下文有什么意外的地方；以及有没有
更简单的办法拦住跨 cgroup 的 SIGIO。这两个问题从当前源码看都有确定答案——正因如此，即使没人回复也值得
一读。I/O 信号钩子的第一个参数是**目标任务**，不是当前任务，而且它成文说明里就写着有时从中断上下文被调用；
包住它的那个权限检查持有读锁和引用回收锁，所以可睡眠程序直接出局。对按 cgroup 挂载的程序，内核是按当前
任务所在的组来选策略的，而选路函数只认"第一个参数是 socket"这一种情况，所以这个钩子会落到当前任务那条路：
真正运行的程序，挂在 I/O 恰好被观察到的那个组里，既不在接收方，也不在当初设置所有者的人身上。要按接收方
做判断，程序必须从自己的参数里读目标任务；要想知道关心的是哪个文件，内核成文说明指出所有权结构里有指回
文件的反向指针——它当初正是为这类安全用途加的。设置所有者的那个钩子是返回 void 的钩子：往上挂是可以的，
也正是记录"谁设置了所有者"的合适位置，但它的返回值会被忽略，所以能记录、不能否决。帖子里另外两条作者踩过的
细节和源码一致，值得对写这类策略的人重复一遍：设备标识有两种打包方式，一种是用户态拿到的，另一种是内核记在
inode 所属超级块上的，混用两者的查找每次都不会命中，而对拒绝名单来说，没命中的表现只是策略像没生效；在校验器
看来安全钩子的指针参数总是有效的，所以对它显式写下的判空可能整段从验证之后的指令流里消失。维护者会更希望用
全局挂载点接这两个钩子，还是用逐 cgroup 加
所有者记录的方案，这个帖子没有给出答案，仍是开放问题。
[讨论串](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/)

**两处小清理，会改变加载器能照抄的东西。** 今天落地两件事，都影响那些从示例里抄代码的人。samples
目录下的 perf 相关示例程序被删掉了，覆盖内容先被搬进了树内自测框架，这是一个"最终彻底废掉这个目录、
改用自测框架"计划的第一步——所以老博文里的片段可能引用了一个如今已经不再构建的程序。另外，让 uprobe
读取用户态浮点寄存器的提案当天到了第三个版本，现在被描述为一个可睡眠的内核函数，拷贝调试器读的那同一组
寄存器，把常见 64 位架构上的寄存器布局写得很明确，并且明确说明两种架构上现有的取值函数不会先把活跃的
浮点状态保存下来，所以那里的值可能是过期的；异步回调会拿到权限错误，因为这份拷贝必须运行在被探测任务里。
这一条延续了前一篇的主题，第三个版本自己说清了答案停在哪里：需要从异步上下文取这份拷贝的程序，得把它安排
进一个可睡眠的 uprobe 程序里，而且在两种寄存器取值函数保存活跃状态之前，那两个架构在修复之前要多留意。
[已合入的清理](https://lore.kernel.org/bpf/179735280690.535670.1368456377962687275.git-patchwork-notify@kernel.org/T/)、
[第三个版本](https://lore.kernel.org/bpf/20261215160747.3000160-1-deparker@redhat.com/T/)

**私有归档带来了什么，又没带来什么。** 七天窗口里的实质内容是一个 instrumentation 项目的一次发布阻塞
讨论。下游 collector 的发布被一次依赖变更挡住了：这个项目换掉了 glob 匹配库，而 Go module 对一个模块
路径只会解析出单一版本，于是升级之后仍在使用旧库接口的消费者编译失败，报某个类型未定义——报告者用同一个
消费者分别对着已发布版本和候选版本各编了一次来证明这一点。第一版修复恢复了一个旧类型别名，评审认为形状
不对被否掉；替代改动保留新库，只重新定义那一个被暴露的接口，因为 Go 的结构化类型系统让任何满足该接口的
类型仍能编译通过。由于发布列车需要的是一个补丁、不是计划中的下一个小版本，团队在上一个发布分支上切了
回合适配，随后发现发布流程还需要那个子目录对应的 tag——而之前的发布从来没带过这样的 tag。对把 eBPF
instrumentation 库内嵌进自己项目的任何人，有两条实用结论：库内部换依赖，对 Go module 的消费者就是接口
变更；一条子目录的发布线要在第一次发布之前就把 tag 命名定下来。这段讨论同时重新打开了另一个问题：这类
instrumentation 库到底该不该以库的形式内嵌——上面那些打包难题在别处是靠把它作为子进程运行解决的；维护者
指出 collector 项目长期不鼓励会自行拉起子进程的组件，这个问题要带到那边去讨论而不是在这里定，所以它确实
还是开放的。[阻塞的 issue](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/issues/4540)、
[替代改动](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/pull/4548)、
[最终被接受的修复](https://github.com/open-telemetry/opentelemetry-ebpf-instrumentation/pull/4541)。
这个窗口里归档侧可见的另一条，是给生成式 AI 属性约定中的推理 token 用量找统一定义这件事的延续：某一方
已经能做的合规工作都做完了，现在等维护者接手，所以本周没有技术边界发生变化。

**本节资料来源。**

- [回归讨论串](https://lore.kernel.org/bpf/CAJ-ks9k6jhiK4f=EvuMV1y=2mOFE3T=P-j-kqSaQSr=veLchhw@mail.gmail.com/T/)
- [窄 token 特性探测系列](https://lore.kernel.org/bpf/20261215-token_narrow-v1-0-be792d64622b@meta.com/T/)
- [继承断点系列](https://lore.kernel.org/bpf/20261215215837.43356-1-od.bjerke@gmail.com/T/)
- [偏移截断补丁](https://lore.kernel.org/bpf/20261215221700.111-1-ndokutovich@gmail.com/T/)
- [teardown 讨论串](https://lore.kernel.org/bpf/f7dd9113-b500-43ea-8543-0804d4f8bb81@kernel.dk/T/)
- [缺失回合讨论串](https://lore.kernel.org/bpf/2026121549-eclair-swear-0013@gregkh/T/)
- [可见性系列](https://lore.kernel.org/bpf/20261215101923.12874-1-jiayuan.chen@linux.dev/T/)
- [无人回复的版面提问](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/)
- [I/O 信号钩子及其权限检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/lsm_hook_defs.h)、[所有权设置与投递路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/fs/fcntl.c)、[钩子的成文说明](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/security/security.c)
- [逐 cgroup 挂载的选路函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lsm.c)与[当前任务那条 shim](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/cgroup.c)
- [samples 清理通知](https://lore.kernel.org/bpf/179735280690.535670.1368456377962687275.git-patchwork-notify@kernel.org/T/)与[浮点 uprobe 的第三个版本](https://lore.kernel.org/bpf/20261215160747.3000160-1-deparker@redhat.com/T/)
