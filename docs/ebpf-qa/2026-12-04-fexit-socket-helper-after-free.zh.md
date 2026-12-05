# 为什么 fexit 程序挂在一个 socket 释放函数上会读到已释放的 socket，又是什么让这次 helper 调用不再安全？

**简短回答：** 因为 fexit（以及 fsession）程序在被挂接的内核函数
*返回之后* 才运行，而释放类函数的全部职责就是把传入对象上的最后一个引用
减掉。当这个引用恰好是最后一个时，对象在 BPF 程序看到参数之前就已经
回到 slab 缓存里了，于是第一个解引用它的 helper 读到的就是已释放的内存。
同一个挂接点换成 fentry 是安全的；换成 fexit 则不安全。目前上游讨论中的
校验器级修复，是把已知释放函数的参数标记为 untrusted，让这次 helper 调用
在加载阶段就被拒绝。

这不是“校验器漏检了一个合法程序”意义上的 bug：这个程序本来就不该被允许
把那个指针传给 helper，因为指针的生命周期在被追踪函数内部就已经结束了。
本周一份真实报告复现了它：KASAN 在网络命名空间销毁过程中，报告了从挂接
在通用 socket 释放路径上的 fexit 程序里调用 socket 类型转换 helper 时的
slab-use-after-free。

## 完整机制

socket 的通用释放路径终止于 `sk_common_release()`。它的最后一条语句是
`sock_put(sk)`，而 `sock_put()` 是一个内联函数，递减 `sk->sk_refcnt`，
减到零就调用 `sk_free()`。链条继续经过 `__sk_free()` 和 `sk_destruct()`
到达 `sk_prot_free()`——正是这一步把对象归还给它所属协议的 slab 缓存。
这一切都发生在被追踪函数自己的调用栈帧*内部*。

fexit 程序与 fentry 程序的差别只有一个关键点：trampoline 在目标函数返回
之后才调用 BPF 程序，所以程序收到的参数值与函数当时看到的一致——但函数
留下的世界已经变了。释放类函数正是那种“值仍然是合法内核虚拟地址、而它
指向的对象已经消失”的典型情形。

复现路径让“最后一个引用”这个条件变得极易命中。IGMP 的每网络命名空间
状态会用 `inet_ctl_sock_create()` 创建一个内核控制 socket。这个 socket
没有文件描述符、也没有其他持有者——它唯一的引用就是网络命名空间自己
持有的那个。当命名空间被拆除时（对新建网络命名空间做 unshare、或任何
短生命周期命名空间退出，都会通过清理工作项触发），该命名空间的退出回调
销毁控制 socket，路径经过 socket 释放、inet 释放、协议 close 函数——
后者只是调用 `sk_common_release()` 的薄包装。没有其他持有者意味着调用
前引用计数为 1、调用内部变为 0，对象在 fexit 程序运行之前就被释放了。

出问题的 helper 家族——把通用 `struct sock *` 转换为具体协议 socket
类型的转换 helper——是触发这个问题的最廉价方式，因为它们每一个都先读
socket 的某个字段来判断转换是否有效：full-socket 检查读 `sk_state`，
协议检查读 `sk_protocol`、`sk_type` 和 `sk_family`。对一个已释放的
1984 字节 UDP 对象的一次单字节读，正是 KASAN 报告钉住的东西，分配栈
指向控制 socket 的创建，释放栈指向命名空间拆除。同样的规则并不专属于
这组 helper：任何穿过释放函数参数的读取，都在等对象内存被复用后变成
use-after-free。

## 为什么校验器此前没有拦住

对 tracing 程序而言，被挂接函数的参数以带 BTF 类型的上下文指针形式
进入 BPF 程序。BTF 访问检查决定程序能否遍历这个类型，同时也决定指针的
*类别*：对少数几种挂接方式（raw tracepoint、iterator、struct-ops 参数，
以及不在 untrusted 名单上的 LSM 钩子），指针会被标记为 trusted；但普通
fexit 挂接内核函数拿到的是不带注解的 pointer-to-BTF-type，这条路径上
没有任何东西知道“被追踪的这个特定函数会释放自己的参数”。

于是，把上下文参数装进寄存器再调用 socket 转换 helper 的程序能通过
编译、通过校验，只在运行时出问题——而且是“有时”。悬垂指针指向的
内存通常还保留着旧对象内容，这正是复现需要 KASAN 或刻意制造分配器
碰撞才能让问题显形的原因。这种不可见性让释放函数挂接比看上去更危险：
程序可以在安静的系统上通过全部测试。

内核侧的拟议修复沿用了校验器已有的三个先例。一个函数名单标记释放
函数——通用 socket 释放路径、各协议 close 包装所通向的释放入口、以及
其他 socket 家族的类似释放入口。校验时，对名单函数的 fexit 或
fsession 挂接做 BTF 上下文访问时，把参数打上 untrusted 标记。untrusted
指针仍然允许程序读取标量上下文，但不能再传给参数契约要求 trusted 或
普通 BTF 类型 socket 指针的 helper——加载在 helper 调用处以类型不匹配
失败，而不是运行时崩溃。

三个先例名单精神一致，且每个都带注释说明这是权宜之计：阻止对 noreturn
函数做 fexit/fmod_ret 挂接的拒绝名单（挂上去程序根本不会运行）、
raw tracepoint 的可空参数掩码表、以及因为钩子运行在对象释放路径上而
把参数标记为 untrusted 的 LSM 钩子集合。

## 验证与调试路径

1. **低成本复现。** 当挂接点位于每命名空间内核 socket 的释放路径上时，
   一个短生命周期网络命名空间就够了：创建再丢弃一个命名空间，就会驱动
   KASAN 报告里点名的那个清理工作项。在 KASAN 下，已释放对象报告的
   分配栈与释放栈会分别指向创建路径和拆除路径。
2. **先对照释放路径检查挂接点，再怀疑 helper。** 如果被追踪函数（或它
   调用的任何东西）可能减掉参数的最后一个引用，那么 fexit 程序读取该
   参数就是读释放后状态。决定性的问题不是“哪个 helper 崩了”，而是
   “函数返回时参数的引用计数是多少”。
3. **修复落地后读校验日志。** 有了 untrusted 标记，加载失败会在 helper
   调用处报出参数类型为 untrusted。拟议的配套改动让日志在解析参数 BTF
   类型的那一行直接写明原因——该函数可能释放参数，所以标记为
   untrusted——把一次干巴巴的类型不匹配变成可操作的错误信息。
4. **今天的规避办法。** 把等价程序改成 fentry 挂接（参数仍然存活，在
   释放路径运行前读取需要的字段），或者只对“调用期间确实持有引用”的
   函数做 fexit 挂接。

## 局限

- 函数名单方案明确是临时措施。名单需要随释放路径的新增和变化手工维护，
  提出评审意见的人用了与其他三个名单完全相同的说法：这是今天最不坏的
  办法，不是终态。漏掉一个函数，同样的洞就仍然开着。
- 标记刻意收窄：只针对名单函数的 fexit/fsession 挂接、只针对直接挂接
  （不覆盖挂接到其他 BPF 程序的情形）、只针对该函数确实会释放的参数。
  名单之外的 helper 与内核释放路径维持现有行为。
- 只读上下文中标量部分、或不经过被释放对象的字段的 fexit 程序仍然可以
  加载且正确。标记拒绝的是一条具体的数据流，不是整个挂接类别。
- 尚无已发布内核携带该标记；这是邮件列表上的讨论补丁，所以今天内核
  在这些挂接上的行为就是那个不安全的行为。

## References

- [BPF 邮件列表：通用 socket 释放路径上 fexit 调用 socket 转换 helper 的 use-after-free 报告](https://lore.kernel.org/bpf/20261130151212.504961-1-s.mahnur.a@gmail.com/) — KASAN 报告、短生命周期命名空间复现器、分配与释放栈。
- [BPF 邮件列表：untrusted 参数标记提案](https://lore.kernel.org/bpf/DN92M6I4LTVS.G22ON77JZ6KQ@gmail.com/) — 释放函数名单、BTF 上下文访问检查中的 untrusted 标记，以及配套的 trampoline 映射键改动。
- [BPF 邮件列表：关于标记及其局限的跟进](https://lore.kernel.org/bpf/20261204141902.605584-1-s.mahnur.a@gmail.com/) — 讨论名单的打地鼠属性与加载期错误信息不清晰的问题。
- [BPF 邮件列表：维护者结束本轮的回复](https://lore.kernel.org/bpf/DNC61UH34HBC.3SM71DFQL7LQJ@gmail.com/) — 手工名单先例（raw tracepoint 空值掩码、LSM untrusted 钩子集合、noreturn 拒绝名单）与更清晰校验日志行的建议。
- [内核源码中的通用 socket 释放](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock.c) — 以 `sock_put()` 结尾的 `sk_common_release()`，以及其后的 sk_free、__sk_free、sk_destruct、sk_prot_free 释放链条。
- [socket 引用与类型检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/sock.h) — 内联引用递减 `sock_put()`，以及转换 helper 首先读取的 `sk_fullsock` 状态检查。
- [内核源码中的 socket 转换 helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — 各转换 helper 的实现与参数契约，每一个都从读取被转换 socket 的字段开始。
- [内核源码中的 BTF 上下文访问检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/btf.c) — tracing 程序参数如何变成带类型指针、raw tracepoint 与 iterator 的 trusted 标记位置、可空参数掩码表。
- [内核源码中的校验器参数检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/verifier.c) — 转换 helper 接受的 socket 类型参数表、noreturn 拒绝名单、untrusted 指针向遍历成员的传播。
- [内核源码中的 LSM untrusted 钩子集合](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lsm.c) — 已有先例名单：因为钩子运行在释放路径上而把参数标记为 untrusted。
- [每命名空间的 IGMP 控制 socket](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/igmp.c) — 每网络命名空间创建、并在其退出回调中销毁的控制 socket。
- [内核控制 socket 的创建](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/af_inet.c) — `inet_ctl_sock_create()`，即 KASAN 报告点名的分配栈。

## Community discussion today

本次运行的覆盖情况：两个归档授权的 Slack 工作区（共三个允许清单频道）
通过批准的只读归档读取；24 小时与 7 天窗口均为零消息，所以这部分窗口
是真空而非未读。两个允许清单中的 Discord 工作区（十个频道）本次仍无法
访问，因为可见网页客户端没有活动会话——这是覆盖缺口，不是安静。
公开的 r/eBPF 页面本次被平台网络安全墙拦截、无法读取：同样按覆盖缺口
如实记录，而不是当作无内容。bpf 邮件列表归档作为普通公开网页读取，
是今天产出最高的来源：上面的问题与下面每个主题都来自它。

**释放路径上的 fexit use-after-free（即本文问题）。** 报告与拟议标记在
窗口内都活跃：原始 KASAN 报告、一份带手工维护释放函数名单的标记提案，
以及一封接受名单形态、同时指出三个既有手工名单为先例并建议更清晰校验
日志行的维护者回复。开放边界正是文中记录的那条：名单是权宜之计，报告者
指出名单之外的 helper 与普通内核路径同样可能出现这类 untrusted 指针，
补丁尚未落地。

**AF-XDP 零拷贝缓冲区在重定向失败时的所有权。** 一个修复系列解释了
具体损坏：当零拷贝缓冲区重定向失败——目标 socket 的接收环已满，或
devmap/cpumap/ifindex 目标需要拷贝且拷贝的重定向又失败——核心的两个
路径会自己释放缓冲区，驱动也会再释放一次。第二次释放在缓冲区还在池的
空闲链表上时无害；但延迟回收缓冲区的驱动（在归还前先补充接收硬件）可能
已经把缓冲区再次分发出去，池随之损坏。该系列让核心路径在失败时把缓冲区
留给驱动，封面信附带五个重定向场景下逐补丁的释放调用计数与泄漏页数。
对在重定向失败下遇到池损坏的人，实用诊断是：按每包计数释放调用，而不
是只看泄漏。

**BPF JIT 喷洒刷新打到隔离 CPU。** 一个两补丁系列收窄了释放 BPF JIT
内存时执行的分支预测器刷新：今天该刷新广播到每个在线 CPU，于是在有
隔离或 nohz-full 核心的系统上，一次非特权 classic-BPF 加载或释放都会
给从未执行过 BPF 的核发送处理器间中断和预测器清空——从延迟敏感的
工作负载那里偷走时间。该系列记录自上次刷新以来哪些 CPU 真正执行过 BPF
程序并只刷新它们，其正确性论证是：对被复用 JIT 块的陈旧预测只可能存在于
执行过旧代码的那个 CPU 上。对在同一主机上把实时或延迟敏感工作与非特权
BPF 混跑的人，这一点直接相关。

**CO-RE 整数匹配跨编译器。** 一个 libbpf 补丁系列放宽了整型的类型匹配
规则：不同编译器对同一整型在 BTF 里的拼写不同（一个 unsigned short
参数随编译器出现两种名字），且 plain char 的符号性跟随编译器选项，
内核的 `-funsigned-char` 构建与 BPF 对象的默认设置可以让 CO-RE 匹配
失败于含 char 成员的类型——进程命令行被点名为具体受害者。修复要求
尺寸相等，然后接受“符号性匹配”或“名字匹配”二者其一。同一线程里的
评审对注释措辞提出异议，并追问是否应该显式特判 char 本身，所以确切
规则仍在变动；对你自己的对象与内核组合，值得检查的症状是“含 char
成员的结构体 CO-RE 重定位失败”。

**一条值得记一笔的安静线程。** 本周早些时候的环形缓冲区唤醒合并争论
仍在继续，但新消息主要关于某个厂商监控工具的 CPU 成本而非环形缓冲区
本身；内核问题已由 12-01 的唤醒策略前篇回答，此处无新内容可记。
