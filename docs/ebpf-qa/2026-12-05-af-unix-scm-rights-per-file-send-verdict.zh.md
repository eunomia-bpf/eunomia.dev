# 为什么今天没有任何 BPF 钩子能在 AF UNIX 发送路径上拒绝单个传递的文件描述符，而逐文件的发送裁决必须保证什么？

**简短回答：** 因为发送路径上的每个钩子裁决的都是整条消息，而不是
消息里面的文件；而逐个文件做裁决的钩子，全都运行在内核已经把文件排入
接收方队列*之后*。数据报与 seqpacket 的 `sendmsg()` 会执行接收方的
socket filter——连同挂在接收侧 skb LSM 钩子上的 BPF LSM 程序——但
该 filter 只能丢弃整个 skb：发送方仍然看到成功，而一个想“接受这个
文件、拒绝那个文件”的程序没有任何表达方式。流式发送路径则根本不执行
任何 filter，它在描述符传递上唯一的闸门是全有或全无的 `SO_PASSRIGHTS`
socket 选项。接收侧，挂在文件接收钩子上的 BPF LSM 确实逐文件裁决，而
且自 `SO_RIGHTS_NOTRUNC` 选项之后甚至能按槽位报告拒绝——但那时文件
已经入队，接收方可能握着它的最后一个引用，拒绝并释放的工作发生在
接收方的上下文里。发送路径上的逐文件裁决必须保证什么、而今天的钩子
无法表达什么，正是当前复兴讨论里写透的那组条件：被拒绝的文件要在
发送方上下文里、在入队*之前*、在 inflight 计数把它记入*之前*就被
丢弃，同时接收方在该槽位看到哨兵值，而不是一个被悄悄截短的数组。

## 完整机制

### 1. 描述符在哪里被挂上，队列决策又在哪里

一条 `SCM_RIGHTS` 控制消息先从发送缓冲区收集进 `scm_cookie`，
`unix_scm_to_skb()` 再把文件列表转移到 skb 上。在 `net/unix/af_unix.c`
里这是一次逐 skb 的调用，并带有一个守卫，使描述符只随流式消息的第一个
skb 走：

```c
	err = unix_scm_to_skb(&scm, skb, !fds_sent);
```

其内部，`unix_attach_fds()` 执行发送路径上唯一的全局限制——用 inflight
计数对照 `RLIMIT_NOFILE`，超限返回 `ETOOMANYREFS`——然后把列表交给
skb。一条消息最多容纳 253 个文件（`SCM_MAX_FD`）。从这一刻起，携带
文件的是 skb，而不是发送方的控制消息。

### 2. 数据报发送路径：整 skb 的裁决，且文件已经上车

对数据报和 seqpacket socket，`unix_dgram_sendmsg()` 是唯一一条在发送方
上下文里咨询接收方策略的路径：

```c
	if (sk_filter(other, skb) < 0) {
		/* Toss the packet but do not return any error to the sender */
		err = len;
		goto out_sock_put;
	}
```

`sk_filter()` 位于 `net/core/filter.c`，按顺序执行三样东西：接收方的
cgroup ingress 程序、接收侧 skb 的 LSM 钩子、以及用 `SO_ATTACH_FILTER`
挂在接收 socket 上的 socket filter——经典 BPF 或 BPF 程序皆可。对
描述符过滤而言，这次调用有两个关键性质：

- **它运行在 `unix_scm_to_skb()` 之后**，所以那里的程序能看到 skb 的
  文件列表（`UNIXCB(skb).fp`）和接收 socket。挂在 `socket_sock_rcv_skb`
  钩子——即 `sk_filter()` 内 `security_sock_rcv_skb()` 背后的 LSM
  钩子——上的 BPF LSM，是现存组合里唯一在发送时刻同时看到接收方和
  已排队文件的那一个。
- **它的裁决以 skb 为单位且是全量的。** 内核丢弃整条消息，源码注释
  写明发送方看到成功，逐文件的决策从未存在过。一个想“接受 socket、
  拒绝 FUSE 文件”的程序无法表达。

### 3. 流式发送路径：根本没有策略

`unix_stream_sendmsg()` 没有 `sk_filter()` 调用。触及描述符传递的
唯一检查是：

```c
		if (UNIXCB(skb).fp && !other->sk_scm_rights) {
			unix_state_unlock(other);
			err = -EPERM;
			goto out_free;
		}
```

`sk_scm_rights` 就是 `SO_PASSRIGHTS` socket 选项，由 `net/core/sock.c`
处理。它对 unix socket 默认开启，且是全有或全无：关掉它的接收方拒绝
*每一条*携带描述符的消息，同时失去接受其中任何一条的能力。带外路径
（`queue_oob()`）做的是同一个检查。所以在流式 socket 上，唯一可能
在发送方上下文运行的逐文件相关钩子并不运行，剩下的只是一个布尔值。

### 4. 接收侧：逐文件，但太迟了

接收方出队消息时，`scm_recv_unix()` 调用 `scm_detach_fds()`，后者遍历
文件列表，对每个文件调用 `net/core/scm.c` 里的 `scm_recv_one_fd()`：

```c
	error = security_file_receive(f);
	if (error)
		return notrunc ? put_user(error, ufd) : error;
```

`security_file_receive()` 就是 LSM 钩子 `file_receive`，BPF LSM 程序
可以挂上去；它对每个文件运行一次。接收 socket 设置了
`SO_RIGHTS_NOTRUNC` 时，拒绝会把错误号写进该 fd 槽位并保持数组长度；
未设置时数组被截断并置 `MSG_CTRUNC`，多数用户空间把它当硬失败。所以
按槽位拒绝是存在的——但拒绝发生在接收方上下文里，而文件已经走完了
旅程：它被入过队，发送方关闭后它可能只握最后一个引用，接收方必须
释放它。该线程的安全论点是，这个缺口不只是不方便：被迫先接受再释放
策略本想拒绝的文件，是同侪可以强加给一个服务的清理义务，也正是讨论
坚持裁决必须运行在 `sendmsg()` 本身里的原因。

### 5. 为什么 inflight 计数让“入队”成为单向门

`scm_stat_add()`——每种 socket 类型的 skb 落到接收队列时都会调用——是
被传递的 unix socket 进入垃圾回收世界的地方：

```c
	if (unlikely(fp && fp->count)) {
		atomic_add(fp->count, &u->scm_stat.nr_fds);
		unix_add_edges(fp, u);
	}
```

`unix_add_edges()` 位于 `net/unix/garbage.c`，为被传递的 unix socket
文件添加图边，使回收器能检测 inflight fd 的环。这一步一旦运行，文件的
生命周期就记到了接收队列账上，发送路径的拒绝必须发生在它*之前*——
否则拒绝就变成接收队列的拆除，而不是一次拒收。这是上面“太迟”论点
的后一半：接收侧钩子不但运行得晚，它留下的成本（最后引用的释放、
GC 图的成员身份）恰恰是发送方上下文丢弃所要避开的东西。

## 验证与调试路径

1. **向自己证明你的内核上哪些钩子会触发。** 挂一个简单的 BPF LSM
   程序到 `socket_sock_rcv_skb`，再挂一个到 `file_receive`，先在数据报
   socket 上发一条带 `SCM_RIGHTS` 的消息，再换流式 socket。数据报发送
   会触发第一个；流式发送两个都不触发；两种接收都触发第二个。这个
   不对称就是全部缺口的一个实验。
2. **确认静默丢弃行为。** 让 socket filter（或挂在接收侧 skb 钩子上
   的 LSM 程序）返回丢弃裁决：数据报 socket 上发送方的 `sendmsg()`
   仍然返回完整长度，接收方队列保持为空。用普通 strace 跟踪：发送侧
   无错误是文档化的行为，不是你程序的 bug。
3. **复现接收侧的代价。** 发送一个文件、关闭它，让挂在
   `file_receive` 上的 LSM 程序拒绝它：设了 `SO_RIGHTS_NOTRUNC` 时
   槽位显示错误号；没设时数组截断且出现 `MSG_CTRUNC`。观察文件对象
   的释放发生在接收进程的上下文里——正是线程想要移走的义务。
4. **对照 `SCM_MAX_FD` 检查你自己的策略。** 每消息 253 个文件的上限
   和 `RLIMIT_NOFILE` 的 inflight 守卫是今天这条路径上仅有的两个
   数量级闸门；假设更小上限的策略必须在程序里自己实现。

## 局限

- 本文没有任何内容已合入内核。逐文件发送裁决目前是邮件列表上的设计
  讨论——2025 年一个停滞于评审的 LSM 方案系列，如今带着计划中的
  纯 BPF 后继者复兴，写作时后者尚未贴出。在你今天能跑的任何内核上，
  行为正是文中描述的缺口：发送侧要么整 skb 裁决要么不裁决，逐文件
  裁决只在接收侧。
- 拟议 API 还有线程自己标出的开放问题：丢弃槽位的哨兵值（槽内
  `EBADF` 加一个新的消息标志，而非 `MSG_CTRUNC`），以及没有选择
  “数组带洞”的接收方怎么办——提案让这类发送以 `EPERM` 失败，
  与 `SO_PASSRIGHTS` 一致。
- 对策略编写者，接收侧 `file_receive` 钩子有它自己的微妙之处：只有
  配合 `SO_RIGHTS_NOTRUNC` 拒绝才是按槽位的答案，而且拒绝之后文件
  最后一个引用仍留在接收方手里。
- 来源匿名是刻意的：上述设计立场来自一个公开邮件列表线程，本页引用
  的是机制，不是参与者。

## References

- [BPF 邮件列表：在 sendmsg 时刻过滤 SCM_RIGHTS 的讨论线程](https://lore.kernel.org/bpf/20261205-wimpel-mitmachen-wachsen-c767aabe9f96@brauner/T/) — 2025 年 BPF LSM 系列的复兴：发送侧需求、sk_filter 分析、逐文件裁决设计，以及计划中的纯 BPF 后继者。
- [内核源码：AF_UNIX 实现](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/unix/af_unix.c) — `unix_scm_to_skb()`、带 `sk_filter()` 调用的 `unix_dgram_sendmsg()`、只有 `SO_PASSRIGHTS` 闸门的 `unix_stream_sendmsg()`，以及 `scm_stat_add()`。
- [内核源码：SCM 辅助层](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/scm.c) — `scm_recv_one_fd()` 与 `file_receive` LSM 钩子、`SO_RIGHTS_NOTRUNC` 的槽位行为，以及 253 文件上限所在的 `scm_fp_copy()`。
- [内核源码：socket filter 入口](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/filter.c) — `sk_filter_trim_cap()`：cgroup ingress、接收侧 skb LSM 钩子、挂接的 socket filter，一次整 skb 裁决。
- [内核源码：socket 选项](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock.c) — 作为全有或全无 `sk_scm_rights` 开关的 `SO_PASSRIGHTS`。
- [内核源码：LSM 钩子定义](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/lsm_hook_defs.h) — 三个相关钩子的名字：
  `file_receive`、`unix_may_send`、`socket_sock_rcv_skb`。
- [内核源码：SCM_RIGHTS 结构](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/net/scm.h) — `SCM_MAX_FD` 与 `scm_fp_list` 布局。
- [内核源码：unix 垃圾回收器](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/unix/garbage.c) — `unix_add_edges()` 与发送上下文丢弃必须先于它的 inflight 计账。

## Community discussion today

本次运行的覆盖情况：两个归档授权的 Slack 工作区（共三个允许清单频道）
通过批准的只读归档读取；24 小时与 7 天窗口均为零消息，所以这部分窗口
是真空而非未读。两个允许清单中的 Discord 工作区（十个频道）本次仍无法
访问，因为可见网页客户端没有活动会话——这是覆盖缺口，不是安静。
公开的 r/eBPF 页面被平台网络安全墙拦截、无法读取：同样按覆盖缺口如实
记录，而不是当作无内容。bpf 邮件列表归档作为普通公开网页读取，是今天
产出最高的来源：上面的问题与下面每个主题都来自它。

**今日问题（本文锚点）。** 一个 2025 年用 BPF LSM 过滤描述符传递的
提案在列表上复活，起因是下游 init 系统维护者报告了具体需求：一些服务
必须接受部分描述符、却绝不能持有某些文件类型（点名的例子是 FUSE
文件），以及基于 xattr 对 socket 和 pidfd 做请求过滤。今天的线程
轨迹是：原作者问自上次评审后什么变了；一位 BPF 维护者画出现有钩子
已覆盖的版图（上文 `socket_sock_rcv_skb` 与 `file_receive` 的表）；
而收尾的 fs 维护者把逐文件裁决设计完整写出——位置在 fd 挂接之后、
入队之前，`EBADF` 哨兵 API，对带洞敏感的接收方拒收，并预告一个纯
BPF 的后继系列即将贴出。本栏记录的缺口是活的、正在移动。

**一个会把自己锁死的 xattr 设置 kfunc。** 一份报告展示了一个可睡眠
LSM 程序在调用设置 dentry xattr 的 kfunc 时挂起，有两个场景：从
link LSM 钩子调用——路径查找已持有父目录锁，而 kfunc 又取 inode 锁；
以及从文件服务器的 getxattr 路径——后者以共享模式持有 inode 锁，
getxattr 的安全钩子（到达同一个 kfunc）却要取独占锁。两者都产生
杀不掉的 D 状态任务；lockdep 只抓到了第二个。这份写法是关于“实现里
取调用方可能已持有的锁”的 kfunc 的干净案例研究：修复合约，而不是修
程序。

**may_goto 状态从共享的 per-CPU 内存搬进寄存器。** 一个七补丁系列给
每次程序调用自己的定时回跳指令循环上限状态：x86-64 用 `r11`，arm64
用 `x24`，其余架构用任务结构。被修的 bug 真实而微妙——旧计数器
位于所有调用共享的 per-CPU 内存里，同一程序的两个调用之间一旦发生
抢占，一个循环可能被提前取消，也可能无界运行。封面信里的基准
（Ice Lake 上空循环每迭代 1.81 到 0.29 纳秒）说明寄存器同时也是更快
的答案。代价是：经 tail call 的程序要通过当前任务把状态传给子程序，
且拒绝在使用该指令的程序的子程序上做 freplace。

**JIT 预测器刷新只找执行过 BPF 的 CPU。** 带隔离 CPU 的系统在别处
运行经典 BPF 时（点名的后台用户：一个网络管理器和 seccomp）会看到
延迟尖峰，因为释放 JIT 内存会向每个在线 CPU 广播分支预测器清空。
这个两补丁系列跟踪自上次刷新以来真正执行过 BPF 的 CPU 并只清空它们
——正确性论证是：对被复用 JIT 块的陈旧预测只可能存在于跑过旧代码
的 CPU 上。对把延迟敏感工作与 BPF 工作混跑在同一主机的人，这是值得
盯住的一个。

**针对剥离符号二进制的 uprobe 符号修复。** 按符号多路挂接 uprobe 在
只带动态符号表的二进制上以 `ENOENT` 失败（点名的场景：一个发行版
libc），因为加载器即使已在动态表里找到全部请求的符号，仍保留着
“没有静态符号表”的错误。单行修复在表缺席而符号已解析时清掉错误。
值得记住的症状：按名挂接只在被剥离的二进制上失败，而同样的符号用
readelf 能解析。

**没有 vmlinux BTF 时的弱类型内核符号。** 一个 libbpf 系列不再在
对象声明弱类型 ksym 引用时强制加载 vmlinux BTF：今天任何类型化
ksym 都会让加载器要求 vmlinux BTF，在无 BTF 内核上失败——即使所有
弱引用都会保持未解析、且对象用自定义 BTF 做重定位。该系列改为让弱
类型 ksym 保持未解析；讨论引用了 cilium/ebpf Go 加载器的先例，而
kfunc 解析仍然需要 BTF。

**BPF rbtree 里一个弱序的 owner 写。** 形式化分析（而非现场报告）
发现节点清除助手在摘链后用普通写把 owner 字段置空；另一个 CPU 上的
“加入另一棵树”序列可以先看到空 owner、完成链接、再看到迟到的
owner 写——让节点变成自己的父节点。修复是对 owner 字段用释放写。
值得记一笔的是模式而非这棵树：发布所有权的派生写需要释放语义，
即使数据结构自身的锁看起来已经足够。

**只读 map 的冻结顺序。** 一个修复把更新侧（先递增再检查）与校验器
读侧（先检查再递增）两侧的顺序都加了栅栏：更新侧在递增之后、读取
冻结标志之前需要全屏障，读者在重读之前也需要一个。未加栅栏的窗口
让一次写与冻结赛跑并落在其后——正是重新引入老提交关闭的常量标量
TOCTOU 的那个回归。

**只在入口程序上检查的 tail call 上下文边界。** 一份带复现器的报告
显示三条路径只校验被挂接程序的上下文大小，而不校验经程序数组可达的
程序；点名的程序类型让被调用方远远读出调用方大小的缓冲区，附 KASAN
崩溃。它得到的回复——无补丁的报告将被忽略——是值得记住的维护者侧
边界；缺口本身尚无修复。

**返回任意值的 modify-return 程序。** 一份报告展示了挂在安全钩子上
的 modify-return 程序返回一个既非错误也非零的值（例子：
0x700000003），在调用方的错误检查里截断成 3，变成伪造的错误指针，
随后被解引用。与上一条相同的维护者边界：无补丁的报告会被忽略。给
这类程序作者的底层规则是：校验器限定允许的返回值集合，正是为了让
这个值不落进错误指针的解读。
