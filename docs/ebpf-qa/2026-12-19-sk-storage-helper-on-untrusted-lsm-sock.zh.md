# 为什么一个 BPF LSM 程序能把一个还没搭好的 socket 塞进 socket storage map？校验器在这里为什么查不出来？

**简短回答：** 因为挡在程序和这张 map 之间的两次检查，谁都没有看一眼那个对象。
socket storage 的 helper 把自己的 socket 参数声明成"指向 socket-common 对象的指针"，
而它接受的寄存器类型里包含一个普通的内核指针——trusted 这个标记并不在要求之中。LSM
程序的参数恰好就是这种普通指针，而 trusted 标记只在不属于"某些参数状态可疑的钩子"
名单的那些钩子上才会加上。于是校验器给出的结论完全一样：一个来自正常 socket option
钩子的 socket，和一个在 socket 还在分配中、或者正在被释放时递过来的 socket，在它眼里
没有区别。今天发到 BPF 邮件列表的补丁把这两个 helper 在名单里的那些钩子上停掉了；
补丁附带的报告显示，在这段时间里程序能拿这个指针做什么——读一个还不是 socket 的对象
的字段，并且往 map 里写进一条内核随后就丢掉的记录。

更深的一点是：这不是"某条检查差一点就抓住了"的漏检。那份钩子名单当初是为另一个问题
写的——这个指针允不允许是 NULL——而引起最糟症状的那个参数，也就是 clone 过程中那个
新 socket，从来不是 NULL。它只是还没建好。

## 机制

### 1. 两处声明，以及它们之间的缝隙

helper 的参数类型，来自 socket storage 的实现：

```c
const struct bpf_func_proto bpf_sk_storage_get_proto = {
	.func		= bpf_sk_storage_get,
	...
	.arg1_type	= ARG_CONST_MAP_PTR,
	.arg2_type	= ARG_PTR_TO_BTF_ID_SOCK_COMMON,
	...
};
```

这个参数类型不带任何 trust 修饰，而校验器里列出的、它能接受的寄存器类型是：
`PTR_TO_SOCK_COMMON`、`PTR_TO_SOCKET`、`PTR_TO_TCP_SOCK`、`PTR_TO_XDP_SOCK`、不带
trusted 的普通 `PTR_TO_BTF_ID`，以及带 trusted 标记的 `PTR_TO_BTF_ID`。那个不带
trusted 的普通内核指针就在这个列表里。当某个参数确实要求 trust 时，校验器会
在加载阶段打印一条点名该参数的消息；而这里根本走不到那次判断，因为这个参数什么都没要求。

另一头，LSM 程序的参数类型是从钩子自己的 BTF 原型推出来的，而 trusted 标记由一个条件
决定：

```c
	info->reg_type = PTR_TO_BTF_ID;
	if (prog_args_trusted(prog))
		info->reg_type |= PTR_TRUSTED;
```

对 LSM 程序来说，这个条件就是"该钩子不在 untrusted 集合里"，而这个集合是一份很短的名单，
记的是内核自己都不敢保证参数状态的钩子：`sk_alloc_security`、`sk_free_security`、
`task_free`、file 与 namespace 的分配和释放钩子，还有几个。今天之前，`sk_clone_security`
不在这份名单上。

于是在三个 socket 钩子上——分配钩子、释放钩子、clone 钩子——程序拿到的是一个被校验器
标注成普通 socket-common 指针的东西，可以直接交给那两个 socket storage helper。加载会
成功，而加载是校验器唯一能看见的事情。

### 2. 分配钩子与释放钩子：对象还不是一个 socket

socket 的分配路径短到可以一次读完。安全钩子紧跟在 slab 分配之后：

```c
	if (sk != NULL) {
		if (security_sk_alloc(sk, family, priority))
			goto out_free;

		if (!try_module_get(prot->owner))
			goto out_free_sec;
	}
```

此刻什么都没有初始化：引用计数没有，锁没有，状态也没有。释放那一侧的顺序是它的镜像，
而哪一步先走就是全部关键：析构函数在链条中段就把 socket 的本地存储丢掉了，而安全钩子在
同一条链的更后面才跑——那时过滤器和凭据都已经释放，对象马上就要回到 slab：

```c
#ifdef CONFIG_BPF_SYSCALL
	bpf_sk_storage_free(sk);
#endif
	...
	sk_prot_free(sk->sk_prot_creator, sk);   /* 内部会调用 security_sk_free() */
```

所以挂在这两个钩子上的程序读到的是一个字段内容完全取决于 slab 槽位上一个占用者的对象。
helper 实际读取的顺序是：

1. socket 状态，用来判断这是不是一个"完整 socket"——而这个判断除了两个时间等待态和
   请求态之外全都通过，所以一个未初始化的状态字节说"是"的概率远大于说"不是"；
2. socket 上的本地存储指针，查找就是顺着它走的；
3. 如果是 create，则是引用计数：helper 只在计数非零时才取引用，并把零计数理解成"这个
   socket 正在离开"。

引出今天这个补丁的报告，展示了第一条在 KASAN 下会怎样出错：一次 slab use-after-free，
存储查找内部的八字节读取，来自挂在 socket 分配钩子上的程序，调用点在 TCP 握手的 socket
clone 里。这个程序并没有违反任何校验规则，递给它的 socket 也是一块真实、已映射、刚刚
分配出来的对象。出问题的那次读取，读的是这个对象自己的某个字段里存的地址：本地存储指针
里还留着 slab 槽位上一个占用者留下的值，而那块存储早已被释放。在那一瞬间，这个对象在
任何有意义的程度上都还不是一个 socket。

一个诚实的限定：对普通用户来说这不算信息泄露。LSM 程序属于"没有 performance-monitoring
能力就加载不了"的那一组程序类型，而拥有该能力的进程本来就能直接读内核内存。这里的洞是
另一回事：校验器是负责说明"程序能碰什么"的那个组件，而它在这里批准了一次调用，其运行
结果取决于从没有人建立过的不变量。

### 3. clone 钩子：一次内核会丢掉的写入，而且它还留着痕迹

所以说这只是"读错了"并不完整，因为程序也能写——而在这里写有三种结果，没有一种是程序
想要的那个。clone 路径按下面的顺序跑安全钩子和 socket 自己的簿记：

| 步骤 | 新 socket 上发生了什么 |
| --- | --- |
| 分配并拷贝 | `sock_copy()` 先 memcpy 对象的两段，然后在末尾调用 clone 安全钩子 |
| 紧接着 | 本地存储指针被置为 NULL |
| 更后 | 为要求克隆的那些 map 拷贝存储，拷贝前会先把引用计数清零 |
| 最后 | 一次写屏障，然后引用计数被设为 2 |

存储代码里内核自己的注释把中间这段说得很明白：在 clone 完成之前，引用计数"保存的是
slab 对象原先留下的内容：此刻还取不到任何引用"。

于是从钩子里发出的一次 create，结果取决于这块新 slab 槽位里恰好有什么：

| 新 socket 的字段里装着什么 | helper 做了什么 | 结果 |
| --- | --- | --- |
| 父 socket 的存储指针（被 memcpy 拷过来了） | 找到父 socket 的值并返回 | 程序读写的是父 socket 的那条记录，却以为它是子 socket 的 |
| 全零（因为分配时页初始化是开着的） | 没有存储；计数为零，于是 create 取不到引用 | 返回空——碰巧是对的 |
| 上一个占用者留下的非零计数 | 在它上面取了一个引用，把存储写进 socket，然后放回引用 | 这个指针被写进一个字段，而 clone 随后把它覆盖成 NULL |

第三行的后果活过了 clone。map 里现在有一条记录，它的 owner 指针指向这个新 socket，而
这个新 socket 已经不再知道自己有这条记录。等 socket 死掉时，负责释放本地存储的那一步读到
NULL，什么也没释放；这条记录的内存由 map 自己的记账回收，而那个悬空的 owner 就是之后
销毁 map 时会踩到的东西。从十二月初起一直在处理同一个问题的 net 侧线程里的调用栈正是
这个：uncharge 步骤里的 use-after-free，分配栈指着 socket clone，释放栈指着用户态正在
销毁的那张 map。

为什么修法不能是"把那个参数标成 untrusted"？因为第 1 节说的：这个 helper 本来就接受
不 trusted 的指针。标成 untrusted 只会拒绝那些要求 trust 的调用，而这个调用并不要求。
而且标记是按钩子给的，不能说"父 socket 可以，子 socket 不行"。真正能使上的杠杆是
helper 表——也就是今天的补丁所做的：对钩子在 untrusted 集合里的程序，干脆不提供这两个
helper。

### 4. 拒绝长什么样

helper 一旦被收走，在这类钩子上调用它的程序加载就会失败，报的是 helper 查不到时校验器
打印的那句通用消息：

```
program of this type cannot use helper bpf_sk_storage_get#107
```

这句话值得仔细读，因为它同时误导了三处。程序类型没有问题——同样的程序原封不动，挂在
socket option 钩子上就能加载。helper 也存在，也没坏。而且这句话完全没有点名钩子，而钩子
是唯一真正决定结论的东西。又因为 helper 表是在加载时选定的，这还是一个会随着内核改变、
而程序一行没改就换结论的判断——和在某个稳定版里某个 helper 从某个程序类型上消失是同一种
形状。

今天这个补丁收到的评审里有一个尚未收口的点，值得原样记下：补丁还拒绝了"扩展另一个程序"
的程序使用这两个 helper，而这一半目前根本走不到。加载路径除了 tracing 和 extension 之外
的所有程序类型都不允许带目标程序，所以 LSM 程序永远不会有；而校验器又拒绝以 LSM 程序为
目标的 extension。评审的结论是：多出来的那个判断是死代码，提交说明里对它的描述说重了。
这个补丁真正生效的一半，是那个关于钩子的判断。

## 验证与排查路径

1. **先问是哪个钩子，而不是哪个类型。** 在 LSM 源码里的 untrusted 集合中查一下你的挂载
   目标。如果钩子在名单上，就把参数当成"可以小心地读、但不要交给任何依赖对象状态的
   helper"的东西。
2. **分清"untrusted"的两层含义。** LSM 的指针参数即使在一个允许 NULL 的钩子上也会被标注
   成"永不为 NULL"，所以程序自己写的那个 NULL 判断会被当成死代码删掉。而在分配钩子和
   释放钩子上，参数不是 NULL——是还没准备好。这两种失效都来自类型信息里的同一位，而且
   都不是 trusted 标记在保护的那件事。
3. **在一台机器上复现 clone 这种情况。** 建一张带 clone 标志的 socket storage map，把程序
   挂到 socket clone 钩子上，让它对第二个参数做一次 create，然后再用父 socket 的 key 把值
   读回来比对。这次 create 最后落在父 socket 的记录上还是自己的记录上取决于 slab，所以在
   宣布"测试通过"之前，先去看运行内核命令行里的页初始化设置：初始化开着时，你只能碰到上面
   那张表的第二行，这个 bug 是看不见的。
4. **读 KASAN 报告里的两个栈。** 本地存储 uncharge 路径上的 use-after-free，分配栈指着
   socket clone、释放栈指着用户态正在销毁的 map，那就是泄漏出去的克隆记录。如果读取发生在
   存储查找内部，而且是由挂在分配钩子上的程序走到的，那是"对象还没初始化"那一版——两种
   情况可以出现在同一台机器上，因为它们来自同一对 helper。
5. **两处修复都要查。** 在 LSM 源码里 grep untrusted 集合中有没有 clone 钩子、helper 表里
   有没有那两个判断；在 socket 核心里 grep clone 安全调用是不是还在拷贝步骤里面。加载期的
   拒绝和顺序修复补的是两个不同的洞，只做其中一个，另一个的症状照样能碰到。

## 边界

- 今天的拒绝是提案，不是已有行为。补丁的两个 `Fixes:` 标签指向 2021 年和 2022 年的提交，
  所以你能启动的每一个内核都有这个洞。
- 这次改动只覆盖那两个 socket storage helper。inode storage 的那两个 helper 用同样的理由
  提供给所有 LSM 钩子，而释放 inode 的钩子也在同一份名单上；这里没有补上那一双。
- untrusted 集合是手工维护的名单。它回答的是"这个参数可能是 NULL 吗，或者它是暂时的吗"，
  比盲目信任更接近事实，但它不是从调用路径推出来的——这恰恰是 clone 钩子（三个钩子里参数
  最不完整的一个）当初不在名单上的原因。
- socket option 那组 helper 早就有按钩子给的开关，是同一个思路：可用性由钩子决定，而不是由
  程序类型决定。这不会让一个今天被拒绝的程序在下一个内核上就变正确；它让拒绝变得可以解释。
- 这不是一个非特权的内存泄露：这个程序类型需要 performance-monitoring 能力。被影响的边界是
  程序自己对"我在跟哪个对象说话"的判断。

## References

- [今天发出的补丁](https://lore.kernel.org/bpf/20261219192910.1142731-5-bestswngs@gmail.com/) — 提交说明、KASAN 读取、两个 fixes 标签，以及 helper 表里的那个判断。
- [今天收到的评审](https://lore.kernel.org/bpf/sashiko-outbox-279809@kernel.org/) — 为什么补丁里关于 extension 的那一半走不到。
- [net 侧的线程](https://lore.kernel.org/netdev/20261207171102.3101477-1-bestswngs@gmail.com/) — clone 顺序的修复、同样三种症状，以及第二条 KASAN 调用栈。
- [LSM 程序的接线](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/bpf_lsm.c) — 这个程序类型的 helper 表、untrusted 钩子集合，以及那个信任判断。
- [socket 的分配、clone 与释放路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/sock.c) — 每个安全钩子在何处被调用，引用计数与存储指针在何处被设置。
- [socket storage 的实现](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/bpf_sk_storage.c) — 完整 socket 判断、引用计数保护，以及带着那段关于 slab 注释的克隆流程。
- [上下文参数的类型推导](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) — 加上 trusted 标记的那个条件，以及它背后的程序类型判断。
- [校验器的参数检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) — 这个参数接受的寄存器类型、被这个参数跳过的 trust 判断，以及加载期那句消息。
- [钩子声明](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h) — 三个 socket 钩子及其参数类型。
- [socket 结构与其辅助函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/net/sock.h) — 本地存储指针、完整 socket 判断，以及被拷贝的那段范围。
- [helper 的用户 API 文档](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/bpf.h) — 文档里对 LSM 程序"参数是内核 socket 指针"的承诺，以及完整 socket 的要求。
- [程序加载路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/syscall.c) — 这个程序类型的能力要求，以及对目标程序的限制。
- [把本地存储开放给 LSM 程序的那个提交](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=30897832d8b9) 与 [停止信任某些钩子参数的那个提交](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=c0c852dd1876) — 补丁标记的两个源头。

## 当日社区讨论

**覆盖情况。** 两个接入归档的聊天工作区（合计三个白名单频道）通过批准的只读归档读取。
它的 24 小时窗口里有 **0** 条消息，受限的 7 天窗口里同样是 **0** 条，所以归档今天没有贡献
任何内容，这里如实记为"空"而不是"没读"。两个没有归档的白名单聊天工作区（十个频道）今天
仍然**无法访问**：它们的网页端只给出一个登录表单，而这台机器上没有会话——这一条是在可见
浏览器里当场重新确认过的，不是推断。两个公开来源可以完整读取：内核 BPF 邮件列表，首页上列出 30 个活跃讨论串，其中 23 个
今天有新动态；以及一个公开的技术者论坛，最新内容是两个项目发布、一个已经有十几条回复的
新问题，以及一个仍无人回复的旧问题。上面那个问题来自邮件列表这一侧。

**几个人共用同一个 XDP 钩子。** 一个十二补丁系列的第三版今天回到列表并当天收到评审。这个
系列让多个程序共用一块网卡的 XDP 钩子：每个程序用各自的 link 挂载，顺序与查询走 tcx 和
netkit 已经在用的那套多程序机制，程序返回一个新的裁决，含义是"把包交给下一个程序"。它点出
的痛点很实在：今天在 netlink 管理的钩子上，最后一个写入者会悄悄替掉所有人；而一个被某个
应用用 link 占住的钩子会把别人挡在门外，于是唯一的共用办法是用户态的分发器——它要求每个
应用都同意用它、用它那套 pin 住的状态。今天的评审集中在流程与边界条件上而不是模型本身，
其中有一点很实用：attach type 是稀缺资源，所以这个系列把 mode 放进 link 的参数里，而不是
每种 mode 加一个 attach type。即使你从不手工挂载程序，这个取舍也值得知道：它解释了为什么
有些能力只能通过 link 创建时的标志来表达。参考：[系列封面信](https://lore.kernel.org/bpf/20261217134102.1002987-1-razor@blackwall.org/)。

**"我的程序没跑"意味着什么。** 一个二十二补丁的系列讲的是构建期工具如何决定哪些"运行时
执行、并可能改写返回值"的目标可以安全跳过。今天有人给出了一个具体的行为测试结果：把这样
一个程序挂到一个文件度量函数上并返回 out-of-memory 错误，内核就不再度量文件，而读取照样
成功。作者与评审都认为这可以接受——通常要 root 才能做的改变，这里只需要 BPF 相关能力——
而他们指向的通用规则正是有用的那条：如果一次跳过可能把"拒绝"变成"放行"，那个目标就放进
显式的 deny 名单。对用这种程序类型写策略的人来说，挂载之前该问的就是这个问题：我的裁决
对内核重要吗，以及在它根本没被咨询的那条路径上会发生什么。参考：[这条评审](https://lore.kernel.org/bpf/CAEXv5_j3sGo-o834xiiKB_ammHi+792JBAiPsTZfpm1yB078VQ@mail.gmail.com/)。

**同一个参数形状出现在 socket 赋值 helper 上。** 一个让 socket 赋值 helper 接受另一种监听
套接字的补丁，今天被评审指出新增了一条从 traffic-control 程序可达的 NULL 解引用路径。回复
说这类路径本来就有不少，而且无法完全防住；评审的反问和本页问题的立足点是同一个：已有的洞
不是再加一个洞的理由，尤其当一个小判断就能把它堵住时。参考：[这条评审](https://lore.kernel.org/bpf/willemb.13cdac9141319@google.com/)。

**驱动簿记与 XDP 程序引用。** 窗口里还有一个三补丁的驱动修复，它是上面两个话题的同类问题
出现在驱动层的样子：当设备因为某个子通道打不开而退回到单队列时，下调队列数的路径既没有删掉
为较高队列数创建的轮询上下文，也没有释放为它们持有的 XDP 程序引用，于是在这个设置尚未完成
时挂上去的程序，每走一次下调路径就漏掉一次引用。它的复现环境是一个很常用的"Windows 上跑
Linux"配置，宿主机改一下虚拟网卡的 MTU 就足以让那里挂住。可推广的教训是：设备的队列数会在
已挂载的程序脚下发生变化，而按队列申请的引用必须在每一条下调路径上被放回。参考：[该系列](https://lore.kernel.org/bpf/20261219201701.1672758-1-julius@bairaktaris.de/)。

**一个悬而未决的旧问题。** 技术者论坛上那个本周早些时候发出、至今无人回复的技术问题，正好
是本页主题的反面：一个策略程序管住了六个钩子上的跨组信号发送，却发现 I/O 信号的投递路径
绕开了全部六个。作者记下两条"踩过的坑"——stat 交给用户态的设备号编码，和内核在 inode 里
打包的那个值不同，于是每一次 map 查找都落空，而由于那是一张拒绝名单，落空是悄无声息的；
以及校验器把一个安全钩子指针参数上的 NULL 判断当成死代码删掉了，这一点只有以 root 跑一次
才暴露出来。后一条正是上面那个 trusted 类型故事从另一端的模样，而且这里更早的一篇回答
已经提到过它。参考：[内核设备号编码](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/kdev_t.h)。

**窗口里的其他内容。** 安全子系统列表上的一个六补丁系列继续在谈：它增加一个 capability
钩子，让某个安全模块管理自己策略时所需的那个 capability 不再由其他已加载模块来裁决——这对
LSM 程序或沙箱会限制 capability 使用的人来说有直接影响。其余活跃的线程包括上面提到的那个
socket 赋值补丁、一个两补丁系列，它让发起 tail call 的程序拿到一块足够大的栈帧，能装得下
它跳进去的那个目标（第七版，评审仍未结束；它修的正是栈帧只按调用者本身来算、于是目标程序
往帧下方写的问题），以及一个八十三补丁的巨大征求意见系列。这些都没有产生第二个值得单独写
一篇的问题。
