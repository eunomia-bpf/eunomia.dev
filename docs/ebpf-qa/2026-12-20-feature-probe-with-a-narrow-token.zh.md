# 为什么一次特性探测会在范围很窄的 BPF token 下失败，而 loader 为什么必须去读内核返回的错误码，而不是探测结果本身？

**简短回答：** 因为一旦有 token 参与，这次探测就不再是在测量内核。loader 判断内核支持什么，靠的是一个小实验：加载一个固定类型的极小程序，或者创建一个很小的 map，把成功读成"支持"。而 BPF token 恰好可以拒绝这个实验——那个程序类型、那个 expected attach type、或者那条命令本身不在 token 的白名单里——于是加载失败，loader 把这项特性记成"不支持"，而答案是错的：内核是支持的，只是 token 不让你证明。邮件列表上正在评审的一个三补丁系列分两步修这件事。第一步是记账。第二步才是值得学的地方：对两项晚于 token 出现的特性，loader 必须把"因为 token 被拒绝"和"因为这个内核根本不知道这个属性"区分开，而它用的办法是读错误码，依据是内核在查看 token 之前先校验这次加载的属性。本周这条补丁收到的评审说，正是这个依赖很脆弱。这两句话各自都有价值。

## 机制

### 1. token 是怎么进到探测里的

loader 不需要谁来告诉它该用 token，它会自己去拿：打开一个 bpfs 挂载点——用 open 选项里指定的，或者对应环境变量里的路径，或者默认挂载点——然后向内核要一个 token。只有当这个文件是某个 bpfs 实例的根、而这个实例的委托掩码是由更 privileged 的一方配好的，并且调用方与该实例处在同一个 user namespace、并在其中持有 BPF capability 时，内核才会答应。拿到之后，loader 把描述符挂在对象上——这里是要紧的一步——还把它存进了对象的特性缓存，从此每一次探测都带着这个描述符被调用：

```c
	obj->token_fd = token_fd;
	obj->feat_cache->token_fd = token_fd;
```

也就是说，从这一刻起，探测实验和真正的加载已经不是同一个实验了。而且内核并不会把"被 token 拒绝"报告成拒绝。加载路径把 token 读出来，如果这个 token 不授权该命令，或者没有把这次加载的程序类型连同它的 expected attach type 一起列进去，内核就把 token *丢掉*，继续走普通的、系统级的 capability 检查——加载路径里的注释说得很直白：不授权加载的 token 会被忽略，由系统级检查决定。输的正是那些只在自己的 user namespace 里有特权的调用方：token 一退出，内核问的就是系统级的 capability，而非特权 BPF 被关掉时，或者程序类型不属于那两种"非特权也总能加载"的类型时，答案就是权限错误。探测看不见这一切，它只看见一次加载失败。

由此立刻推出两件事。一次类型被拒绝的探测得出"不支持"，而这个答案会被缓存——而且缓存于整个进程的全局缓存里，底层那条 map 与 program 入口也会去查它。另外，当 token 存在时，loader 自己那次"我到底能不能加载东西"的最低限度预检会被跳过，所以加载路径里没有任何东西会去交叉验证这些否定答案。

### 2. 一个错误的"不支持"要付什么代价：attach type 这一例

cover letter 里给出的那个具体失败值得记住，因为它处处不像 token 问题。有一个探测问的是内核是否理解程序加载的 expected attach type 属性，它用的实验程序是一个 socket 创建类的 cgroup 程序——而很多很窄的 token 并不列出这个程序类型。在只允许 cgroup socket-buffer 类型的 token 下，这次探测被拒绝，特性被缓存成"不支持"，于是 loader 启用它针对老内核的规则：对那一类把 attach type 标成可选的 section 定义，把它清零。

```c
	/* old kernels might not support specifying expected_attach_type */
	if ((def & SEC_EXP_ATTACH_OPT) && !kernel_supports(prog->obj, FEAT_EXP_ATTACH_TYPE))
		opts->expected_attach_type = 0;
```

两种 cgroup skb 的 section 定义都带着这个"可选"标志，于是一个 egress 程序会在 attach type 为 0 的情况下被加载，而内核会把 0 读成那个默认类型。校验器接着按 ingress 的规则评判它。这个程序类型的返回值范围默认是 0 到 1，校验器只在程序按 egress attach type 加载时才把它放宽到 0 到 3。所以返回那两个额外取值之一的程序会在加载时被拒，报出的信息里有寄存器和范围，却没有一行提到 token。作者的那句话就是重点：loader 把 egress 程序按 ingress 加载，校验器于是拒掉那些返回 2 或 3 的程序。

### 3. 第二种情形，失败得更安静

另外两个例子是全局数据和 per-CPU 数据这两项特性。它们的探测先创建一个小的 array 或者 per-CPU array，然后加载一个从里面读取的 socket-filter 程序。如果 token 没有列出 socket filter，这次探测就变成去问系统级的 capability；而在那种非特权 BPF 被关掉的环境里，两次探测都会是否定，于是 loader 针对内部数据 section 的老内核规则生效，这个 map 不创建。

```c
			feat_id = is_percpu ? FEAT_PERCPU_DATA : FEAT_GLOBAL_DATA;
			if (!kernel_supports(obj, feat_id))
				map->autocreate = false;
```

这是有意为之，通常也无害——不碰全局变量的程序不需要这些 map，这正是 loader 选择跳过而不是报错的理由。但*确实*引用了它们的程序总得能加载，于是重定位那一步会把本该指向缺失 map 的那条指令下毒，程序加载失败。在一台显然支持全局数据的机器上，能看到的症状是一条读起来像程序自身 bug 的加载失败。

### 4. 修复的第一半：别去探测 token 已经证明过的东西

第一个补丁背后的洞见是一条下限，而不是对这台内核的猜测：BPF token 出现在 v6.9，所以任何能递给你一个 token 的内核，都比 token 之前那些特性更晚。向这样一个内核问它是否支持程序名、或者 expected attach type 属性、或者按 memcg 记账，是一个它不可能答"不支持"的问题——因此一个否定答案只可能来自 token。特性表为此增加了一个标志，而探测入口在运行任何东西之前先查它：

```c
/* A token can deny a probe program, so do not probe features older than tokens */
static int feat_probe_token(enum kern_feature_id feat_id, int token_fd)
{
	const struct kern_feature_desc *feat = &feature_probes[feat_id];

	if (feat->pre_token)
		return feat->map_type ? probe_token_map(feat->map_type, token_fd) : 1;
	return feat->probe(token_fd);
}
```

如果某项特性还需要一个 map 类型才可用——全局数据需要普通 array，绑定 map 的特性也需要——loader 并不假定，而是去问 token 唯一能诚实回答的问题：用这个 token 创建那个 map 类型，并把权限错误读成"不行"。同一个补丁还止住了两处静默丢失：带着 token 的加载或创建 map，现在会直接送出名字，而不去查那个关于名字的全局缓存答案；也不会再抬高锁定内存的上限，因为会接受 token 的内核是按 cgroup 记账的。而和第 2 节直接相关的那一行是：有了 token，程序就保留它写出来时的那个 expected attach type。如果 token 不允许，加载失败——这是一个响亮且位置正确的失败，而不是悄悄降级成 ingress。

### 5. 第二半：看清回来的是哪个错误

两项特性用不上那条下限，因为它们晚于 token：程序加载里那个描述符数量属性，以及 per-CPU 全局数据。第二个补丁继续带着 token 探测它们，并去读错误码：

```c
	/* the kernel rejects an unknown attribute before it checks the token */
	if (token_fd && ret == -EPERM)
		return 1;
```

它依赖的推理是关于内核内部顺序的一个事实。加载路径先校验传进来的属性，超出这台内核所知道的那最后一个属性会被判成参数无效错误。只有在那之后它才去看 token，而 token 不允许的程序类型经过"退回系统 capability"这条路，最后落在权限错误上。所以一个权限错误恰好证明那个属性是被理解的，而这正是探测要问的全部问题。至于 per-CPU 数据，补丁加了第二个更便宜的问题：只有支持 per-CPU 数据的内核才接受在创建 per-CPU array 时把 value 类型写成 data section，于是权限错误之后，loader 就用这个 token 去创建这样一个 map，看它是否被接受。

### 6. 为什么评审说它脆弱，以及什么还悬着

对第二个补丁的回复，是打算自己写这类探测代码的人最该记住的一段。有两点。第一，同一条命令里两个检查之间的先后并不是接口：评审指出，这些检查应用的顺序以及它们返回的错误码，此前已经被另一个提交改过一次；而且这条系统调用的 security hook 在按命令分派之前就会运行，它同样可以返回权限错误，也能按程序类型过滤。第二，新加的 per-CPU 探测会加载 BTF，而加载 BTF 本身也是一条 token 可能不列出的命令；评审写出了一个具体白名单——授权创建 map、加载程序、一个 per-CPU array、以及某一种 cgroup 程序类型——并指出 BTF 并不是创建或使用这种 map 的前提。同一线程里，补丁对更早一个问题的回答同样诚实：之前有人建议用对象里实际包含的程序类型去探测，作者放弃了，理由是通用情形下太复杂——探测可能需要 attach type，有时需要 attach target，有时还需要返回非零值，而一个对象可能根本没有程序，或者只有 struct-ops 程序。系列里的第一个补丁已经拿到认可，第二个还在讨论；分歧在于这个假设将来还靠不靠得住，而不是它今天的行为对不对。

## 验证与排查路径

1. **先读你自己那个 token 的掩码。** token 描述符会把它的授权打印出来：procfs 下这个 fd 的 fdinfo 会列出四张掩码——允许的调用命令、map 类型、程序类型、attach 类型——如果全都允许，就印一个 "any"，否则印成十六进制的位掩码。这一次读取就能告诉你，一个 socket-filter 或 socket 创建类 cgroup 程序的探测是否*有可能*成功，也正是"内核缺这个"和"我的委托比 loader 的探测更窄"之间的分水岭。
2. **让 loader 开口说话。** 检测函数会区分两种否定答案：探测只是回答"不支持"时，会被静默缓存成缺失；探测返回一个错误时，会打印一行，点名它当时在检测哪项特性。而跳过 map 那一步会在 debug 级别记下一条"某个 map 被跳过、不自动创建"。这两条信息就是本次故障和"程序有 bug"之间的全部区别：一条说探测失败了，另一条说某个数据 map 被悄悄丢掉了。
3. **检查实际加载出来的程序的 attach type，而不是你写下的那个。** 对第 2 节那种情形，程序是被加载并被拒绝的，所以有意思的产物是你本来想要的那个程序。被清零的 attach type 会让一个 egress 分类器按 ingress 定型，唯一可靠的信号就是校验器那句关于范围的抱怨——通常误诊也就停在这里。
4. **同一个对象，带 token 和不带 token 各跑一次。** 完全不派生 token 是一个显式选项；同一个对象两种跑法，用一句话就把"内核有没有"和"我的 token 让 loader 看见没有"分开，也是确认某次加载失败是探测伪影而非你需要放宽的策略的最快方法。

## 这条回答在哪里失效

第 4 节那条下限只和特性自身的历史一样宽：它适用于早于 token 的特性，而对内核里变化最快的那一半什么也没说——那里诚实的选项仍然是"去探测""要求某个内核版本"，或者"让调用方自己声明"。第 5 节读错误码的做法，依赖的是一条今天成立、但评审已要求把它当作不稳定看待的顺序；作者那个退一步的问法——去创建一个 token 必须接受的 map——是两者里更耐用的想法，因为一次通过 token 成功的创建同时给出了关于内核*和*关于 token 的证据，而这正是一个在 token 之下的探测必须同时确立的两件事。这一切也不会让 token 变得容易推理：它把 loader 的问题从"这是哪个内核"改成"这是哪个内核、在多高的授权之下"，而后一个问题，只有本来就知道这两半的代码才答得上来。

## 参考资料

- [这个系列的 cover letter](https://lore.kernel.org/bpf/20261217-token_narrow-v3-0-1a0032f1df47@meta.com/) —— 上面引用的那两个实例，包括只允许一种 cgroup 程序类型的那个 token，以及第三版的改动清单。
- [第一个补丁](https://lore.kernel.org/bpf/20261217-token_narrow-v3-1-1a0032f1df47@meta.com/) 与[它对到的认可](https://lore.kernel.org/bpf/e2317faad370658e62df353e1f5adae732e70b80.camel@gmail.com/) —— 特性表标志、map 类型检查、名字与锁定内存的改动，以及保留 attach type。
- [第二个补丁](https://lore.kernel.org/bpf/20261217-token_narrow-v3-2-1a0032f1df47@meta.com/) —— 用权限错误判断那个属性特性，以及为 per-CPU 数据加的创建 map 探测，含那句关于内核检查顺序的注释。
- [对第二个补丁的评审](https://lore.kernel.org/bpf/db75f00c8e2643040c76af8ff62c2117a721955b.camel@gmail.com/) 与[对评审的回复](https://lore.kernel.org/bpf/fd7c5e7d-8188-4590-b559-f0651bb467bc@gmail.com/) —— 顺序依赖这条反对意见（连同那个曾改变顺序的更早提交）、security hook 的提醒、会拒掉 BTF 加载的那个白名单，以及为什么放弃"按对象探测"。
- [把非特权检查挪进各命令的那个提交](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/1d28635abcf1) —— 评审引用的那次顺序变更。
- [特性探测代码](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/features.c) —— 各探测程序及其固定程序类型、缓存、以及探测失败时打印的警告。
- [loader](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/libbpf.c) —— token 派生、特性缓存、清零 attach type、跳过数据 map、以及跳过那次加载预检。
- [底层系统调用封装](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/bpf.c) —— map 与 program 入口所查询的那个全局特性缓存，以及抬高锁定内存上限的地方。
- [加载路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/syscall.c) —— 属性检查、被忽略的 token、capability 退路，以及排在按命令分派之前的那个 security hook。
- [token 的实现](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/token.c) —— 创建条件、白名单判断，以及描述符的 fdinfo 输出。
- [校验器的返回值规则](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) —— 默认范围，以及为 egress attach type 放宽的那一条。
- [用户态 API 头文件](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/bpf.h) —— 那些加载属性：老内核拒绝的正是"未知但被置了值"的这种形式。
- [token 路径的选项与环境变量](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/libbpf.h) —— open 选项及其环境变量退路所记录的行为。

## 当天的社区讨论

**覆盖情况。** 两个已授权归档的聊天工作区（三个白名单频道）通过批准的只读归档读取。它的 24 小时窗口里有 **0** 条消息，有界的 7 天窗口里同样是 **0** 条，因此今天归档没有贡献任何内容，这里如实报告为"空"，而不是"读不到"。两个没有归档的白名单聊天工作区（十个频道）今天仍是**不可访问**：它们的网页客户端返回的是登录页，而这台机器上没有会话——本次运行中已在可见浏览器里重新确认。可以完整读取的是两个公开来源：内核 BPF 邮件列表，其首页在当日窗口里列出 70 个活跃线程，其中 34 个今天有动静；以及一个公开的技术者论坛，那里最新的条目是两个项目发布和一篇有少量回复的简短技术说明。上面这个问题来自邮件列表的评审。

**生命周期长于它所描述的那个数据包的簿记。** 窗口里有两个线程是同一个错误在不同层的模样，而两件事都关于"解封装路径忘记清掉的状态"。较长的那个已经到第四版，起点是一个嵌套数据包会留下一条指向数据包数据起点之前的内层头记录，随后的 MPLS 压栈或分片步骤会把它当作有效的偏移去消费，从而越界；它在剩余的解封装路径上，用一次单独的标志清除换成一个把所有已经不再有意义的封装字段一并作废的通用 helper——对读这一页的人来说要紧的是，它改到了两处 BPF 站点：一处在解封装之后清掉封装元数据，另一处每当某个 helper 弹出头部字节时就把一条已失效的内层头记录去掉，因为一次没有配对标志的收缩并不能说明它去掉了哪一层。这个 helper 刻意保留内层头的偏移，因为一次通用接收聚合提示可能暴露出另一个仍然有效的嵌套隧道，其偏移还是对的。较短的那个线程是同一类问题落在一条路径上：Segment 6 的一个 BPF helper 里的封装动作去掉了外层头部，之后的投递路径会从每 CPU 控制块里读到一个过期偏移，报出一个 slab 越界；更早的一次修复覆盖了普通解封装，而这个补丁通过在程序返回后重置控制块来覆盖 BPF 动作。写给解封装程序的人的一般规则是：你改动的不只是那个数据包，你留下的那些偏移，会被假定它们来自你刚删掉的那层头部的代码读到。参考：[该系列](https://lore.kernel.org/bpf/cover.1797722463.git.kyuwoncho18@gmail.com/)、[单路径修复](https://lore.kernel.org/bpf/179755031766.264047.2738421551197204319@proton.me/)。

**拆除延迟是一条设计约束，不是细节。** 上周开始的一个三补丁系列提出：从一台活着的设备上摘掉一个 traffic-control 或 netkit 程序，会在持有网络锁的情况下等待一次普通的 RCU 宽限期，并给出了技术者会在意的数字：在 8 vCPU 的客户机里，关闭一千个 link 大约需要 6.2 秒，而删除一千台各带一条这种 link 的隧道设备大约需要 6.6 秒。这正是代理在循环里拆除每容器过滤器时付出的那类成本，也是这个系列选择让等待变得更少、更短，而不是去调宽限期本身的原因。如果你曾经纳闷过容器关闭为何会以一种"内核莫名其妙很慢"的方式卡住，一次每设备、又持着全局锁的宽限期就值得被计时。参考：[该系列](https://lore.kernel.org/bpf/20261213215709.286145-1-valentin@devling.xyz/)。

**一次校验器的改动要拿什么来衡量。** 今天到了第二版的一个两补丁校验器改动，其测试说明可以作为"你要给校验器接受什么提改动"的范本。它修的 bug 是一次从被 spill 的标量内部的窄读：从 8 字节的 spill 里读 1、2 或 4 个字节，只有当读取从低端开始时才拿得到那个值，换个偏移校验器就答"未知"，而编译器确实会发出这种读取，例如把一个结构体交给循环回调时——于是一个完全普通的程序被拒了。附在这个改动上的数字才是有意思的部分：一个近二十五万个编译产物的语料，改动前后加载成功的集合完全相同，24 个程序需要的指令变少、29 个需要的状态变少，没有任何一个变多；此外还点名列出了一些改动前后同样失败的测试组，原因是某个模块在那台机器上加载不了。主动交代"没变也本来就失败"的那一组，正是让评审能区分真改进和运气好的 diff 的东西。参考：[该系列](https://lore.kernel.org/bpf/20261220081215.3950615-1-priya13swarn@gmail.com/)。

**一个必须会表达"缺席"的过滤上下文。** 一个两补丁的征求意见到了第三版，今天继续在 io_uring 列表上讨论（BPF 列表在抄送里）：它为发送类操作提供一个描述"这个请求给出的目标地址"的过滤上下文。真正值得读的是它划下的边界，因为这些边界在别处写同类上下文时同样适用。一个独立标志记录地址到底有没有被给出，于是过滤器能区分"省略了目标"和"显式给了一个未指定地址"；地址与端口只在两种互联网协议族下填充，且只在给出的长度覆盖其布局时填充；要求过滤器拒绝自己不认识的协议族而不是去猜；而这个上下文刻意不暴露目标 socket 的协议族、类型和协议。最后这条限制最该注意：一条只针对请求自身字段写的策略，不能假定它描述的就是最终承载这些字节的那个 socket。参考：[该补丁](https://lore.kernel.org/bpf/179776880693.62062.10783734090680623098@gmail.com/)。

**驱动簿记又来了，以及两个子系统都想要的查找接口。** 昨天出现过的那一类问题没有消失：一个三补丁修复在恢复（suspend/resume）之后重新装回 MAC 地址、过滤表和已挂载的 packet-filter 程序，因为设备复位会把这三样一起丢掉而驱动并不放回去；它的第四版之所以存在，是因为在恢复后保留了程序却留下那个队列数记录，会让一次队列数变更触发发送看门狗、阻塞后续挂载，或者除零。窗口里另一个更大的驱动系列加入多缓冲接收支持，并因此新增了两个用于收缩和归还缓冲区的通用 helper。另外，一个关于内核符号"按名字/按地址查找"接口的设计方案今天收到一条说明：它新增的 BPF helper 和 BPF 树里已有的一个提交冲突——这是一个小信号，说明两个子系统现在想要同一种查找，而这类事情通常的结局是变成一个共享的内核接口。参考：[恢复修复](https://lore.kernel.org/bpf/20261220130103.12506-1-yanhaishuang@cmss.chinamobile.com/)、[那次查找接口的讨论](https://lore.kernel.org/bpf/20261220-ertrugen-insgeheim-kopfsache-57a7f10df47a@brauner/)。

**一个仍然悬着的旧问题。** 技术者论坛上上周发出的那个技术问题——一个策略程序管住了六个钩子上的跨组信号发送，却发现信号投递路径绕开了全部六个——今天依然无人回复。它仍然是本页主题的反面：两者讲的都是一个看似已被强制执行、实际却取决于某条没人检查过的边界的决定，那里是绕过钩子的一条路径，这里是一份比内核更窄的授权。

**窗口里的其他内容。** 其余活跃线程各一句话：一次针对零拷贝接收所用包缓冲区池的内存布局重排，主体是缓存行的摆放；一个驱动修复，在重定向失败时释放缓冲区；一个关于另一款以太驱动资源与拆除平衡的系列，收到十条回复；仍在继续的那个安全子系统提议，让一个模块管理自身策略所需的 capability 不再由其他已加载模块裁决；一个关于设备驱动发送看门狗恢复的系列；以及一个八十三补丁的征求意见系列。这些都没有产生第二个值得单独写一篇的问题。
