# 为什么 AF-XDP 的发送校验和卸载请求在 copy 模式下最后还是由软件算出来的？

**简短回答：** 因为 copy 模式的发送路径为每个描述符造一个普通 skb，只填了校验和三元组——校验和起始位置、校验和偏移，以及 `CHECKSUM_PARTIAL`。它既没有设置这一帧的以太类型，也没有把网络头、传输头挪到真正的头部上。`validate_xmit_skb()` 里决定「设备能不能保留部分校验和」要问 skb 两个问题：这是什么协议，你的头从哪里开始。以太类型是 0、各头部偏移都没设置，两个答案都是「不知道」，于是协议栈把该帧可用的校验和特性全部剥掉，改用 `skb_checksum_help()` 在软件里算完。包本身仍然正确，只是卸载请求被忽略，本来想交给设备的 CPU 工作又回到了你的线程。

## copy 模式的元数据路径到底设了什么

AF_XDP 的发送描述符可以带元数据：帧前面预留 16 到 255 字节，由 `tx_metadata_len` 指定，布局是 `struct xsk_tx_metadata` 的固定 UAPI。其中一个标志位向设备请求 L4 校验和：

```c
#define XDP_TXMD_FLAGS_CHECKSUM          (1 << 1)
```

`request.csum_start` 是从 `desc->addr` 起算、校验和应该开始计算的位置，`request.csum_offset` 是结果写回的位置。

socket 以 copy 模式绑定后，`__xsk_sendmsg()` 走 `__xsk_generic_xmit()`，它给每个描述符构造一个真正的 skb，再用 `__dev_direct_xmit()` 发出去。`xsk_skb_metadata()` 负责把元数据翻译成 skb 字段，而翻译只有三条赋值：

```c
skb->csum_start = hr + csum_start;
skb->csum_offset = csum_offset;
skb->ip_summed = CHECKSUM_PARTIAL;
```

`hr` 是帧前预留的 headroom，于是 `csum_start` 变成 `skb->head` 里的绝对偏移。就这些。对照一下普通 socket 的发送路径走到这里时已经具备的东西：`skb->protocol` 是以太类型，`skb->network_header` 指向 L3 头，`skb->transport_header` 指向 L4 头，`skb->mac_header` 指向 L2 头。XSK 路径一个都没有：

- `skb->protocol` 一直是 0 —— `net/xdp/xsk.c` 从头到尾没写过它。
- `skb->mac_header` 还是分配时 `__finalize_skb_around()` 装进去的哨兵值 `~0U`。
- `skb->network_header` 被 `xsk_skb_init_misc()` 重置到 `skb->data`，这让*偏移*变成 0，但它指向的是帧的开头，而不是以太头（以及可能的 VLAN 头）之后的 IP 头。
- `skb->transport_header` 仍是 `~0U` 哨兵，而 `skb->csum_start` 其实已经精确指出了 L4 的位置。

`CHECKSUM_PARTIAL` 这个标志本身是一句「从 `csum_start` 开始帮我算」的承诺，它不含任何关于协议类型和头部边界的信息。这些得由发送栈从 XSK 路径留下的空字段里自己重建。

## 协议栈为什么退回去

`__dev_direct_xmit()` 调 `validate_xmit_skb_list()`，后者对每个 skb 调 `netif_skb_features()`。这一步把设备特性与驱动接受的特性取交集，然后跑 `harmonize_features()`：

```c
type = skb_network_protocol(skb, NULL);
...
if (skb->ip_summed != CHECKSUM_NONE &&
    !can_checksum_protocol(features, type)) {
	features &= ~(NETIF_F_CSUM_MASK | NETIF_F_GSO_MASK);
}
```

`skb_network_protocol()` 从 `skb->protocol` 出发。XSK 帧这里是 0，而 0 不是 VLAN 以太类型，`vlan_get_protocol_and_depth()` 原样返回。接着 `can_checksum_protocol()` 落到 `default:` 分支：只要不是 `ETH_P_IP`、`ETH_P_IPV6`、`ETH_P_FCOE`，且设备没有 `NETIF_F_HW_CSUM`，就返回 false。于是对只通告按协议区分校验和位的设备——`NETIF_F_IP_CSUM` 和 `NETIF_F_IPV6_CSUM`，`ice` 和大多数驱动通告的就是这两个——这一帧的校验和特性被全部清掉。

同一个函数稍后的部分校验和分支会把传输头挪到 `csum_start`，然后调用校验和卸载 helper。`features` 里已经没有校验和位了，这个 helper 就走到 `sw_checksum` 标签，调用 `skb_checksum_help()`，在整个帧上算完校验和并把 `ip_summed` 置为 `CHECKSUM_NONE`。帧带着正确的校验和离开，没有发生任何卸载。

`ice` 还有一道独立的否决，它的 `ndo_features_check` 在 `__netif_skb_features()` 里运行，对 `CHECKSUM_PARTIAL` 帧测量描述符能编码的头部长度：

```c
len = skb_network_offset(skb);
if (len > ICE_TXD_MACLEN_MAX || len & 0x1)
	goto out_rm_features;

len = skb_network_header_len(skb);
if (len > ICE_TXD_IPLEN_MAX || len & 0x1)
	goto out_rm_features;
```

`skb_network_header_len()` 是传输头偏移减网络头偏移。传输头还在 `~0U` 哨兵、网络头在帧开头，这个差值是一个巨大的无符号数，远超描述符里 7 位的 L3 长度字段。函数跳到 `out_rm_features`，自己又把校验和与 GSO 两组特性掩码都掩掉。所以在 `ice` 上这一帧被剥了两次：一次是协议无关的那道检查，一次是驱动自己的头部距离检查。

这条路径上没有任何一步会对 AF_XDP 应用报错。发送正常完成，唯一可观察的差别是 `skb_checksum_help()` 里的 CPU 时间，以及这一帧以 `CHECKSUM_NONE` 的语义到达对端。

## L2 头也没有被锚定

同一个通用路径还是唯一不重置 MAC 头的发送入口。`__dev_queue_xmit()` 一上来就 `skb_reset_mac_header(skb)`，`__dev_direct_xmit()` 没有，于是 XSK 帧上 `skb_mac_header()` 返回 `skb->head + 0xFFFF`，比帧尾还远 64 KiB。通过 `skb_mac_header()` 读以太头的驱动读到的就是无关内存。`ice` 在普通发送路径上恰好这么做，用来识别 LLDP：

```c
eth = (struct ethhdr *)skb_mac_header(skb);
...
eth->h_proto == htons(ETH_P_LLDP)
```

在 KFENCE 内核上，这会被报成对恰好落在那个偏移上的对象的 use-after-free 读。AF_PACKET 的发送路径早先因为同样的原因拿到过自己的 reset，XSK 路径一直没有。

## 能真正卸载的帧长什么样

修法的形状由上面两处失败决定。先在共享的发送入口把 MAC 头锚定一次，和 qdisc 路径完全一样：

```c
int __dev_direct_xmit(struct sk_buff *skb, u16 queue_id)
{
	...
	skb_reset_mac_header(skb);
	skb = validate_xmit_skb_list(skb, dev, &again);
```

然后在 XSK 路径里，从帧本身重建元数据给不出的那部分信息。L4 位置本来就是已知的——`request.csum_start` 就是从帧开头算起的 L4 头偏移——所以只需要找到 L2 长度，办法是解析以太头，以及存在时的 VLAN 标签栈。用 `skb_header_pointer()` 读，可以保证数据在 frags 里而不在 skb 线性区时也成立，而这正是通用路径「零拷贝形状」构建方式的常态：

```c
eth = skb_header_pointer(skb, 0, sizeof(*eth), &eth_buf);
proto = eth->h_proto;
if (eth_type_vlan(proto))
	proto = __vlan_get_protocol(skb, proto, &nhoff);
...
skb->protocol = eth->h_proto;
skb_set_network_header(skb, nhoff);
skb_set_transport_header(skb, skb_checksum_start_offset(skb));
```

有两个细节值得注意。`skb->protocol` 设成*外层*以太类型，这是协议栈对带内 VLAN 标签的一贯约定，于是 `skb_vlan_tagged()` 和多标签特性掩码仍能看到标签，而 `can_checksum_protocol()` 和驱动通过 `vlan_get_protocol()` 拿到 L3 类型。另一个是传输头直接由校验和起点设定，而不是从 IP 头长度推出来，因为这个偏移是应用选的，不是内核算的。

## 自己怎么验证

1. **数回退次数，别靠推断。** 在 `skb_checksum_help` 上挂个 kprobe，然后跑 copy 模式发送循环。帧带着 `XDP_TXMD_FLAGS_CHECKSUM` 时计数器稳定增长，说明卸载请求被转换掉了、没被采纳。去掉校验和标志再跑同一循环对照，干净的一轮计数器应当不动。

2. **看线上的帧，不要只看 API 返回值。** 抓包让解析器去校验校验和。校验和正确只能证明*有人*算了它；配合第 1 步才能说明是谁算的。在支持零拷贝的驱动上，用 `XDP_ZEROCOPY` 绑定再抓一次同样的流量做对比——那时描述符直接进驱动，`xsk_tx_metadata_request()` 会把 `csum_start` 和 `csum_offset` 交给设备的 `tmo_request_checksum` 回调。

3. **看协商出来的特性。** `ethtool -k <dev>` 能看出设备通告的是 `tx-checksum-ip-generic`（即 `NETIF_F_HW_CSUM` 位）还是只有按协议区分的位。只有后者时完全依赖 `skb->protocol` 正确，所以这类设备会立刻暴露这个 bug。

4. **区分「故意的软件路径」。** 注册 UMEM 时给 `XDP_UMEM_TX_SW_CSUM` 是主动要求 CPU 算校验和，而且只对 copy 模式 socket 生效：把这样的 pool 绑到带 `IFF_TX_SKB_NO_LINEAR` 的设备上会以 `-EOPNOTSUPP` 失败。设了这个标志，软件校验和就是契约而不是回退。另外内核在注册时就校验 `tx_metadata_len`——必须是 8 的倍数、不小于 16 且小于 256——不合法的长度让 UMEM 注册失败，而不是发送失败。

5. **怀疑 L2 读越界时盯哨兵值。** `DEBUG_NET` 内核会在 `skb_mac_header()` 里对没设置过头的 skb 报警；KFENCE 或 KASAN 内核会把驱动读 `eth->h_proto` 报成发送路径上的越界读或 use-after-free 读，栈里能看到 `__xsk_generic_xmit()`。

## 答案到哪里为止

- **这是 copy 模式路径。** 零拷贝绑定时负载根本不会被做成 skb；驱动直接拿描述符，通过 `xsk_tx_metadata_request()` 评估元数据。卸载到底发不发生是每个驱动自己的事，没有 `tmo_request_checksum` 回调的驱动等于免费忽略这个请求。
- **重建只覆盖它能解析的东西。** 上面的修法解析以太头、跟随 VLAN 标签、接受 IPv4 和 IPv6 作为 L3。非以太设备上的帧、非 IP 以太类型、或 `csum_start` 没给 L3 头留出空间的帧，会被有意地原样留下——以太类型仍是 0，由 `validate_xmit_skb()` 像以前一样在硬件和软件之间做决定。这些情况下软件回退仍是结果，而且仍然正确。
- **从来不是正确性问题，只是成本问题。** 这条路径的每个版本都产出合法校验和；变化的是哪个 CPU 来算。在一条本来就被每次 `sendto` 32 个描述符的拷贝限制住的发送路径上，再给每个包加一次整帧校验和，移动的是墙而不是天花板。
- **头部锚定是核心改动，而且有下线计划。** 在 `__dev_direct_xmit()` 里重置 MAC 头恢复了「`ndo_start_xmit()` 看到的头一定是锚定的」这一保证；列表上讨论的长期方向是让驱动不再依赖这个保证、然后把它删掉，也就是说驱动侧的读无论如何都得修。

## 参考资料

- [AF_XDP TX 元数据文档](https://docs.kernel.org/networking/xsk-tx-metadata.html) — 元数据布局、三个标志位，以及 `XDP_UMEM_TX_SW_CSUM` 的语义。
- [补丁：在直接发送路径里重置 MAC 头](https://lore.kernel.org/bpf/20261129111056.11124-2-kerneljasonxing@gmail.com/) — 那两行锚定，以及 qdisc 路径为什么早就有它。
- [补丁：为发送校验和卸载填写头部偏移](https://lore.kernel.org/bpf/20261129111056.11124-3-kerneljasonxing@gmail.com/) — VLAN 遍历、以太类型与头部赋值，以及有意不动的那三种情况。
- [系列 cover letter](https://lore.kernel.org/bpf/20261129111056.11124-1-kerneljasonxing@gmail.com/) — 把 harmonize 和驱动特性检查的失败写成触发条件。
- [Bug 报告：AF_XDP 帧带着 MAC 头哨兵到达驱动](https://lore.kernel.org/bpf/20260817153957.3177627-1-poros@redhat.com/) — KFENCE 报告、实测帧计数，以及命中它的那次驱动读。
- [关于锚定网络头的评审回复](https://lore.kernel.org/bpf/arKm5gCaERk6MaGA@boxer/) — 为什么 L2 锚定属于核心路径、网络头是另一个问题。
- [内核 net/xdp/xsk.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/xdp/xsk.c) — `xsk_skb_metadata`、`xsk_skb_sw_csum`、`xsk_skb_init_misc`、`xsk_build_skb` 和 `__xsk_generic_xmit`。
- [内核 net/core/dev.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/dev.c) — `__dev_direct_xmit`、`validate_xmit_skb`、`__netif_skb_features`、`harmonize_features` 和 `skb_csum_hwoffload_help`。
- [内核 include/linux/netdevice.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/netdevice.h) — `can_checksum_protocol` 及其 default 分支。
- [内核 net/core/skbuff.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/skbuff.c) — `__finalize_skb_around` 及其写入的头部哨兵。
- [内核 drivers/net/ethernet/intel/ice/ice_main.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/drivers/net/ethernet/intel/ice/ice_main.c) — `ice_features_check` 和它强制的 L2 长度上限。
- [UAPI include/uapi/linux/if_xdp.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/if_xdp.h) — `struct xsk_tx_metadata`、各标志位和 UMEM 标志。

## 今天的社区讨论

本次运行的覆盖情况：两个启用了归档的 Slack 工作区、共三个白名单频道，通过只读归档读取，24 小时窗口和 7 天窗口里都没有任何消息，所以那边是安静，而不是没读到。两个白名单 Discord 工作区共十个频道读不到——网页客户端停在登录页——因此它们的活跃度是覆盖缺口，而不是沉默。公开的 r/eBPF 列表用可见浏览器读过，最新的帖子都是好几天前的，所以窗口内没有讨论。下面窗口内的材料来自公开的 bpf 邮件列表归档，那边很忙：当天新开了 12 个线程，归档列表页覆盖的三天里共 51 个。

**一个没有头部就到达驱动的 AF_XDP 帧。** 锚定线程就是上面问题的来源。copy 模式发送从描述符元数据里设好校验和三元组就结束了，于是帧带着以太类型 0、头部偏移全空抵达 `validate_xmit_skb()`，又带着 MAC 头哨兵抵达驱动。随后两套彼此独立的机制把卸载请求撤了回来：协议无关的特性调和无法把校验和类型匹配到协议 0，驱动自己的特性检查也无法从一个从未设置过的传输头算出 L3 长度。值得记住的诊断是：部分校验和是关于*哪里*的承诺，从来不是关于*什么*的承诺——任何产出 `CHECKSUM_PARTIAL` 的代码都欠协议栈一个以太类型和真实的头部指针，而读 L2 头的驱动欠核心一个已锚定的 MAC 头。仍未确定的是长期形态：核心永久保留这个锚定，还是把责任移交给驱动。

**一个活得比监听 socket 更久的 request socket。** 第二个线程是 SYN cookie 路径上的 use-after-free。把 TCP request socket 赋给 skb 时，监听者被存进 `req->rsk_listener` 但不带引用，skb 挂的析构函数也不会钉住它，于是这个指针只在 ingress 的 RCU 临界区内有效。netfilter 排队恰好打破了这个假设：skb 在临界区之外等用户态裁决，而排队层的「预取 socket」检查覆盖不到 request socket，因为这种 socket 不是完整 socket。如果监听者在此期间关闭、宽限期过去，重注入路径就会把已释放的内存交回 TCP 接收路径。提议的修法是在排队钩子上拒绝这种帧、让它被丢弃；线程还解释了为什么看起来更顺手的替代方案——orphan 掉 skb——更糟：它丢掉了已校验的 request socket，重注入时 cookie 校验失败，对端收到一个本不该有的 RST。可迁移的规则是：把不带引用的指针存进 skb 的捷径，其寿命只有 skb 停留在同一个 RCU 临界区里那么长。

**一个让扩展返回任意指针的校验器。** 第三个系列补上 modify-return 程序的一个缺口。校验器本来就允许把这类程序挂到返回指针的函数上，并且允许程序返回任意值；调用者随后会解引用它。错误注入列表上某个成功时返回新建对象的函数就是动机。系列把返回指针的目标的返回值范围限制为 0 和负 errno 区间，要求 64 位返回必须有 JIT（解释器会截断），并让标签生成器也标记返回错误指针的函数——某次 arm64 构建里多标了 1380 个函数。可推广的结论是：返回值范围的语义只相对于调用者对这个值做什么才有意义，从返回整数的目标那里照搬过来的范围检查，搬到指针上并不成立。

**挂在 softirq 回调上的可睡眠程序。** 窗口内合入的一个补丁拒绝没有成员检查的 struct_ops 类型上的可睡眠程序。这些类型里有几个会在 softirq、自旋锁下或 RCU 读锁下调成员，而可睡眠程序走的是可睡眠蹦床，于是第一次睡眠时 lockdep 就报无效等待上下文。内核最终确立的规则是：能否以可睡眠方式加载是挂载点的属性，不是程序的属性——一个无法说明自己哪些成员允许睡眠的类型，必须直接拒绝可睡眠程序，而不是相信作者不会睡。

**XDP 建立失败路径上的两处泄漏。** 一个驱动补丁修 XDP ring 分配的错误路径。每 ring 的统计分配失败时，ring 还没发布到接口的 ring 数组里，而用来释放它的 helper 只释放 ring 拥有的资源、不释放 ring 本身，于是那块分配泄漏。如果更早某个 ring 的描述符分配失败，展开循环会因为它描述符指针仍为空而跳过它，泄漏的反而是它的统计分配。修法是直接释放未发布的 ring，并且不论初始化走到哪一步都展开每个已发布的 ring。这个模式很常见：以「是否初始化完成」而不是「是否已发布」为键的展开循环，会静默跳过部分初始化的情形，而那恰恰是错误路径存在的理由。

**一个描述了错误 IP 头的 GSO 标志。** 第四个系列修的是标志归属而不是崩溃。GRO 会标记 IPv4 ID 不变的 TCP 流，而自某次改动之后该标志描述的是最外层头。任何添加或移除封装头的路径都得搬动这个标志，但没有一处搬，于是被 GRO 合并、随后又穿越隧道边界的流会按错误头的 fixed-ID 状态分段。可观察的后果是 IPv4 ID 重复或该不变却变了，不是内存损坏；系列给内层标志配了一个外层标志，并在每次头部转换时清除或复制它，而当下的权宜手段是在把流量转发进这种隧道的宿主机上关掉入口设备的 GRO。可推广的诊断是：当一个逐包标志按位置指向某个头时，任何在它前面插入头的代码都共同拥有这个标志，而在那次转换上无人负责的标志，恰恰会在穿越它的流上出错。

**窗口之外，从业者在问什么。** 可读的公开材料里最具体的从业者问题是 r/eBPF 上那条：一个 copy 模式的 AF_XDP 发送 socket 在 24k 小包每秒左右封顶、与提交速率无关，以及他想知道「每队列一个 socket 配共享 UMEM」是否有用，还是 copy 模式发送相比 raw socket 根本就是错的工具。这和上面的机制是同一件事的另一面：copy 模式发送是为每个描述符造 skb 再拷贝，再加上这里一整套没人要的软件校验和，所以有用的比较是描述符成本对包成本，而不只是卸载能力。这也是为什么头部元数据这件事的意义超出「线上正确性」：它决定了那条路径上昂贵的那一半是否继续留在 CPU 上。