# 为什么在一个已进 sockmap 的套接字上安装 TLS ULP 会让 close 永远自旋，这场竞态又该由谁赢？

**简短回答：** 因为这对组合的两道保护守的是不同时刻。把套接字加入
sockmap 会拒绝已带 ULP 的套接字，配置 TLS *密钥* 会拒绝已带 psock 的
套接字——但两者之间那一步轻量操作没有任何保护：在密钥设置之前，先
加载 TLS ULP 本身。走这一步的内核路径持有 socket 锁，而 BPF 程序把
套接字加入 sockmap 时根本不取这把锁，于是两个检查可以在一场真实竞态
的两侧各自通过。等套接字随后离开 map，psock 的拆除路径只恢复它记得的
回调——那是 ULP 出现之前的回调——这个错配可以让拆除路径永远绕着同一条
close 路径打转。拟议的修复没有在 TLS 一侧再加检查，而是把边界挪进
ULP 安装本身：在回调锁下、在 ULP 自己的初始化运行之前设置 ULP 指针，
发现已有 psock 就拒绝。

## 完整机制

### 1. 两道保护，以及中间的缺口

一个 TCP 套接字可以承载两个相互独立的层：用
`setsockopt(TCP_ULP, "tls")` 挂上的 ULP（上层协议，例如 TLS），以及
套接字进入 sockmap 或 sockhash 时内核挂上的 psock
（`struct sk_psock`）。两者按设计互斥，且各有一道守卫：

- `net/core/skmsg.c` 里的 `sk_psock_init()` 在回调锁下运行，发现
  已安装 ULP 就直接拒绝该套接字：

```c
	write_lock_bh(&sk->sk_callback_lock);

	if (sk_is_inet(sk) && inet_csk_has_ulp(sk)) {
		psock = ERR_PTR(-EINVAL);
		goto out;
	}
```

- `net/tls/tls_main.c` 里的 TLS 密钥配置路径
  `do_tls_setsockopt_conf()` 拒绝已带 psock 的套接字：

```c
	/* TLS and sockmap are mutually exclusive. A socket already in a
	 * sockmap (i.e. with a psock attached) cannot be upgraded to TLS.
	 * sockmap rejects TLS sockets already (see sk_psock_init()).
	 */
	rcu_read_lock();
	if (sk_psock(sk)) {
		rcu_read_unlock();
		return -EINVAL;
	}
	rcu_read_unlock();
```

缺口正是两者之间那一步：安装 ULP。`setsockopt(TCP_ULP)` 取 socket 锁并
调用 `tcp_set_ulp()`；成功时 `__tcp_set_ulp()` 要等 ULP 自己的
`init()` 跑完才发布 ULP 指针：

```c
	err = ulp_ops->init(sk);
	if (err)
		goto out_err;

	icsk->icsk_ulp_ops = ulp_ops;
```

TLS 的 `init()` 会换掉 `sk->sk_prot`，随后在配置阶段把
`tls_write_space()` 顶替套接字自己的写空间回调——而 psock 记住的
`saved_write_space` 与 `sk_proto` 来自它挂接的那一刻。放在 ULP 路径里
的检查必须决定自己运行在这些步骤*之间*的哪个位置；放在 TLS 一侧的
检查则要面对一个根本不取 socket 锁的 sockmap 写方。

### 2. 为什么 sockmap 一侧能赢下竞态

修复此问题的线程，以及更早把两道保护拆开的那个提交，都把不对称性写
得很直白：BPF 程序把套接字加入 sockmap 不取 socket 锁。2022 年那个
把 ULP 检查挪进 `sk_psock_init()` 的原始提交解释了它所修复的顺序
要求：如果允许 psock 在 ULP 已存在时挂接，psock 的销毁路径会用 ULP
自己的协议当作“原始”协议去调用 ULP 更新助手，“最可能导致 ULP
循环调用自己的回调”。2026 年对剩余缺口的修复保持同一形状，补上缺失
的方向：在 `init()` 运行*之前*、在 `sk->sk_callback_lock` 之下发布
`icsk_ulp_ops`，且仅在没有 psock 时；`sk_psock_init()` 在同一把锁下
检查 ULP，于是两侧在同一把锁上串行化，而不是各自相信各自的检查。

锁的选择并非偶然。回调锁是两侧发布各自标记时都已经持有的唯一一把锁：
psock 在它之下挂接，ULP 指针如今也必须在它之下发布，于是后到的一方
看到先到一方的标记并返回错误（ULP 一侧 `-EBUSY`，psock 一侧
`-EINVAL`）。

### 3. 拆除路径究竟丢了什么

挂死发生在 `net/core/sock_map.c` 的 `sock_map_close()`：

```c
retry:
	lock_sock(sk);
	rcu_read_lock();
	psock = sk_psock_get(sk);
	if (likely(psock)) {
		saved_close = psock->saved_close;
		sock_map_remove_links(sk, psock);
		rcu_read_unlock();
		sk_psock_stop(psock);
		release_sock(sk);
		cancel_delayed_work_sync(&psock->work);
		sk_psock_put(sk, psock);
		...
	} else {
		saved_close = READ_ONCE(sk->sk_prot)->close;
		...
	}

	saved_close(sk, timeout);
```

psock 恢复的是它保存的东西。对 psock 带有 verdict 或 parser 程序的
TCP 套接字，`net/ipv4/tcp_bpf.c` 的 `tcp_bpf_update_proto()` 是恢复
路径，而它分支判断的正是被竞态破坏的那份状态：

```c
	if (restore) {
		if (inet_csk_has_ulp(sk)) {
			WRITE_ONCE(sk->sk_prot->unhash, psock->saved_unhash);
			tcp_update_ulp(sk, psock->sk_proto, psock->saved_write_space);
		} else {
			WRITE_ONCE(sk->sk_write_space, psock->saved_write_space);
			sock_replace_proto(sk, psock->sk_proto);
		}
		return 0;
	}
```

这个感知 ULP 的分支之所以存在，正是为了让恢复与*先*于 psock 存在的
ULP 合作：它把写空间回调经 `tcp_update_ulp()` 路由，而不是直接写
套接字字段。一个在 psock *之后*到达的 ULP 从未走过这种合作：修复的
封面信描述了残留——写空间回调没有被恢复；当 map 带 `sk_skb` 程序
时协议指针也没有。close 路径随后沿着一个指回 sockmap 拆除而不是走出
它的 `close` 指针行走，worker 于是自旋。

当前树里带着这个 ULP 合作分支，是因为这对组合*曾经被支持*：TLS 覆盖
sockmap 一度可用，后来以“潜在 bug……肯定可被利用”且找不到实际用户为由
被拒绝，而修复现在删除的正是 TLS 一侧的死代码（`tls_update()`、
`tcp_update_ulp()` 与 TLS 里的 psock 检查）。“为什么拆除路径这么缠”
的答案就是这段历史：每层都还带着另一层可以以任一顺序到达的那个年代的
兼容代码，而修复的清理删掉的正是已不可能的那个方向。

## 验证与调试路径

1. **复现的是顺序，不是症状。** 修复系列用一个自测覆盖它：把套接字
   放进 sockmap，再对其 `setsockopt(TCP_ULP, "tls")`，预期失败。修复
   落地之前，这个 setsockopt 在原版内核上会成功——对 bug 的复现就是
   这次*成功*的 ULP 安装，随后把套接字移出 map 并关闭它。
2. **区分三个错误。** `setsockopt(TCP_ULP)` 返回 `-EBUSY`，是修复后的
   内核在 psock 套接字上拒绝 ULP；同一套接字的密钥配置步骤返回
   `-EINVAL`，是更早的仅密钥守卫。如果你在自认为已入 map 的套接字上
   只看到密钥错误、没有 ULP 错误，你在跑的是未修复的内核。
3. **挂死在哪就读哪。** 同一套接字上 sockmap 加 TLS ULP 后 close 不
   返回，应连同 worker 的内核栈一起上报：循环在 sockmap 的 close
   路径里，不在 TLS 或应用程序里。
4. **不要从任意包路径收纳套接字。** 让竞态成真的那个内核侧写方，是
   一个不取 socket 锁就把套接字加入 sockmap 的 BPF 程序。从控制面
   代码或文档化的 `BPF_PROG_TYPE_SOCK_OPS` 路径收纳，把顺序决策留在
   一处；TC 路径插入的问题另有本站早前记录的独立风险。

## 局限

- 本文描述的修复是写作时仍在评审中的补丁系列，不是已合入的行为：
  今天的原版内核上，ULP 安装会成功，挂死是真实的。系列里的自测断言
  的是拒绝，所以修复后的内核会让 setsockopt 失败。
- 修复的清理会删除 TLS 一侧的合作助手，因为唯一需要它们的顺序
 （先 ULP、后 psock、再恢复）将变得不可能。介于 2026 年拒绝提交与
  本修复之间的内核仍带着旧合作代码的两半，这正是读中间版本源码会
  误以为该组合被部分支持的原因。
- 竞态窗口本身很窄：它要求一次 sockmap 收纳与同一套接字上的一次
  ULP 安装，在锁持方式不同的上下文间交错。它不构成“sockmap 操作与
  所有套接字选项都竞态”的一般性结论。
- 来源匿名是刻意的：机制来自公开邮件列表线程与公开内核历史；本页
  引用的是代码，不是参与者。

## References

- [BPF 邮件列表：拒绝带 psock 套接字上的 ULP 的讨论线程](https://lore.kernel.org/bpf/20261204061110.1929596-1-rhkrqnwk98@gmail.com/T/) — v2 修复系列：psock 拆除残留、EBUSY 拒绝、在回调锁下先于 init 发布 ULP 指针，以及 TLS 一侧死代码的删除。
- [内核源码：psock 挂接守卫](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/skmsg.c) — `sk_psock_init()` 在 `sk_callback_lock` 下拒绝带 ULP 的套接字，以及 psock 携带的保存回调。
- [内核源码：ULP 安装路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp_ulp.c) — 要求 socket 锁的 `tcp_set_ulp()`，以及 `__tcp_set_ulp()` 在 ULP `init()` 之后发布 `icsk_ulp_ops`。
- [内核源码：TLS 密钥守卫](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/tls/tls_main.c) — `do_tls_setsockopt_conf()` 拒绝 psock 套接字，以及配置路径上的写空间回调替换。
- [内核源码：sockmap close 循环](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock_map.c) — 带 retry 循环与 saved-close 恢复的 `sock_map_close()`。
- [内核源码：TCP psock 恢复路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp_bpf.c) — 按 `inet_csk_has_ulp()` 分支、把写空间恢复经 `tcp_update_ulp()` 路由的 `tcp_bpf_update_proto()`。
- [内核源码：setsockopt 入口](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/ipv4/tcp.c) — socket 锁之下的 `TCP_ULP` 选项处理。
- [拒绝 TLS 与 sockmap 组合的提交](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=460e6486617c) — 为什么让密钥配置拒绝 psock：该组合的可利用性，以及与不持 socket 锁的 sockmap 之间的竞态。
- [重做 psock 与 ULP 保护的提交](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=e34a07c0ae39) — 更早的顺序修复：为什么 psock 必须在 `sk_psock_init()` 失败，而不是到协议更新时才失败。
- [sockmap 地图文档](https://docs.kernel.org/bpf/map_sockmap.html) — 内核文档中关于 sockmap 插入与程序挂接的说明。

## Community discussion today

本次运行的覆盖情况：两个归档授权的 Slack 工作区（共三个允许清单频道）
通过批准的只读归档读取；24 小时与 7 天窗口均为零消息，所以这部分窗口
是真空而非未读。两个允许清单中的 Discord 工作区（十个频道）本次仍无法
访问，因为可见网页客户端没有活动会话——这是覆盖缺口，不是安静。公开的
r/eBPF 页面被平台网络安全墙拦截、无法读取：同样按覆盖缺口如实记录，
而不是当作无内容。bpf 邮件列表归档作为普通公开网页读取，是今天的
问题与下面每个主题的来源；其当日窗口约有二十几个线程根，多数是评审中
的补丁系列。

**今日问题（本文锚点）。** 上面的 sockmap 对 ULP 系列是当天最活跃的
新修复，它闭合了社区已经两次到访的一个环：2022 年首次为两道保护定序
的提交，以及 2026 年彻底放弃该组合的提交。线程新增的是第三条腿——
缺失方向上的检查，放在让两侧在同一把锁上串行化的位置——外加一段
清理，删掉旧顺序所需要的 TLS 一侧合作助手。对在 sockmap 附近使用
kTLS 的人，实际的读法是：今天的内核上互斥的是“密钥对 psock”，不是
“ULP 对 psock”，而系列里的自测就是在信任一个内核跑这对组合之前该
做的那个探针。

**塞不进指令的 CO-RE 枚举值。** 一个 libbpf 系列处理重定位枚举值的
目标值放不进编译器如今发出的 32 位立即数的情形：clang 学会了用一条
move 指令（有符号枚举者符号扩展、无符号者零扩展）加载 32 位重定位
枚举值，而 libbpf 一直在不检查目标值是否放得下的情况下，用低 32 位
直接补立即数。超范围的目标值被静默截断——程序能跑，值是错的。修复
对指令投毒，与今天处理缺失枚举者完全一致，于是只有在指令可达时程序
才被拒绝。对 CO-RE 用户，这是一个月内第二条枚举值边界，早前那页的
建议仍然适用：把枚举重定位留在小值上，并把任何 31 位以上取值的枚举
重定位当作要在实际加载器版本上核对的事。

**一个 vhost worker 在一个坏包上自旋。** 一个 vhost-net 修复针对批量
发送路径：构造 XDP 缓冲失败且错误是重试救不了的时候——点名场景是
校验和偏移越过报文导致 `-EINVAL`——worker 把描述符放回队列并立即
重试同一个包，永远如此，吃满一个 CPU 并停住队列。修复让 `-EINVAL` 与
`-EFAULT` 时丢包，与非批量路径一致，只在什么都没拷贝的 `-ENOMEM` 时
保留重试。对在启用 XDP 的后端后面跑 virtio 负载的人，通用诊断是：
vhost worker 100% CPU 且无进展，先按数据面错误循环读，再按调度问题
读。

**tail call 上下文边界，这次带补丁。** 那份“经程序数组可达的程序能读
出其调用方校验缓冲区之外”的报告——本站昨天作为无补丁报告收录——今天
带着两补丁修复回归：给 raw tracepoint 的 test-run 程序该类型允许的
最大上下文，并为填充后的上下文加自测。维护者侧边界不变（缺口只在
补丁出现后才移动），修复方向——上下文按类型而非按调用方定尺寸——
正是报告所提议的。

**逐文件 SCM_RIGHTS 裁决继续推进。** 昨天的锚点线程又动了：下游需求
被带着具体动机重述（一些服务必须接受部分描述符、却绝不能持有某些
文件类型，点名 FUSE 文件），设计讨论收敛到为被丢弃的描述符用逐槽
哨兵值以保持顺序，外加一个非失败标志，让接收方区分“部分被丢弃”与
错误。系列作者要求具体的用法例子来支撑特性、避免评审反复；回答勾画
了在 socket 与 pidfd xattr 上做请求过滤这第二个安全之外的用途。本站
昨天记录的缺口——今天没有任何钩子在发送时刻逐文件裁决——没有变化，
纯 BPF 的后继系列仍是承诺而非已贴出。

**map 冻结顺序，作为屏障问题重访。** 一个单补丁的只读 map 修复给
冻结标志检查的两侧都加栅栏：更新方在递增写计数与读取冻结标志之间
需要全屏障，校验器侧读者在重读之前也需要一个。未加栅栏的窗口让一次
竞态写在冻结之后落下——重新引入老提交关闭的常量标量 TOCTOU。对推理
只读 map 保证的人，教训可推广：“冻结”是一个双方协议，每一方的顺序
义务都要写下来，而不是从另一侧的锁里推导。
