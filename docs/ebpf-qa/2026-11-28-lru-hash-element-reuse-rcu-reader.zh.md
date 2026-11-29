# 为什么 BPF LRU 哈希能在 RCU 读路径还在比较键的时候就覆写它，而这又不构成 use-after-free？

**简短回答：** 因为哈希表的元素是一块由 map 在整个生命周期里持有的内存，而不是带引用计数的对象。一次回收了受害元素的更新会先把它从桶里摘下，然后把新键拷进同一块内存，全程不等读者离开 RCU 临界区。仍然握着那个指针的读者继续走一块合法分配的内存；它可能读到一个正在被改写的键，而后果只有比较结果会变、以及这次遍历可能需要重来。这就是「这次复用要不要等一个 grace period」的答案是「不用」，而并发检测工具仍然把它报成 data race 的原因。

## 更新路径到底做了什么

对 `BPF_MAP_TYPE_LRU_HASH` 来说，元素内存是一个池子，不是每个键一次分配。`prealloc_init` 在建 map 时一次性分配 `max_entries` 个元素所在的连续区域，把节点交给 LRU；`htab_free_elems` 在 map 销毁时释放那一块区域。LRU map 也无法关掉预分配：用 `BPF_F_NO_PREALLOC` 创建会以 `-ENOTSUPP` 被拒，因为 LRU 列表需要每个条目都有一个能在列表之间搬动的节点。所以 LRU 哈希里每个键背后的那段内存，从建 map 到销毁 map 一直存在。

对 LRU map 的一次更新，先从空闲池里取一个节点，而且必须在拿桶锁**之前**取：

```c
l_new = prealloc_lru_pop(htab, key, hash);
if (!l_new)
	return -ENOMEM;
copy_map_value(&htab->map, htab_elem_value(&l_new->elem, map->key_size), value);

ret = htab_lock_bucket(b, &flags);
...
hlist_nulls_add_head_rcu(&l_new->elem.hash_node, head);
```

调用上方那段注释给了理由：取空闲节点可能触发淘汰、淘汰需要受害元素的桶锁，而本文件里的加锁顺序是 LRU 锁在先、桶锁在后。于是分配在桶锁之外，插入在桶锁之内。

复用就发生在 `prealloc_lru_pop` 里：

```c
struct bpf_lru_node *node = bpf_lru_pop_free(&htab->lru, hash);
...
l = container_of(node, struct htab_elem_lru, lru_node);
memcpy(l->elem.key, key, htab->map.key_size);
```

池子耗尽时，`bpf_lru_pop_free` 会收缩 inactive 列表，对近期使用位未置位的节点调用 map 的删除钩子 `htab_lru_map_delete_node`。这个钩子拿受害元素的桶锁、遍历该桶，命中就调用 `hlist_nulls_del_rcu(&l->hash_node)`。随后节点进入空闲列表，又立刻作为调用者的 `l` 被取出来，上面那次键拷贝就跑起来了。

`hlist_nulls_del_rcu` 只做摘链，别的什么都不做：

```c
static inline void hlist_nulls_del_rcu(struct hlist_nulls_node *n)
{
	__hlist_nulls_del(n);
	WRITE_ONCE(n->pprev, LIST_POISON2);
}
```

`__hlist_nulls_del` 通过写前驱的前向指针把节点摘出去，并刻意保留节点自己的 `next`——头文件注释说，正因为可能还有人在走，前向指针不能被 poison。所以删除结束时，受害元素已不在链上，它的内存即将被改写，而没有任何读者被告知。

## 读者握着什么，又需要什么

查找路径对同一个桶做无锁 RCU 遍历。被查的键是一份稳定副本——syscall 查找用 `__bpf_copy_key` 从用户内存拷出来，辅助函数查找的键在寄存器或程序栈上——所以比较里只有一侧会动。

对 LRU map，比较是整键的 `memcmp`，不是单字比较：

```c
hlist_nulls_for_each_entry_rcu(l, n, head, hash_node)
	if (htab_elem_hash(l) == hash &&
	    !memcmp(&l->key, key, key_size))
		break;
```

`htab->has_hash` 对每个 LRU map 为真，对任何键宽超过一个字的 map 也为真；只有非 LRU、键不超过八字节的 map 才走单字 `READ_ONCE` 比较。这正是被报告的那次竞争为什么是宽键 LRU map 上的 `bcmp`：读者在逐字节读元素的键，写者在逐字节写它。检测工具抓到的是八字节的读对 280 字节的写。

那次遍历里没有任何一次解引用取自元素负载的指针；它读的是元素的 hash、键字节和 `next`。三者都在元素里，而元素在池子里。

## 为什么比较被撕裂也能活下来

三条性质撑起这个论证。

**只要读者还可能握着它，内存就不会被释放。** 复用是原地改写字节，不是把页还回去。区域只在 `htab_map_free` 里释放，而进行中的查找通过文件描述符或程序持有 map 的引用，池子不可能在它脚下消失。没有 use-after-free 可找，这条竞争日志里也确实没有 KASAN 报告。

**一次命中，代价至多是读到正在被写的 value。** 落在拷贝中途的受害元素上的读者，比较的是正在变化的字节，两个方向都可能：`!=` 就走到下一个节点，`==` 就返回该元素的 value。这个匹配甚至可能是伪的——撕裂的键读可以拼出与一个从未存在过的键相等——但每个分支返回的都是该元素 value 区域的字节，且 map 仍然存活。调用者可能拿到的是与同一次更新赛跑的一份 value 副本，这正是「跨 CPU 共享的 value 要用 `bpf_spin_lock` 或原子操作」的文档理由。它拿不到的是对已释放内存的解引用。

**走岔的遍历会被发现并重启。** 桶链是 `hlist_nulls` 列表，末端是一个编码了桶下标的标记，而不是空指针。如果被回收的节点已被重新链进另一个桶，它的 `next` 现在指向那个桶，读者就跟着过去；走到错的链尾时读到标记，其值不是它在找的下标，无锁包装层就从头再来：

```c
again:
	n = __lookup_elem_raw(head, hash, key, key_size, elem_has_hash);
	if (!is_a_nulls(n))
		return hlist_nulls_entry(n, struct htab_elem, hash_node);
	if (unlikely(get_nulls_value(n) != (hash & (n_buckets - 1))))
		goto again;
	return NULL;
```

这正是 RCU 文档为无锁哈希表描述的那套协议：标记让「被删除并搬走」的对象无需读者侧内存屏障就能被发现。重启的代价是多扫一遍短链。

剩下的放宽，是每条遍历可变链的 RCU 路径都有的那一条：遍历途中变化的桶，可能被读成一种整体上从未存在过的状态，所以与插入赛跑的查找可能漏掉新键，与淘汰赛跑的查找可能返回被淘汰键的旧值或新值。没有读者会看到它没比较过的键，也没有读者会看到已释放的内存。

## 为什么这条竞争并非 LRU 独有

同样的形状存在于键宽超过八字节的普通预分配 `BPF_MAP_TYPE_HASH` 里。删除把元素摘链后压入每 CPU 的空闲链表——`hlist_nulls_del_rcu` 加 `pcpu_freelist_push`——该 CPU 的下一次更新把它弹出来，在元素被链上之前用 `memcpy` 拷入新键。那里同样不等读者。区别只在于非 LRU map 通常不会在每次更新时回收，窗口更窄，检测工具碰到的机会更少。

所以对引发这串讨论的补丁——把被淘汰元素的返回延迟到一个 RCU grace period 之后——的回答是：没有要修的东西，所有哈希 map 都在没有 grace period 的情况下复用元素。只修 LRU 一条路径，会把同一对读写通过宽键普通哈希再次暴露出来。

## 自己怎么验证

1. **读两个栈，别读标签。** 报告的是 `prealloc_lru_pop` 写键与 `__lookup_elem_raw` 比较键之间的 data race。两个栈帧都是普通的 map 代码，同一份日志里既没有 KASAN 报告也没有缺页。没有非法内存的竞争，与内存被破坏，是两个不同的主张。

2. **确认内存是池子。** 对一个活着的 map 查类型与 flag：`BPF_MAP_TYPE_LRU_HASH` 不可能带 `BPF_F_NO_PREALLOC`（创建会以 `-ENOTSUPP` 失败），所以元素来自 `prealloc_init` 分配、`htab_free_elems` 释放的那一整块区域。

3. **确认你拿到的是哪种比较。** 非 LRU map 上不超过八字节的键，`htab_has_hash` 为假，查找是一次单字读；LRU map 或更宽的键则是 `memcmp`。这决定了检测工具能否看到这一对。

4. **想亲眼看就复现这个形状。** 一个线程用批量更新（`BPF_MAP_UPDATE_BATCH`）打进一个每次更新都会淘汰的小 LRU 哈希，另一个线程对一个不在 map 里的键做单次查找，全程开 `CONFIG_KCSAN=y`。注意被报告的写者走的是批量 syscall 路径，而手写的压测循环用单次更新、经不同入口进到同一批函数；原始报告没有 syzkaller 复现器，报告者自己的压测也没复现出完全相同的栈。

5. **插桩就看重启。** 在 `again:` 路径上计数，显示的是遇到过被回收节点的遍历次数；在稳定的 map 上它应该接近零，只在并发淘汰时上升。

## 边界

- **淘汰期间读到的 value 可能混进新来者的内容。** 键拷贝和 value 拷贝都发生在元素被链上之前，握着旧指针的读者可能拷到正在被写的 value 区域。解法是文档里的那一个——在 value 里放 `bpf_spin_lock` 或原子操作——而不是 grace period。
- **那个延迟复用的补丁有自己的代价，作者本人也这么说。** 把复用推迟到一个 grace period 之后，需要每条 LRU 的 RCU 队列、一个回调，以及 syscall 更新路径里的一次等待重试；BPF 辅助函数的更新仍可能看到瞬时的 `-ENOMEM`。在一次 30 秒的压测里，`max_entries` 为 32、工作集 64 个键，两次基线运行分别完成 19,819 与 20,092 次更新；打补丁的内核完成 5,351 次，少约 73%。那是一次打过补丁的运行，map 也刻意极小，所以读作方向而不是 benchmark。
- **检测工具的严重度标签是分诊，不是证明。** 报告带 `race:harmful`；有意思的是哪些字节在竞争、读者能否依据一个错的比较做出动作，而后者由上面那套遍历规则回答。
- **这里说的是元素，不是 map。** 正在销毁的 map 确实要过 RCU，而程序可能仍在运行的 map 由它自己的引用保活。两者都不改变每个元素的复用窗口。

## 参考资料

- [BPF_MAP_TYPE_HASH 及 PERCPU、LRU 变体（内核文档）](https://docs.kernel.org/bpf/map_hash.html) —— 默认预分配、`BPF_F_NO_PREALLOC`、LRU 淘汰的各个步骤，以及 internals 一节不属于稳定 ABI 的说明。
- [把 LRU 元素复用推迟到 grace period 之后的补丁](https://lore.kernel.org/bpf/179587316462.32208.2314387285324230199@gmail.com/) —— 被报告的竞争、补丁形状，以及实测的更新吞吐。
- [结束该串讨论的回复](https://lore.kernel.org/bpf/DN70V8ZRD16P.T4W5ILFX8D9J@gmail.com/) —— 裁定：所有哈希 map 都在没有 grace period 的情况下复用元素。
- [LRU 哈希键竞争的检测报告](https://syzkaller.appspot.com/bug?extid=542d2bc50fc9545a27d6) —— 两个栈、280 字节的写对 8 字节的读，以及所用 map 与内核。
- [kernel/bpf/hashtab.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/hashtab.c) —— `htab_lru_map_update_elem`、`prealloc_lru_pop`、`prealloc_init`、`__lookup_elem_raw`、`lookup_nulls_elem_raw`、`htab_lru_map_delete_node`、`free_htab_elem`、`htab_map_free`，以及 `htab_map_alloc_check` 里 LRU 必须预分配那一项。
- [kernel/bpf/bpf_lru_list.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lru_list.c) —— `bpf_lru_pop_free`、common 与 per-CPU 两个变体、inactive 列表收缩，以及空闲列表。
- [include/linux/rculist_nulls.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/rculist_nulls.h) —— `hlist_nulls_del_rcu` 与前向指针可继续遍历的注释，以及遍历宏。
- [RCU nulls 列表文档](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/Documentation/RCU/rculist_nulls.rst) —— 桶下标标记，以及无锁查找的重启规则。
- [kernel/bpf/syscall.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/syscall.c) —— 包住这些 map 回调的 `bpf_map_copy_value` 与 `bpf_map_update_value`。

## 今日社区讨论

本轮覆盖情况：两个选择加入只读归档的 Slack 工作区（三个白名单频道）通过经批准的只读归档读过，24 小时与 7 天窗口内均无消息，所以那一边是安静，而不是未读。两个白名单 Discord 工作区（十个频道）读不到——网页客户端停在登录界面——因此它们的活跃度是覆盖缺口，而不是沉寂。公开的 r/eBPF 列表通过一个只读归档镜像读过，因为站点本身不肯直接给出列表页；它最新的几个帖子早于窗口，所以没有窗口内的讨论。上面的问题与本节其余部分来自公开的 bpf 邮件列表归档，那里很忙：当天新开了三十多个线程。

**一个键缓冲区、两个写者，和一场关于谁该等的争论。** 锚点线程是这条边界最干净的陈述，只要 BPF 存储出现在检测工具日志里，它就会重现。症状是元素键上的一次 data race，一方是回收受害元素的更新，另一方是在比较它的查找。机制见上：先摘链，再原地改写。能定性的诊断是「没有生命周期问题」——池子比每一次复用都活得久，所以读者总有内存——再加上「命中要求键字节相等」这条遍历规则。未决的边界不是正确性而是代价：让复用等待要付吞吐，提案自己的数字把代价放在小 map 上约四分之三的更新速率，这正是「没有要修的东西」成为更便宜答案的原因。

**两条 detach 路径，其中一条遵守锁。** 当天被评审的第二个线程关于 `SO_LOCK_FILTER`：一旦 socket 的过滤器被锁，文档契约就是附加、拆下或替换都以 `EPERM` 失败，这样进程可以锁好过滤器再把描述符交给权限更低的进程。单独拆下 reuseport 程序的那条路径不检查锁，而普通过滤器拆下会检查、各条附加路径也会——于是一个拿着锁定 socket 的非特权进程仍能移除 reuseport 程序，改变整个组如何分发连接。修复是 `reuseport_detach_prog` 里的三行，并在窗口内获得评审。评审还指出隔壁一个既有形状：附加函数在锁外检查 `sk_reuseport_cb`，拿到锁后又不再复核就解引用，而拆下函数会在持锁后复核，这就是并发 close 下空指针解引用与干净 `-ENOENT` 的差别。可推广的诊断：对另一个路径能清掉的、受锁保护的指针，检查要在持锁的地方做，而不是在方便的地方做。

**同一个接收队列的两套账。** 第三个线程从 sockmap 的后果出发：一个 verdict 可以把接收 skb 交给 `tcp_read_skb`，它把 skb 从接收队列摘下却不推进读序号。socket 报告的字节数由序号算出，于是它继续统计那些 skb 已经不在了的字节，而信任这个数字决定可用量的零拷贝接收路径就可能撞上空队列并解引用 `NULL` skb。补丁在 straggler 拷贝路径和映射循环两处补上检查，并在最后一个 skb 处停止前进。可带走的点是：任何在常规读路径之外移除 skb 的路径，都欠序号记账一次更新；留开的边界是 sockmap 的入向队列，补丁刻意不消费它。

**一个页被错误的分配器释放。** 一个九次修订的系列修 XDP 里一族 page-pool 泄漏。当程序用尾调整辅助函数把某个分片整个缩掉时，内核按接收队列里记录的内存类型释放它，但 generic XDP 与 veth 把 skb 拷进 page-pool 内存时仍让那条记录写着共享页，于是一个 page-pool 页走了 page-fragment 路径被归还。症状是坏页状态与 page-pool 泄漏，并可能以 use-after-free 收场。该系列让程序带着一份按路径构造、类型正确的接收队列信息副本运行。值得记住的诊断：当释放路径按类型字段分派时，字段的生产者和页的消费者必须达成一致，而 generic 或虚拟驱动正是它们分道的地方。

**校验器分不清的一次设备寄存器读取。** 当天一个三补丁系列给 `__iomem` 加上 BTF 类型标签，就像 `__user`、`__percpu`、`__rcu` 已有的那样，并让校验器对带该标签的结构体成员、参数或返回值交出标量，于是程序无法顺着指针走。动机场景是一个追踪程序通过普通字段遍历读设备寄存器：那次加载是对一个已映射地址的 probe-memory 加载，所以不会缺页，而且它**确实**读了寄存器，而一次寄存器读可以有程序既没打算、也观察不到的副作用。值得记住的诊断是：probe-memory 的「不会出错」与「访问是否正确」是两件事——一个不会缺页的地址，仍然是程序可能并不打算碰的地址——而对 `__user`、`__percpu`、`__rcu` 的既有答案，就是一个让校验器学会不信任的类型标签。

**一个在被使用的上下文里并不安全的时钟。** 当天一份 bug 报告说：从 NMI 程序与上下文切换程序同时写 ring buffer，一秒内硬锁死，但只在特定 clocksource 下发生。线程里的回答是：某个快速单调时钟读在若干地方被依赖为 NMI 安全，而在高精度事件定时器下它并不安全，于是那条路径里等待的锁可能死锁。可推广的诊断：当锁定需要一个特定 clocksource 才出现时，怀疑路径里在拿锁之前读时间的任何东西，并在看程序之前先看 clocksource。留开的边界是同假设下的其他调用点。