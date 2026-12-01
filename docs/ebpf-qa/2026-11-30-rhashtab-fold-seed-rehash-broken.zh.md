# 为什么一个可调整大小的 BPF 哈希表几乎拒绝所有插入并报 EBUSY，而 rehash 又救不了它？

**简短回答：** 因为这个 map 对 8 字节键的优化哈希先折叠键、后混入种子，于是一整族键在*任何*种子下都坍缩成同一个哈希值。可调整大小的哈希表类型构建在 rhashtable 之上，它的扩容、rehash、以及每一代表格抽取一个全新随机种子，本来就是为了打散长链。但 `(u32)(k ^ (k >> 32)) ^ seed` 先把键的两个半边 XOR 折叠到一起、然后才作用种子，所以两个半边 XOR 相同的键，无论抽到什么种子都彼此冲突。一次 rehash 只能把这堆键挪到另一个桶里，永远无法把它们拆开。链长一旦超过表格的弹性上限，后续每个这种键的插入都以 `EBUSY` 失败，而已经进去的键的查找要整链扫描。最容易被这个坍缩族吃掉的，恰恰是追踪类程序天然会用的键：单线程任务的 `bpf_get_current_pid_tgid()` 两个半边相等，这类键在种子生效之前就已经全部折叠为零。

## 快速路径到底算了什么

键长为 8 字节的 `BPF_MAP_TYPE_RHASH` map 不走通用哈希。`kernel/bpf/hashtab.c` 里，`rhtab_map_alloc()` 在 `key_size == sizeof(long)` 时装上一对特化的哈希函数和比较器：

```c
if (rhtab->map.key_size == sizeof(long)) {
	params.hashfn = rhtab_hashfn_long;
	params.obj_cmpfn = rhtab_key_cmp_long;
}
```

而那个特化函数就是全部问题所在：

```c
static __always_inline u32 rhtab_hashfn_long(const void *data, u32 len, u32 seed)
{
	u64 k = *(const unsigned long *)data;

	return (u32)(k ^ (k >> 32)) ^ seed;
}
```

特化的动机是速度：一次移位加一次 XOR 把 64 位键折到 32 位，再 XOR 进每张表的种子，完全绕开 Jenkins 哈希。对半边充分混合的键，这是个合理的哈希。失败在于顺序：折叠发生在原始键上，种子只见到*折叠后的*值。同一个文件里经典 8 字节键路径是反过来的：

```c
else if (key_len == sizeof(u64))
	return jhash_2words(k[0], k[1], hashrnd);
```

`jhash_2words()` 把两个半边和种子一起送进最终的混合步，所以换一个种子会重排结果的每一位；而在特化函数里，换种子只是往一个已经坍缩的值上再 XOR 一个常数。

## 哪些键会坍缩，为什么最显眼的那个正好中招

键 `k = (hi << 32) | lo` 折叠成 `hi ^ lo`。两个键在所有种子下都冲突，当且仅当它们的半边 XOR 出同一个 32 位值。三类实际的键族如此：

- **半边相等，`hi == lo`。** 折叠值为零。这正是邮件列表报告里测的那一族：向 `max_entries` 为 40,000 的 map 插入 20,000 个形如 `(i << 32) | i` 的键。这也是追踪程序会不小心踩进去的族：`bpf_get_current_pid_tgid()` 返回 `(tgid << 32) | pid`，而单线程任务的 `pid == tgid`。以它为键、工作负载又都是单线程任务的 map，键集整体坍缩到一个折叠值上。
- **常数 XOR。** 任何满足 `hi ^ lo == c`（固定 `c`）的键共享一个折叠值，比如所有 `(x << 32) | (x ^ 0x11)` 在任何种子下互相冲突。
- **半边对称对。** `(a << 32) | b` 和 `(b << 32) | a` 折叠值相同，所以一个把一个配对的两个方向都存进去的 map —— 端点、对端 id、请求与应答标识 —— 会成对冲突。

对半边相等族，折叠值为零，所以每个这样的键哈希出来的就是种子本身。

## 表格随后做了什么，又为什么无济于事

rhashtable 的防御机制是真的，而且全都跑了。桶链超过 16 个条目的弹性上限时，`rhashtable_lookup_one()` 返回 `-EAGAIN`；元素数超过表大小时，插入路径请求 rehash；延迟 worker 在 `ht->mutex` 下分配新一代表格。而 `bucket_table_alloc()` 给新一代换了新种子：

```c
tbl->hash_rnd = get_random_u32();
```

这套重新设计存在的理由，就是让新种子能重新铺开被攻击者或坏哈希堆进一条链的键。对这个折叠它是空转。坍缩族里每个键的哈希都是 `fold ^ seed`，而这整族是*同一个* fold：这堆键挪到新种子指定的那个桶里，仍然是一条链。表大小翻倍也无济于事，因为桶索引是对一个在整族上取常数的值做 `hash & (size - 1)`。

BPF 包装层的插入路径 `rhtab_map_update_elem()` 是错误浮出水面的地方。它调 `rhashtable_lookup_get_insert_fast()`，弹性检查的 `-EAGAIN` 经 `rhashtable_try_insert()` 传进 `rhashtable_insert_rehash()`。这个函数会安排 rehash，但它同时有一道闸：

```c
	err = -EBUSY;

	if (rht_grow_above_75(ht, tbl))
		size *= 2;
	/* Do not schedule more than one rehash */
	else if (old_tbl != tbl)
		goto fail;
```

`old_tbl != tbl` 表示这次插入尝试里已经有一个 rehash 在途，函数返回 `-EBUSY` —— 除非表在 75% 负载以下并继续扩表，那样的话循环再来一轮：一张新表、一个新种子、同一堆键。报告里量到的结果：20,000 个等半边键对 40,000 上限的 map，18,447 次插入以 `-EBUSY` 失败，存活键的查找退化成对那一条链的线性扫描。插入失败还会和 `max_entries` 赛跑：元素计数永远到不了上限，因为表格早在 map 自己的限额之前就把这些键拒了。

查找侧没有错误码可返回，于是只能付时间。包装层的 `rhtab_lookup_elem()` 用 `rhashtable_lookup_likely()`，在 RCU 下走链；一个插入流坍缩进一个桶的 map，每次查找都变成最多弹性上限个条目的遍历，每个条目都要过一遍特化的 8 字节比较器。

## 修法：让种子见到两个半边

提议的改动只有一行，它让特化函数回到它替换掉的经典路径的行为：

```c
-	return (u32)(k ^ (k >> 32)) ^ seed;
+	return jhash_2words((u32)k, (u32)(k >> 32), seed);
```

现在种子是一个真正混合函数的 `initval`：两个半边和种子都穿过 `__jhash_final()`，所以换种子会改变每个键的哈希，而两个半边相等的键以压倒性概率落进互不相同的桶。报告里的测量证实了形状：同样的 20,000 个冲突键，改动前 18,447 次失败、123 µs 查找，改动后零失败、7.7 µs 查找 —— 与随机键基线一致。`Fixes:` 标签指向引入字长键特化的那次提交，所以系列把折叠定性为回归，而不是设计约束。

折叠的性能论证在这件事之后也站不住。特化存在的意义是绕开热路径上的 Jenkins 哈希；而 `jhash_2words()` 对两个词的代价，恰好是 `htab_map_hash()` 在同一个文件里对每个普通 8 字节键已经付出的代价，所以修法付的是经典 map 的价钱，消除的是一类静默退化。

## 自己怎么看到它

1. **造一个键会坍缩的 map。** 类型 `BPF_MAP_TYPE_RHASH`、`key_size` 8、`BPF_F_NO_PREALLOC`（该类型强制要求），键构造成 `(i << 32) | i`。用 `BPF_MAP_BATCH_UPDATE` 循环或一个程序插入几万个。同样数量的随机键进同一个 map 是对照组。
2. **盯失败本身，别盯计数。** 可观察的签名是插入报 `-EBUSY`（rhashtable 内部的 `EAGAIN`，被 rehash 闸翻译），而 `bpf_map_sum_elem_count()` 远低于 `max_entries`。普通装满的 map 失败报的是 `-E2BIG`；这个区别本身就是诊断。该类型创建时还拒绝 `BPF_F_ZERO_SEED`，所以零种子实验对这个类型根本做不了 —— 随机种子是强制的。
3. **给查找计时，而不只是插入。** 坍缩 map 里存活键挂在长链末端。对每个键测 `bpf_map_lookup_elem()` 延迟、与随机键对照，即使每次插入都侥幸成功也能看到线性扫描的退化。
4. **先检查键的形状，再怪表格。** 以 `bpf_get_current_pid_tgid()` 为键、负载全是单线程任务的 map 是最现实的陷阱；在带这个折叠的内核上，那个 map 的插入和查找都随任务数退化。把这个类型的 map 上线之前，在用户态把 `hi ^ lo` 在预期键集上打出来是耗时一分钟的健全性检查：折叠值集中在少数几个值上的键集，就是被这个 bug 吃掉的那族。

## 答案到哪里为止

- **修复后的行为按表代生效，不追溯。** rehash 只在增长启发式触发时发生；在受影响内核上已经退化的 map，要等表格扩容、收缩或重建时键才被重新分布。一个从不触发增长的工作负载可以在一条坍缩链上无限期地待下去。
- **不是所有 8 字节键的 map 都受影响。** 普通哈希 map（`BPF_MAP_TYPE_HASH` 一族）用 `htab_map_hash()` 里的 jhash 家族函数；特化折叠只存在于 rhashtable 支撑的可调整大小类型，且仅当 `key_size == sizeof(long)`。在大端 64 位平台上特化同样作用于整个 64 位键，坍缩族是镜像的那几类。
- **弹性上限是护栏，不是承诺。** 弹性限制的存在让链不能无界增长；配置成容忍超限的表，等于把这个失败换成无界长链，那是另一种退化。BPF map 并不暴露那个旋钮。
- **种子仍然是按表、不是按键。** 即便修了，同一表代期间插入的所有键都用这一代的种子哈希。修复给的保护是新一代*现在真的能*重新铺开它们，而不是逐键随机化。

## 参考资料

- [补丁：在折叠前把种子混入 8 字节可调整大小哈希表的键](https://lore.kernel.org/bpf/20261130140332.80373-1-flyingpeng@tencent.com/) —— 折叠、20,000 键实测（18,447 次失败、123 µs 查找），以及一行的 jhash 修复。
- [内核 kernel/bpf/hashtab.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/hashtab.c) —— `rhtab_hashfn_long`、装上特化的 `rhtab_map_alloc`、`rhtab_map_update_elem`，以及经典路径的 `htab_map_hash`。
- [内核 lib/rhashtable.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/lib/rhashtable.c) —— 抽每表种子的 `bucket_table_alloc`、`rhashtable_lookup_one` 的弹性检查、`rhashtable_insert_rehash` 的 `-EBUSY` 闸。
- [内核 include/linux/rhashtable.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/rhashtable.h) —— `rht_key_get_hash`、`rht_bucket_index`，以及 16 的 `RHT_ELASTICITY` 上限。
- [内核 include/linux/jhash.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/jhash.h) —— `jhash_2words` 与被折叠绕过的最终混合。
- [UAPI include/uapi/linux/bpf.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/bpf.h) —— `BPF_MAP_TYPE_RHASH` 类型与 `map_extra` 的初始表大小提示。

## 今天的社区讨论

本次运行的覆盖情况：两个启用了归档的 Slack 工作区、共三个白名单频道，通过只读归档读取，24 小时窗口和 7 天窗口里都没有任何消息，所以那边是安静，而不是没读到。两个白名单 Discord 工作区共十个频道读不到 —— 网页客户端停在登录页 —— 因此它们的活跃度是覆盖缺口，而不是沉默。公开的 r/eBPF 列表用可见浏览器读过，最新的实质性帖子是好几天前的，窗口内没有讨论。下面窗口内的材料来自公开的 bpf 邮件列表归档，那边很忙：当天索引上约有 30 个线程在当天新开或推进。

**一个让自己的 rehash 失效的哈希特化。** 锚定线程就是上面问题的来源。8 字节键的可调整大小 BPF 哈希表类型走了「先折叠后种子」的捷径，于是一整族键在任何种子下坍缩到一个哈希值，而 rhashtable 为重新铺开键而存在的那套机器 —— 增长、rehash、新随机种子 —— 只能把这堆键挪个位置，永远拆不开它。可迁移的规则是：哈希表基于种子的防御，只有在种子被混进「取桶索引的那个值」里时才成立；任何在种子*之前*施加的折叠，都会在恰好折叠到一起的键上把防御整个取消。信任一个特化哈希之前，应该先检查候选键集有没有折叠冲突。

**一个丢掉无辜事件的每 CPU 递归检查。** 窗口里最大的系列把追踪类程序的递归检查从每 CPU 改成每任务。fentry、fexit、raw tracepoint 和 syscall tracepoint 程序运行中可能被抢占；在每 CPU 计数器下，第一个任务被抢占时第二个任务在同一 CPU 上进入同一程序，会被当成递归调用，事件被静默丢弃。报告实测：4 vCPU 虚拟机上 HTTP 负载下，挂在 `inet_sendmsg()` 和 `inet_recvmsg()` 上的一对 fentry 程序 800 万次里丢了 9,254 次；系列之后为零。保持每 CPU 状态的程序 —— 每 CPU map、读 CPU id、尾调用、私有栈 —— 由校验器标记，改为关抢占运行，而不是丢掉别的任务的事件。代价是显式的：被标记的程序不能被抢占；被标记的 freplace 程序不能再挂到未标记的追踪程序上（`-EINVAL`）；raw tracepoint 程序失去私有栈 —— 那在那边本来就不安全。线程里的基准数据是值得保留的诚实部分：fentry 和 fexit 在 0.6% 以内移动，raw tracepoint 带 CPU id 标记掉 7.4%、不带掉 3.9%。

**一个无视 SIGKILL 的 sk_msg verdict 循环。** 一个单补丁修复在致命信号挂起时终止 sockmap verdict 循环。循环每轮最多发送 `apply_bytes` 字节、每当预算耗尽就重跑 SK_MSG 程序；一个推送字节数不少于其应用预算的程序 —— 给的例子是 8 字节头配 `apply_bytes` 8 —— 让消息永远排不空，而一旦重定向到持续可读的 socket，`send()` 永不返回，任务对 SIGKILL 视而不见。修法在致命信号挂起时释放消息剩余部分并返回 `-EINTR`，与推送错误路径一致。可推广的诊断：任何由程序输出重新武装的 BPF 驱动循环都需要致命信号检查，因为程序是数据，不是信号契约的一方。

**一个检查过又被从共享 map 重读的 setsockopt 名字。** 一个小修复封住 BPF TCP 拥塞控制 setsockopt 助手里的 TOCTOU。助手从 `optval` 校验拥塞控制名字，通用 setsockopt 路径又从同一个 `optval` 拷贝名字做查找；若 `optval` 指向 BPF map，而另一个 CPU 在两次读取之间更新了它，校验可以通过一个名字、拷贝却选中另一个 —— 报告的具体场景是最终触达一个校验刻意拒绝的拥塞控制模块，并经由不匹配的释放路径释放内存。修法把名字拷进有界局部缓冲，校验和请求都用这份拷贝。程序数据进入内核的通用规则：任何「先校验、后另行消费」的字段都必须做快照，因为 helper 运行期间 BPF map 内存可以被其他程序写。

**零拷贝缓冲下用户态可写的共享信息。** 一个网络系列把零拷贝 AF_XDP 多缓冲接收的共享信息 —— 片段链表及其计数 —— 从 UMEM 挪进内核内存，并补上四个驱动的派生修复：它们的构建器按旧尾部空间假设数据布局。用户可以在内核使用 UMEM 期间写它，重写过的片段计数会让内核越界读写。结构性的教训是：一个允许用户态持有内核解引用内存的零拷贝契约，必须为内核要走的每个字段提供固定的内核侧布局，而每个读到数据末端之后的驱动都是同一条缺失边界的独立实例。

**一个从 fexit 助手走向已释放 socket 的 use-after-free。** 窗口内的一份 bug 报告钉死了 fexit 程序里 `bpf_skc_to_*` 助手的生命周期规则。`sk_common_release()` 丢掉 socket 最后一个引用并释放它；fexit 程序随后在已释放的指针上运行，助手读 `sk->sk_state`，在网络命名空间拆除期间触发 KASAN。控制 socket 的情形能可靠复现，因为那个 socket 没有其他持有者。值得写下的边界是：fexit 程序观察的是函数参数*在函数结束之后*的状态，包括它释放掉的一切；一个解引用自己参数的助手，只有在该参数活得比函数体长时，从 fexit 挂载点才是安全的。这个线程目前是报告而不是修复，所以规则暂时落在追踪者一侧：挂到一个对象仍被持有的位置。
