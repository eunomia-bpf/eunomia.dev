# 为什么一次在软中断里发起的 getsockopt 调用能把整个 CPU 挂住，而明明没有往用户空间复制，那次检查却照样要跑？

**简短回答：** 因为 BPF 程序调用的那几个套接字选项读取函数，现在是用"迭代器复制"把值写回去的，而一次迭代器复制会对它自己的内核源地址执行 hardened usercopy 检查——哪怕目的地是一块内核缓冲区。`bpf_getsockopt()` 可以在软中断里运行，而 x86-64 上的软中断跑在那块每 CPU 的中断栈上，默认内核是用 `vmap()` 把它映射出来的。于是这次检查看到一个既不在 vmalloc 区之外、也不在当前任务栈上的地址，就去 vmalloc 区链表里查它——用的是一把普通的自旋锁。这把锁并不是软中断安全的。如果这次软中断恰好打断了同一个 CPU 上正持有那把锁的任务，这个 CPU 就永远自旋下去。今天在 BPF 邮件列表上的那一行修复，把这个调用用 `pagefault_disable()` 包了起来，而那正是告诉这次检查"跳过那次查找"的既有办法。

## 机制

### 1. 两次看起来一样、其实不一样的复制

很久以来，选项读取函数用 `sockptr_t` 作为目的地把值写回去。那个 helper 会先判断自己往哪一侧写，如果是内核目的地，就只做一次普通内存复制：

```c
static inline int copy_to_sockptr_offset(sockptr_t dst, size_t offset,
		const void *src, size_t size)
{
	if (!sockptr_is_kernel(dst))
		return copy_to_user(dst.user + offset, src, size);
	memcpy(dst.kernel + offset, src, size);
	return 0;
}
```

内核到内核的 `memcpy` 不归任何东西检查。就在这个开发周期里，IPv4 和 IPv6 的读取函数被换成了较新的套接字选项类型，那种类型的目的地是一个迭代器，于是它们的复制变成了 `copy_to_iter()`。而这个包装函数在复制之前一定会执行长度检查和对象检查，不管迭代器指向哪里：

```c
static __always_inline __must_check
size_t copy_to_iter(const void *addr, size_t bytes, struct iov_iter *i)
{
	if (check_copy_size(addr, bytes, true))
		return _copy_to_iter(addr, bytes, i);
	return 0;
}
```

这就是全部的关键差别，也是标题里那个问题的前半段答案：被检查的对象是**源**，而源永远在内核里。目的地是用户内存还是内核缓冲区，改变的是复制，不是检查。于是一个把选项读进自己缓冲区的 BPF 程序，现在要付一次本来为保护用户复制而存在的检查。

这次检查由 `CONFIG_HARDENED_USERCOPY` 编进内核，可以用 `hardened_usercopy=off` 关掉这一次的启动检查；它的默认值跟着同一特性的"默认开启"选项走，而发行版内核是开着的。

### 2. 检查在进程栈上会提前放弃，而且只在那里放弃

在 `mm/usercopy.c` 里，对象检查先问一句：这个对象是不是在当前任务的栈上？

```c
	switch (check_stack_object(ptr, n)) {
	case NOT_STACK:
		/* Object is not touching the current process stack. */
		break;
	case GOOD_FRAME:
	case GOOD_STACK:
		...
		return;
```

`GOOD_STACK` 这个结论会让检查就此结束，所以一个跑在进程上下文里的读取函数根本走不到后面——尽管在默认内核上，进程栈本身也是一块 vmalloc 分配。只有 `NOT_STACK` 会往下掉进堆检查，而这正好就是"这个栈帧属于另一块分配"时发生的事：中断栈。

堆检查里有第二句决定一切的话：

```c
	if (is_vmalloc_addr(ptr) && !pagefault_disabled()) {
		struct vmap_area *area = find_vmap_area(addr);

		if (!area)
			usercopy_abort("vmalloc", "no area", to_user, 0, n);
		...
		return;
	}
```

要出事情，两个条件必须同时成立：地址在 vmalloc 区里，而且缺页没有被禁用。修复用的正是第二个条件，因为这是那个 helper 能诚实地做出的承诺——`__bpf_getsockopt()` 从来不碰用户内存。内核提交 `d319f344561d`（"mm: Fix copy_from_user_nofault()."）已经确立：在免缺页路径里，禁用缺页就是绕开那次查找的正确方式。

如果缺页是开着的、地址又是 vmalloc 的，检查就会调用 `find_vmap_area()`，而 `mm/vmalloc.c` 里的这个函数用一把普通 `spin_lock()` 去拿按节点分的那把锁：

```c
		if (mode == VMAP_LOCK) {
			spin_lock(&vn->busy.lock);
		} else {
			if (!spin_trylock(&vn->busy.lock))
				continue;
		}
```

普通的 `spin_lock()` 不会关下半部。凡持有者不会被软中断打断的地方它是安全的，别的地方就不安全——这就是这个 bug 的全部。

### 3. 为什么软中断栈是一个 vmalloc 地址

在 x86-64 上，一旦 `CONFIG_VMAP_STACK` 打开（默认就是开的），中断栈就不再是一块普通的每 CPU 数组：

```c
#ifdef CONFIG_VMAP_STACK
/*
 * VMAP the backing store with guard pages
 */
static int map_irq_stack(unsigned int cpu)
{
	...
	va = vmap(pages, IRQ_STACK_SIZE / PAGE_SIZE, VM_MAP, PAGE_KERNEL);
	...
	per_cpu(hardirq_stack_ptr, cpu) = va + IRQ_STACK_SIZE - 8;
}
```

所以 `do_ip_getsockopt()` 的那个栈帧——以及它要复制出去的那个局部变量——就在一块 vmalloc 区里面。而软中断代码真的是跑在那里的：软中断入口要么在 irq 退出时直接在 irq 栈上跑，要么显式切过去，而那个栈就是上面赋的值：

```c
#define do_softirq_own_stack()						\
{									\
	__this_cpu_write(hardirq_stack_inuse, true);			\
	call_on_irqstack(__do_softirq, ASM_CALL_ARG0);			\
	__this_cpu_write(hardirq_stack_inuse, false);			\
}
```

把这三块拼起来，成形的条件清单很短：hardened usercopy 开着、`VMAP_STACK` 开着，而且这个 helper 是从软中断里被调用的。如果 `VMAP_STACK` 关着，中断栈就是那块原始的每 CPU 后备内存，`is_vmalloc_addr()` 为假，检查会安静地返回。这就是为什么跑同一份 BPF 程序的两台机器会给出不同的结果。

### 4. 哪些程序、哪些层级会被卷进来

所有走到这条路上的 helper 最后都汇进修复所改的那一个内部函数，位置在 `net/core/filter.c`：

```c
static int __bpf_getsockopt(struct sock *sk, int level, int optname,
			    char *optval, int optlen)
{
	...
	if (level == SOL_SOCKET)
		err = sol_socket_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_INET) && level == SOL_TCP)
		err = sol_tcp_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_INET) && level == SOL_IP)
		err = sol_ip_sockopt(sk, optname, optval, &optlen, true);
	else if (IS_ENABLED(CONFIG_IPV6) && level == SOL_IPV6)
		err = sol_ipv6_sockopt(sk, optname, optval, &optlen, true);
```

这几个层级彼此并不相同，而这一点决定了谁会被影响：

- **SOL_SOCKET** 还走老路子：`sk_getsockopt()` 加一个 socket 指针目的地，所以没有迭代器复制，也就没有检查。
- **SOL_TCP** 在当前这条线上还没被转换：TCP 的读取函数仍然拿那一旧式成对的参数，用 `copy_to_sockptr()` 复制。那个待合并的 TCP 转换确实把它的 BPF 入口用 `pagefault_disable()` 包了起来——但只管 TCP 一个层级，而当时就有一条评审意见问：IPv4 和 IPv6 那条路是不是带着同样的暴露？今天的修复用一个地方守住全部层级，算是回答了这个问题。
- **SOL_IP 和 SOL_IPV6** 已经转换完，也就是今天的内核上真正被暴露的那两个。IPv4 的读取函数最后会把一个普通的局部整数——长度要到运行时才知道——复制进选项迭代器，而那个局部变量就是被检查的源。IPv6 那个文件已经整体换成了新写法。

至于程序类型：起决定作用的不是程序类型，而是调用上下文。套接字操作程序是最清楚的例子，因为它有好几个回调是在接收路径上从软中断里跑的；一个针对被动建立连接的 `sock_ops` 回调，用 `SOL_IP` 和 `IP_TOS` 去读一次选项，是最短的一条路。BPF 拥塞控制程序也能调同一个 helper，cgroup 的 socket 地址程序也能——只是那些通常跑在进程上下文里，栈检查会提前返回，所以同一个程序在测试里看着毫无问题，到生产环境却挂住。

还有一道闸值得知道。这些 helper 一开始会做一次允许性检查，如果程序正运行在异步回调里（map 的定时器或者工作回调），就直接拒绝，所以一个从 map 定时器里读选项的程序是被干脆拒绝的，而不是被暴露：

```c
static bool bpf_sockopt_allowed(const struct sock *sk)
{
	return sk && sk_fullsock(sk) && !bpf_in_async_cb();
}
```

但软中断在那个意义上并不是异步回调，所以这道闸在这里帮不上忙。

### 5. 失败长什么样，为什么它时有时无

在带 lockdep 的内核上，第一次出现的症状是警告，不是挂死，因为这把锁的使用状态和它被记录下来的用法相冲突：

```text
 inconsistent {SOFTIRQ-ON-W} -> {IN-SOFTIRQ-W} usage.
 (&vn->busy.lock){+.?.}-{3:3}, at: find_vmap_area_lock
  find_vmap_area
  __check_object_size
  do_ip_getsockopt
  sol_ip_sockopt
  __bpf_getsockopt
```

从下往上读这条回溯：把一个 vmalloc 查找拉进软中断的，是一个 BPF helper，而不是某个套接字系统调用。这条栈轨迹也是这件事尚可诊断的原因：软中断的帧里出现 `__bpf_getsockopt`，不是别的东西伪装的。

没有 lockdep 的时候，症状就是一个不再推进的 CPU，而且只有重叠真的发生时才会出现：被打断的那个任务必须在那次软中断触发的瞬间正持有同一个节点的 vmalloc 锁。这种重叠很少，于是这个 bug 的实际签名是"偶尔一次卡住、想复现就复现不出来"——而如果机群设了"软锁死就 panic"或"RCU 停滞就 panic"，就变成偶尔一次重启。在 `PREEMPT_RT` 内核上，或者开了强制线程化时，软中断工作通常改在内核线程里跑，也就是进程上下文、任务栈上：栈检查提前返回，那次查找根本不会发生。

## 验证与排查路径

从最便宜的检查开始，往最具体的走。

1. **前提条件到底有没有？**

```bash
zcat /proc/config.gz 2>/dev/null | grep -E 'CONFIG_(HARDENED_USERCOPY|VMAP_STACK)' \
  || grep -E 'CONFIG_(HARDENED_USERCOPY|VMAP_STACK)' "/boot/config-$(uname -r)"
grep -o 'hardened_usercopy=[a-z]*' /proc/cmdline
```

两个符号都必须是 `y`；而命令行上有 `hardened_usercopy=off` 意味着检查是关着的，这个 bug 不可能发生。

2. **你的内核在受影响的窗口里吗？** 暴露从那两个转换提交开始（IPv4 的 `67582bdf5349`、IPv6 的 `52f243f4ff04`），它们在当前的开发线上，而不在 7.4 里。在一份内核源码里做一次源码级判断是决定性的——看那个 helper 的函数体里有没有那道护栏：

```bash
git grep -n -A3 'sol_ip_sockopt(sk, optname, optval, &optlen, true)' -- net/core/filter.c
git grep -n 'pagefault_disable' -- net/core/filter.c
```

在 7.4 内核上，`SOL_IP` 那个分支里根本没有迭代器，也就不需要护栏，所以早于这些转换的内核不受影响。

3. **复现它。** 在带 `CONFIG_PROVE_LOCKING` 的内核上，加载一个从接收路径回调里读一个 IPv4 选项的套接字操作程序，然后盯日志：

```bash
# sock_ops 程序，BPF_SOCK_OPS_PASSIVE_ESTABLISHED_CB 回调里：
#   bpf_getsockopt(sk, SOL_IP, IP_TOS, &buf, sizeof(buf));
watch -n1 dmesg | grep -E 'inconsistent|find_vmap_area'
```

上面那条警告就是阳性结果。然后在本地加上护栏重编，确认因果：在这个内部 helper 的层级分派外面套一层 `pagefault_disable()`，报告就会消失——这正是今天那一行补丁的形状。不要把 `hardened_usercopy=off` 当作验证手段，因为那是为了证明一个调用点而把整个内核的一项安全检查关掉。

4. **排除几个无辜的邻居。** 接收路径上一个 BPF 程序内部的卡住还有别的原因，有两个值得在怪 usercopy 之前先查：程序在软中断上下文里跑得太久（本页早先写过循环界限和那个限时退出的机制，而今天有一份报告主张新的循环分析根本没有运行时上限），以及 `struct_ops` 程序里一次真正的套接字锁错误。lockdep 报告能把它们分开：这一条点的是 `find_vmap_area_lock` 和 `__check_object_size`，而 `__bpf_getsockopt` 上面那一帧是读取函数，不是你的程序。

这一篇没能给出本地内核运行：本机容器设置下 `bpf()` 系统调用返回权限错误（非特权 BPF 被禁用，而当前生效的能力集合里没有 BPF 能力），而且这台机器不能重新编译或重启内核，所以上面引用的日志来自报告本身；本文其余的每一条断言都来自下面列出的源码，而不是来自执行。

## 边界

- 这一篇讲的是这一个 helper 和它的一类调用点。同样的推理适用于任何从软中断上下文走到"被检查的复制"的内核读取函数，但每一个都需要自己的护栏或者自己的转换；修复并没有改变那次检查本身。
- 这是软中断上下文的 bug。在进程上下文里——cgroup 的 bind 或 connect 程序、map 定时器回调（在这里本来就被拒绝）、一个测试运行器——栈检查提前返回，什么都不会发生，这就是这类 bug 对大多数测试不可见的原因。
- 这个暴露在时间上两头都有边界：转换之前的内核走的是不被检查的复制路径，带今天修复的内核被守住了。真正需要去找的，是那些把转换收了、却没把修复一起收的 stable 内核。
- `pagefault_disable()` 会在这条路上抑制 vmalloc 查找，同时也抑制对 vmalloc 地址的包含性检查。这是被接受的取舍，而且并不新鲜：免缺页复制路径本来就是这样工作的。它不是一道"检查只是有点烦人"时的通用绕过。
- 这里没有任何内容说这次死锁很常见。它需要被打断的任务恰好持有那一把具体的锁，所以一个没有 lockdep 的内核可能带着同一个程序跑上好几个月才撞上。

## References

- [今天贴出的修复](https://lore.kernel.org/bpf/20261223170648.1178799-1-alexei.starovoitov@gmail.com/) — lockdep 报告、关于中断栈的推理，以及守住全部层级的护栏。
- [IPv4 的转换](https://github.com/torvalds/linux/commit/67582bdf5349) — 第一个 `Fixes:` 标签，以及叶子读取函数改了什么。
- [IPv6 的转换](https://github.com/torvalds/linux/commit/52f243f4ff04) — 第二个 `Fixes:` 标签。
- [免缺页复制的先例](https://github.com/torvalds/linux/commit/d319f344561d) — 为什么禁用缺页是被认可的绕开 vmalloc 查找的方式。
- [待合并的 TCP 转换](https://lore.kernel.org/bpf/20261112-getsockopt_phase7-v1-2-1eb759dd0929@debian.org/) — 通向上面那个修复的那个系列里，只给一个层级加的同一道护栏。
- [那条问起其他层级的评审](https://lore.kernel.org/bpf/179476205975.2199510.5756511034430735330@kernel.org/) — 上面引用的、穿过这个 helper 的完整调用链。
- [usercopy 的对象检查](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/usercopy.c) — 会提前返回的那个栈检查，以及 vmalloc 那个分支。
- [复制长度的包装](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/ucopysize.h) — 一次复制是在哪里长成一次对象检查的。
- [迭代器复制的入口](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/uio.h) — 带检查的那个包装，以及 socket 指针头文件里不带检查的那个兄弟。
- [vmalloc 区查找](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/vmalloc.c) — 用普通自旋锁拿的那把按节点分的锁。
- [中断栈的映射](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/irq_64.c) — 对中断栈做的那次 `vmap()`，以及它关掉时走的那个分支。
- [在中断栈上调用的helper](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/irq_stack.h) — 软中断工作是怎么走到那个栈上的。
- [软中断入口](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/softirq.c) — 两条进来的路，以及能避开这件事的那个线程化情形。
- [BPF 网络相关文件](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/core/filter.c) — 那个内部 helper、按层级的分派，以及异步回调的拒绝。
- [IPv4 读取函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/ip_sockglue.c) 与 [IPv6 读取函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv6/ipv6_sockglue.c) — 被检查的那些复制，以及它们的局部源。
- [TCP 读取函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/tcp.c) — 那个还走在不被检查的路径上的层级。
- [拥塞控制的 helper 表](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/net/ipv4/bpf_tcp_ca.c) — 又一个能调用这个 helper 的程序类型。
- [禁用缺页的原语](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/uaccess.h) — 那道护栏实际做了什么。
- [那个启动选项](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/admin-guide/kernel-parameters.txt) — 关掉一次启动检查的选项。
- [虚拟栈选项](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/Kconfig) — 它的默认值。

## 当日社区讨论

**覆盖情况。** 两个启用了归档的聊天工作区（合计三个白名单频道）通过批准的只读归档读取：两条连接都报告 24 小时窗口内零条消息，受限的 7 天窗口内也是零条，所以归档在这个窗口是空的，这里按"空"报告，而不是按"读不到"。两个没有归档的白名单聊天工作区（合计十个频道）本轮**无法访问**：它们的频道需要一个已登录的网页会话；本机本该使用的共享可见浏览器这一轮完全没有应答；改用普通浏览器只能读到公开的加入页和登录页，其中一个回答的是"这个邀请无效或已过期"——因此任何频道的内容都读不到。这是一个覆盖缺口，不是"社区很安静"。那个公开的技术论坛可以打开，但这一轮它的列表页回答的是一堵登录墙，所以也没有提供任何内容。因此今天的问题和下面这份简报，全部来自本轮唯一完全可读的那个许可来源：公开的邮件列表归档，以及它指向的内核源码。

**本篇这个 bug 早在一个月前就被点出来过，点的是另一个层级。** 今天这个修复最有教育意义的部分在于：这处暴露其实已经被写下来了——在待合并的 TCP 转换那条系列的评审里，有人指出一个兄弟路径构造出同样的内核端迭代器、然后毫无护栏地去调那个已转换的读取函数，并问同一个软中断问题是否也存在于那里。答案是存在，而今天的补丁一次守住了全部层级，不是一个。给任何要把一个被广泛调用的读取函数换成"带检查的复制"的人一条一般规则：**在**转换之前把内核内的调用者枚举一遍，因为这个改动在它们的源码里是看不见的，而只有它们的调用上下文决定这件事要不要紧。[修复](https://lore.kernel.org/bpf/20261223170648.1178799-1-alexei.starovoitov@gmail.com/)和[那条更早的评审](https://lore.kernel.org/bpf/179476205975.2199510.5756511034430735330@kernel.org/)。

**一个关于指针的证明，不是关于它指向什么的证明。** 同一天有两条来自相反方向的条目。一个单补丁修复把两个文件系统与内存管理相关 tracepoint 里的九个参数标成可为空，并附了一张表，说明每一个在什么时候真的是 `NULL`——一次硬链接、一个永远为空的引用、一个被禁用的内存 cgroup。它的理由值得复述一遍：校验器把没有标注的指针当成"永不为空"，于是把程序里的空值判断当死代码删掉，然后那次穿过它的加载就 oops。修复让校验器保留那次判断，并拒绝一个不判断就解引用的程序。另一条是一份源码审计，主张在那几种 trusted 指针类型上穿过尾部柔性数组的行走并没有被标成"容易缺页"：这些读取不会被改写成免缺页的形式，而且某个 ring buffer helper 内部的一次复制会接受这样的指针。它明确说明目前还没有活的复现。底下的张力正是[本页上次谈免缺页加载时](/ebpf-qa/2026-11-22-probe-mem-smap-range-check-vs-page-fault-fixup/)说过的：证明一个指针可信，和证明穿过它的行走有界，是两件事。当下的实践规则是：如果某个钩子可能传 `NULL`，那个参数就需要可为空的标注，而一个会判断它的程序应当加载在一个"会保留这次判断"的内核上。[那个补丁](https://lore.kernel.org/bpf/20261223025725.4158324-1-alexei.starovoitov@gmail.com/)。

**一条附加规则必须在每一条进来的路上重查。** 一个两补丁的修复关掉了同一条规则的第二条绕行路径，而这条规则本页从另一侧碰过：一个会写自己探针上下文寄存器的程序，只能挂在 uprobe 上，因为 kprobe 的上下文属于一个内核函数。这条规则早先的修复关掉了"程序替换"那条路；tail call 是第二条。程序数组的兼容性检查没有看那个"可写上下文"标志，于是一个可写的程序可以待在不可写程序的数组里，而那个不可写的程序可以挂到 kprobe 上再跳进它——结果可写的程序还是改到了一个被探测内核函数的寄存器。报告里那张三行的"内核接受什么、拒绝什么"的表是其中最清楚的部分。修复把这个标志记在 map 的拥有者上并要求一致，由调用方和被调用方中先被看到的那个来设，这也顺带故意禁止了把可写与不可写程序混在同一个数组里。把它读成一条关于任何附加限制的一般规则：如果这个性质属于程序，那么所有能到达这个程序的路径——直接挂载、程序替换、tail call，以后还会有新的分派机制——都需要同一个判断。[这个修复](https://lore.kernel.org/bpf/20261223045643.55814-1-flyingpeng@tencent.com/)，以及[它所照抄的早先那个](https://github.com/torvalds/linux/commit/611fe4b79af7)。

**校验器在证明循环上变强了，却失去了运行时上限。** 一份带两种架构和一个复现程序的 bug 报告，把新循环分析的代价讲得很具体：一个嵌套计数循环在校验器只处理了 13 条指令之后就被接受，而估算的运行时间是以"几十年"计的，因为那次分析推出来的循环次数只被用来放宽数值范围，从来没有变成一个预算。在 test_run 之下，这个循环触发了软锁死看门狗，而且即便收到致命信号，这个任务也不可被杀掉。它需要 BPF 能力，所以报告诚实地说明这只是特权问题——紧接着给出了对机群真正要紧的两个后果：一个被委托的能力可以让一个容器无限期占住主机的一个 CPU；而一个配置成"软锁死即 panic"或"RCU 停滞即 panic"的主机会把它变成一次重启。它提出的两个修法是谁都猜得到的两种形状：要么像限时循环退出那样给这些回边装上仪表，要么在嵌套循环次数相乘超过迭代器上限时直接拒绝。这正是整个秋天本页反复写的那类"校验器能力"问题的镜像：一个更强的加载时证明并不是一条运行时保证，而旧的、间接的上限（校验器逐次走每一轮循环）本身也同时是一个预算。在它被定下来之前，热路径程序的实践规则是：继续用那些确实带着预算的有界构造。[报告](https://lore.kernel.org/bpf/DU4P194MB2971C07C8BC80D8936112D98A727A@DU4P194MB2971.EURP194.PROD.OUTLOOK.COM/)，以及[那些有界 helper 已经在遵守的每次迭代上限常量](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/bpf.h)。

**拆除时得知道当初用户选了哪把锁。** 一个生命周期修复走到了第五版：内嵌的链表和 rbtree 根可以用一种弹性自旋锁，但释放对象的那条路径只找普通自旋锁，于是当程序选了那把弹性锁时，清理就把两个容器都跳过了。它的后果正是让任何生命周期问题变得难熬的那两条：容器握着再也不会释放的引用，而在拆除之后仍然活着的节点还指向自己原来的拥有者。修复是在"再也没有程序能到达这些根"的那个点上，不拿锁地把两个容器都排空，并加了一个测试：把一个活下来的节点插进一个新的链表和一棵新的 rbtree。如果你把一个容器嵌进 arena 对象并且选了那把弹性锁，那么在这个修复落地之前，对它的根是否被排空，诚实的预期就是"没有"。[这个系列](https://lore.kernel.org/bpf/20261223082353.29507-1-m202672221@hust.edu.cn/)。

**两个小 bug，同一课关于长度的约定。** 两个都是一眼能看完的一行问题。格式化输出的那个 helper 用自己的暂存游标加上字符串格式化函数的返回值来前进，而那个返回值是"这个字符串本来会有多长"，不是"这里存了多少字节"；一个装不下的值会把游标推到结尾之外，剩下的空间变成负数，而因为它是无符号的，于是变成一个巨大的数——结果要么是格式化函数里的一次警告，要么是写到缓冲区之外。让它成为生产问题而不是角落问题的，是其中一种格式在内核打开了行号信息之后会打印源文件名和行号，于是一次普通的栈回溯就可能装不下；修复改为返回一个"空间不足"的错误，包括对最后一个参数——它过去是被静默截断的。第二个是 loader 侧的：一个在加载完之后释放自己那份逐程序校验器日志缓冲区的应用，从 getter 那里仍然被报告回原来那个指针，而且没有任何办法把它清掉；贴出的改动允许把这个引用设成空，并且同时测了"重置"和"那个必须继续失败的情形"。两个讲的是同一种纪律：长度是两边之间的约定，而那个表示"本来会有多长"的返回值，并不等于"这里有多少字节"。[格式化的修复](https://lore.kernel.org/bpf/20261223025837.4159738-1-alexei.starovoitov@gmail.com/)，[loader 的改动](https://lore.kernel.org/bpf/20261223114210.675-1-denghaowen59@gmail.com/)。

**一个子系统把自己贴过的膏药重写了一遍，而且从测试开始。** 今天最大的一系列改动，二十个补丁，在连续一批逐个评审的修复之后，重做了输入设备 BPF 钩子的生命周期与加锁规则。它自己的摘要是最诚实的那种诊断：静态分析不断找出问题，每一个单独的修复看起来都合理，而真正的规律是"修复摞修复"——该用读拷贝更新保护的地方用了串行化——并且没有一个测试覆盖那些正在被修的竞态。于是这个系列先加单元测试，再把报告归成三种原因，全都是生命周期问题，然后去修原因。如果你维护一套年轻的钩子，这就是该瞄准的形状：测试集才是那个修复，代码改动是它的推论。[覆盖信](https://lore.kernel.org/bpf/20261222-wip-hid-bpf-fixes-v1-0-dae7bfb60e48@kernel.org/)。

**窗口里的其他内容，每条一行。** 一个测试在"带锁调试"的内核的持续集成里间歇性失败，因为它的插入循环撞上了限时循环退出——修法是 arena 满了就停止插入，第二个补丁修一个只在另一种架构的 64K 页面上才出现的整数溢出，是测试第一个补丁时发现的。一条评审回复否掉了一个校验器补丁：作者承认真实程序并不需要那个一般情形，而一个更便宜的掩码足以保住需要的界限——关于"多少严格性值得它的复杂度"，这是一个有用的数据点。一个自测修复，处理一个调度器测试里始终无法解析的内核函数引用。一个第五版改动，不再在 read-copy-update 推迟工作之前拿那把调试用的锁。一个 cgroup 统计刷新的系列改用按节点的锁来降低争用，和本篇标题里那把 vmalloc 锁是同一个"一把全局锁、许多 CPU"的形状。还有本页从十一月起一直在跟的那一类数据包内存问题继续出现：好几个以太网卡驱动里的缓冲区界限与拆除修复、零拷贝接收路径上的一个泄漏，以及那个页池泄漏系列的又一版修订。
