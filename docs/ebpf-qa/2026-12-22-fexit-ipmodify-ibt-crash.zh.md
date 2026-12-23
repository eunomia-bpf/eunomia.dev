# 一个 fexit 程序为什么会让启用 IBT 的内核崩溃，只要同一个函数上还挂着 kprobe 或 livepatch？

**简短回答：** 因为两种插桩机制对"怎样到达被跟踪函数"的意见不一致，而在 x86-64 上，其中一方是用一条普通的间接调用去到达那个地址的——而那个地址并不是合法的间接调用目标。`fexit` 或 `fmod_ret` 程序通常会直接调用原函数。当*另一个* ftrace 使用者在同一函数上也会修改指令指针时——一个 livepatch、一个带 post-handler 的 kprobe，或者 `fail_function` 错误注入器——BPF trampoline 会被带着一个标记重建，意思是"通过调用者保存的那个地址去到达函数"，而在 x86 上这就变成了 `call *%rbx`。启用 Indirect Branch Tracking 之后，每一次间接调用都必须落在一条 `ENDBR` 指令上。寄存器里那个地址通常是函数内部第 9 个字节，或者错误注入器自己的那个返回桩，两者都没有 `ENDBR`，于是 CPU 抛出 control-protection 异常，默认行为就是把内核打死。今天在 BPF 邮件列表上发出的一笔补丁把 trampoline 改成*返回*到那个地址——而函数跟踪器自己一直都是这样做的。

## 机制

### 1. trampoline 到达被跟踪函数的两条路

一个只处理返回、或者会修改返回值的 trampoline 必须去调用原函数，因此 BPF trampoline 代码会为它设置两个标记。在 `kernel/bpf/trampoline.c` 里：

```c
	if (tnodes[BPF_TRAMP_FEXIT].nr_nodes ||
	    tnodes[BPF_TRAMP_MODIFY_RETURN].nr_nodes) {
		/* NOTE: BPF_TRAMP_F_RESTORE_REGS and BPF_TRAMP_F_SKIP_FRAME
		 * should not be set together.
		 */
		tr->flags |= BPF_TRAMP_F_CALL_ORIG | BPF_TRAMP_F_SKIP_FRAME;
	}
```

再往下一点，同一个文件里会加上决定下文一切的标记——但只有在别的使用者共享这个函数时才加：

```c
	if (tr->flags & BPF_TRAMP_F_CALL_ORIG) {
		if (tr->flags & BPF_TRAMP_F_SHARE_IPMODIFY) {
			tr->flags |= BPF_TRAMP_F_ORIG_STACK | BPF_TRAMP_F_SKIP_FRAME;
		} else if (IS_ENABLED(CONFIG_DYNAMIC_FTRACE_WITH_JMP)) {
			tr->flags &= ~BPF_TRAMP_F_SKIP_FRAME;
		}
	}
```

`BPF_TRAMP_F_ORIG_STACK` 的含义是：不要跳到函数开头，去函数跟踪器为这次调用留下的那个指令指针处。原因关乎正确性，而不是性能。livepatch 希望未打补丁的任务继续跑旧函数体、已打补丁的任务跑新函数体；kprobe 的 post-handler 希望执行从插桩点之后继续；错误注入器希望干脆跳过函数体。如果 BPF trampoline 跳到旧函数的开头，这三件事就全被它撤销了。

这种共享是函数跟踪器协商出来的，不是各自假设出来的。livepatch、kprobe post-handler 和错误注入器注册时都带上"会修改指令指针"这一类标记，函数跟踪器会在每个调用点上记录这件事。当一个直接调用点（BPF trampoline 的挂接方式）注册在这种调用点之上时，跟踪器会回调 BPF 这一侧，BPF 一侧设置 `BPF_TRAMP_F_SHARE_IPMODIFY` 并返回一个重试码，于是 trampoline 带着新标记被重建。没有这次握手，挂接会被一个 busy 错误拒绝：两个使用者不能同时改写同一地址上的指令指针。

### 2. 这个标记变成一条间接调用

在 x86-64 上，这个标记落成两条指令，今天仍然在原样躺在 `arch/x86/net/bpf_jit_comp.c` 的即时编译器里：

```c
		if (flags & BPF_TRAMP_F_ORIG_STACK) {
			emit_ldx(&prog, BPF_DW, BPF_REG_6, BPF_REG_FP, 8);
			EMIT2(0xff, 0xd3); /* call *rbx */
		} else {
			/* call original function */
			if (emit_rsb_call(&prog, orig_call, image + (prog - (u8 *)rw_image))) {
```

取出保存的返回地址，调用它。`else` 分支值得一看：到达原函数的其他每条路都先经过一个 helper，它先发出调用深度记账，然后发出的是一条直接调用，因此这次调用会经过 return-stack-buffer 那套机制。而 `call *%rbx` 是裸的。今天这笔补丁提出的第二个问题正在这儿：这条裸间接调用绕开了 retpoline 与 call-thunk 机制，也没有被计入调用深度记账，而它的修复版本把这两件事都补了回来。

### 3. 那个地址上到底放着什么

下面的布局决定了这个 bug。一个同时启用 Indirect Branch Tracking 与函数跟踪的内核，会在每个被插桩函数开头放一条 4 字节的落点指令，接着是 5 字节的跟踪调用点：

```text
   0:  f3 0f 1e fa      endbr64
   4:  e8 .. .. .. ..   call <tracing site>
   9:  8d 47 01         ... 函数体从这里继续
```

这两个尺寸都写在内核头文件里：`arch/x86/include/asm/ibt.h` 里的 `ENDBR_INSN_SIZE` 是 4 字节（内核未启用 IBT 时为 0），`arch/x86/include/asm/ftrace.h` 里的 `MCOUNT_INSN_SIZE`——跟踪调用的长度，在 BPF 的 JIT 里也写作 `X86_PATCH_SIZE`——是 5 字节。BPF 的 JIT 想要真正的函数体时，就把两者都加上去：

```c
		if (is_endbr(orig_call))
			orig_call += ENDBR_INSN_SIZE;
		orig_call += X86_PATCH_SIZE;
```

所以一个刚在入口处运行过的跟踪器，它的恢复地址是 `函数 + 4 + 5 = 函数 + 9`——越过落点指令 3 个字节，落在函数体中间，看不到任何 `ENDBR`。而两个最常见的邻居恰恰就把指令指针留在这一处：

- **带 post-handler 的 kprobe。** 基于 ftrace 的 kprobe 处理函数先把指令指针设为插桩地址加 1（模拟断点命中），恢复时再把它设为插桩地址加跟踪调用的长度——注释里写的是"当作那里有 5 字节的 nop"——然后运行 post-handler。这就是 `函数 + 9`。注意 kprobe 代码选择哪一组 operations 只依据一个判断：有没有 post-handler。所以*没有* post-handler 的 kprobe 根本不算修改指令指针者，与它共享函数的 `fentry` 程序会走直接调用那一支。
- **处于过渡状态的 livepatch。** livepatch 的处理函数为已打补丁的任务把指令指针设为新函数；对仍处于未打补丁状态的任务则不动它，也就是留在 `函数 + 9`；对用来撤下补丁的 nop 替换同样不动它，因为在那里设置会造成死循环。它的 operations 注册时带着 `FTRACE_OPS_FL_IPMODIFY`。

补丁自己的测量与这一点吻合：它列出的每一个会出错的场景都涉及 `函数 + 9`——kprobe post-handler 加返回 trampoline、livepatch 关闭时的过渡，以及原子替换补丁的 nop 函数。

### 4. 注入错误那种情况指向的是完全不同的地方

错误注入器真的注入时，根本不恢复执行。它的处理函数先设好返回值，再把指令指针重定向到一个私有桩，定义在 `arch/x86/lib/error-inject.c`：

```asm
	"just_return_func:\n"
		ANNOTATE_NOENDBR "\n"
		ASM_RET
```

那个 `ANNOTATE_NOENDBR` 是在陈述事实：没有落点指令，因为函数跟踪器是靠*返回*到达这里的，不是靠调用。于是一次注入会把一条裸 `ret` 摆在 BPF trampoline 那条 `call *%rbx` 的目标位置上——同样不是合法的间接调用目标，而且这一次和函数自身的布局毫无关系。这就是 bug 会双向出现的原因：注入会发生，不注入也会。

而且注入器即使什么都不注入，也算修改指令指针者。错误注入器注册的是一个带 post-handler 的 kprobe，而正是 post-handler 的存在决定了它使用会修改指令指针的那组 operations，所以只把函数名写进注入器的文件里，就足以让 trampoline 进入 `ORIG_STACK` 那个形态。

### 5. 为什么结果是崩溃而不是一条警告

Indirect Branch Tracking 是 Intel Control-flow Enforcement Technology 里负责"前向边"的那一半：间接调用或跳转的目标若不以 `ENDBR` 开头就出错。内核自己的配置文本里，`X86_KERNEL_IBT` 在带合适工具链的 x86-64 上是 `def_bool y`，所以这是发行版内核的默认值，不是专家选项。

异常处理在 `arch/x86/kernel/cet.c`：

```c
	pr_err("Missing ENDBR: %pS\n", (void *)instruction_pointer(regs));
	if (!ibt_fatal) {
		...
		__warn(__FILE__, __LINE__, (void *)regs->ip, TAINT_WARN, regs, NULL);
		...
		return;
	}
	BUG();
```

`ibt_fatal` 的初值是 true，启动参数 `ibt=warn` 会把它清掉。所以默认行为就是走到 `BUG()`——一次内核死亡，起因看起来只是"一个 BPF 程序加一个调试开关"这种无害组合。带上 `ibt=warn` 时同一件事变成一条警告，这也正是它在测试里可以被计数的原因。报告者从模拟机上取到的调用栈同时给出了异常和它的调用者：

```text
 Missing ENDBR: __x64_sys_nanosleep+0x9/0xf0
 kernel BUG at arch/x86/kernel/cet.c:133!
 RIP: 0010:__x64_sys_nanosleep+0x9/0xf0
  bpf_trampoline_6442538053+0x77/0x121
```

### 6. 为什么"返回到它"就是修复

函数跟踪器从来没有这个问题，因为它从不调用那个地址。它那个保存寄存器的入口在恢复寄存器之后直接返回到保存的值；在本来没有东西调用过它的情形里，它压入一个占位值以保持 return-stack-buffer 平衡。它的汇编自己写着：

```asm
	/*
	 * The above left an extra return value on the stack; effectively
	 * doing a tail-call without using a register. This PUSH;RET
	 * pattern unbalances the RSB, inject a pointless CALL to rebalance.
	 */
```

`ret` 不是间接调用，所以 Indirect Branch Tracking 根本不检查它的目标。这笔补丁把同样的形态搬进 BPF trampoline——压入保存的地址、跳过一段小的再平衡调用、落进那段调用、丢弃多出来的栈槽、返回——顺带让这次调用得到裸 `call *%rbx` 跳过的记账。它接受的代价是最后那次返回一定预测失败，而这个代价可以接受，正因为这个形态只在别的使用者共享该函数时才存在，并没有丢掉什么快速路径。

同一类 bug 在 arm64 上早就用它的 Branch Target Identification 对应机制修好了，就是 commit `738a96c4a8c3`（"bpf, arm64: Fixed a BTI error on returning to patched function"）。这是一个有用的提醒：BPF trampoline 的这种问题通常是按架构出现的，需要逐个架构检查。

有一个变体更糟，而且和上面这些地址无关。在启用 Fine Indirect Branch Tracking 的内核上——由 `FINEIBT` 决定，只要 IBT、编译器侧的控制流完整性以及 retpoline 缓解同时开启它就是 `def_bool y`——函数入口的落点指令会被*下毒*：`ENDBR` 被替换成一条独特的 4 字节 nop，间接调用者被要求改走控制流前导。BPF 的 JIT 对自己的镜像是知道这一点的，并因此拒绝了一个特性：

```c
	/*
	 * FineIBT poisons ENDBR at the entry of a JITed function and expects
	 * indirect callers to go through the CFI preamble instead.
	 */
	return cfi_mode != CFI_FINEIBT;
```

在这种配置下，报告者统计的异常次数是所有配置里最高的，而且包含一些看起来安全的场景：重定向到一个源码里*确实*有落点指令的函数同样出错，因为那个落点已经被下毒了。

## 验证与排查路径

最便宜的复现来自补丁的说明信，需要一台启用 IBT 的 x86-64，以及编译进来的函数错误注入器：

```bash
# 终端 1：让被跟踪函数总是返回错误
echo __x64_sys_nanosleep > /sys/kernel/debug/fail_function/inject

# 终端 2：给 __x64_sys_nanosleep 挂上 fexit 程序
sleep 5
dmesg | grep 'Missing ENDBR'
```

没有修复的内核在这里就会死掉。如果想活着并改为计数，先带 `ibt=warn` 启动：这个参数正是在抛出该异常的那个 CET 文件里解析的。两个细节能让这件事变得可排查而不是神秘。恢复场景报告的地址是 `函数 + 9`，注入场景是注入器的那个桩；而它下面一帧是 BPF trampoline，这告诉你*调用方*是 trampoline，不是被跟踪函数被破坏了。要判断自己是不是踩了这种函数共享，就去看看还有什么挂在同一个函数上：任何覆盖它的 livepatch、任何带 post-handler 的 kprobe（`bpftrace` 这类基于 kprobe 的跟踪器会用到），以及任何被写进注入器文件的函数名。注意注入器文件的效果会一直保留到名字被移除，所以清理时要带一个前导 `!` 再写一次。

第 3 节里的布局论断完全不需要内核就能检查。把一个小函数同时用跟踪调用与分支保护编译出来再反汇编：

```bash
gcc -O1 -pg -fcf-protection=branch -fno-pie -c -o layout.o t.c
objdump -d layout.o | sed -n '/<traced>:/,/^$/p'
```

得到偏移 0 处的 `endbr64` 与偏移 4 处的 5 字节调用，因此函数体从偏移 9 继续。trampoline 自己的那两条指令汇编、反汇编都同一种样子（下面略去了新版本里那段再平衡调用，两种形态正好并排）：

```text
   0:  48 8b 5d 08   mov    0x8(%rbp),%rbx
   4:  ff d3         call   *%rbx
   6:  ff 75 08      push   0x8(%rbp)
   9:  c3            ret
```

新旧两形的全部差别就在这里：旧形调用到一个带 4 字节落点的函数体中间，新形返回到那里。本机没能做内核内的实跑：这台机器的 CPU 支持 Indirect Branch Tracking，但本机既不能加载 BPF 程序，也不能换用不同的 CET 参数重启，所以这台机器上没有复现过内核内的异常——上面引用的复现数字来自报告者，取自一个强制开启该特性的模拟器。

新加的 selftest 是这笔改动的另一半，而它已经引来的自动评审里有两个坑值得知道，即使你从不碰这段代码。测试通过一个按线程的计数器来武装注入，评审指出任何中途发生的系统调用——包括冗长测试模式会做的一次标准输出缓冲写——都可能抢在目标调用之前把这个计数器消耗掉，于是注入落在错误的调用上，断言因一个无关原因失败。第二条是计数器必须在清理路径里*复位*，不能只被消耗，否则下一个测试会继承它。这两条都是故障注入测试的通用规则，不是 x86 的规则。

## 边界

- 这里说的是某一个架构对某一个标记的实现。异常需要 x86-64 上强制启用 IBT：`CONFIG_X86_KERNEL_IBT` 开着，CPU 与固件启用该特性，且内核命令行上没有 `ibt=off`。arm64 有它自己的同形问题，并且早已修好。
- 只有共享函数的 trampoline 受影响。没有"修改指令指针"邻居的返回 trampoline 走直接调用那一支，完全不受影响——这正是 bug 长期隐藏的原因：要有人把 BPF 程序和某个调试或打补丁工具用在*同一个*函数上才会触发。
- 这种组合不算罕见，但也不是常见情形：需要带 post-handler 的 kprobe、livepatch，或注入器里的一条记录；普通 kprobe、普通 fentry、普通 tracepoint 都不在其中。
- 修复不能原样回合化。补丁说明它可原样适用于 6.12 及以后，而 6.1 和 6.6 需要小改，因为它们的调用深度记账 helper 不同。主线今天仍然是那条间接调用，测试也是新的，所以你现在跑的任何一个内核里都还没有这个修复。
- 这笔补丁没有修掉 selftest 故意回避的那件事。测试自己的注释就写着：注入的返回值无法穿过这个 trampoline，无论改动前后，调用方拿到的是任意的值。那是另一个独立问题，selftest 之所以选一个系统调用，正因为它的返回值只回到用户空间。

## References

- [今天发出的补丁集](https://lore.kernel.org/bpf/20261222173018.679096-1-yehoshuapw@gmail.com/) — 报告本身、复现步骤、三种编译器与缓解配置下的前后异常计数，以及稳定版回合化的说明。
- [trampoline 的改动本体](https://lore.kernel.org/bpf/20261222173018.679096-2-yehoshuapw@gmail.com/) — 它替换掉的那两条指令、关于恢复地址的推理，以及 ftrace 的先例。
- [新加的 selftest](https://lore.kernel.org/bpf/20261222173018.679096-3-yehoshuapw@gmail.com/) — 为什么错误注入器即使不注入也算修改指令指针者，以及测试为什么选系统调用。
- [该 selftest 的自动评审](https://lore.kernel.org/bpf/sashiko-outbox-284744@kernel.org/) — 上文引用的两个注入计数器坑。
- [x86 的 BPF 即时编译器](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/net/bpf_jit_comp.c) — 那条带标记的间接调用、直接调用分支、落点指令的算术，以及 FineIBT 的限制。
- [BPF trampoline](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/trampoline.c) — 调用原函数标记在哪里设置、共享标记在哪里变成"用栈上的调用者地址"，以及那次重试握手。
- [函数跟踪器的指令指针记账](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/trace/ftrace.c) — 为什么直接调用者与修改指令指针者必须显式达成一致。
- [保存寄存器的那个 ftrace 入口](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/ftrace_64.S) — 返回到地址的写法，以及修复照抄的那次再平衡调用。
- [kprobe 在这一组文件里的那一半](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/kprobes/ftrace.c) — 恢复地址在哪里设置，以及 post-handler 那一支。
- [kprobe 选择哪一组 operations](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/kprobes.c) — 两组 operations，以及决定用"修改指令指针"那组的唯一判断。
- [错误注入器](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/fail_function.c) — 它的 kprobe 与 post-handler，以及重定向在哪里武装。
- [注入器的返回桩](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/lib/error-inject.c) — 那个没有落点指令的桩。
- [livepatch 的处理函数](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/livepatch/patch.c) — 它的 operations 标记、过渡逻辑，以及 nop 那种情况。
- [control-protection 异常处理](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/cet.c) — 那行打印、致命标志，以及启动参数。
- [头文件里的 Indirect Branch Tracking](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/ibt.h) — 落点指令长度、毒值，以及封装修补的宏。
- [内核配置项](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/Kconfig) — 默认开启的 IBT 项，以及它上面的 FineIBT 项。
- [封装修补这一趟](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/kernel/alternative.c) — 不是间接调用目标的函数，其落点指令在哪里被改成填充。
- [函数跟踪的尺寸常量](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/arch/x86/include/asm/ftrace.h) — 上文每一个偏移都用到的跟踪调用长度。
- [函数错误注入的文档](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/fault-injection/fault-injection.rst) — 复现要写入的那个接口。
- [同一类问题在 arm64 上的修复](https://github.com/torvalds/linux/commit/738a96c4a8c3) — 分支目标等价的那个 bug，在另一个架构上更早被修掉。
- [本补丁恢复其正确调用目标的那笔改动](https://github.com/torvalds/linux/commit/316cba62dfb7) — 引入"用栈上的调用者地址"这条路径的改动。

## 当日社区讨论

**覆盖情况。** 两个接入归档的聊天工作区（合计 3 个允许清单内的频道）通过批准的只读归档读取，同一次探测报告它们在 24 小时窗口内均为 0 条消息，在受限的 7 天窗口内也均为 0 条：是空，就按空报告，而不是当作读不到。两个没有归档的允许清单工作区（合计 10 个频道）仍是**不可访问**——本机那台共享可视化浏览器整轮都没有接受连接，改用的普通浏览器只能打开公开邀请页，而邀请页回答邀请无效或已过期，也没有可用的登录会话。这是覆盖缺口，不是安静的一天。公开的技术者论坛可以通过普通浏览器按时间倒序的列表读到；邮件列表读了公开索引与原始邮件页：索引上共有 49 个讨论串，其中 38 个今天（协调世界时）有过活动，这 38 个里有 27 个与 BPF、XDP 或 AF_XDP 相关。本页的问题就来自这个列表。

**同一个 bug，各在一个架构。** 本页主题是当天最清楚的例子，但当天还单独带着它的另一半：第五版的另一笔改动让 arm64 不再把调用者重复报两次——当内核是用采样层自己填充的寄存器（而非真实异常）构造调用链时。它的历史对任何写栈遍历器的人更有用：某一版用一个处理器模式值来标记这些寄存器，并据此跳过多余的那一帧，结果被否，因为那个模式字段有架构含义，不能借来当自己的标记用；下一版改为在调用方把重复项过滤掉；第五版又回到用调用者自己的帧指针推导。有两条经验可以推广到 `bpf_get_stack` 这类使用者：对硬件有含义的字段不能拿来当你的簿记标记；一套人造的寄存器集合必须显式决定最外层那一帧到底算不算真。这个重复问题在 x86-64 上更早已被修掉，所以同一个内核里，一条栈可能在一个架构上正确、在另一个架构上错。[该系列](https://lore.kernel.org/bpf/20261222204206.847953-1-andrii@kernel.org/)。

**挂接延迟其实是一整段宽限期被压在一只全局锁下。** 一笔单补丁的报告会测算普通 XDP 挂接与卸载的开销并解释得很准确：更新路径要等一个宽限期，确保没有调用者还留在正被重写的 dispatcher 那一半上，而它用的是普通变体，并且是在网络锁持有时等的——于是每一次挂接、每一次带着程序的网卡摘除，都要在全局锁下付出一整段宽限期。在 32 个虚拟 CPU 的客户机上，中位数从挂接约 8 毫秒降到约 0.25 毫秒、卸载从 4 毫秒降到 0.25 毫秒，降幅九成以上，办法是换成网络感知的那个变体，它在该锁已持有时加速宽限期。为什么加速是安全的，这一推理值得留下：读者是在关闭底半部的状态下运行程序的，而加速的宽限期同样会等这个条件。当天紧随其后的后续是一个"x86 上没人看得见"的可移植性失败：两套随机配置、较老编译器的构建报链接错误，补丁要调用的那个 helper 在那些构建里不存在，而补丁的第二版现在也已经发出了。同一类"在我的配置上没问题"的问题，[本页在特性探测必须去读内核返回错误码时遇到过](/zh/ebpf-qa/2026-12-20-feature-probe-with-a-narrow-token/)。[补丁串，含两份构建报告](https://lore.kernel.org/bpf/20261221-feat-xdp-dispatcher-sync-net-v1-1-e0ba1265669f@linux.dev/)。

**一个不断被打补丁贴补丁的子系统把补丁重写了。** 当天最大的一笔系列共 20 个补丁，重做了输入层 BPF 钩子的生命周期与加锁规则，起因是过去几个月里逐条评审过的多个修复。它自己的总结是最诚实的那一种：静态分析不断找出问题，每个单独的修复看起来都合理，而真正的诊断是修复在被堆叠——锁上再叠锁，本该用读拷贝更新守护的地方用了串行化——并且被修复的那些竞态一个测试都没有。它把报告归成三个成因，全都是生命周期问题：一个读写更新守护的存活期相对它保护的设备结束得太早；一块事件缓冲区的分配与释放和设备不一致；设备拆除与仍假设设备活着的钩子在赛跑。它还说明普通用户态测试架具做不到什么——拆除状态之间的竞态无法可靠驱动——于是为这些情形加了内核内单元测试，把用户态测试留给它确实能控制的顺序用例。对任何在驱动子系统里挂钩子的人，这是一条通用警告：只要测试不主动销毁设备，挂在设备钩子上的程序就活得比设备长，而真正会出事的是卸载与拆除赛跑，以及程序回调进一个已经停止的设备。维护者表示假期不干活、评审也欢迎推到一月，所以形态仍可能变化。[该系列](https://lore.kernel.org/bpf/20261222-wip-hid-bpf-fixes-v1-0-dae7bfb60e48@kernel.org/)。

**校验器不断丢掉它本来知道的事实，当天就有三篇补丁在说这件事。** 二十四小时之内三篇投递，再加上前一天的一篇，都在从不同角度描述同一个形态：校验器手里有一个边界，然后在某个本该无关紧要的操作之后把它丢了。把一个标量溢出到栈上、之后通过偏移非常量的指针写入，会丢掉校验器关于那个溢出值所知的一切；一次两边相差已知量的比较，会丢掉那个差；还有一整套在做的系列提议把这些丢掉的边界找回来——交给回调函数的索引、在回调里读的 map 键、只能通过更窄字段读的上下文字段、变偏移下的只读 map 读取，以及若干相关情形。今天的修复配了 selftest，这是这类改动可靠的信号：修复本身很小，真正有意思的是那个过去会被拒绝的程序形态。对被拒绝过两次的读者有两条实际读法。第一，如果常量偏移能过、变偏移不能过，丢信息的是校验器对溢出的处理，不是你的算术——今天可用的写法是在写入*之后*重新证明边界，而不是之前。第二，当天有一篇标题就写成"更多误报清单"的信，并明确说这些补丁会改变校验器的工作方式，这提醒你：你正在绕开的那些规则本身也在被修理。[今天的修复](https://lore.kernel.org/bpf/20261222230743.19188-1-priya13swarn@gmail.com/)，[同一位作者的更多误报清单](https://lore.kernel.org/bpf/20261221233650.4151522-1-priya13swarn@gmail.com/)，[在做的边界系列](https://lore.kernel.org/bpf/20261221231643.4148390-1-priya13swarn@gmail.com/)。

**下一个合并窗口已经落地的东西。** 当天 BPF 的拉取请求被合入，记录它的那封回复重复了维护者写的摘要：新增约九万行、删除两万六千行、四百四十个 commit，其中新增行大约一半在测试里。这个比例值得为按特性清单评估子系统的人说白一点：这个合并窗口里最大的一类工作是"用来证明行为的机器"，这也解释了为什么现在到达的修复常常带着一个"没有它就会失败"的测试——本页讲的改动也一样，把测试和修复放在同一组里发出。[记录](https://lore.kernel.org/bpf/179796339601.1050289.2824880385722238714.git-patchwork-notify@kernel.org/)。

**论坛里那条一直没被回答的问题，以及资料给出的答案。** 论坛唯一那条开放的技术问题仍然无人回答：一个策略程序在六个钩子上管住跨组信号，却发现进程仍能把异步 I/O 信号送到另一个组的任务上，因为投递路径绕过了这六个钩子。公开资料能回答它问的两个问题。它猜测的两个钩子都存在：投递那个声明为整型钩子、默认值 0——也就是可以否决；设置属主那个声明为 void 钩子，所以报告者的直觉是对的：设置那一侧可以记录是谁提出的，但不能拒绝。这个不对称就写在[钩子声明文件](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h)里，因此"设置时记录、投递时判断"是这组钩子被设计成的形状，而不是权宜之计。资料*确实*会给出一条限定的，是报告者问到的执行上下文：内核把异步信号发送路径标注为可能从中断状态到达，所以挂在投递钩子上的程序必须假定自己可能在那里运行，这就排除了任何可睡眠的东西以及在该上下文里不安全的 map 操作。报告者自己贡献的另一条提醒值得重复，因为它两半都是文档化的内核行为，而不是某个工具的怪癖：设备号与 inode 号在用户空间和内核自己的 inode 字段里编码不同，用一种编码建的键，用另一种编码去查会次次落空——在允许名单上会大声拒绝，在拒绝名单上则是静默放行——并且校验器把一个钩子的指针参数视为永不为空，所以针对它写的空指针判断会被当作死代码删掉，连警告都没有。仍未解决的部分确实仍未解决：是否存在一种更简单的门，不需要按文件记录属主是谁。[这条提问，含报告者自己的发现](https://www.reddit.com/r/eBPF/comments/1yk0pac/bpflsm_policing_sigio_sent_through_f_setown/)，以及[钩子声明](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h)，后者正好回答它问出的那两问。

**窗口内的其他内容，各一行。** 一个第四版的修复，处理从 packet socket 零拷贝发送失败时泄漏且永不回收的缓冲区，现在带着一次关于清理路径由驱动哪一侧负责的评审讨论；若干围绕同一 packet socket 内存的驱动改动，其中一个拒绝对从未交给页分配器的内存调用页地址 helper；一处网络改动，让设备重定向一帧时分片的映射状态保持正确；一个请求，要求把跟踪器自己的重复帧记账在展开后的指令流里归一化，使两个等价程序可以逐字节比较；两个架构后端获得另一个后端早已有的带符号扩展加载与存储指令，其中一篇是重发，因为第一版在整个假期无人问津；以及一个两补丁的集合，只保留即时编译后的 classic filter 与子程序的头部，那是"一个已加载的程序到底占多少内存"这个问题的内存记账侧面。这些在窗口内都没有出现会改变程序写法的回复，所以记为观察，不是建议。
