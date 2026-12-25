# 为什么一条跨 cgroup 的 SIGIO 策略在 BPF LSM 里只能等到信号投递时才能裁决，而 fcntl 那道钩子为什么还什么都不知道？

**简短回答：** 因为"异步 I/O 的接收者"是内核记下来、以后在别处执行的一条记录。`F_SETOWN` 写下这条记录；信号则是在某个驱动或终端报告有 I/O 时才发出的，而那条路径根本不会经过进程策略通常挂靠的那个信号权限钩子。所以内核为这件事准备的两个 BPF LSM 钩子，正好按内核自己的文档把职责分开了：记录接收者的那个钩子连返回值都没有，只有投递那个钩子能说"不"。于是一条想按 cgroup 管 SIGIO 的策略，只能"记录"在设置时、"裁决"在投递时，而且它根本没法用那组任务级钩子来表达。粗暴一点的替代办法是直接拒绝那条 `fcntl` 命令——但命令执行前，接收者还没确定，而且内核自己替终端设置接收者的那种情况，压根没有人调用 `fcntl`。

## 从源码看这两条路径

### 1. 设置接收者

`F_SETOWN` 和 `F_SETOWN_EX` 最后都走到同一个写入函数。这条记录保存的是一个 `struct pid`、一个种类，以及发起者当时的凭据：

```c
void __f_setown(struct file *filp, struct pid *pid, enum pid_type type,
		int force)
{
	struct fown_struct *f_owner;

	f_owner = file_f_owner(filp);
	...
	write_lock_irq(&f_owner->lock);
	if (force || !f_owner->pid) {
		put_pid(f_owner->pid);
		f_owner->pid = get_pid(pid);
		f_owner->pid_type = type;

		if (pid) {
			security_file_set_fowner(filp);
			put_cred(f_owner->cred);
			f_owner->cred = get_current_cred();
		}
	}
	write_unlock_irq(&f_owner->lock);
}
```

对策略来说，这里有两个细节要紧。这个钩子只在真正要装入一个接收者时才被调用：清除接收者走的是同一个函数，但传进去的指针是空的，于是钩子根本不会被叫到。另一个是 `force` 决定已有的接收者会不会被覆盖——`F_SETOWN` 是强制覆盖的，而终端层传的是 0，所以通过终端抢占前台进程组时，不会覆盖一次显式的 `F_SETOWN`。

这个安全钩子在声明上是没有返回值的：

```c
LSM_HOOK(void, LSM_RET_VOID, file_set_fowner, struct file *file)
LSM_HOOK(int, 0, file_send_sigiotask, struct task_struct *tsk,
	 struct fown_struct *fown, int sig)
```

就是这一个 `void`，决定了挂在这个钩子上的程序能做什么。调用点把它返回的东西直接丢掉：

```c
void security_file_set_fowner(struct file *file)
{
	call_void_hook(file_set_fowner, file);
}
```

校验器也知道这件事，所以这样的程序退出时它连返回值都不检查：

```c
static bool program_returns_void(struct bpf_verifier_env *env)
{
	...
	case BPF_PROG_TYPE_LSM:
		if (prog->expected_attach_type != BPF_LSM_CGROUP &&
		    !prog->aux->attach_func_proto->type)
			return true;
```

所以"记录"这个钩子只能观察：挂在这里的程序可以把它学到的东西写进 map，仅此而已。这不是疏漏——内核给这个钩子写的注释直说，它的用途就是把接收者的信息存下来，留给后面的投递钩子使用。

### 2. 投递信号

I/O 发生时，这条记录被读出来，权限判断是针对每一个目标任务分别做的：

```c
static inline int sigio_perm(struct task_struct *p,
                             struct fown_struct *fown, int sig)
{
	const struct cred *cred;
	int ret;

	rcu_read_lock();
	cred = __task_cred(p);
	ret = cred_ids_allow_sigio(fown->cred, cred) &&
	      !security_file_send_sigiotask(p, fown, sig);
	rcu_read_unlock();
	return ret;
}
```

这里有两次判断，而且顺序很关键。先做一次凭据检查，比的是设置接收者那一刻存下的凭据——设置者必须是 root，或者它的 uid、euid 必须等于目标任务的 suid 或 uid。这就是为什么同一用户的两个进程之间跨 cgroup 发 SIGIO，内核本来就已经放行：cgroup 归属根本不在这个判断里，任何凭据规则也不会替它加上。然后，只有在这一步之后，才问安全钩子；而那是一个整数钩子，默认值是 0，也就是允许：

```c
int security_file_send_sigiotask(struct task_struct *tsk,
				 struct fown_struct *fown, int sig)
{
	return call_int_hook(file_send_sigiotask, tsk, fown, sig);
}
```

这就是唯一能放更严规则的地方。返回一个负数错误，这个收件人的信号就被丢掉。

同一个函数既服务 SIGURG 也服务 SIGIO，而且一次 I/O 事件可能问钩子两次。如果进程用 `F_SETSIG` 指定了自己的信号，而那个信号排队失败，内核会为普通的 SIGIO 重新跑一遍权限判断，然后改发 SIGIO：

```c
			if (!do_send_sig_info(signum, &si, p, type))
				break;
			/* The fallback signal may have different permissions. */
			if (signum != SIGIO && !sigio_perm(p, fown, SIGIO))
				break;
		}
			fallthrough;	/* fall back on the old plain SIGIO signal */
		case 0:
			do_send_sig_info(SIGIO, SEND_SIG_PRIV, p, type);
```

所以一个会记录信号号的程序，会看到一次事件产生两次调用、两个不同的信号值。裁决要看接收方和文件，不要看信号号。

### 3. 为什么任务级钩子覆盖不到它

进程策略通常挂靠的那条发信号路径，结束在另一个钩子上。`kill` 的最后是这一行：

```c
	return security_task_kill(t, info, sig, NULL);
```

异步 I/O 那条路径永远走不到这里。投递函数读出记录、调用上面那个权限判断函数，所以建立在任务级钩子上的策略——发信号、调度、优先级——根本不在这条路上。这条路上正好只有两个钩子，而上一节已经说明各自能返回什么、不能返回什么。

## 执行上下文，这才是让人意外的部分

内核在钩子自己的注释里就警告过："这个钩子有时是在中断里被调用的。"周围的加锁方式证明了这句话的代价：

```c
void send_sigio(struct fown_struct *fown, int fd, int band)
{
	...
	read_lock_irqsave(&fown->lock, flags);
	...
		rcu_read_lock();
		p = pid_task(pid, PIDTYPE_PID);
		if (p)
			send_sigio_to_task(p, fown, fd, band, type);
		rcu_read_unlock();
	...
	read_unlock_irqrestore(&fown->lock, flags);
}
```

中断是关着的，外面已经套着一层 RCU 读侧临界区，而且代码可能正跑在中断或软中断上下文里。三条结论直接来自这段源码。

**这里不能睡眠。** 允许挂可睡眠程序的钩子是一份写死的名单，这两个钩子都不在里面。所以可睡眠的挂载形式在这里用不了，而且校验器是在加载时说的，不是等运行时才出问题：

```c
	case BPF_PROG_TYPE_LSM:
		/*
		 * LSM progs check that they are attached to bpf_lsm_*() funcs.
		 * Only some of them are sleepable.
		 */
		if (bpf_lsm_is_sleepable_hook(btf_id))
			return 0;
		break;
```

凡是 helper 原型被标成"可能睡眠"的，在非可睡眠程序里一律被拒绝，而这条规则在这里恰恰是决定性的。它在本题上的代价很具体：那个去读另一个任务内存的 helper 就带着这个标记，所以程序在这里完全没法查看收件人的地址空间。普通的读用户内存 helper 还能用，但它们读的是"当前正在运行的人"的内存——也就是那个把 I/O 报告上来的驱动，既不是设置者，也不是收件人。路径解析那个 helper 则被另一条专门规则挡住，而它对这类程序的条件就一句话："这个钩子是否可睡眠"。

**map 里的自旋锁还是能用。** helper 自己的加锁原语在获取锁前后关中断，所以在一处已经持锁、中断已关的上下文里再套用它，是合法的：

```c
NOTRACE_BPF_CALL_1(bpf_spin_lock, struct bpf_spin_lock *, lock)
{
	__bpf_spin_lock_irqsave(lock);
	return 0;
}
```

**归属判断是可用的，而且这正是关键。** 这里的程序拿到的是作为可信指针的目标任务，而且它能用到 cgroup 那组 kfunc：那一组通用 kfunc 注册的入口，正是安全类程序解析 kfunc 时走的那个槽位，所以按 cgroup id 查对象、以及判断是否互为子孙，都能通过加载。这一对就是问"这个收件人是不是在那个 cgroup 里"的干净写法——照例，获取引用的那次查询必须判空、必须释放。

```c
__bpf_kfunc long bpf_task_under_cgroup(struct task_struct *task,
				       struct cgroup *ancestor)
{
	long ret;

	rcu_read_lock();
	ret = task_under_cgroup_hierarchy(task, ancestor);
	rcu_read_unlock();
	return ret;
}
```

它的文档也缩小了范围：这个判断只按默认层级的子孙规则走。

有一个坑属于"当前任务的 cgroup id"这个 helper，而它确实从这类程序可达。它报告的是 `current` 所在的 cgroup，而在投递时刻，`current` 是恰好把这次 I/O 收尾的那个人——常常是内核线程或中断处理，既不是设置者，也不是收件人。要记录设置者的 cgroup，就该在"记录"那个钩子里做，那里的 `current` 才真的是调用 `fcntl` 的进程。

## 验证路径

1. **先确认这个钩子能挂。** 挂在一个内核已经关掉的钩子上，或者挂在一个不属于可挂载函数名单的名字上，加载就会被拒绝，而且报错里会点出目标名字。这两个钩子都在可挂载名单里，也都不在禁用名单里，所以挂载应该成功。
2. **证明"记录"钩子没有否决权。** 在它上面挂一个返回负数错误的程序，然后跑一个设置接收者、期望 `fcntl` 失败的程序。它不会失败——返回值被丢掉了两次，一次在调用点，一次因为校验器对"返回 void 的程序"不检查退出值。这个实验能一锤定音地说明这个钩子的用途。
3. **证明投递钩子真有否决权。** 在投递钩子上挂一个无条件返回负数错误的程序。装上 `O_ASYNC` 之后，只要钩子还挂着，信号就不再到达。因为裁决是按收件人逐个做的，如果接收者是一个终端前台进程组或一个进程组，你会看到它的每个成员都被挡下。
4. **检查"一次事件两次调用"。** 用 `F_SETSIG` 指定一个私有信号，把信号队列灌满，然后记录信号号。一次事件出现两次调用、第二次带的是普通 I/O 信号，这是文档里写明的回退，不是程序的 bug。
5. **检查你用来做键的那个身份。** 促成这一页的那份报告发现，所有 map 查找都落空，因为一次设备号比较跨了两种编码——一边是 inode 所属超级块的内部值，另一边是 `stat` 调用返回的那个数。在内核内部，设备号是把主号左移二十位拼出来的：

```c
#define MINORBITS	20
#define MKDEV(ma, mi)	(((dev_t)(ma) << MINORBITS) | (mi))
```

而 `stat` 调用返回给用户空间的那个数，是同一对数字的另一种 packing：

```c
static __always_inline u32 new_encode_dev(dev_t dev)
{
	unsigned major = MAJOR(dev);
	unsigned minor = MINOR(dev);
	return (minor & 0xff) | (major << 8) | ((minor & ~0xff) << 12);
}
```

只朝一个方向做转换，或者干脆按扩展属性风格那套 stat 接口分开报告主号、次号来比较；并且把"查不到"这一支做成响亮的：白名单里查不到是一次看得见的拒绝，黑名单里查不到是一次悄悄放行的许可。
6. **留意那个永远不会来的接收者。** 既然清除接收者不会调用"记录"钩子，一张按文件做键的 map 就得自己负责收尾。释放钩子是存在的，也可以挂在这里，正是为这件事准备的；它同样是一个 void 钩子，同样不可睡眠。

## 边界

"记录"钩子告诉你谁在设置接收者，并通过他告诉你这次请求来自哪个 cgroup；"投递"钩子告诉你信号会送给谁。没有任何东西以某种能在两者之间携带的形式告诉你接收者是谁，所以策略只能自己维护状态——而上面已经说了这份状态会在两种情况下变陈旧：接收者被清除时不会调用任何钩子，以及终端层自行认领接收者时压根没有一次 `F_SETOWN`。

粗暴的替代办法是去管 `fcntl` 命令本身——安全钩子能在命令执行之前就看到它：按号拒绝那两条设置接收者的命令，新的接收者就装不上来。这两个命令号请从你目标架构的用户空间头文件里读，别写死——普通形式在通用定义里的号，和好几种架构各自用的号并不相同，而扩展形式在这些架构之间倒是一致的。当目标是"这个 cgroup 不许往外发异步 I/O 信号"时，这是个真正的答案；当目标是按收件人裁决时，它就是错的答案，因为这条命令根本不携带收件人，而终端在内核侧认领接收者的那次，也不是谁调用的 `fcntl`。

程序能不能从接收者记录走回文件，是另一个问题。这条记录确实为安全模块带了一个文件指针，内核的注释也说文件总能从它拿到。但一个 BPF 程序能不能跟随一个普通结构体指针，取决于内核把哪些指针类型登记为可以安全穿行，而这份名单是会变的；请在你实际部署的内核上量一次，不要假设。走不通的地方，就用你在设置时刻抓到的那个身份去做 map 的键。

最后，钩子名单本身正在讨论中。有一个待审的补丁系列提出一种在官方名单之外新增安全式钩子的办法，好让 BPF 覆盖经典名单够不到的那些 API。如果你需要的边界今天还没被覆盖，那个讨论就是要定下来的地方。

## 参考资料

- [保存这条记录的文件层](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/fs/fcntl.c) — 接收者写入函数、凭据判断、逐收件人的投递，以及回退信号。
- [接收者记录本身](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/fs.h) — 它的字段、保护它们的锁，以及给安全模块用的文件反向指针。
- [钩子声明](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h) — 记录钩子声明为 void 钩子，投递钩子声明为默认值 0 的整数钩子。
- [安全框架的调用点](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/security/security.c) — void 与整数两种分发宏，以及点明中断上下文、并说明"先记录后裁决"这一用意的注释。
- [钩子之前那条凭据规则](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/cred.c) — root 或 uid 匹配的检查，它本来就已放行同用户投递。
- [能力模块](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/security/commoncap.c) — 这两个钩子在那里都没有实现，所以它不贡献任何基线拒绝。
- [走另一个钩子的信号路径](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/signal.c) — 异步 I/O 不走的那次权限调用。
- [安全程序的挂载规则](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/bpf_lsm.c) — 可挂载、禁用、可睡眠、不可信、void 这几份钩子名单，以及可睡眠判断。
- [校验器这一侧](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) — void 程序规则、可睡眠挂载的拒绝，以及对可能睡眠 helper 的拒绝。
- [kfunc 标志的规则](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/bpf/kfuncs.rst) — 获取型、可空、引用计数可选的 kfunc 分别对调用方要求什么。
- [cgroup 的 kfunc 与基础 helper 表](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/helpers.c) — 归属判断、cgroup 查询、map 自旋锁，以及当前任务 cgroup 那个 helper。
- [kfunc 名单如何对各类程序开放](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) — 安全类程序解析 kfunc 时经过的"程序类型到槽位"映射。
- [加载器使用的段名](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/libbpf.c) — 普通与可睡眠两种安全挂载形式及其标志。
- [设备号的两种编码](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/kdev_t.h) 与 [重新打包它的 stat 层](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/fs/stat.c) — 内核内部的二十位 packing 与用户空间那套并不相同。
- [终端认领接收者的地方](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/tty/tty_io.c) — 一次非强制的接收者设置，背后没有任何 `fcntl`。
- [命令号](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/asm-generic/fcntl.h) — 两条设置接收者的命令，以及三种接收者种类。
- [待审的钩子扩展系列](https://lore.kernel.org/bpf/20260831110934.241898-1-a.s.protopopov@gmail.com/) — 让安全程序挂到官方名单之外钩子上的提案。

## 今天的社区讨论

**覆盖情况。** 六份允许清单里的社区，今天有两份能正常读到内容，两份读到了但确实是空的，两份无法访问。两份有归档授权的聊天工作区（三个白名单频道）是通过批准的只读归档读取的；两个连接都报告 24 小时窗口内零条消息，收紧的七天窗口内也是零条，所以这里按"空"报告，而不是"没读到"。两份没有归档的白名单聊天工作区（十个频道）仍然**无法访问**：它们的公开加入页面回答"邀请无效或已过期"，未登录会话看不到任何频道内容——这是一个覆盖缺口，不是"没人说话"。公开邮件列表和公开的技术人员论坛今天都正常读到。上面这个问题来自技术人员论坛，而且它至今没有答案；下面更宽的简报来自邮件列表。

**关于指针"可空"的证明，并不等于关于长度的证明。** 当天最有迁移价值的一条，是一个两补丁的修复，针对的是"参数被声明为可空缓冲区、旁边跟着一个长度"的 helper 参数。字面量空指针配正长度本来就被拒绝，但一个*有类型的*可空指针配正的、或者仅仅是可能为正的 length 却被接受，因为在匹配参数类型时可空标记被抹掉了，随后做边界检查时就像这个指针已经确定有效一样。修复要求：只要长度参数可能非零，就必须证明指针非空，同时刻意保留一个历史例外，留给那种只为查询大小而存在的调用形状。作为规则来读：当一对参数隐含一份约定时，检查器必须拒绝*违反约定的那件事*，而不是它的某一种写法，否则下一种写法就是一个新的 bug 类别。这套补丁上自动化的评审那一遍只提了一条风格意见，这本身就是"逻辑本身没争议"的一个不错信号。[补丁系列](https://lore.kernel.org/bpf/20261224232846.904025-1-xyx2021@mail.ustc.edu.cn/)

**同一个证明缺口，往下了一层，拿到了一条 ack。** 一个配套修复把两个文件系统与内存管理 tracepoint 里的九个参数标成可空，并给出一张表，逐项写明它们各自什么时候真的是空——一个新名字是硬链接、某个引用永远为空、某个 memory cgroup 被关掉。它的理由很值得重复一遍：校验器把没标注的指针当成永不为空，于是把程序自己写的判空当成死代码删掉，紧接着那次取值就 oops。修复让校验器保留这个判断，并拒绝一个不做判空就解引用的程序。今天它收到了一条认可，所以这个方向——把可空性编进类型，别在散文里争论——看起来是定下来了。[那条评审](https://lore.kernel.org/bpf/ay2hFeYQtephMTMb@krava/)

**一次不带错误码的回滚，是最糟的一种"成功"。** 一行修复让 struct_ops 的 map 更新诚实起来。更新路径要求用户传入值里的模块指针是 0，并由内核自己填上；当调用方给了一个非零值时，代码把 map 恢复成初始状态，却返回了一个非负值，因为那个错误变量里还是早前空洞检查留下的 0，或者更早一次成员访问留下的正数。于是调用方被告知 map 已经装好，而内核刚刚把它回滚了。给所有写校验循环的人两条教训：回滚和失败必须是同一个决定；一个含义是"消耗了多少字节"的正返回值，不能拿来当错误位用。[这个修复](https://lore.kernel.org/bpf/20261224123152.1241512-1-congnt264@gmail.com/)

**一个只会变大的偏移，必须在上游处限界。** 一个带复现和 hex dump 的网络修复，说明一个没限界的每包计数器怎么变成信息泄漏。每弹出一个 VLAN 头就把媒体访问偏移推进固定大小，而没有任何地方数弹出次数：这个偏移只有十六位宽，所以被弹出足够多次之后它回卷成 0，而数据指针还远远停在缓冲区起点之外。于是一次随后的上行调用报告的长度超过了帧尾，并把前面的堆内容一起带了出去——dump 里能看到一个指针和一个来自已释放流控对象属性，都不是包内容。这件事同样值得 BPF 读者注意的地方在于：修复之所以把限界放在产生处，正是因为这样也能覆盖 BPF 侧那个弹出 helper。同一类问题更早那次修复限的是*收包*入口，而报告明确列出两条绕开它的来路：一条从发送侧进入的路径，以及一步不经过任何网络设备的重循环。给一个计数器限界，要限在它被递增的地方，而不是只限在它被检查的地方。[那份报告](https://lore.kernel.org/bpf/20261224200247.3827792-1-xmei5@asu.edu/)

**一个今天用不上的校验器变量，照样烧掉一次运行。** 一个很小的修复给一个类型标识符加了初始化：这个变量只在字段是"指向结构体的指针"时才被赋值，其他情况下它是未初始化就被传下去的。那种情况下没人读它，所以什么都没坏——但内存状态检查器会报它，而修复只有一个字符。有用的是它的配对方式：同一文件里的姊妹函数早就初始化了同一个变量，所以正确写法靠读邻居就能发现。[这个修复](https://lore.kernel.org/bpf/20261224181410.1823124-1-omermetekaya0@gmail.com/)

**昨天的死锁有了评审方的回音。** 昨天这一页报告的那个异步套接字选项 helper 修复——一次加固复制检查走到一个在软中断上下文里并不安全的 vmalloc 查表的锁——今天收到一条回复，读的就是那圈保护本身，引用了被包住的各个层级，以及"这个 helper 从不访问用户内存"这条理由。修复本身没有变化，所以这一条仍然是它通用规则的提醒：一次复制"多长出一次检查"，在被转换那个函数的每一个调用方的源码里都是看不见的，所以要在转换*之前*枚举这些调用方和它们的上下文，而不是之后。[那条回复](https://lore.kernel.org/bpf/16bfe962-b065-41da-9932-5bf7814405ff@linux.dev/)

**大家在造什么，又在问什么。** 公开技术人员论坛最近的内容以小系统工具为主，而且明显偏向 agent 负载，不是调试提问：这一页所回答的那个异步 I/O 权限策略；一个内核级守卫，它把失控的 agent 进程树原地冻住并封一份取证快照，而不是直接杀掉；一个通过设备 ioctl 路径上的函数入口程序，把加速器调用归因到发起它的 pod 的工作；还有一个录制工具的新版本，卖点正是它的录制能在自己的目录被删掉之后活下来。那里有两条技术线索还没有结论，而且都是这一页存在的理由那一类：上面那个异步 I/O 策略问题，以及在一个传递文件描述符、被普通读写与输入输出复用共用的发送路径上，能不能对*单个*对象做裁决——这问的是"存在哪个钩子"，而不是"程序怎么写"。这两条都早于今天，所以这一页把它们当作尚未解决的问题，而不是当作当天的讨论。
