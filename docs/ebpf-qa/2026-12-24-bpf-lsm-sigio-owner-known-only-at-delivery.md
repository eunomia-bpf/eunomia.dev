# Why does a cross-cgroup SIGIO policy in BPF LSM have to judge at delivery, and what can the fcntl hook not know yet?

**Short answer:** because an asynchronous-I/O owner is a record the kernel keeps and acts on later, somewhere else. `F_SETOWN` writes that record; the signal is sent when some driver or tty reports I/O, on a path that never passes through the signal-permission hook a process policy usually sits on. So the two BPF LSM hooks that exist for this — the one that records the owner and the one that delivers — split the job exactly the way the kernel documents it: the recording hook returns nothing at all, and only the delivery hook can say no. A policy that wants per-cgroup SIGIO rules therefore has to *record* at set time and *judge* at delivery time, and it cannot express itself in the task-level hooks at all. The blunt alternative — refusing the `fcntl` command — sees the command before the owner is known, and it misses the case where the kernel sets the owner by itself.

## The two paths, from the source

### 1. Setting the owner

Both `F_SETOWN` and `F_SETOWN_EX` reach the same writer. The value the record keeps is a `struct pid`, a kind, and the credentials of whoever asked:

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

Two details matter for a policy. The hook runs only when a real owner is being installed: clearing one goes through the same function with a null pointer, and then the hook is not called at all. And `force` decides whether an existing owner is replaced — `F_SETOWN` forces, while the tty layer passes zero, so a foreground process group claimed through the terminal never overwrites an explicit `F_SETOWN`.

The security hook here is declared without a return value:

```c
LSM_HOOK(void, LSM_RET_VOID, file_set_fowner, struct file *file)
LSM_HOOK(int, 0, file_send_sigiotask, struct task_struct *tsk,
	 struct fown_struct *fown, int sig)
```

That single word decides what a program attached to the first hook can do. The call site discards whatever it returns:

```c
void security_file_set_fowner(struct file *file)
{
	call_void_hook(file_set_fowner, file);
}
```

And the verifier knows this, so it does not even check the exit value of such a program:

```c
static bool program_returns_void(struct bpf_verifier_env *env)
{
	...
	case BPF_PROG_TYPE_LSM:
		if (prog->expected_attach_type != BPF_LSM_CGROUP &&
		    !prog->aux->attach_func_proto->type)
			return true;
```

So the recording hook is observe-only: a program attached there can save what it learns into a map, and nothing more. That is not an oversight — the kernel's own comment for that hook states its purpose is to save owner information for *later* use by the delivery hook.

### 2. Delivering the signal

When I/O happens, the record is read back, and the permission decision is made per target task:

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

Two things happen here, in this order. First a credential test against the credentials saved at set time — the setter must be root, or its uid or euid must be the target's suid or uid. That is why a cross-cgroup `SIGIO` between two processes of the same user is already allowed by the kernel: cgroup membership is not part of this test, and no credential rule will ever add it. Then, and only then, the security hook is consulted, and it is an integer hook whose default is zero, meaning allow:

```c
int security_file_send_sigiotask(struct task_struct *tsk,
				 struct fown_struct *fown, int sig)
{
	return call_int_hook(file_send_sigiotask, tsk, fown, sig);
}
```

This is the one place a tighter rule can live. Returning a negative error drops the signal for that recipient.

The same function is used for `SIGURG` as well as `SIGIO`, and one I/O event can consult the hook twice. If the process asked for a private signal with `F_SETSIG` and that signal cannot be queued, the kernel re-runs the permission test for plain `SIGIO` and then sends that instead:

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

A program that logs the signal number will therefore see one event produce two calls with different values. Judge on the recipient and the file, not on the signal number.

### 3. Why the task hooks cannot cover it

The signal-sending path that a process policy usually attaches to ends at a different hook. From `kill`:

```c
	return security_task_kill(t, info, sig, NULL);
```

The asynchronous-I/O path never reaches that line. `send_sigio()` reads the record and calls the permission helper above, so a policy built on the task-level hooks — killing, scheduling, priority — is simply not on this road. There are exactly two hooks on the road, and the section above shows what each one can and cannot return.

## The context, which is the surprising part

The kernel warns about it in the hook's own comment: "this hook is sometimes called from interrupt". The locking around it confirms what that costs:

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

Interrupts are off, an RCU read-side section is already held, and the code may be running in interrupt or softirq context. Three consequences follow directly from the source.

**It is not sleepable.** The set of hooks that accept a sleepable program is written out explicitly, and neither of these two hooks is in it. So the sleepable attach form is not available here, and the verifier says so at load time, not at run time:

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

Anything whose helper prototype is marked as possibly sleeping is refused in a program that is not sleepable, and that is the decisive rule here. What it costs on this hook is specific: the helper that reads another task's memory is marked as possibly sleeping, so a program here cannot inspect the recipient's address space at all. The ordinary user-memory reads still work, but they read the memory of whoever is running, which is the interrupting driver and not the party the policy is about. The path-resolution helper is blocked by a rule of its own, whose condition for this program type is simply "the hook is sleepable".

**A map spin lock is still fine.** The helper's own lock primitive disables interrupts around the acquisition, so nesting it inside this already-locked, interrupts-off context is well formed:

```c
NOTRACE_BPF_CALL_1(bpf_spin_lock, struct bpf_spin_lock *, lock)
{
	__bpf_spin_lock_irqsave(lock);
	return 0;
}
```

**Membership tests are available, and they are the point.** A program here has the target task as a trusted pointer, and it can reach the cgroup kfuncs: the generic kfunc set is registered under the same hook slot that a security program resolves to, so a lookup by cgroup id and a descendant test both load. That pair is the clean way to ask "is this recipient inside that cgroup?" — with the usual obligation that a lookup which acquires a reference must release it, and must be null-checked.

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

Its documentation narrows it: the test follows the descendant rules of the default hierarchy only.

One trap belongs to the current-task cgroup helper, which is reachable from this program type. It reports the cgroup of `current`, and at delivery time `current` is whoever happened to finish the I/O — often a kernel thread or an interrupt handler, not the setter and not the recipient. Recording the setter's cgroup belongs in the recording hook, where `current` really is the process calling `fcntl`.

## Verification path

1. **Confirm the hook is attachable at all.** A program attached to a hook the kernel has switched off, or to a name that is not one of the attachable functions, is rejected at load with a message that names the target. Both of these hooks are in the attachable set and neither is in the disabled set, so an attach should succeed.
2. **Prove the recording hook cannot veto.** Attach a program there that returns a negative error, then run a program that sets an owner and expects `fcntl` to fail. It will not fail, because the value is discarded twice over — at the call site and by the verifier's void-program rule. This is the experiment that settles what the hook is for.
3. **Prove the delivery hook does veto.** Attach a program to the delivery hook that returns a negative error unconditionally. With `O_ASYNC` armed, the signal stops arriving while the hook is attached. Because the verdict is per recipient, a program that owns a terminal or a process group as owner will observe the drop for each member.
4. **Check the double call.** Arm a private signal with `F_SETSIG`, fill the signal queue, and log the signal number. Two calls for one event, the second with the plain I/O signal, is the documented fallback and not a bug in the program.
5. **Check the identity you key on.** The report that prompted this page found every map lookup missing because a device number was compared across the two encodings — the inode's super-block value on one side, the number a `stat` call returned on the other. Inside the kernel a device value is built with the major shifted by twenty bits:

```c
#define MINORBITS	20
#define MKDEV(ma, mi)	(((dev_t)(ma) << MINORBITS) | (mi))
```

The value a `stat` call returns is a different packing of the same pair:

```c
static __always_inline u32 new_encode_dev(dev_t dev)
{
	unsigned major = MAJOR(dev);
	unsigned minor = MINOR(dev);
	return (minor & 0xff) | (major << 8) | ((minor & ~0xff) << 12);
}
```

Convert in one direction only, or compare major and minor as the extended attribute-style stat interface reports them, and make the missing-lookup branch loud: a miss in an allow list is a visible denial, a miss in a deny list is a silent permission.
6. **Watch for the owner that never arrives.** Since clearing an owner does not run the recording hook, a map keyed by file needs its own teardown. The release hook exists and is attachable for that purpose; it is also a void hook, and it is not sleepable either.

## Limitation

The recording hook tells you who is setting the owner and, through them, which cgroup the request came from; the delivery hook tells you who would receive the signal. Nothing tells you the owner in a form you can carry between them, so a policy is forced to keep its own state, and that state can go stale in the two ways above — an owner cleared without a hook call, and an owner claimed by the terminal layer without a `F_SETOWN` at all.

The blunt alternative is to police the `fcntl` command itself, which is visible to a security hook before the command runs: refuse the two owner-setting commands by number, and no new owner can be installed. Read those numbers from the user-space header of the architecture you target rather than hard-coding them — the generic value for the plain form differs from the ones several architectures use, while the extended form keeps one number across them. That is a real answer when the goal is "no asynchronous I/O signals out of this cgroup", and a wrong one when the goal is per-recipient, because the command carries no recipient at all and the kernel-side owner claim by a tty is not an `fcntl` anyone called.

Whether a program can walk from the owner record back to the file is a separate question. The record does carry a file pointer for security modules, and the kernel's comment says the file is always reachable from it. Following a plain struct pointer through a BPF program, however, depends on which pointer types the kernel has registered as safe to traverse, and that list changes; measure it on the kernel you deploy instead of assuming it. Where it does not work, key your map on the identity you captured at set time.

Finally, the hook set itself is under discussion. A pending series proposes a way to add security-style hooks outside the official list, so that BPF can cover APIs the classic list does not reach. If a needed boundary is not covered today, that discussion is where it will be settled.

## References

- [The file layer that keeps the record](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/fs/fcntl.c) — the owner writer, the credential test, the per-recipient delivery, and the fallback signal.
- [The owner record itself](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/fs.h) — the fields, the lock that protects them, and the file backpointer for security modules.
- [The hook declarations](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/lsm_hook_defs.h) — the recording hook as a void hook, the delivery hook as an integer hook with a default of zero.
- [The security framework call sites](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/security/security.c) — the void and integer dispatch macros, and the comment that names the interrupt context and the intended set-then-judge pattern.
- [The credential rule applied before the hook](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/cred.c) — the root-or-matching-ids test that already permits same-user delivery.
- [The capability module](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/security/commoncap.c) — no implementation of either hook, so nothing there contributes a baseline denial.
- [The signal path that uses the other hook](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/signal.c) — the permission call asynchronous I/O does not take.
- [The attach rules for security programs](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/bpf_lsm.c) — the attachable, disabled, sleepable, untrusted, and void hook sets, and the sleepable test.
- [The verifier side](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/verifier.c) — the void-program rule, the sleepable-attach rejection, and the possibly-sleeping helper refusal.
- [The kfunc flag rules](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/bpf/kfuncs.rst) — what an acquiring, nullable, and reference-count-optional kfunc requires of its caller.
- [The cgroup kfuncs and the base helper table](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/helpers.c) — the membership test, the cgroup lookup, the map spin lock, and the current-task cgroup helper.
- [How kfunc sets are opened to each program type](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/kernel/bpf/btf.c) — the program-type to hook-slot mapping a security program resolves through.
- [The section names a loader uses](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/tools/lib/bpf/libbpf.c) — the plain and sleepable security attach forms and their flags.
- [The device-number encodings](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/kdev_t.h) and [the stat layer that repacks them](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/fs/stat.c) — the twenty-bit kernel packing and the user-space packing that do not match.
- [The terminal owner claim](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/tty/tty_io.c) — a non-forcing owner set with no `fcntl` behind it.
- [The command numbers](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/asm-generic/fcntl.h) — the two owner-setting commands and the three owner kinds.
- [The pending hook-extension series](https://lore.kernel.org/bpf/20260831110934.241898-1-a.s.protopopov@gmail.com/) — the proposal to attach security programs to hooks outside the official list.

## Community discussion today

**Coverage.** Two of the six allowlisted communities were readable today through content, two were read and genuinely empty, and two were inaccessible. The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive; both connections reported zero messages in the 24-hour window and zero in the bounded seven-day window, so they are reported as empty, not as unread. The two allowlisted chat workspaces with no archive (ten channels) stayed **inaccessible**: their public join pages answered that the invitation is invalid or expired, and no channel content was reachable without a signed-in session — a coverage gap, not a quiet channel. The public mailing list and the public practitioner forum were both read normally. The question above came from the practitioner forum, where it is still open; the wider briefing below comes from the mailing list.

**A proof about a pointer being optional is not a proof about the length.** The most transferable item of the day is a two-patch fix for helper arguments that are declared as a maybe-null buffer next to a length. A literal null pointer with a positive length was already rejected, but a *typed* nullable pointer with a positive — or merely possibly positive — length was accepted, because the nullable mark is dropped while the argument types are being matched, and the bounds check then runs as if the pointer were known good. The fix enforces a non-null proof whenever the size argument can be non-zero, and deliberately keeps one historical exception for the call shape that exists only to ask for a size. Read as a rule: when an argument pair has an implied contract, the checker must reject the *contract*, not each spelling of it, or the next spelling becomes a new bug class. An automated review pass on the same patch produced only a style note, which is a fair signal that the logic itself was not in dispute. [The patch set](https://lore.kernel.org/bpf/20261224232846.904025-1-xyx2021@mail.ustc.edu.cn/)

**The same proof gap, one layer down, drew an ack.** A companion fix marks nine tracepoint arguments in two filesystem and memory-management tracepoints as nullable, with a table of when each one genuinely is null — a new name that is a hard link, a reference that is always null, a memory cgroup that is disabled. Its reasoning is the one worth repeating: the checker treats an unannotated pointer as never null, so it deletes the program's own null check as dead code, and the load through it then faults. The fix makes the checker keep the check and reject a program that dereferences without it. Today it drew an acknowledgement, so the direction — encode nullability in the type, do not argue it in prose — looks settled. [The review](https://lore.kernel.org/bpf/ay2hFeYQtephMTMb@krava/)

**A reset without an error code is the worst kind of success.** A one-line fix makes a struct_ops map update fail honestly. The update path requires the module pointer inside the user-supplied value to be zero and fills it in itself; when a caller handed it a non-zero value, the code left the map in its initial state but returned a non-negative value, because the error variable still held either zero from an earlier hole check or a positive value from an earlier member visit. So the caller was told the map was installed while the kernel had just rolled it back. Two lessons for anyone writing a validator loop: reset and failure must be one decision, and a positive return from a helper that means "bytes consumed" cannot be reused as an error slot. [The fix](https://lore.kernel.org/bpf/20261224123152.1241512-1-congnt264@gmail.com/)

**An offset that only grows needs a bound at its producer.** A networking fix with a reproducer and a hex dump shows how an unbounded per-packet counter becomes an information leak. Each VLAN pop advances the media-access offset by a fixed size and nothing counts the pops: the offset is sixteen bits wide, so a frame popped enough times wraps it to zero while the data pointer stays far past the buffer start. A following upcall then reports a length past the end of the frame and carries heap content in front of it — the dump shows a pointer and an attribute from a freed flow-action object, not packet bytes. What makes this a BPF concern as well is that the fix bounds the growth at the producer precisely because that also covers the BPF-facing pop helper. The earlier fix for the same class bounded the *receive* entry point, and the report is explicit about the two ways in that bypass it: a transmit-side path and a recirculation step that never visits a network device. Bound a counter where it is incremented, not only where it is checked. [The report](https://lore.kernel.org/bpf/20261224200247.3827792-1-xmei5@asu.edu/)

**A checker variable that is unused today still costs a run.** A tiny fix initializes a type identifier that is only set when a field is a pointer to a struct, and is passed along uninitialized otherwise. The value is not read in that case, so nothing broke — but the memory-state checker reports it, and the fix is one character. The useful part is the pairing: the sibling function in the same file already initializes the same variable, so the correct shape was discoverable by reading the neighbours. [The fix](https://lore.kernel.org/bpf/20261224181410.1823124-1-omermetekaya0@gmail.com/)

**Yesterday's deadlock has a reviewer's follow-up.** The asynchronous socket-option helper fix reported here yesterday — a hardened copy check reaching a vmalloc lookup whose lock is not safe from softirq context — drew a reply today that reads the guard itself, quoting the wrapped levels and the reasoning that the helper never touches user memory. Nothing in the fix changed, so the item stays a reminder of its general rule: a copy that gains a check is invisible in the source of every caller of the function being converted, so enumerate those callers and their contexts before the conversion, not after. [The reply](https://lore.kernel.org/bpf/16bfe962-b065-41da-9932-5bf7814405ff@linux.dev/)

**What practitioners are building, and what they ask.** The public practitioner forum's recent items were dominated by small systems tools aimed at agent workloads rather than by debugging questions: the asynchronous-I/O permission policy this page answers, a kernel-level guard that freezes a runaway agent process tree in place and seals a forensic snapshot instead of killing it, an effort to attribute accelerator calls to the pod that made them through a function-entry program on the device ioctl path, and a recording tool whose new release is about keeping a capture alive after its directory is deleted. Two technical threads there are still unresolved, and both are the kind this page exists for: the asynchronous-I/O policy question above, and whether a per-object verdict can be attached at all on the descriptor-passing send path shared by ordinary and input-and-output system calls — a question about which hook exists, not about how to write the program. Both predate today, which is why this page treats them as open questions rather than as same-day discussion.
