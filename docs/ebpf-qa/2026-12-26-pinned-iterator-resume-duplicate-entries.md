# Why does cat of a pinned BPF iterator print some entries twice, and what must a resume path remember that a bucket number does not?

**Short answer:** because a BPF iterator is read many times, not once, and the target's `start` method runs again at the beginning of every read that needs new data. Its only input is the object position, so a target that remembers its place as a *bucket number* cannot resume in the middle of a bucket — it restarts that bucket and hands out its first element a second time. The sockhash iterator had exactly that shape, and a patch posted today fixes it by remembering the *key* to resume from. The same day, a second patch fixed a different violation of the same contract in the dmabuf iterator, where `start` did trust the position, but the position had never been advanced for the first object.

## The symptom, in numbers

Pin a sockhash iterator whose program prints one short line per element, and read it:

```text
elements    lines before    lines after
    1024            1025           1024
    4096            4098           4096
   16384           16401          16384
```

Nothing is wrong with the data and nothing is wrong with the program: every map element is visited, and the extra lines are elements that were *already* returned. The excess grows with the element count, which is the first clue — it tracks how many times the read had to be resumed, not how much data the map holds. The same iterator, read with a loop that asks for a little at a time, never reaches the end at all: the reporter's stress loop gave up after 20,000 reads without finishing one pass.

Both shapes have one cause. The fix is two patches today: the iterator itself, and a selftest that reads one key per `read()` so a resume happens at every element.

## How one read becomes a stop and a start

A pinned iterator is a regular file with three operations and no seeking:

```c
const struct file_operations bpf_iter_fops = {
	.open		= iter_open,
	.read		= bpf_seq_read,
	.release	= iter_release,
};
```

`bpf_seq_read()` is a trimmed-down copy of the kernel's sequential-file reader, and the two things it gives up are the whole story. Its own comment says it uses a **fixed** buffer size (`PAGE_SIZE << 3`, 32 KiB) and assumes there is **no** `llseek`. So one read cannot return more than the buffer holds, and user space cannot seek to rewind:

```c
/* bpf_seq_read, a customized and simpler version for bpf iterator.
 * The following are differences from seq_read():
 *  . fixed buffer size (PAGE_SIZE << 3)
 *  . assuming NULL ->llseek()
 *  . stop() may call bpf program, handling potential overflow there
 */
```

Each read that needs fresh objects therefore does this: call `start` with the current object position, show and advance while the output still fits, then call `stop`. Always. A 100 KiB report from a 32 KiB buffer is four reads, so it is three resumes:

```c
	seq->from = 0;
	p = seq->op->start(seq, &seq->index);
```

That `seq->index` is the position `start` receives. It counts *objects shown*, it is not a byte offset, and the core does not keep any cursor of its own: keeping a resumable place is entirely the target's job, in its own private state. `cat` is the ordinary way to discover this, because `cat`'s read buffer is far smaller than a large report.

There is a second entry to the same path, and it surprises people: an iterator program may return 1 to ask for the current object to be retried, and the core turns that into a failed read.

```c
	/* bpf program can only return 0 or 1:
	 *  0 : okay
	 *  1 : retry the same object
	 */
	return ret == 0 ? 0 : -EAGAIN;
```

If nothing was copied yet, `read()` returns `-EAGAIN`, user space retries the read, and the retry calls `start` again. Any program that ever returns 1 — or whose first record simply does not fit — spends its life on the resume path.

## Shape one: start ignores the position inside a bucket

Here is the sockhash iterator before today's fix. Its private state keeps one position, and it is a bucket index:

```c
struct sock_hash_seq_info {
	struct bpf_map *map;
	struct bpf_shtab *htab;
	u32 bucket_id;
};

static void *sock_hash_seq_start(struct seq_file *seq, loff_t *pos)
{
	struct sock_hash_seq_info *info = seq->private;

	if (*pos == 0)
		++*pos;

	/* pairs with sock_hash_seq_stop */
	rcu_read_lock();
	return sock_hash_seq_find_next(info, NULL);
}
```

`sock_hash_seq_find_next()` with no previous element starts at `info->bucket_id` and returns the first element of the first non-empty bucket at or after it. A read that stops in the middle of bucket 17 leaves `bucket_id` at 17, so the next `start` returns bucket 17's *first* element — an element this pass already printed. Everything from that element up to the resume point is printed a second time. With several keys per bucket and enough resumes, that is the extra-lines table above. And if one read cannot get past the bucket it is sitting in, each resume returns to the same element and the walk never ends.

The core cannot catch this. It does watch for a `next` method that refuses to advance the position, and prints a rate-limited message naming the function — but here `next` advances correctly on every call; only the resume is wrong, and a wrong resume leaves no trace in the log.

Two neighbouring targets show the two ways to get this right. The array-based sockmap iterator keeps a plain element index in its private state and never resets it in `start`, so its position survives a resume for free. The hash map iterator keeps a bucket *and* a count of elements to skip inside that bucket, and re-finds its place by skipping.

## Shape two: start trusts a position that never moved

The dmabuf iterator does remember its place, and it does gate on the position — which is the correct pattern:

```c
	if (*pos) {
		struct dma_buf *dmabuf = p->dmabuf;

		if (!dmabuf)
			return NULL;

		p->dmabuf = NULL;
		return dmabuf;
	}

	return dma_buf_iter_begin();
```

But look at the fresh-start branch, and at how the position is advanced: only `next` does `++*pos`. So when the very **first** object is retried — the program returned 1, or that record overflowed the buffer — `stop` runs with that object and saves it, holding a reference to it, while the position is still 0. The retrying read calls `start`, sees 0, takes the branch meant for a new pass, and takes a *second* reference on the same buffer. The saved first reference is then overwritten at the next `stop` and never dropped, so every failed read of the first buffer leaks one reference. And if that read runs to the end, `stop` gets a null object and leaves the stale saved pointer in place, so the next read resumes from the first buffer and prints the whole list again.

The fix is one line, and it names the convention it follows — advance the position before taking the first object, the way the cgroup iterator's `start` does:

```c
	++*pos;
	return dma_buf_iter_begin();
```

The cgroup iterator is the third shape again: it treats a resume as something it cannot honor at all — it drops its lock between reads, so a resume with a non-zero position returns an explicit "not supported" error rather than inventing a position. Honest failure, not a silent repeat.

## What the fix remembers, and why not a count

The sockhash fix saves the key of the element the pass stopped at, in `stop`, and looks that key up in `start`:

```c
	if (info->has_next_key) {
		hash = sock_hash_bucket_hash(info->next_key, key_size);
		bucket = sock_hash_select_bucket(info->htab, hash);
		elem = sock_hash_lookup_elem_raw(&bucket->head, hash,
						 info->next_key, key_size);
	}
	/* If next_key is gone, start its bucket again */
	return elem ?: sock_hash_seq_find_next(info, NULL);
```

If that key has been deleted in the meantime, the bucket is started again — one repeat, never a skip. That trade-off is the whole design decision, and it is why the patch does not simply copy the hash map iterator's skip counter: a counter is smaller, but after a delete it silently skips elements that were never returned. A key is a name; a count is a coincidence. The cost is stated in the commit: `MAX_BPF_STACK` bytes, 512, per open iterator, because keys are variable-length and that is the kernel's ceiling for one.

## Verification path

1. **Prove the resume boundary, not the data.** Read the pinned file twice and diff the sorted output. `cat` prints duplicates as extra lines, so a stable count of distinct keys against a growing line count is the signature: the keys are right, the passes are not.
2. **Force a resume at every element.** The added selftest does exactly this: 64 keys in 64 buckets with a fixed hash seed so some buckets always hold several keys, read one key per `read()`. Before the fix that pass never ends. Any small read buffer reproduces it — the trigger is the number of resumes, not the map size.
3. **Look for the resume in your own reader.** If a `read()` returns -1 with `EAGAIN`, an iterator program returned 1 and your loop is about to resume. A loop written as `while ((n = read(fd, buf, size)) > 0)` treats that as end of data and silently truncates; retry the read instead, and count how often you do.
4. **Compare targets, to see that the core is not at fault.** The same 32 KiB read boundary applies to the array-based sockmap iterator, which resumes correctly because it stores an index. If one target repeats and its neighbour does not, the bug is in that target's `start`/`stop` pair.
5. **If you write a target.** `start` must answer one question — where was I? — from `*pos` and your private state. Either name the object (a key, a pointer, a saved reference), or count within a stable order, or refuse the resume with an error. Never restart a container you have already partly visited.

## Limitation

Both patches are one day old at the time of writing: they are not merged, and both ask to be queued for stable — the sockhash bug dates from the commit that introduced socket-map iteration years ago. So on a current kernel the honest answer to "why does my cat print extra lines" is still "because it does".

The fix also does not buy isolation, and it is worth being precise about that. This walk holds no lock across reads and runs under RCU, so a key deleted or inserted between two reads is expected to change what later reads return; the guarantee the fix offers is narrower and explicit — every key that stays unmodified is still visited, and a missing resume key costs one repeat. A separate earlier request to hold the socket lock across this iterator, so a pass reflects one consistent instant, is still open. And nothing here reaches the open-coded iterator kfuncs used inside a BPF program: those have their own drain contract, and none of this read/resume machinery is involved.

## References

- [The sockhash iterator fix](https://lore.kernel.org/bpf/20261226143342.277184-2-aaron.ilift@gmail.com/) — the duplicate-line table, the never-ending pass, the key-based resume, the 512-byte cost and why a skip counter was rejected.
- [The matching selftest](https://lore.kernel.org/bpf/20261226143342.277184-3-aaron.ilift@gmail.com/) — 64 keys in 64 buckets with a fixed seed, one key per read, plus a second pass that deletes keys while reading.
- [The dmabuf iterator fix at second revision](https://lore.kernel.org/bpf/20261226191906.37326-2-aaron.ilift@gmail.com/) — the one-line position advance, the leak and the doubled output it prevents, and the reference to the cgroup iterator's convention.
- [The socket iterator read path](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/net/core/sock_map.c) — the private state that keeps only a bucket id, the `start` that ignores the position inside a bucket, and the array-based sockmap iterator that stores a plain index instead.
- [The iterator core](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_iter.c) — the trimmed reader with its fixed buffer and no seek, the per-read start and stop, the rate-limited complaint about a `next` that does not advance, and the program return value that becomes a failed read.
- [The dmabuf iterator](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/dmabuf_iter.c) — the saved-buffer resume, the reference it holds between reads, and the position that only `next` advances.
- [The hash map iterator](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/hashtab.c) — the alternative resume strategy: a bucket id plus a count of elements to skip.
- [The cgroup iterator](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/cgroup_iter.c) — the third answer: advance the position before the first object, and refuse a resume the lock cannot honor.
- [The commit that introduced this iteration](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=0365351524d7) — the target the unfixed `Fixes:` tag points at.
- [The earlier request for a locked socket-hash pass](https://lore.kernel.org/bpf/20250909170011.239356-3-jordan@jrife.io/) — the review thread this bug report closes, and the isolation question still open.
- [The kernel's BPF iterator documentation](https://www.kernel.org/doc/html/latest/bpf/bpf_iterators.html) — pinning, reading the pinned file, and the per-pass counter an iterator program can use.

## Community discussion today

**Coverage.** Six allowlisted communities were in scope; content was readable from two of them. The two archive-backed chat workspaces (three allowlisted channels) were read through the approved read-only archive, and both reported zero messages in the 24-hour window and zero in the bounded seven-day window — genuinely empty, and reported as empty rather than as unread. The two chat workspaces without an archive (ten channels) stayed **inaccessible**: one invitation page still resolves and shows the workspace itself, but every channel view needs a signed-in session, and the other invitation answers that it is invalid or expired — a coverage gap, not a quiet day. The public practitioner forum was readable: no new post landed inside the window, but an existing thread gained a question in it. The kernel mailing list was readable through its public archive pages: 58 messages across 33 distinct threads had arrived in the window by the time of this run, which was still open — a partial window, and counted from the archive rather than estimated. That list is where today's question came from: two same-day fix series for the same contract, one of them a change in behavior anyone can see with `cat`.

**Reading a report twice is a different problem than reading it once.** The question this page answers, and worth stating in its own terms: the core gives each read a fixed 32 KiB buffer and no way to seek, so any report larger than the buffer forces the target to resume, and the resume contract is enforced by nothing but convention. That is why two unrelated targets broke it in two opposite ways on the same day — one kept a bucket number where it needed an object name, the other trusted a position the core had not yet advanced. The array-based neighbour target and the cgroup target show the two correct answers that already existed in the tree; what was missing was a test that reads one element at a time, which is the only shape that exercises resume at all.

**A review comment worth stealing.** The second revision of the dmabuf fix drew a small, general test-review point: assert that the retry actually *resumed*, not just that the read ended without error — otherwise a retry that happens to hit the end early passes for the wrong reason. Naming the expected count as a constant and comparing against it is the fix. Any test of a resume path, in any component, should ask the same question: would this test fail if the code under test simply gave up sooner? The same revision round also carried a reviewer's suggestion to check that the retry reaches *all* the test buffers, which is the same point seen from the other side.

**Packet length, at second revision.** The largest series of the day appeared during the window as revision two, fifteen patches that teach the verifier the *length of the packet* as a value it can relate — so a runtime length can be checked against a bound, an access can be justified by a length comparison rather than a constant byte count, and a loop bounded only by the end of the packet can be bounded. The day's replies landed on six of its patches, including the one that keeps the difference of two pointers inside one object, the one that relates the two numbers a jump compares, and the documentation patch that has to describe the new equations in the same document the verifier's rules live in. The design risk is not the idea but the cost: everything here is extra work on every load, so the load-time measurements are the part to watch.

**Forced access, and who owns the flag.** A thread that merged one release ago kept earning replies today, and it is the day's sharpest boundary question. New kfuncs that reach into a task's user memory use the same forced-access flag the debugger path uses, and the memory-management owner's position is that the flag exists for core mechanisms, not for new entry points — a BPF program writing into a process's address space can land on a read-only private mapping, which is exactly the case the careful machinery around that flag was built to constrain. The follow-ups today were practical rather than theoretical: a proposal to keep executable code out of the new path by having a program map a page writable, fill it, and then flip it to read-execute through a proposed protection-change kfunc instead of mapping it writable-and-executable; and a maintenance change so that any future patch touching that flag reaches its owners automatically. The unresolved point is real and open: whether the new access should get its own flag rather than borrow the debugger's.

**A build that quietly drops the thing loaders need.** The last item in the window is the most likely to be felt as a mystery. A module is relinked when the link command changes, and the type-information step that runs after the link only looks for *newer inputs* — so a relink caused by a changed command leaves the object without its BTF section, and the build says nothing about it. The trigger can be as innocent as adding one linker flag, or a configuration change that alters only the link line. Every CO-RE loader then sees a module with no type information at all, which surfaces as a relocation or annotation error far from the build. The fix makes the type step follow the same rebuild condition the link uses, and it is marked for stable. The debug path for this class of problem is boring and decisive: check that the section is in the object file before debugging the loader.

**Two other small fixes.** In the same window a one-line patch fixed a reference-count leak in the routine that duplicates per-command BTF records — the kind of bug that only shows up as slow growth in a long-lived loader — and a selftest fix removed a flake from the arena's address-sanitizer test, which matters more than it looks: a test that fails one run in fifty is a test whose next red gets ignored. A third item, from the previous evening, is the cautionary version of the same thing: a patch for a possibly-null argument to a print call in a verifier helper drew a blunt maintainer reply that the configuration being built was not one anyone ships. As automated reporters become common, "does this reproduce in a normal build?" is becoming the first question a patch must answer.

**Program metadata loaders actually need.** A two-patch series opened just before the window and drew a review comment as it closed: publish the expected attach type in the program info structure, and show it in the inspection tool. The reason it matters is operational: a loader that finds an already-loaded program can read its program type but not the expected attach type it was loaded with, so two feature decisions — whether a program of this subtype may be attached, and whether the kernel that loaded it supports the feature — have to be guessed or probed. The comment itself is the usual cost of widening a stable interface stated precisely: the structure is eight-byte aligned and the new field lands on a boundary, so it leaves four bytes of *implicit* tail padding, which both trips a warning mode in user-space builds and hides the reserved tail slot that tools check is zero; the request is to declare those bytes instead. That a machine wrote this comment is itself the subject of the paragraph above — automated review is now detailed enough to argue about struct padding.

**A scheduler's own bug reports, in the window.** The scheduler framework's user-space schedulers got a documentation-and-leak revision inside the window: two sample schedulers now document a stall that appears when a synchronous wakeup is handled by a scheduler that is not running on the current CPU, and one of them frees a per-cgroup node it had stashed, on cgroup exit. The reason this reached the page rather than the inaccessible chat workspace is that the workspace has no archive and needs a signed-in session — the mailing list is the only readable surface for that community today. The shape is the common one for scheduler extensions: a stall that only exists while the scheduler itself is being debugged, and a small leak on a teardown path nothing tests twice.

**A BPF program that forged a length nobody initialized.** The day's most instructive networking item is a crash report caused by a BPF classifier. The receive paths that build an ICMP error-queue entry clone the received packet, which copies the whole kernel control buffer, while the initialization written next to that entry covers only part of it — the last byte, which holds the count of saved IP options, is left alone. A traffic-control classifier that moves the end-of-data pointer across that byte therefore makes the count mean something arbitrary, and a later read of socket timestamps then copies a length taken from it out of a small buffer: the report shows a user-space copy check aborting on a request to expose six tens of kilobytes from an object that holds a few hundred. The fix zeroes everything after the part the code does initialize. The general shape is one this page keeps meeting: BPF is allowed to move a pointer that other code treats as data, and the field it lands on must not be one that was never written.

**A driver fix that needs its reason written down.** The other networking item in the window is a receive-side fix for one NIC family: its TLS receive offload could hand a packet to a queue that a teardown had already removed. The reply in the window did not ask for code; it asked for a paragraph of *why* — which requirement, device or software, forces the offload to use the channel the packets are flowing on, whether that stops mattering after a restart, and whether the receive-side queue-selection table is being held still too. It is a good model for how to review a lifetime fix: the code can be obviously safe and still be unreviewable, because the next change is made against the reason, not against the patch.

**One question from the practitioner forum.** The window's only new question outside the mailing list came from a thread the previous day about a tracing tool that speaks the familiar one-liner tracing language but runs over a remote shell and executes from memory, leaving nothing on disk, with probe pairs promoted to a first-class latency primitive. The question asked why the language deviates slightly from the tool it imitates. It is the right question, and the honest answer is that this is where such tools fork: the syntax is free to copy, but any capability that needs a kernel feature the original does not use — here, joining an entry probe to its matching return probe as one measured pair — has to be spelled somehow, and a compatible spelling would give up the expressiveness that motivated it. The same tension drives userspace eBPF runtimes and static tracing binaries for machines you may not write files on. No reply had landed by the end of the window.

**What remains open across the day.** Neither iterator fix is merged, so the duplicate lines stay reproducible on a current kernel. The socket-lock question — whether a pass should be internally consistent — is still unanswered, and a fix that repeats rather than skips deliberately leaves that to a different change. The forced-access question needs either a removal patch or a new flag of its own. The packet-length series has a second revision and no decision. And the expected-attach-type field is one review round in, on whether and how to widen a structure that every inspection tool reads.
