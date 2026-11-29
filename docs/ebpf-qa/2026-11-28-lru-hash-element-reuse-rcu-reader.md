# Why can a BPF LRU hash overwrite a key an RCU reader is still comparing, and why is that not a use-after-free?

**Short answer:** because a hash map element is a piece of memory the map owns for
its whole life, not an object with a reference count. An update that recycles a
victim unlinks it from its bucket and then copies the new key into that same
memory, without waiting for readers to leave their RCU section. A reader that
still holds the pointer keeps walking a valid allocation; it can read a key that
is being rewritten under it, and the only consequences are a comparison that
changes its mind and a walk that may have to restart. That is why the answer to
"should the reuse wait for a grace period" is no, and why a concurrency
sanitizer still reports it as a data race.

## What the update path actually does

For `BPF_MAP_TYPE_LRU_HASH` the element memory is a pool, not an allocation
per key. `prealloc_init` allocates one contiguous area of `max_entries` elements
at map creation and hands the nodes to the LRU; `htab_free_elems` frees that
one area when the map is destroyed. An LRU map cannot opt out of this: creation
with `BPF_F_NO_PREALLOC` is rejected with `-ENOTSUPP`, because the LRU list
needs a node per entry that it can move between lists. So every key in an LRU
hash is backed by a byte range that exists from map creation to map destruction.

An update to an LRU map starts by taking a node out of the free pool, and it has
to do that **before** it takes the bucket lock:

```c
l_new = prealloc_lru_pop(htab, key, hash);
if (!l_new)
	return -ENOMEM;
copy_map_value(&htab->map, htab_elem_value(&l_new->elem, map->key_size), value);

ret = htab_lock_bucket(b, &flags);
...
hlist_nulls_add_head_rcu(&l_new->elem.hash_node, head);
```

The comment above that call gives the reason: getting a free node may have to
evict an element, eviction needs the victim's bucket lock, and the lock order in
this file is LRU lock first, bucket lock second. The allocation therefore sits
outside the bucket lock, and the insertion sits inside it.

`prealloc_lru_pop` is where reuse happens:

```c
struct bpf_lru_node *node = bpf_lru_pop_free(&htab->lru, hash);
...
l = container_of(node, struct htab_elem_lru, lru_node);
memcpy(l->elem.key, key, htab->map.key_size);
```

When the pool is exhausted, `bpf_lru_pop_free` shrinks the inactive list and,
for a node whose recently-used bit is clear, calls the map's delete hook,
`htab_lru_map_delete_node`. That hook takes the victim's bucket lock, walks the
bucket, and on a match calls `hlist_nulls_del_rcu(&l->hash_node)`. Then the
node goes onto the free list, comes straight back out of it as the caller's
`l`, and the key copy above runs.

`hlist_nulls_del_rcu` unlinks and does nothing else:

```c
static inline void hlist_nulls_del_rcu(struct hlist_nulls_node *n)
{
	__hlist_nulls_del(n);
	WRITE_ONCE(n->pprev, LIST_POISON2);
}
```

`__hlist_nulls_del` splices the node out by writing its predecessor's forward
pointer, and deliberately leaves the node's own `next` intact — the header
comment says the forward pointers cannot be poisoned precisely because they may
still be walked. So at the end of the delete the victim is off the chain, its
memory is about to be rewritten, and no reader has been told.

## What the reader holds, and what it needs

The lookup path is a lockless RCU walk of the same bucket. The searched key is
a stable copy — a syscall lookup copies it out of user memory with
`__bpf_copy_key`, a helper lookup has it in registers or on the program stack —
so only one side of the comparison can move.

For an LRU map the comparison is a `memcmp` of the whole key, not a word
compare:

```c
hlist_nulls_for_each_entry_rcu(l, n, head, hash_node)
	if (htab_elem_hash(l) == hash &&
	    !memcmp(&l->key, key, key_size))
		break;
```

`htab->has_hash` is true for every LRU map and for any map whose key is wider
than a word; the single-word `READ_ONCE` comparison is only used for non-LRU
maps with keys of eight bytes or less. That is exactly why the reported race
was a `bcmp` of a wide key on an LRU map: the reader is doing a byte-wise read
of the element's key while the writer is doing a byte-wise write of it. The
sanitizer caught a read of eight bytes and a write of 280.

Nothing in that walk dereferences a pointer the reader obtained from the
element's payload; it reads the element's hash, its key bytes, and its `next`.
All three live in the element, and the element lives in the pool.

## Why a torn compare is survivable

Three properties carry the argument.

**The memory is never freed while a reader can hold it.** Reuse rewrites bytes
in place; it does not return the page. The area is released only in
`htab_map_free`, and a lookup in progress holds a reference to the map through
the file descriptor or the program, so the pool cannot disappear under it.
There is no use-after-free to find, and no KASAN report accompanies the race.

**A hit costs at most a value that is mid-write.** A reader that lands on a
victim mid-copy compares bytes that are changing, so it can go either way: on
`!=` it moves to the next node, and on `==` it returns that element's value. The
match can even be spurious — a torn read of the key can assemble equality with
a key that never existed — but every branch returns bytes belonging to that
element's value region, in a map that is still alive. What the caller can then
hold is a value copy that raced the same update, which is the documented reason
a value shared between CPUs wants `bpf_spin_lock` or atomics. What it cannot
hold is a dereference of freed memory.

**A walk that wanders is detected and restarted.** The bucket chain is an
`hlist_nulls` list, which ends in a marker encoding the bucket index rather than
in a null pointer. If a recycled node has been re-linked into a different
bucket, its `next` now points into that other bucket, and the reader follows it
there; when it reaches the end of the wrong chain it reads a marker whose value
is not the index it is searching, and the lockless wrapper starts over:

```c
again:
	n = __lookup_elem_raw(head, hash, key, key_size, elem_has_hash);
	if (!is_a_nulls(n))
		return hlist_nulls_entry(n, struct htab_elem, hash_node);
	if (unlikely(get_nulls_value(n) != (hash & (n_buckets - 1))))
		goto again;
	return NULL;
```

This is the protocol the RCU documentation describes for lockless hash tables:
the marker is what makes a deleted-and-moved object detectable without a memory
barrier on the reader. The cost of a restart is one more scan of a short chain.

The remaining relaxation is the one every RCU walk of a mutable chain has: a
bucket that changes while it is being walked can be read in a state that never
existed as a whole, so a lookup racing an insert can miss the new key, and a
lookup racing an eviction can return either the old or the new value of the
evicted key. No reader observes a key it did not compare, and none observes
freed memory.

## Why the race is not LRU-specific

The same shape exists in a plain preallocated `BPF_MAP_TYPE_HASH` with a key
wider than eight bytes. Delete unlinks the element and pushes it onto the
per-CPU freelist — `hlist_nulls_del_rcu` followed by `pcpu_freelist_push` — and
the next update on that CPU pops it and copies the new key into it with
`memcpy` before the element is linked. Nothing waits for readers there either.
The difference is only that a non-LRU map usually does not recycle on every
update, so the window is narrower and the sanitizer meets it less often.

That is why the answer to the patch that started this thread — defer returning
an evicted element to the LRU free pool until an RCU grace period passes — was
that there is nothing to fix, and that every hash map reuses elements without a
grace period. Fixing only the LRU path would leave the same read/write pair
reachable through a wide-key plain hash.

## How to check it yourself

1. **Read the two stacks, not the label.** The report is a data race between
   `prealloc_lru_pop` writing the key and `__lookup_elem_raw` comparing it.
   Both frames are ordinary map code, and there is no KASAN report and no page
   fault in the same log. A race without invalid memory is a different claim
   from corruption.

2. **Confirm the memory is a pool.** On a live map, check the type and flags:
   an `BPF_MAP_TYPE_LRU_HASH` cannot have `BPF_F_NO_PREALLOC` (creation fails
   with `-ENOTSUPP`), so the elements come from the single area allocated in
   `prealloc_init` and released in `htab_free_elems`.

3. **Confirm which comparison you get.** With a key of eight bytes or less on a
   non-LRU map, `htab_has_hash` is false and the lookup is a single word read;
   with an LRU map or a wider key it is a `memcmp`. That decides whether a
   sanitizer can see the pair at all.

4. **Reproduce the shape if you want to watch it.** One thread issuing batched
   updates (`BPF_MAP_UPDATE_BATCH`) into an LRU hash small enough that every
   update evicts, one thread issuing single lookups of a key that is not in the
   map, all with `CONFIG_KCSAN=y`. Note that the reported writer came through
   the batched syscall path, while a hand-written stress loop using single
   updates exercises the same functions through a different entry point; the
   original report carries no syzkaller reproducer, and the reporter's own
   stress test did not reproduce the exact stack.

5. **Watch the restart if you instrument it.** A counter incremented on the
   `again:` path shows the walks that met a recycled node; it should stay near
   zero on a stable map and rise only under concurrent eviction.

## Where the answer stops

- **A value read during an eviction can mix with the newcomer's value.** The key
  copy and the value copy both happen before the element is linked, and a reader
  holding the old pointer can copy the value region mid-write. The fix for that
  is the documented one, `bpf_spin_lock` or atomics inside the value, not a
  grace period.
- **The deferral patch has its own costs and its author says so.** Deferring
  reuse to a grace period requires per-LRU RCU queues, a callback, and a
  wait-and-retry in the syscall update path; BPF helper updates would still be
  able to see a transient `-ENOMEM`. On a 30-second stress run with
  `max_entries` of 32 and a 64-key working set, two baseline runs completed
  19,819 and 20,092 updates; the patched kernel completed 5,351, about 73% fewer.
  That is one patched run on a deliberately tiny map, so read it as a direction,
  not a benchmark.
- **The sanitizer's severity label is triage, not proof.** The report carries
  `race:harmful`; the interesting part is which bytes are racing and whether a
  reader can act on a wrong comparison, which is what the traversal rules above
  answer.
- **This is about the element, not the map.** A map being destroyed does go
  through RCU, and a map that a program may still be running is kept alive by
  its own reference. Neither changes the per-element reuse window.

## References

- [BPF_MAP_TYPE_HASH, with PERCPU and LRU Variants (kernel docs)](https://docs.kernel.org/bpf/map_hash.html) — preallocation by default, `BPF_F_NO_PREALLOC`, the LRU eviction steps, and the note that the internals section is not a stable ABI.
- [Patch that defers LRU element reuse past a grace period](https://lore.kernel.org/bpf/179587316462.32208.2314387285324230199@gmail.com/) — the reported race, the patch shape, and the measured update throughput.
- [Reply that closes the thread](https://lore.kernel.org/bpf/DN70V8ZRD16P.T4W5ILFX8D9J@gmail.com/) — the ruling that every hash map reuses elements without a grace period.
- [Sanitizer report for the LRU hash key race](https://syzkaller.appspot.com/bug?extid=542d2bc50fc9545a27d6) — both stacks, the 280-byte write against the 8-byte read, and the map and kernel in use.
- [kernel/bpf/hashtab.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/hashtab.c) — `htab_lru_map_update_elem`, `prealloc_lru_pop`, `prealloc_init`, `__lookup_elem_raw`, `lookup_nulls_elem_raw`, `htab_lru_map_delete_node`, `free_htab_elem`, `htab_map_free`, and the LRU prealloc requirement in `htab_map_alloc_check`.
- [kernel/bpf/bpf_lru_list.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/bpf_lru_list.c) — `bpf_lru_pop_free`, the common and per-CPU variants, inactive-list shrinking, and the free list.
- [include/linux/rculist_nulls.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/rculist_nulls.h) — `hlist_nulls_del_rcu` and the note that forward pointers are left walkable, plus the traversal macros.
- [RCU nulls-list documentation](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/Documentation/RCU/rculist_nulls.rst) — the slot-number marker and the restart rule for a lockless lookup.
- [kernel/bpf/syscall.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/syscall.c) — `bpf_map_copy_value` and `bpf_map_update_value`, the read and update wrappers around these map callbacks.

## Community discussion today

Coverage for this run: two archive-opted Slack workspaces (three allowlisted
channels) were read through the approved read-only archive and held no message
in either the 24-hour or the 7-day window, so that side is quiet rather than
unread. The two allowlisted Discord workspaces (ten channels) could not be read
— the web client sat at its login screen — so their activity is a coverage gap,
not silence. The public r/eBPF listing was read through a read-only archive
mirror, because the site would not serve the listing directly; its newest
threads predate the window, so it carries no in-window discussion. The question
above and the rest of this section come from the public bpf mailing-list
archive, which was busy: more than thirty threads opened on the day itself.

**One key buffer, two writers, and an argument about who should wait.** The
anchor thread is the cleanest statement of a boundary that recurs whenever BPF
storage shows up in a sanitizer log. The symptom is a data race on an element's
key between an update that recycles a victim and a lookup that is comparing it.
The mechanism is above: unlink, then rewrite in place. The diagnostic that
settles it is the absence of a lifetime problem — the pool outlives every reuse,
so the reader always has memory — combined with the traversal rule that a hit
requires equal key bytes. The open boundary is not correctness but cost: making
the reuse wait costs throughput, and the proposal's own numbers put that cost at
roughly three quarters of the update rate on a small map, which is what makes
"nothing to fix" the cheaper answer.

**Two detach paths, one of which honours the lock.** A second thread, reviewed
on the day, is about `SO_LOCK_FILTER`: once a socket's filter is locked, the
documented contract is that attaching, detaching or replacing it fails with
`EPERM`, so a process can lock a filter and hand the descriptor to a less
privileged one. The single-call detach of a reuseport program did not check the
lock, while the ordinary filter detach did, and the attach paths did — so an
unprivileged holder of a locked socket could still remove the reuseport program
and change how the whole group spreads connections. The fix is three lines in
`reuseport_detach_prog`, and it was reviewed in-window. The review also flagged
a pre-existing shape next door: the attach function checks
`sk_reuseport_cb` outside the lock and then dereferences the pointer it reads
under the lock without re-checking, while the detach function re-checks after
taking it, which is the difference between a `NULL` dereference under a
concurrent close and a clean `-ENOENT`. The generalisable diagnostic: for a
lock-protected pointer that another path can clear, the check has to happen
where the lock is held, not where it is convenient.

**Two accounts of one receive queue.** A third thread starts from a sockmap
consequence: a verdict can hand receive skbs to `tcp_read_skb`, which unlinks
them from the receive queue without advancing the read sequence. The byte count
the socket reports is computed from sequence numbers, so it keeps counting
bytes whose skbs are gone, and the zerocopy receive path — which trusts that
count to decide how much is available — can then find an empty queue and
dereference a `NULL` skb. The patch adds the missing check in both the
straggler-copy path and the mapping loop, and stops advancing past the last skb.
The transferable point is that any path that removes skbs outside the normal
read path owes the sequence accounting an update; the boundary left open is the
sockmap ingress queue, which the patch deliberately does not consume.

**A page freed with the wrong allocator.** A nine-revision series fixes a
family of page-pool leaks in XDP. When a program shrinks a fragment away with
the tail-adjust helper, the kernel frees it according to the memory type
recorded in the receive queue, but generic XDP and veth copy skbs into
page-pool memory while leaving that record saying shared pages, so a page-pool
page is returned through the page-fragment path. The symptom is a bad page
state and a page-pool leak, and it can end in a use-after-free. The series runs
the program with a per-path copy of the receive-queue info carrying the right
type. The diagnostic worth keeping: when a free path dispatches on a type field,
the producer of that field and the consumer of the page must agree, and a
generic or virtual driver is where they drift apart.

**A device register read that the verifier could not tell from a normal load.**
A three-patch series on the day gives `__iomem` a BTF type tag, as `__user`,
`__percpu` and `__rcu` already have, and makes the verifier hand out a scalar
for a struct member, argument or return value carrying it, so a program cannot
walk through the pointer. The motivating case is a tracing program reading a
device register through a plain field walk: the load is a probe-memory load of a
mapped address, so it does not fault and it *does* read the register, and a
register read can have side effects that the program did not intend and cannot
observe. The diagnostic worth keeping is that probe-memory safety and
correctness of access are different properties — an address that cannot fault is
still an address the program may not have meant to touch — and that the existing
answer for `__user`, `__percpu` and `__rcu` was a type tag the verifier learns
to distrust.

**A clock that is not safe in the contexts it is used from.** A bug report on
the day is a hard lockup within a second when a ring buffer is written from an
NMI program and from a context-switch program, but only with a particular
clocksource. The answer in the thread is that a fast monotonic read is relied
on to be NMI-safe in several places, and with the high-precision event timer it
is not, so the lock that waits inside that path can deadlock. The generalisable
diagnostic: when a lockup needs a specific clocksource to appear, suspect
anything in the path that reads time before it takes the lock, and check the
clocksource before the program. The boundary left open is the set of other
call sites with the same assumption.