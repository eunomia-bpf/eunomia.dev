# Why can a resizable BPF hash map reject almost every insert with EBUSY, and why does the rehash not fix it?

**Short answer:** because the map's optimized 8-byte key hash folds the key
before the seed is mixed in, so a whole family of keys collapses to one hash
value under *every* seed. The resizable hash map type is built on rhashtable,
which grows, rehashes, and draws a fresh random seed per table generation
precisely to break up long chains. But `(u32)(k ^ (k >> 32)) ^ seed` first
XOR-folds the two halves of the key together and only then applies the seed,
so two keys whose halves already XOR to the same value collide with each
other no matter what seed is drawn. A rehash moves the pile to a different
bucket; it never splits it. Once the chain exceeds the table's elasticity
limit, every further insert of such a key fails with `EBUSY`, and lookups of
the keys that did get in walk the whole chain. The keys most likely to sit in
the collapsing family are the exact ones a tracer naturally uses:
`bpf_get_current_pid_tgid()` of a single-threaded task has two equal halves,
and every one of those keys folds to zero before the seed is ever applied.

## What the fast path actually computes

A `BPF_MAP_TYPE_RHASH` map with an 8-byte key does not go through the
generic hash. In `kernel/bpf/hashtab.c`, `rhtab_map_alloc()` installs a
specialized hash function and comparator when `key_size == sizeof(long)`:

```c
if (rhtab->map.key_size == sizeof(long)) {
	params.hashfn = rhtab_hashfn_long;
	params.obj_cmpfn = rhtab_key_cmp_long;
}
```

and that specialized function is the whole story:

```c
static __always_inline u32 rhtab_hashfn_long(const void *data, u32 len, u32 seed)
{
	u64 k = *(const unsigned long *)data;

	return (u32)(k ^ (k >> 32)) ^ seed;
}
```

The intent of the specialization is speed: fold the 64-bit key to 32 bits
with one shift and one XOR, then XOR the per-table seed, and skip
Jenkins hash entirely. For keys whose halves are well mixed, that is a
reasonable hash. The failure is in the ordering: the fold happens on the raw
key, and the seed only meets the *folded* value. The classic 8-byte key path
in the same file does it the other way:

```c
else if (key_len == sizeof(u64))
	return jhash_2words(k[0], k[1], hashrnd);
```

`jhash_2words()` feeds both halves and the seed into a final mixing step,
so a seed change rearranges every bit of the result. In the specialized
function, a seed change only XORs a constant into an already-collapsed
value.

## Which keys collapse, and why the obvious one matters

A key `k = (hi << 32) | lo` folds to `hi ^ lo`. Two keys collide under every
seed exactly when their halves XOR to the same 32-bit value. Three practical
families do:

- **Equal halves, `hi == lo`.** The fold is zero. This is the family the
  mailing-list report measures: 20,000 keys of the form `(i << 32) | i`
  inserted into a map with `max_entries` 40,000. It is also the family a
  tracing program falls into by accident, because `bpf_get_current_pid_tgid()`
  returns `(tgid << 32) | pid`, and a single-threaded task has `pid == tgid`.
  A map keyed by that value, on a workload of single-threaded tasks, has a
  key set that collapses to a single folded value.
- **A constant XOR.** Any pair of keys with `hi ^ lo == c` for fixed `c`
  shares one folded value, so for example all keys `(x << 32) | (x ^ 0x11)`
  collide with each other under every seed.
- **Half-symmetric pairs.** `(a << 32) | b` and `(b << 32) | a` fold to the
  same value, so a map that stores both directions of a pair — endpoints,
  peer ids, request and reply identifiers — collides them pairwise.

For the equal-halves family the folded value is zero, so every such key
hashes to the seed itself.

## What the table then does about it, and why it cannot work

rhashtable's defenses are real and they all run. When a bucket chain grows
past the elasticity limit of 16 entries, `rhashtable_lookup_one()` returns
`-EAGAIN`; when the element count passes the table size, the insert path
asks for a rehash; the deferred worker allocates a new table generation
under `ht->mutex`. And `bucket_table_alloc()` gives that new generation a
fresh seed:

```c
tbl->hash_rnd = get_random_u32();
```

The redesign exists exactly so that a new seed re-spreads keys that an
adversary or a bad hash piled into one chain. Against this fold it is a
no-op. Every key in the collapsing family hashes to
`fold ^ seed`, and the *same* fold for all of them: the pile moves to
whatever bucket the new seed names, still as one chain. Doubling the table
size does not help either, because the bucket index is `hash & (size - 1)`
of a value that is constant across the pile.

The insert path in the BPF wrapper, `rhtab_map_update_elem()`, is where the
error surfaces. It calls `rhashtable_lookup_get_insert_fast()`, which
propagates the `-EAGAIN` from the elasticity check through
`rhashtable_try_insert()` into `rhashtable_insert_rehash()`. That function
schedules the rehash, but it also holds a guard:

```c
	err = -EBUSY;

	if (rht_grow_above_75(ht, tbl))
		size *= 2;
	/* Do not schedule more than one rehash */
	else if (old_tbl != tbl)
		goto fail;
```

`old_tbl != tbl` means a rehash is already in flight from this insert
attempt, and the function returns `-EBUSY` — unless the table is below 75%
load and grows, in which case the cycle repeats with a new table that has a
new seed and the same pile. The measured outcome in the report: with 20,000
equal-half keys against a 40,000-entry map, 18,447 inserts fail with
`-EBUSY` and lookups of the surviving keys degrade to a linear scan of the
one chain. The insert failures also race with `max_entries`: the element
count never approaches the cap, because the table refuses the keys long
before the map's own limit is reached.

The lookup side has no error code to return, so it just pays. The wrapper's
`rhtab_lookup_elem()` uses `rhashtable_lookup_likely()`, which walks the
chain under RCU; a map whose insert stream collapsed into one bucket turns
every lookup into a traversal of up to the elasticity limit entries, each
one compared through the specialized 8-byte comparator.

## The fix: let the seed see both halves

The proposed change is one line, and it makes the specialized function
behave like the classic path it replaced:

```c
-	return (u32)(k ^ (k >> 32)) ^ seed;
+	return jhash_2words((u32)k, (u32)(k >> 32), seed);
```

Now the seed is an `initval` into a real mixing function: both halves and
the seed pass through `__jhash_final()`, so any change of seed changes the
hash of every key, and two keys with equal halves land in independent
buckets with overwhelming probability. The measurement in the report
confirms the shape: the same 20,000 colliding keys that produced 18,447
failures and 123 µs lookups produce zero failures and 7.7 µs lookups after
the change — matching the random-key baseline. The `Fixes:` tag points at
the commit that introduced the word-sized key specialization, so the series
marks the fold as a regression rather than a design constraint.

The performance argument for the fold does not survive this either. The
specialization's reason to exist was avoiding Jenkins hash on the hot path;
`jhash_2words()` on two words is exactly what `htab_map_hash()` already
does for every ordinary 8-byte key in the same file, so the fix costs the
classic map's cost and removes a class of silent degradation.

## How to see it yourself

1. **Build a map whose keys collapse.** A map of type `BPF_MAP_TYPE_RHASH`,
   `key_size` 8, `BPF_F_NO_PREALLOC` (the type requires it), and keys built
   as `(i << 32) | i`. Insert tens of thousands of them from a
   `BPF_MAP_BATCH_UPDATE` loop or a program. Random keys of the same count
   in the same map are the control.
2. **Watch the failure, not the count.** The observable signature is
   `-EBUSY` (`EAGAIN` inside rhashtable, translated by the rehash guard)
   on inserts while `bpf_map_sum_elem_count()` sits far below
   `max_entries`. An ordinary full map fails with `-E2BIG` instead;
   that distinction is the diagnosis. The map type also refuses
   `BPF_F_ZERO_SEED` at creation, so a zero-seed experiment cannot be
   run against this type at all — the random seed is mandatory.
3. **Time lookups, not just inserts.** A collapsed map's surviving keys are
   found at the end of a long chain. `bpf_map_lookup_elem()` latency
   measured per key, against the random-key control, shows the linear-scan
   degradation even when every insert happened to succeed.
4. **Check the key shape before blaming the table.** A workload of
   single-threaded tasks keyed by `bpf_get_current_pid_tgid()` is the
   realistic trap; on kernels carrying the fold, that map's inserts and
   lookups both degrade with task count. Printing
   `hi ^ lo` across the intended key set in userspace before moving a map
   to this type is a one-minute sanity check: a key set whose folds
   concentrate in a few values is the family this bug eats.

## Where the answer stops

- **The fixed behavior is per-generation, not retroactive.** A rehash only
  happens when the growth heuristics fire; a map that is already degraded
  on an affected kernel gets its keys redistributed only when the table
  grows, shrinks, or is re-created. A workload that never triggers growth
  can sit on a collapsed chain indefinitely.
- **Not every 8-byte-key map is affected.** Ordinary hash maps
  (`BPF_MAP_TYPE_HASH` and friends) hash with `jhash`-family functions in
  `htab_map_hash()`; the specialized fold exists only in the resizable
  rhashtable-backed type, and only for `key_size == sizeof(long)`. On
  big-endian 64-bit platforms the specialization applies the same way to
  the whole 64-bit key, so the fold families there are the mirrored ones.
- **Elasticity is a guard, not a promise.** The elasticity limit exists so
  that a chain cannot grow without bound; a map configured with
  `insecure_elasticity`-style tolerance trades this failure for unbounded
  chains, which is a different degradation. The BPF map does not expose
  that knob.
- **The seed change remains per-table, not per-element.** Even with the
  fix, all keys inserted during one table generation are hashed with that
  generation's seed. The protection is that a *new* generation can now
  actually re-spread them; it is not a per-key randomization.

## References

- [Patch: mix the seed into 8-byte resizable hashtab keys before folding](https://lore.kernel.org/bpf/20261130140332.80373-1-flyingpeng@tencent.com/) — the fold, the 20,000-key measurement with 18,447 failures and 123 µs lookups, and the one-line jhash fix.
- [Kernel kernel/bpf/hashtab.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/kernel/bpf/hashtab.c) — `rhtab_hashfn_long`, `rhtab_map_alloc` installing the specialization, `rhtab_map_update_elem`, and `htab_map_hash` for the classic path.
- [Kernel lib/rhashtable.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/lib/rhashtable.c) — `bucket_table_alloc` drawing the per-table seed, the elasticity check in `rhashtable_lookup_one`, and the `-EBUSY` rehash guard in `rhashtable_insert_rehash`.
- [Kernel include/linux/rhashtable.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/rhashtable.h) — `rht_key_get_hash`, `rht_bucket_index`, and the `RHT_ELASTICITY` limit of 16.
- [Kernel include/linux/jhash.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/linux/jhash.h) — `jhash_2words` and the final mixing the fold bypasses.
- [UAPI include/uapi/linux/bpf.h](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/plain/include/uapi/linux/bpf.h) — the `BPF_MAP_TYPE_RHASH` type and the `map_extra` initial table size hint.

## Community discussion today

Coverage for this run: two archive-opted Slack workspaces, three allowlisted
channels in total, were read through the approved read-only archive and held
no message in either the 24-hour or the 7-day window, so that side is quiet
rather than unread. The two allowlisted Discord workspaces, ten channels,
could not be read — the web clients stop at their login screens — so their
activity is a coverage gap, not silence. The public r/eBPF listing was read
in a visible browser; its newest substantive thread is several days old, so
it carries no in-window discussion. The in-window material below comes from
the public bpf mailing-list archive, which was busy: the day's index shows
roughly 30 threads opened or advanced on the day itself across patch series
and replies.

**A hash specialization that defeated its own rehash.** The anchor thread is
the one the question above comes from. A resizable BPF hash map type with an
8-byte key takes a fold-then-seed shortcut, so whole key families collapse
to one hash value under every seed, and the rhashtable machinery that exists
to re-spread keys — growth, rehash, fresh random seed — rearranges the pile
without ever splitting it. The transferable rule is that a hash table's
seed-based defense only works if the seed is mixed into the value the
bucket index is taken from; any fold applied *before* the seed removes the
defense for exactly the keys that fold together. The candidate key set
should be checked for fold collisions before trusting a specialized hash.

**A per-CPU recursion check that drops innocent events.** The largest series
in the window makes the tracing recursion check per task instead of per CPU.
fentry, fexit, raw tracepoint and syscall tracepoint programs can be
preempted mid-run; with a per-CPU counter, a second task entering the same
program on that CPU while the first is preempted is counted as a recursive
call and its event is silently dropped. The report measured 9,254 lost runs
out of 8 million for an fentry pair on `inet_sendmsg()` and `inet_recvmsg()`
under HTTP load on a 4-CPU VM; with the series, zero. Programs that keep
per-CPU state — per-CPU maps, CPU-id reads, tail calls, private stacks —
are marked by the verifier and run with preemption disabled instead of
dropping other tasks' events. The cost is explicit: marked programs cannot
be preempted, a marked freplace program can no longer attach to an unmarked
tracing program (`-EINVAL`), and raw tracepoint programs lose the private
stack, which was already unsafe there. The bench numbers in the thread are
the honest part worth keeping: fentry and fexit move within 0.6%, raw
tracepoints lose 7.4% with the CPU-id mark and 3.9% without.

**A sk_msg verdict loop that ignores SIGKILL.** A one-patch fix stops the
sockmap verdict loop when a fatal signal is pending. The loop sends at most
`apply_bytes` per round and re-runs the SK_MSG program whenever the applied
budget is consumed; a program that pushes at least as many bytes as it
applies — an 8-byte header with `apply_bytes` 8 is the given example — keeps
the message from ever draining, and with a redirect to a socket that keeps
reading, `send()` never returns and the task ignores SIGKILL. The fix frees
the rest of the message and returns `-EINTR` when a fatal signal is pending,
matching the push-error path. The diagnostic generalizes: any BPF-driven
loop that re-arms on program output needs a fatal-signal check, because the
program is data, not a party to the signal contract.

**A setsockopt name checked and then re-read from a shared map.** A small
fix closes a TOCTOU in the BPF TCP congestion-control setsockopt helper.
The helper validates the congestion-control name from `optval`, and the
general setsockopt path then copies the name from the same `optval` for
lookup; if `optval` points into a BPF map that another CPU updates between
the two reads, the check can pass for one name while the copy selects
another — the report's concrete case reaches a congestion control module
the check deliberately rejects, and frees memory through a mismatched
release path. The fix copies the name into a bounded local buffer and uses
that copy for both the check and the request. The general rule for program
data crossing into the kernel: any field validated and then separately
consumed must be snapshotted, because BPF map memory is writable by other
programs while the helper runs.

**Userspace-writable shared info under a zero-copy buffer.** A net series
moves the shared info of multi-buffer AF_XDP zero-copy receives — the
fragment list and its count — out of the UMEM and into kernel memory, plus
the derived buffer sizing fixes in four drivers whose builders assumed the
old tailroom. Userspace can write the UMEM while the kernel uses it, so a
rewritten fragment count makes the kernel read and write out of bounds. The
structural lesson: a zero-copy contract that lets userspace own memory the
kernel dereferences needs a fixed kernel-side layout for every field the
kernel walks, and each driver reading past the data end is an independent
instance of the same missing boundary.

**A use-after-free through an fexit helper on a freed socket.** A bug report
in the window pins down the lifetime rule for `bpf_skc_to_*` helpers from
fexit programs. `sk_common_release()` drops the last reference to the socket
and frees it; the fexit program then runs on the freed pointer, and the
helper reads `sk->sk_state`, tripping KASAN during network namespace
teardown. The control-socket case reproduces it reliably because that socket
has no other holders. The boundary worth stating is that an fexit program
observes the function's arguments *after* the function has finished,
including after everything it released; a helper that dereferences its
argument is only safe from an fexit attach point if that argument outlives
the function body. The thread is a report, not yet a fix, so the rule for
now is on the tracer: attach to a point where the object is still held.
