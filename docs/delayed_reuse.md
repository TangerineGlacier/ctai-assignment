# When does a computed KV block become reusable? (N8)

**Question.** PrefixSim, vLLM and SGLang all keep computed KV blocks for reuse. When a block is
computed for request A, at what point can request B get a prefix hit on it: as soon as the block
is computed, after A's prefill, or only when A completes? And is there a pending state, where
the block exists but is not yet reusable?

**Why it matters.** Vyoman needs this to decide whether version 2 of our model needs "one slot or
two" per block. One slot means a block is either absent or resident, which is what version 1
does (immediate reuse). Two slots means a block can also be computed-but-pending: it holds
capacity but cannot be hit yet.

**Versions read** (shallow clones in `external/`, not committed):

| repo | commit | date |
|---|---|---|
| PrefixSim | `160d5f81724dd9ec28b10d6abb64615e6adbb332` (libCacheSim `3fa480b6894ed1b9f75b8a9c737a2e34c2ca6016`) | |
| vLLM | `eff4de9be3c901c6ad12cb651de64e4b10ced219` | 2026-11-23 |
| SGLang | `2544c9ac34be4447bdffa612c37015a3f8da9e84` | 2026-11-22 |

Paths below are relative to each repo root. **[code]** marks what the cited lines show.
**[inference]** marks my reading of what follows from them. Nothing here was run against a live
engine.

## Summary

| | reusable from | pending state? | duplicate copies of one block |
|---|---|---|---|
| **PrefixSim** | the request's **completion**, by its documentation | no: no time model, and every request is served atomically at its completion | no (one object per block id) |
| **vLLM v1** | the **scheduling step that computes it**, per full block, during prefill *and* decode | **no** in the default path. **Yes** for KV loaded from a remote/connector (`WAITING_FOR_REMOTE_KVS`), and partly deferred for spec decode / Mamba | **yes**: no de-duplication, so two requests that both miss each keep their own copy |
| **SGLang** | **after the prefill forward's result is processed** (or after each chunk of a chunked prefill). Decode KV only when the request finishes | **yes**: from allocation to the post-forward checkpoint, at least one batch, two with the overlap scheduler | no lasting duplicates: at checkpoint the request's copy of an already-cached prefix is freed and it is pointed at the tree's copy |

## PrefixSim

- **[code]** The lcp format defines `complete_time_us` as "when the request completed, which is
  when its blocks are registered in the global cache and become reusable by later requests.
  Requests are ordered by it" (`doc/lcp_format.md:89-93`). Requests appear in non-decreasing
  completion order (`doc/lcp_format.md:82`), and the writer rejects anything else
  (`src/lcp_writer.cpp:122-129`).
- **[code]** The reader sets the simulator's `timestamp` to the completion time
  (`src/trace.cpp:237`). The JSONL reader takes `timestamp` as given and `timestamp_arrival` as
  the start (`src/trace.cpp:165-167`).
- **[code]** The simulator serves requests one at a time in file (that is, completion) order
  (`src/simulator.cpp:228`, `252`): match (`:310`), then allocate (`:341`), then access (`:369`),
  all in one call. Outside the trace readers and writers, nothing reads `start_timestamp`.
  `doc/design.md:862-863`: "**No time model.** … replay is request-ordered; there is no batching,
  scheduling, or concurrency."
- **[code]** Pinning covers only the arriving request's blocks, and only during its allocation
  phase (`src/simulator.cpp:341-354`).
- **[inference]** PrefixSim says blocks register at completion, but it also *matches* each
  request at its own completion, so the pending state never shows up. Request B, which arrives
  while A is running but finishes after A, still gets hits on A's blocks. If B finishes first,
  A is credited with B's blocks even though A started earlier. `docs/prefixsim_parity.md` cases
  C5 and C6 show both effects. So PrefixSim is a "one slot" model whose clock is the completion
  order, not a delayed-reuse model.

## vLLM (v1 engine, `vllm/v1/core/`)

- **[code] Blocks are published when they are scheduled, not after the forward pass.**
  `KVCacheManager.allocate_slots` allocates the new slots, then caches the blocks:
  `num_tokens_to_cache = min(total_computed_tokens + num_new_tokens, request.num_tokens)` and
  `self.coordinator.cache_blocks(request, num_tokens_to_cache)`
  (`vllm/v1/core/kv_cache_manager.py:627-637`). The comment says it commits up to
  "num_local_computed_tokens + num_external_computed_tokens + num_new_tokens", the tokens
  *about to be computed* in this step, capped so that unverified draft tokens are excluded.
  `cache_blocks` caches every full block up to that point (`single_type_kv_cache_manager.py:607-660`)
  through `BlockPool.cache_full_blocks`, which adds the blocks to
  `cached_block_hash_to_block` (`block_pool.py:203-217`, insert at `:661`).
- **[code] Lookup reads that same map.** `get_computed_blocks` → `find_longest_cache_hit` →
  `BlockPool.get_cached_block` (`kv_cache_manager.py:278`, `block_pool.py:175-201`). The
  scheduler schedules RUNNING requests first (`sched/scheduler.py:778`) and WAITING requests
  next (`:1040`). A waiting request's prefix is looked up while it is being scheduled
  (`:1225-1231`).
- **[inference]** A request scheduled later in the *same* step can therefore hit blocks that an
  earlier request's step will write during this very forward pass (not traced further).
- **[code] Decode blocks are published too, as each one fills.** `allocate_slots` runs every
  step for running requests, and the cap is `request.num_tokens`. A request's KV is therefore
  reusable block by block while it decodes, long before it completes.
- **[code] Exceptions, where publication waits for a later event:**
  - KV loaded asynchronously by a connector (P/D disaggregation, offloading):
    `allocate_slots(..., delay_cache_blocks=load_kv_async)` (`sched/scheduler.py:1496`) returns
    before caching (`kv_cache_manager.py:622-626`, "P/D: delay caching blocks if we have to
    recv from remote"). The request is parked in `RequestStatus.WAITING_FOR_REMOTE_KVS`
    (`sched/scheduler.py:1567-1571`, "Set num_computed_tokens even though KVs are not yet
    loaded"). Only `_update_waiting_for_remote_kv` caches the blocks: "Now that the blocks are
    ready, actually cache them" (`sched/scheduler.py:3675-3709`). **This is an explicit pending
    state**: the slots are allocated and held, but they cannot be hit.
  - Spec decode, output placeholders and Mamba layers publish some tokens after the step
    (`sched/scheduler.py:2500-2517`); they don't change the picture for us.
- **[code] Completion frees the blocks but keeps them cached.** `free_blocks` decrements
  `ref_cnt`. A block that reaches 0 and has a hash is *appended* to the free queue: "FIFO reuse
  of cached blocks for LRU eviction behavior" (`block_pool.py:798-838`, comment at `:831`). It
  stays in the hash map until it is reallocated, so it can still be hit. A hit on a free block
  takes it off the queue and increments `ref_cnt` (`touch`, `block_pool.py:774-790`). A running
  request's blocks have `ref_cnt > 0`, are not in the free queue, and cannot be evicted: that is
  the in-flight pin. Freeing is itself deferred while a GPU step may still write the blocks
  (`sched/scheduler.py:3274-3282`).
- **[code] No de-duplication.** `BlockHashToBlockMap` maps a hash to "one or more cached blocks"
  ("NOTE #1: We currently don't de-duplicate the blocks in the cache … so that block tables are
  append-only", `block_pool.py:38-51`). `get_cached_block` returns the first one
  (`block_pool.py:180`).
- **[inference]** For prompt KV, vLLM is close to our version 1 immediate reuse. A block is
  hittable from the step in which it is computed. With chunked prefill that step can be later
  than the request's start, so "reusable at start" is slightly optimistic for long prompts.
  Version 1 ignores two other things: duplicates (two concurrent misses on the same block cost
  two slots in vLLM, but one in our model), and the eviction order among freed blocks, which is
  set by **free time**, i.e. request end (see parity case C4).

## SGLang (`python/sglang/srt/`)

- **[code] Lookup happens at scheduling.** `Req.init_next_round_input` calls `match_kv_cache`
  against the radix tree (`managers/schedule_batch.py:1175`, `:1219`).
- **[code] Prompt KV is inserted after the prefill forward's result is processed.** In
  `process_batch_result_prefill` (`managers/scheduler_components/batch_result_processor.py:389`),
  a request that has not finished queues `checkpoint_kv_cache` (`:545-549`). A request that has
  finished queues `request_retirer.release(req, checkpoint=True)` (`:536-542`). The queue runs
  in `_flush_prefill` (`:366-387`). `checkpoint_kv_cache` → `tree_cache.checkpoint(req,
  up_to=req.extend_end)` ("Publish what the running request has computed so far",
  `mem_cache/common.py:235-245`) → `RadixCache.checkpoint` → `_insert_cache` → `insert`
  (`mem_cache/radix_cache.py:515-549`, `455-513`). After inserting, `checkpoint` re-matches and
  locks the new last node (`:527-549`).
- **[code] Chunked prefill publishes each finished chunk.** Before the next batch is built, the
  chunked request is stashed (`managers/scheduler.py:4401-4410`, in `get_next_batch_to_run`
  at `:4386`). `stash_chunked_request` calls `checkpoint_kv_cache` (`:4271-4275`).
- **[code] Decode KV is inserted only at the end.** `release_kv_cache(req, tree_cache,
  checkpoint=True)` checkpoints up to `owned_kv_len`, then frees the row and unlocks it
  (`mem_cache/common.py:385`, `414-427`). It is called when a request retires
  (`managers/scheduler_components/request_retirer.py:95-115`). Along the ordinary prefill path,
  I found no other `checkpoint_kv_cache` call for a decoding request (the other callers are in
  `disaggregation/` and the embedding path).
- **[code] The overlap scheduler delays it by another batch.** `event_loop_overlap` builds and
  launches batch N+1 (`managers/scheduler.py:2303-2315`) *before* it processes batch N's result
  (`:2320-2322`). The exception is when `should_process_last_batch_early` says otherwise
  (`:2338-2356`): only with `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` (default `False`,
  `environ.py:761`) or a grammar sync.
- **[code] Pins and eviction.** `inc_lock_ref` locks every node on a request's path
  (`mem_cache/radix_cache.py:589-602`). `evict` pops only from `evictable_leaves` and only moves
  up to a parent with `lock_ref == 0` and no children (`:559-587`). The cache is leaf-only and
  prefix-closed, like ours.
- **[code] Duplicates are folded at insert.** When the request's KV is inserted, `_insert_cache`
  frees the request's own copy of the part that was already in the tree:
  `free_segment(kv_indices[req.kv.cache_protected_len : result.prefix_len])`
  (`radix_cache.py:509-512`). `checkpoint` then rewrites the request's token row to point at the
  tree's copy (`:538-541`).
- **[inference]** In SGLang, a block computed by request A cannot be hit by anyone between A's
  allocation for it and A's post-forward checkpoint. That gap is at least one batch, and usually
  two with the overlap scheduler. For prompt blocks it ends after A's prefill (or after A's
  chunk), well before A completes. For output (decode) blocks it ends only when A completes.
  During the gap, the block occupies pool memory and belongs to A alone, so in effect it is
  pinned. If B misses on the same prefix during the gap, it computes its own copy, and the
  duplicate is freed at B's checkpoint. So the pending state is real, but transient.

## What this means for version 2

**[inference]**

1. **There are two distinct "reusable from" times in real engines.** vLLM's is, in effect, the
   moment of computation (immediate, per block). SGLang's is "after prefill" for prompt blocks
   and "at completion" for output blocks. Neither engine uses "only at completion" for prompt
   KV. PrefixSim's documentation says completion, but its replay (matching at completion)
   behaves like immediate reuse in completion order.
2. **A pending state exists in SGLang always, and in vLLM for connector loads.** In that state
   the block occupies a slot and cannot be evicted (SGLang: the request's private row; vLLM:
   `ref_cnt > 0`), but it cannot be hit either. That is not the same as immediate reuse, and
   it is not the same as "absent".
3. **Our traces carry only start and end times** (plus `output_length`), not prefill-end times.
   A version 2 that marks prompt blocks reusable at prefill end would need a duration model for
   it. Using `end` as the ready time matches PrefixSim's documented semantics and SGLang's
   output blocks, but it is pessimistic for SGLang's prompt blocks.

## Recommendation (adopted 8 Dec 2026: see the rules below)

**Two slots.** Version 2 should give a block a **pending** state, distinct from resident and
reusable. A pending block:

- is created when a request that misses it is admitted (at the request's start, as now);
- counts against capacity and is pinned while its request is in flight;
- is **not** a hit for any other request until its request's *ready time*, and becomes an
  ordinary resident (evictable once unpinned) block after that;
- may then be computed again by a second concurrent request that misses it. Whether that second
  copy takes a second slot (vLLM: yes, until one copy is evicted) or is folded into the first
  (SGLang: yes, at the second request's ready time) has to be decided too. The simplest choice
  consistent with the "one slot" capacity accounting in version 1 is to fold: one slot per
  block id, with the pending copy charged once.

Set the ready time to the request's **end** in version 2. That is the only time our traces
carry, and it matches PrefixSim's stated semantics. Note in the paper that SGLang's ready time
for prompt KV is earlier (after prefill), and vLLM's is effectively immediate, which version 1
already covers. If this is confirmed, `Instance.reuse="delayed"` would mean "ready at end", and
"ready at prefill end" would be a possible later variant.

All three were adopted: (a) two states, (b) ready time = request end, (c) fold duplicates.

## Version 2 rules (adopted 8 Dec 2026)

Version 2 is `Instance.reuse = "delayed"`. It keeps rules 1–4 and 6–9 of plan §2.2, replaces
rule 5 by rule 5′, and adds rules 10–14. It writes out plan §2.5 and settles its open points.

5′. **Hit length** h is the number of leading blocks of the request that are resident *and
    ready* when it starts.

10. **Pending.** A block admitted by a miss is pending: it takes a slot like any resident
    block but is not a hit for anyone. It becomes ready at the end of the request that
    computed it.

11. **Recomputing a pending block.** A request pays for every block after its hit length
    (rule 6), including resident pending ones. Recomputing a resident pending block takes no
    new slot (one slot per block, as SGLang folds duplicates), and the block becomes ready at
    the earlier of its current ready time and this request's end.

12. **Ties.** A block that becomes ready at time t is ready for every start at time t, because
    ends come before starts (rule 3). Of two requests starting at the same time, the later one
    in file order sees the earlier one's new blocks as pending.

13. **Eviction forgets.** An evicted block is gone; admitted again, it is pending again. While
    pending, a block is pinned by the request computing it (rule 4), so it cannot be evicted
    then.

14. **Scope.** Version 2 is defined for prefix-closed caches only. `holes=True` together with
    `reuse="delayed"` is refused: no engine combines the two (vLLM is immediate reuse with
    holes, SGLang is leaf-only with delayed reuse; `docs/real_systems.md`), and with holes a
    ready block could sit under a pending parent.

Consequences, each checked by the tests:

- **Ready blocks are prefix-closed.** A pending block was absent when its request started, so
  its whole subtree was absent too; anything below it admitted since then is pending with a
  ready time no earlier than its own. So h is also the number of resident ready blocks on the
  path, and every block after h is either absent or pending.
- **Pending blocks are always pinned.** The pinned set, the capacity check and the sequences on
  which OPT is defined are exactly those of version 1.
- **Version 2 never costs less than version 1** for OPT: it only takes hits away.
- **Version 1 is version 2 with ready time = start.** With one-at-a-time timing, or whenever no
  two overlapping requests share a block, the two versions give the same costs.

### How the solvers handle it

- **DP:** the state is the resident set plus each pending block's ready time. Pending blocks are
  pinned, so this adds little: the pending part is a subset of the pinned set.
- **Gap ILP:** a block is ready at its next use only if it stayed resident since some earlier
  use whose request has already ended. So the hit at a use needs every gap variable from the
  latest such use onwards to be 1: one hit variable per use, bounded by those gap variables.
- **Brute force:** extended independently of the DP, as for version 1.
- The per-step `ilp` and `sat` solvers do not support version 2; `auto` uses the DP or the gap
  ILP.

A "ready at prefill end" variant (closer to SGLang's prompt blocks) needs only a different ready
time per request, for example from `input_length`, which every trace we use carries. It is not
implemented.
