# Our cache model against real serving engines

How the cache model in `prefixadv` compares with how real engines manage prefix KV cache,
checked against their source on 8 Dec 2026 at these commits:

| repo | commit | date |
|---|---|---|
| vLLM | `ec3d17cbb9` | 2026-12-08 |
| SGLang | `878e6f1f43` | 2026-12-07 |
| llama.cpp | `aa16847d7` | 2026-12-07 |
| Transformers | `4d3c8dcf90` | 2026-12-07 |

File paths below start with the repo's folder name (`vllm/`, `sglang/`, …). These projects
change quickly: recheck a line before quoting it in the report.

**Short answer:** the model is a fair abstraction of SGLang (leaf-only, the default) and of vLLM
(holes mode). llama.cpp and Transformers do not fit the block-tree model: llama.cpp caches whole
prompts, and Transformers flushes its whole cache under pressure. Most remaining gaps are out of
scope or stretch goals in the plan.

## The model in one paragraph

Requests are root-to-block paths in a prefix tree (`Universe`), with fixed integer start and end
ticks, so they can overlap. A cache of capacity `K` blocks holds a prefix-closed set: a block is
resident only if its parent is. On each request start, the simulator finds the hit length (the
longest resident prefix) and pins those blocks. If space is short, it asks the policy to evict
**unpinned leaves** (no resident child) until the missing blocks fit, or until no leaf is left.
Then it admits and pins the missing blocks, shallowest first, as many as fit ("rule 9 overflow").
Ends unpin. A missed block at depth `d` costs `c(d) = a + b·d`. "Immediate" reuse (version 1)
lets a later-starting request hit blocks as soon as they're admitted; "delayed" reuse (version 2,
not implemented yet) only after the request that computed them ends. With `holes=True`
(stretch B, in the simulator and every OPT solver) any unpinned block
may be evicted, and a request pays for every non-resident block on its path.

## Engine by engine

### SGLang: the closest match (leaf-only)

- **Radix tree, leaf-only eviction.** `evict()` heaps the evictable leaves by the policy's
  priority, frees the top one, and pushes its parent once the parent has no children and no
  lock (`sglang/python/sglang/srt/mem_cache/radix_cache.py:642-670`). That is our rule 8.
- **Pin count = `lock_ref`.** `inc_lock_ref`/`dec_lock_ref` walk up to the root; a locked node is
  never evictable (`radix_cache.py:672-700`).
- **Same policy family as ours.** `evict_policy.py` has `lru`, `lfu` (hit count, then last
  access), `fifo` (creation time), `mru`, `filo`, `priority`, plus newer `tlru`, `state_cost`
  and `slru`. Default is `lru` (`--radix-eviction-policy`).
- **Memory pressure:** decode requests are retracted (`managers/schedule_batch.py:1453`,
  `retract_decode`), so pressure causes delay, not partial caching.
- **Reuse timing:** blocks become hittable after the prefill result is processed (see
  `docs/delayed_reuse.md`; not rechecked here).

### vLLM: close, but really a holes cache

- **Free queue in LRU order.** Blocks with `ref_cnt == 0` sit in `FreeKVCacheBlockQueue`; the
  front is evicted first. Its docstring: least recently used first, and among blocks with the
  same last access, "the one with more hash tokens (the tail of a block chain) is at the front"
  (`vllm/vllm/v1/core/kv_cache_utils.py:257-263`). A finished request frees its blocks in reverse,
  "so that the tail blocks are freed first" (`vllm/vllm/v1/core/single_type_kv_cache_manager.py:733`).
  That is our LRU tie-break (deeper first).
- **Pin count = `ref_cnt`** (`vllm/vllm/v1/core/block_pool.py:722-741, 804-846`).
- **Not leaf-only.** Nothing checks for resident children: any block with `ref_cnt == 0` can be
  evicted. With LRU plus tail-first freeing a parent is never older than its child, so holes are
  rare in practice, but the rule is the holes rule. **Our `holes=True` mode is the faithful
  model of vLLM; leaf-only is a close approximation under LRU.**
- **Uncached blocks go first.** Freed blocks with no hash are prepended (reused first); hashed
  ones are appended (LRU) (`block_pool.py:841-843`).
- **Memory pressure:** the scheduler preempts a running request (recompute later) when
  `allocate_slots` fails (`vllm/vllm/v1/core/sched/scheduler.py:928-1000`).
- **Block size default is now 64 tokens**, not 16 (`vllm/vllm/config/cache.py:185`;
  `DEFAULT_GPU_MEMORY_UTILIZATION = 0.92`). Prefix hits land at `hash_block_size` granularity.
- **Duplicates:** no de-duplication of two requests computing the same block at once (see
  `delayed_reuse.md`).

### llama.cpp: whole-prompt (session-level) caching

- Not a shared block tree. Each server slot holds its own KV; a separate RAM **prompt cache**
  stores whole prompt states (`--cache-ram`, default 8192 MiB; `common/common.h:665`).
- A new task reuses the stored prompt with the longest common prefix
  (`tools/server/server-slot-sched.cpp:167`, `find_better`), and idle slots are chosen least
  recently used first (`server-slot-sched.cpp:314-330`).
- When over the limit it drops **the oldest whole entry** (`server-slot-sched.cpp:277-300`,
  `update`).
- This is **session-level eviction**: the unit is a whole prompt of arbitrary size. That is the
  variant the plan's theory track reduces from offline caching with arbitrary sizes (NP-hard),
  so llama.cpp is a concrete example for that section.

### Transformers (continuous batching): no eviction policy to test

- Blocks are hashed with their parent hash (`compute_block_hash(parent_hash, tokens)`) and shared
  by reference count (`src/transformers/generation/continuous_batching/cache_allocators/cache_allocator.py:26-110`).
- Unreferenced complete blocks are kept for reuse, but under memory pressure the scheduler calls
  `evict_cached_blocks()`, which **drops all of them at once**: "cached blocks are a bonus, never
  worth starving live requests" (`continuous_batching/cache.py:445-455`,
  `scheduler.py:180-195`).
- So it has prefix sharing but no eviction order. Not a useful target for adversarial search.

## Where our model differs from all of them

1. **Admission under memory pressure.** We admit what fits and pay for the rest (rule 9).
   Every engine above delays instead: vLLM preempts, SGLang retracts, Transformers stops
   admitting below a safety margin. Real systems turn memory pressure into **queueing delay**.
   Adversarial sequences always fit (rule 9 never fires), so this matters only for trace replay.
2. **Decode growth.** Engines allocate blocks as output is generated and cache full ones too.
   Our request's footprint is its prompt path for its whole lifetime.
3. **When a block becomes reusable** (version 2). vLLM: as soon as its block is computed.
   SGLang: after prefill. Version 1 (immediate) is optimistic for SGLang; version 2 with ready
   time = end is pessimistic for both. See `delayed_reuse.md`.
4. **End times don't depend on the cache.** A hit shortens prefill in reality; here end times are
   inputs (stretch A).
5. **Cost.** `c(d) = a + b·d` is a first-order prefill cost model (per-token MLP/projection work
   plus attention growing with position). Queueing and batching effects on TTFT are left out.
6. **Not modelled:** offloading tiers (SGLang HiCache, vLLM CPU offload / LMCache, Mooncake
   store), cache-aware routing across replicas.

## Real-world scale

Rough cache capacities, back-of-envelope arithmetic (KV bytes per token = 2 × layers × KV heads × head dim ×
2 bytes for bf16; memory left after weights at vLLM's 0.92 utilisation default). Not measured.

| setup | KV per token | KV memory | capacity |
|---|---|---|---|
| Llama-3.1-8B, 1× H100 80 GB | 128 KiB | ~55 GB | ~430k tokens ≈ 27k blocks of 16 (≈ 6.7k of 64) |
| Llama-3.1-70B, 4× H100 | 320 KiB | ~150 GB | ~470k tokens ≈ 29k blocks of 16 (≈ 7.3k of 64) |

- Real prompts are thousands of tokens: dozens to hundreds of 16-token blocks deep.
- Trace universes: freeinference has 39.6 million distinct blocks; E1 already simulated caches
  from 4k to 1M blocks.
- `3x4` is 12 blocks (192 tokens). It is small on purpose: exact OPT is exponential for the DP.
  The plan finds bad patterns on small instances, amplifies them, proves a lower bound as a
  function of K, and replays the amplified sequences at trace scale. How far exact OPT reaches
  is in `docs/opt_solvers.md`.

## Real traces

None of the four repos contains traces. What they offer:

- **Replay of the Mooncake traces.** SGLang's benchmark downloads the four public Mooncake
  (Kimi / Moonshot AI, FAST '25) traces (`sglang/python/sglang/benchmark/datasets/common.py:15-20`);
  vLLM has a `TimedTrace` reader for the same shape (`vllm/vllm/benchmarks/datasets/datasets.py:1433`).
  We use them in E1: `docs/notes/e1_findings.md`, "Update, 8 Dec 2026".
- **Recording our own.** vLLM publishes `BlockStored` (block hashes plus parent hash) and
  `BlockRemoved` events (`vllm/vllm/distributed/kv_events.py:59,126`); SGLang can dump incoming
  requests (`dump_requests_folder`). Either would need a running deployment (GPU and real users).

## What this means for the OPT solvers and the report

- The default solvers solve the **leaf-only, non-blocking-admission** problem: a clean model of
  SGLang, and a close approximation of vLLM under LRU. With `holes=True` they solve vLLM's actual
  eviction rule. Say both explicitly in the report.
- The "worst case" measured is about **which blocks get evicted**, not latency. A real system
  turns some of those misses into queueing delay instead of recomputation.
- llama.cpp gives a real example of session-level caching for the hardness section.
- Version 2 (delayed reuse) is the most realistic core variant for SGLang, so the solvers must
  handle it, as the proposal requires ("no version 2 ratio is reported before DP, ILP and brute
  force agree").
