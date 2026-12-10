# PrefixSim parity (N7)

Ten small timed sequences, replayed in our simulator and in PrefixSim, LRU and FIFO.

> Our column runs the registered `lru` and `fifo` policies. Rerun on 10 Dec 2026: every number
> in the version 1 results table is the same as with the earlier test-only stand-ins.
>
> **The PrefixSim side is checked against the real binary.** The script runs a ~40-line Python
> model of PrefixSim's serve loop (`emulate_prefixsim`, written from
> `external/PrefixSim/src/simulator.cpp`, `libCacheSim/.../LRU.c`, `FIFO.c` and
> `doc/design.md`) and the built `prefixsim` binary on every case, and exits 1 if they
> disagree on hits, misses, skipped requests, recompute cost or evictions. On 23 Nov they
> agreed in all 20 rows. The tests pin the emulation to those numbers, so they need neither
> the binary nor `data/`. The emulation stays only as that cross-check; it is not a PrefixSim
> reimplementation (out of scope in the proposal).

## Setup

PrefixSim is cloned at `external/PrefixSim`, commit `160d5f81724dd9ec28b10d6abb64615e6adbb332`,
libCacheSim submodule at `3fa480b6894ed1b9f75b8a9c737a2e34c2ca6016`.

Build (works on Fedora 45; needs the glib headers, `glib2-devel`, plus `libzstd-devel`;
tcmalloc is optional; cmake and ninja come from the venv):

```bash
sudo dnf install glib2-devel libzstd-devel
git -C external/PrefixSim submodule update --init --recursive
. .venv/bin/activate && uv pip install cmake ninja
cd external/PrefixSim && cmake -G Ninja -B _build -DCMAKE_BUILD_TYPE=Release \
  && ninja -C _build prefixsim traceConvLLM tracePrint
```

As a check on the real data, `tracePrint data/madsys/freeinference.lcp.zst lcp --print-stat 1`
reports n_req 327548, n_block 656240179 and n_unique_block 39578367, the same counts our
`trace_io.read_lcp` reads from the header.

Reproduce everything with one command (from the repo root, venv active):

```bash
python scripts/prefixsim_parity.py
```

For each case, the script writes PrefixSim's JSONL to `experiments/results/prefixsim_parity/`
(gitignored), converts it with `traceConvLLM` to `.lcp.zst`, and runs
`prefixsim --algo lru,fifo --cache-size K --cost-model uniform|linear:A,B`.

The JSONL conventions differ between the two tools, so the script writes its own JSONL and
does not use our `write_trace`:

| | ours (`trace_io.write_trace`) | PrefixSim |
|---|---|---|
| `timestamp` | **start** | **completion** (`doc/lcp_format.md:89-93`) |
| other time field | `end_timestamp` (end) | `timestamp_arrival` (start) |
| order | any; we sort events | lcp requires non-decreasing completion (`src/lcp_writer.cpp:122-129`) |

So passing one of our JSONL files straight to `traceConvLLM` would read our start times as
completion times. Block ids are shifted by +1 on export, so none is 0. Every case here has
prefix-unique ids, so PrefixSim's `(parent, raw)` interning keeps our block identity.

Costs: PrefixSim's `linear:A,B` charges `A + B*p` at the 0-based position `p`. Ours charges
`a + b*d` at the 1-based depth `d`. They are the same with `a = A - B`, `b = B`. Nine cases use
`uniform`. C9 uses `position` (`linear:1,1`), which is our `CostModel(0, 1)`.

## How the two simulators differ

Everything in the results follows from six modelling differences. Each one is labelled
here and cited by its label in the explanations below.

| | ours (version 1, `simulator.py`) | PrefixSim (`src/simulator.cpp` `serve()`) |
|---|---|---|
| **D1 when a request is served** | at its **start**, events in time order (ends before starts at equal times, then file order) | atomically at its **completion**, in completion order (`lcp_format.md:82,89-93`). The start time is stored but never read by the simulator (`design.md:862-863`: "No time model … no batching, scheduling, or concurrency") |
| **D2 what counts as a hit** | the leading resident run only (rule 5, `cache.hit_length`) | **every** resident block, even after a miss (`design.md` "A block after a miss still counts") |
| **D3 what can be evicted** | only leaves of the resident prefix tree, so the cache stays prefix-closed | any block; blocks are independent objects (`design.md:856-860`) |
| **D4 pinning** | every block of every **in-flight** request, from start to end | only the arriving request's own blocks, and only while it allocates (phase 2; `simulator.cpp:341-354`) |
| **D5 requests that don't fit** | admit the shallowest blocks that fit, count the rest as `overflow_blocks` (rule 9) | a request with more distinct blocks than K is **skipped** and left out of every count (`simulator.cpp` `serve()`, "Requests larger than the cache") |
| **D6 recency / admission stamp** | `t` = the request's start index, the same for all its blocks; ties go to the deeper block | the order of phase-3 calls, made at completion and deepest block first, so the root ends up most recent |

D6 makes the two LRUs agree whenever D1 does not come into play. In PrefixSim, the deepest-first
replay gives each request a strict order: root newest, deepest block oldest. Our tie-break
(deeper goes first) produces the same order. Under LRU, PrefixSim also never evicts a non-leaf,
so D3 never bites for LRU. The argument: every request touches its whole root path, so a parent
is always strictly more recent than its children. The least-recent unpinned block therefore has
no unpinned resident child. Any child it has is pinned, which means it belongs to the arriving
request, and then the parent belongs to it too and is pinned as well. FIFO has no such
guarantee, because a hit does not refresh the queue.

## The ten sequences

`[a,b,c] s→e` is a request for blocks a, b, c (root first) that starts at tick s and ends at
tick e. "Sequential" means request i runs over [i, i+1). K is the capacity in blocks.

| case | K | requests | what it probes |
|---|---|---|---|
| C1 sequential-fits | 8 | sequential `[1,2,3] [1,2,4] [1,2,3] [5,6]` | sanity: no overlap, no eviction |
| C2 sequential-pressure | 4 | sequential `[1,2,3] [4,5] [1,2,3] [4,5,6] [1,2]` | eviction without overlap (D3 for FIFO) |
| C3 fifo-orphan | 3 | sequential `[1] [1,2] [1,2,3] [9] [1,2]` | FIFO evicts a root and keeps its children (D2, D3) |
| C4 recency-at-completion | 4 | `[1,2] 0→10`, `[3,4] 1→2`, `[5,6] 11→12`, `[1,2] 13→14` | a long request's stamp (D1, D6) |
| C5 served-at-completion | 8 | `[1,2,3] 0→10`, `[1,2] 1→3` | the short request finishes first (D1) |
| C6 arrives-before-registration | 8 | `[1,2,3] 0→10`, `[1,2,4] 5→15` | B arrives while A is still running (D1, delayed reuse) |
| C7 concurrency-overflow | 2 | `[1,2] 0→10`, `[3,4] 1→2`, `[3,4] 3→4` | in-flight pins fill the cache (D4, D5) |
| C8 oversized-request | 2 | sequential `[1,2,3] [1,2,3] [1,2]` | request larger than K (D5) |
| C9 gap-hit-position-cost | 3 | sequential `[1] [1,2] [1,2,3] [9] [1,2,3]`, cost `linear:1,1` | same hit count, different cost (D2) |
| C10 mixed | 6 | 14 overlapping requests, seeded (`random.Random(7)`), over three sessions under root 0 | all of the above together |

## Results

h/m = block hits/misses. ovf = our `overflow_blocks`. skip = PrefixSim's `n_req_skipped`.
"hits per req" lists hits in file order, with `-` for a skipped request. Cost = recompute cost:
our `SimResult.cost`, and `(1 - compute_saving_ratio) × total cost` on the PrefixSim side.
PrefixSim h/m/skip and cost are the binary's numbers (the emulation gives the same in every
row). The binary reports totals only, so "PrefixSim hits per req" comes from the emulation.

| case | K | policy | ours h/m/ovf | ours hits per req | PrefixSim h/m/skip | PrefixSim hits per req | ours cost | PrefixSim cost |
|---|---|---|---|---|---|---|---|---|
| C1 | 8 | lru | 5/6/0 | 0,2,3,0 | 5/6/0 | 0,2,3,0 | 6 | 6 |
| C1 | 8 | fifo | 5/6/0 | 0,2,3,0 | 5/6/0 | 0,2,3,0 | 6 | 6 |
| C2 | 4 | lru | 4/9/0 | 0,0,2,1,1 | 4/9/0 | 0,0,2,1,1 | 9 | 9 |
| C2 | 4 | fifo | 4/9/0 | 0,0,2,1,**1** | **3/10**/0 | 0,0,2,1,**0** | 9 | 10 |
| C3 | 3 | lru | 5/4/0 | 0,1,2,0,2 | 5/4/0 | 0,1,2,0,2 | 4 | 4 |
| C3 | 3 | fifo | 5/4/0 | 0,1,2,0,**2** | **4/5**/0 | 0,1,2,0,**1** | 4 | 5 |
| C4 | 4 | lru | **0/8**/0 | 0,0,0,**0** | **2/6**/0 | 0,0,0,**2** | 8 | 6 |
| C4 | 4 | fifo | **0/8**/0 | 0,0,0,**0** | **2/6**/0 | 0,0,0,**2** | 8 | 6 |
| C5 | 8 | lru | 2/3/0 | **0,2** | 2/3/0 | **2,0** | 3 | 3 |
| C5 | 8 | fifo | 2/3/0 | **0,2** | 2/3/0 | **2,0** | 3 | 3 |
| C6 | 8 | lru | 2/4/0 | 0,2 | 2/4/0 | 0,2 | 4 | 4 |
| C6 | 8 | fifo | 2/4/0 | 0,2 | 2/4/0 | 0,2 | 4 | 4 |
| C7 | 2 | lru | **0/6/4** | 0,0,0 | **2/4/0** | 0,0,2 | 6 | 4 |
| C7 | 2 | fifo | **0/6/4** | 0,0,0 | **2/4/0** | 0,0,2 | 6 | 4 |
| C8 | 2 | lru | **4/4/2** | 0,2,2 | **0/2/2** | -,-,0 | 4 | 2 |
| C8 | 2 | fifo | **4/4/2** | 0,2,2 | **0/2/2** | -,-,0 | 4 | 2 |
| C9 | 3 | lru | 5/5/0 | 0,1,2,0,2 | 5/5/0 | 0,1,2,0,2 | 10 | 10 |
| C9 | 3 | fifo | 5/5/0 | 0,1,2,0,2 | 5/5/0 | 0,1,2,0,2 | **10** | **8** |
| C10 | 6 | lru | 30/8/1 | 0,1,2,1,2,2,1,3,4,4,3,3,3,1 | 29/9/0 | 1,0,2,1,2,2,3,1,4,3,3,3,3,1 | 8 | 9 |
| C10 | 6 | fifo | 30/8/1 | 0,1,2,1,2,2,1,3,4,4,3,3,3,1 | 28/10/0 | 1,0,2,1,2,2,3,1,4,3,3,3,2,1 | 8 | 10 |

Agreement: 7 of 20 rows are identical in every column (C1, C2-lru, C3-lru, C6, C9-lru). In
C5, the totals agree but which request gets the hits does not.

## Every difference, explained

**C1, C2-lru, C3-lru, C9-lru: identical.** The requests are sequential, so D1 does not apply.
For LRU, D6 makes the eviction orders coincide and keeps PrefixSim's cache prefix-closed (see
above), so D2 and D3 never come into play.

**C2-fifo (ours 4 hits, PrefixSim 3).** PrefixSim inserts deepest first, so its FIFO queue after
`[1,2,3]` is 3, 2, 1 (oldest first). `[4,5]` evicts 3. `[1,2,3]` then hits 1 and 2 and evicts 5,
leaving 4 resident without its child 5. `[4,5,6]` needs two slots. The two oldest blocks that are
not pinned are 2 and 1, so PrefixSim evicts the **root path** and keeps 3 as an orphan (D3).
The final `[1,2]` misses both blocks. Our FIFO can only evict leaves: it takes 3 and then 2,
keeps root 1, and the final `[1,2]` hits 1. The orphaned 3 in PrefixSim is a wasted slot:
nothing hits it again here, and under our hit rule (D2) nothing could.

**C3-fifo (ours 5, PrefixSim 4).** After `[1,2,3]`, PrefixSim's FIFO evicts the oldest block,
root 1, to admit 9 (D3). The final `[1,2]` misses 1 and **hits 2 past the gap** (D2). Ours must
evict leaf 3, keeps 1 and 2, and hits both. PrefixSim's rule lets it count hits that a vLLM- or
SGLang-style leading match would not (design.md says so itself). Here it still loses, because it
evicted the root.

**C4 (ours 0 hits, PrefixSim 2, both policies).** D1 + D6. The long request A=`[1,2]` (0→10)
stamps its blocks at its start in our model, so after it ends they look older than B's
(`[3,4]`, 1→2). C=`[5,6]` at 11 evicts A's blocks, and D=`[1,2]` misses. PrefixSim serves A at
its completion (10), after B (2), so A's blocks are the newest. C evicts B's blocks instead, and
D hits 2. FIFO behaves the same way, because the admission stamp is also start vs completion.
Neither is "right". Ours matches an engine that stamps at allocation. PrefixSim matches one that
stamps at free time: vLLM appends a request's blocks to the free (eviction) queue when it frees
them, so in vLLM recency among freed blocks is set by the **end** time
(`vllm/v1/core/block_pool.py:831`, see `docs/delayed_reuse.md`).

**C5 (same totals, hits moved to another request).** D1. A=`[1,2,3]` (0→10), B=`[1,2]` (1→3). We
serve B at its start, while A is in flight, so B reuses A's blocks immediately: hits 0, 2.
PrefixSim serves B first because it **finishes** first, so B misses and A is credited with B's
blocks: hits 2, 0. That is reuse running backwards in time: A started before B and had to
compute blocks 1 and 2 itself. The totals agree only because the cache is large enough. The
cost is attributed to the wrong request, and under pressure the totals diverge too (C10).

**C6 (identical, but both are optimistic).** B=`[1,2,4]` arrives at 5, while A=`[1,2,3]` (0→10)
is still running. We give B two hits through immediate reuse. PrefixSim gives B two hits because
A completed (10) before B **completed** (15). The two agree. However, PrefixSim's documented
semantics are "a block becomes reusable when its request completes" (`lcp_format.md:89-91`), and
under those semantics B, which started at 5, could not have used A's blocks. PrefixSim matches
at completion rather than at arrival, which hides this. A model with true delayed reuse (our
version 2) would give B 0 hits. This case is the bridge to `docs/delayed_reuse.md`.

**C7 (ours 0 hits / 4 overflow, PrefixSim 2 hits).** D4 + D5. A=`[1,2]` holds both slots pinned
from 0 to 10. B and C (`[3,4]`, both during A) cannot be admitted at all in our model: their
blocks overflow (rule 9), so C misses. PrefixSim has no in-flight state. It serves B (end 2),
then C (end 4), which hits B's blocks, then A (end 10), which evicts them. Under sustained
concurrency our capacity is effectively smaller than PrefixSim's, which is the more realistic
behaviour: a real engine cannot evict blocks that a running request is using.

**C8 (ours 4 hits / 2 overflow, PrefixSim 0 hits / 2 skipped).** D5. The 3-block requests do not
fit in K=2. We admit their two shallowest blocks and count one overflow each, so the second
`[1,2,3]` and the final `[1,2]` hit 2 each. PrefixSim skips both oversized requests: they add
nothing to the counts and touch nothing in the cache. The final `[1,2]` then misses 2. The two
hit ratios average over different sets of requests (ours over 8 blocks, PrefixSim's over 2).
Always compare `n_req_skipped` with our `overflow_blocks` before comparing ratios.

**C9-fifo (same hits, cost 10 vs 8).** D2 + D3 under the position cost. As in C3, PrefixSim's
FIFO evicts root 1 to admit 9. The final `[1,2,3]` then misses position 0 (cost 1) and hits
positions 1 and 2. Ours evicts leaf 3 and misses depth 3 (cost 3). The hit counts are equal,
5 each. PrefixSim's recompute cost is 2 lower because its miss is at the cheap root. (It assumes
the engine can prefill block 1 alone and reuse 2 and 3 after the gap.) With a depth-dependent
cost, block counts alone are not enough for parity.

**C10 (ours 30 hits, PrefixSim 29 for LRU and 28 for FIFO).** Every mechanism above at once.
Indices are in file order:
- requests 0/1 (`[0,1,2]` 1→5 and `[0]` 3→4) and requests 6/7 (`[0,7,8]` 8→12 and
  `[0,7,8,9]` 8→9): the C5 swap. The request that finishes first is served first in PrefixSim,
  so the hits move to the other request of the pair (ours 0,1 and 1,3; PrefixSim 1,0 and 3,1).
- request 9 (`[0,7,8,9]` 10→14) and request 10 (`[0,1,2,3]` 10→11): in our model, request 9 is
  in flight and pins all four of its blocks, so request 10 cannot evict anything. Its block 3
  overflows (the 1 in `ovf`), and request 9 keeps all 4 hits. PrefixSim serves request 10 first
  (it ends at 11) and evicts block 9 to make room. Request 9, served at 14, then misses block 9:
  3 hits instead of 4 (C7's D4, seen from the other side).
- request 12 under FIFO (ours 3 hits, PrefixSim 2): FIFO's structural eviction (C2/C3, D3).

## Parity under delayed reuse (version 2, plan V2)

The same ten cases with `reuse="delayed"`: a block is reusable only once the request that computed
it has ended (rules 5′ and 10–14, `docs/delayed_reuse.md`). PrefixSim has no setting for this, so
its column is the same as above. Run on 10 Dec 2026 with
`python scripts/prefixsim_parity.py --delayed`. LRU and FIFO give the same version 2 numbers on every case.

| case | ours v1 h/m | ours v2 h/m/ovf | v2 hits per request | PrefixSim h/m/skip (lru; fifo) | cost v1 → v2 | PrefixSim cost (lru; fifo) |
|---|---|---|---|---|---|---|
| C1 | 5/6 | 5/6/0 | 0,2,3,0 | 5/6/0 | 6 → 6 | 6 |
| C2 | 4/9 | 4/9/0 | 0,0,2,1,1 | 4/9/0; 3/10/0 | 9 → 9 | 9; 10 |
| C3 | 5/4 | 5/4/0 | 0,1,2,0,2 | 5/4/0; 4/5/0 | 4 → 4 | 4; 5 |
| C4 | 0/8 | 0/8/0 | 0,0,0,0 | 2/6/0 | 8 → 8 | 6 |
| C5 | 2/3 | **0/5**/0 | 0,0 | 2/3/0 | 3 → **5** | 3 |
| C6 | 2/4 | **0/6**/0 | 0,0 | 2/4/0 | 4 → **6** | 4 |
| C7 | 0/6 | 0/6/4 | 0,0,0 | 2/4/0 | 6 → 6 | 4 |
| C8 | 4/4 | 4/4/2 | 0,2,2 | 0/2/2 | 4 → 4 | 2 |
| C9 | 5/5 | 5/5/0 | 0,1,2,0,2 | 5/5/0 | 10 → 10 | 10; 8 |
| C10 | 30/8 | **24/14**/1 | 0,0,2,1,2,2,1,1,1,4,3,3,3,1 | 29/9/0; 28/10/0 | 8 → **14** | 9; 10 |

- **Only the overlapping cases that share blocks change: C5, C6 and C10.** Sequential cases are
  identical, as they must be, because every request ends before the next starts. C4, C7 and C8
  have no overlapping requests that share a block.
- **C5 and C6.** The second request starts while the first is still computing the shared blocks,
  so it computes them again. PrefixSim still credits two hits, because it matches at completion
  time (D1).
- **C10.** Six hits are lost to the same effect. Version 1 was one hit *above* PrefixSim here;
  version 2 is four to five hits *below* it.
- **So version 2 does not bring us closer to PrefixSim.** PrefixSim's "reusable at completion"
  orders requests by completion but serves each one there, so a request sees blocks finished after
  it started. Version 2 matches engines that look up the prefix when a request starts
  (`docs/delayed_reuse.md`), which PrefixSim does not model. Do not use PrefixSim as a reference
  for version 2 numbers.

## Takeaways for using PrefixSim as a cross-check

- For **sequential traces under LRU**, the two simulators should agree exactly (C1, C2, C3 and
  C9 under LRU). That is the regression check worth wiring up for the real policies.
- FIFO parity can only be partial: PrefixSim's FIFO ignores the tree (D3) and counts hits past
  gaps (D2). Our FIFO is the leaf-restricted version that plan §4 specifies.
- Any trace with overlapping requests will differ, because the two simulators answer different
  questions (D1, D4). PrefixSim has no concurrency and replays in completion order. Ours has
  concurrency and reuses immediately at the start. Neither models a block that is computed but
  not yet reusable; that is our version 2, compared below.
- Compare ratios only after comparing `n_req_skipped` (PrefixSim) with `overflow_blocks` (ours).
