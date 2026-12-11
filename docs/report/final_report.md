# Adversarial stress-testing of prefix-cache eviction

Komandur Sridhar Sreevatsan (1012332), Vyoman Jain (1012539), Tejas Prasad (1012328), Nishumbh Shah (1012439)

Computational Thinking for AI, group project

## Problem, model and algorithms

The eviction policies are described under "Policies under test" (the hardened policy under E6),
and references are listed at the end.

### The problem

LLM servers keep the key/value (KV) cache of prompt prefixes in fixed-size blocks (16 tokens in
our main traces), so a request that shares a prefix with an earlier one skips recomputing it. The
cache is a prefix tree. When it is full an eviction policy picks a block to drop, and a bad choice
forces recomputation later. Published work studies these policies on average traffic or on
hand-built worst cases. We ask which request sequences make a given policy pay the most relative
to the best schedule possible, and whether real traffic contains them. For a sequence σ and cache
size K we measure

ρ(σ) = cost_policy(σ, K) / cost_OPT(σ, K),

where OPT is the cheapest eviction schedule when all of σ is known in advance.

### Model

Requests are root-to-block paths in a prefix tree, each with an integer start and end time.

1. The cache holds at most K blocks.
2. It is prefix-closed: a block is resident only if its parent is.
3. Events are processed in time order; at equal times ends come before starts.
4. A request pins every block on its path from start to end; a pinned block cannot be evicted.
5. Its hit length is the number of leading blocks resident when it starts.
6. It pays c(d) = a + bd for each missed block at depth d, at its start.
7. At its start all its blocks become resident and pinned.
8. Eviction happens only at a start, only when space is needed, and only removes unpinned leaves.
   The policy chooses which.
9. If pinned blocks leave too little room, the shallowest missing blocks that fit are admitted;
   the rest are paid for and not cached.

The pinned set depends only on the timing, never on the policy. Generated instances keep it within
K, so rule 9 fires only on real traces.

**Version 2, delayed reuse.** A block admitted by a miss is *pending* until the request computing
it ends. A pending block takes one slot and is not a hit: a request that needs it pays again, and
it becomes ready at the earliest end among the requests computing it (rules 5′ and 10–14,
`docs/delayed_reuse.md`).

**Holes.** A variant without rule 2: any unpinned block may be evicted (stretch B, results in the
Stretch B chapter).

**Relation to real engines** (source checked 8 Dec 2026, `docs/real_systems.md`). The leaf-only
model with delayed reuse is a fair abstraction of SGLang, and the holes variant of vLLM, which
reuses at once. llama.cpp caches whole prompts and Transformers flushes its whole cache under
pressure; neither fits a block tree. We do not model schedulers: end times are inputs and do not
react to hits.

### Computing OPT

Several independent solvers check one another (`src/prefixadv/opt/`, `docs/opt_solvers.md`).

| solver | what it is | where we use it |
|---|---|---|
| DP | frontier of cache contents, one step per request | search loops, up to 24 blocks |
| gap ILP | one 0/1 variable per gap between two uses of a block | larger universes, trace slices |
| LP bounds | relaxation of the gap ILP plus rounding: lower ≤ OPT ≤ upper | traces too big to solve |
| per-step ILP, SAT, brute force | direct formulations | cross-checks |

The gap program rests on one observation: a block enters only on a request, so between two uses
the only decision is whether it stays until the next one. This shrinks the per-step program from
blocks × requests variables to at most one per block access (on a 2,000-request Bailian slice,
59,000 against 281 million). At 3 × 4 with 20 requests the DP solves about 11,000 instances a
second and the gap ILP 440; at 6 × 6 the order reverses (13 against 1,283). Past about 48 blocks
the DP is unusable, while the gap ILP solves 128 sessions × depth 16 × 2,560 requests in 38 s.

On the seven real-slice settings in `docs/opt_solvers.md` (Mooncake [Mooncake] and Bailian traceA [bailian]) the LP
bounds met on six, which proves OPT there, and were 0.005% apart on the seventh. LRU paid 8–29%
more than OPT on them. That is small next to the ratios of the adversarial sequences below.
Version 2 is solved by the DP, the gap ILP and brute force, cross-checked on random instances.

## Theory and complexity

Notation: a *schedule* chooses what stays resident. At each start the cache must hold the pinned
set Pin (which contains the request's path P), at most K blocks, and, in the prefix-closed model,
the parent of every resident block. A block enters only when a request for it starts. Instances
are those where Pin never exceeds K.

### 1. On-demand eviction loses nothing

**Theorem 1.** For every schedule A there is a schedule L that evicts only at a start, only when
space is needed and only as many blocks as needed (rule 8), with cost(L) ≤ cost(A).

*Proof.* A may evict at any time; only its resident set after each start matters for later hits.
L admits each request's path and evicts as follows, keeping the invariant R_L ⊇ R_A after every
start. Both start empty. At a start with path P, the invariant before the start means every block
L misses is also missed by A, so L pays no more than A.

Let U = R_L ∪ P and let R_A' be A's resident set after this start. R_A' ⊆ R_A ∪ P ⊆ U. If
|U| ≤ K, L keeps U. Otherwise |U| > K ≥ |R_A'|, so U \ R_A' is not empty. Take a deepest block b
in U \ R_A'. A child of b that lies in U is not in R_A', because R_A' is prefix-closed and does
not contain b. Since b is deepest, it has no child in U, so it is a leaf of U. It is not pinned,
because Pin ⊆ R_A'. So L may evict b. The set U − b still contains R_A', and we repeat until
|U| = K. ∎

**Holes.** The same argument with "any block of U \ R_A'" in place of "a deepest block".

**Version 2 (delayed reuse).** Strengthen the invariant: every block of R_A is in R_L and becomes
ready in L no later than in A (a block that is already ready counts as ready now). At a start, the
leading ready blocks of P in A are then ready in L, so L's hit length is at least A's and L pays
no more (rule 6; `docs/delayed_reuse.md`). Both then compute the blocks after their own hit
length. A block of P that is absent in A becomes ready in A at this request's end e; in L it is
absent too and gets e, or is already ready, or is pending and gets the earlier of e and its old
time (rule 11). A pending block that A computes again gets min(old time in A, e), and L's time is
at most that for the same reason. So the invariant holds after admission. For the eviction step: a
block that is pending at this start is on the path of an in-flight request, the one whose end is
its ready time, so it is in Pin and hence in R_A'. The block b that L evicts is outside R_A', so
it is neither pinned nor pending, and the step is unchanged. Ties follow rules 3 and 12: ends come
first, and simultaneous starts are taken one at a time in file order. ∎

*Numerical support:* `test_on_demand_eviction_loses_nothing`,
`test_holes_on_demand_eviction_loses_nothing` (`tests/test_opt.py`) and
`test_dp_equals_brute_force` (`tests/test_delayed.py`).

### 2. Session-level eviction is NP-hard

**Theorem 2.** If the unit of eviction is a whole session (a request needs its whole session
resident, and a session is kept or dropped as one), computing offline OPT is strongly NP-hard,
already with uniform block cost and one request at a time.

*Proof.* Reduce from offline caching with multi-size pages in the **bit model** with **forced**
caching: pages p of integer size s_p, a cache of size K ≥ max s_p that starts empty, every
requested page must be in the cache when it is served, and a miss on p costs s_p. (A page is
loaded when it is requested; loading it earlier at the same price never helps.) Chrobak,
Woeginger, Makino and Xu prove this strongly NP-complete [CWMX12]. Give each page p its own chain
of s_p blocks (a session), keep the capacity K, and turn the request sequence into requests for
whole chains, one at a time. Only the requested chain is pinned, and it fits because s_p ≤ K, so
every sequence is legal. Eviction removes whole chains, so a cache state is a set of pages of
total size at most K; the requested chain must be resident; and a miss costs s_p under uniform
block cost. Schedules and their costs correspond one to one. The output lists every block of every
requested chain, so its length is at most the number of requests times max s_p. That is
polynomial for instances whose sizes are polynomially bounded, which is enough because the source
problem is strongly NP-hard. ∎

The reduction gives the bit model only: a depth-based cost cannot make every session's
miss cost 1. Real systems that evict whole prompts exist (llama.cpp, `docs/real_systems.md`).

### 3. Block-level eviction

#### 3.1 With holes, immediate reuse: polynomial

In the gap program (`src/prefixadv/opt/gap.py`) a block is forced to stay while it is pinned. No
request for it starts between two consecutive uses, so within a gap it is pinned for one run of
starts directly after the earlier use. What is left of the gap is again a run of consecutive
starts, and one variable y says whether the block stays resident over it (dropping it part of the
way costs the same miss and frees less). With holes the only constraints are, for each start t,
that the y covering t sum to at most K − F_t, where F_t ≥ 0 counts the pinned blocks, and
0 ≤ y ≤ 1. K − F_t is a non-negative integer on every instance where OPT is defined. Every column
of the capacity rows has its ones in consecutive rows: the matrix is an interval matrix, which is
totally unimodular, and adding the bound rows keeps it so. By Hoffman and Kruskal [HK56] a totally
unimodular system with integer right-hand sides has only integral vertices, so the linear
programming relaxation already gives OPT, in polynomial time. ∎

Version 2 needs no statement here: it is defined for prefix-closed caches only (rule 14).

#### 3.2 Leaf-only (prefix-closed): open

We have neither a hardness proof nor a polynomial algorithm.

- The prefix rows (a child is kept only if its parent is) break the interval structure. On 3,000
  small random cases without overlap and 3,000 with it (`random_case` in `tests/reference.py`, at
  most 12 requests), the LP optimum was below OPT in 15% and 14%, by up to 17% and 16% of OPT.
- Exact solving gets expensive with size (`docs/opt_solvers.md`): the DP is unusable past about
  48 blocks, and on three real slices with 34,015 to 60,657 variables the gap ILP did not finish
  within 60 s (on 6,251 variables it took 2.2 s).
- Yet on the seven real-slice settings listed there, the LP lower bound and its rounded upper
  bound met on six and were 0.005% apart on the seventh. On its larger random benchmark sequences
  they were within 1%. This is not true of tiny instances (first point). Hard instances, if they
  exist, were not common in what we tried.

### 4. A lower-bound family for LRU

**The cycle family** (`src/prefixadv/analysis/lower_bound.py`). m ≥ 2 sessions of depth D ≥ 1
below a shared prefix of length s ≥ 0; cache K = s + (m − 1)D; request the full paths of sessions
1, …, m, 1, …, m, … one at a time, n ≥ m requests. Let P be the cost of the prefix, S the cost of
one session's D blocks, and c(d) = a + bd with a, b ≥ 0, not both zero (so S > 0).

**Theorem 3.** In the prefix-closed model, cost_LRU = P + nS and cost_OPT = P + F·S, where
F = (m − 1) + ⌈(n − m + 1)/(m − 1)⌉. Hence cost_LRU / cost_OPT → m − 1 = (K − s)/D as n grows.

*Proof.* The prefix is pinned at every start, so it is paid once. From request m on, a request
needs D free slots and the cache is full. LRU takes them from the session used longest ago,
deepest block first, which is exactly the session requested next. So every request misses all D
of its session blocks.

*OPT, upper bound.* Belady's rule on whole sessions (evict the session used furthest ahead,
deepest block first) only ever removes leaves, so it is a legal schedule. It is classical paging
with m pages and m − 1 slots: it misses the first m − 1 requests and then once every m − 1
requests, F times in all.

*OPT, lower bound.* This is the part that does not follow from paging: a schedule here may keep
parts of sessions. Take any schedule. Call it a *saving* when a session block (not a prefix block)
of the request made at start u is still resident at its next use, start u + m. A block enters only
when requested, so it is then resident after each of the starts u + 1, …, u + m − 1. Savings exist
only for u = 1, …, n − m, and cost = P + nS minus the total value of the savings.

Mark the starts p_k = m + k(m − 1) for k = 0, …, q − 1, where q = ⌈(n − m)/(m − 1)⌉. If n = m then
q = 0, there are no savings and F = m = n, so assume n > m. The run u + 1, …, u + m − 1 of every
saving contains exactly one marked start. So the total saving is the sum over marked starts of
what the savings crossing it are worth.

At a marked start, the requested session fills D slots and the prefix s, leaving (m − 2)D slots
for the other m − 1 sessions, and only their blocks can be savings crossing it. Prefix closure
makes what each keeps a prefix of length h_i ≤ D, worth W(h_i) = c(s+1) + … + c(s+h_i). W is convex
because c is non-decreasing; extend it linearly between integers. A sum of convex functions on the
polytope {0 ≤ h_i ≤ D, Σh_i ≤ (m − 2)D} is largest at a vertex. A vertex has at most one h_i
strictly between 0 and D, and only if Σh_i = (m − 2)D; that h_i would then be a multiple of D.
So every h_i is 0 or D: at most m − 2 whole sessions. The savings crossing one marked start are
worth at most (m − 2)S.

The last marked start is crossed only by savings with u from (q − 1)(m − 1) + 1 to n − m. Write
n − m = q(m − 1) − r with 0 ≤ r < m − 1. That is m − 1 − r values of u, so m − 1 − r sessions,
and these savings are worth at most min(m − 2, m − 1 − r)·S.

The total saving is therefore at most S times q(m − 2) if r = 0, and q(m − 2) − r + 1 if r ≥ 1.
In both cases this equals n − F. So cost_OPT ≥ P + nS − (n − F)S = P + F·S. ∎

**Checks.** Two separate checks test the theorem against the code.

- *Check 1, the OPT formula (4,860 cases).* `scripts/check_theorem3.py` compares the formula with
  `opt_cost(method="gap")` with no disagreement: m from 2 to 7, D ∈ {1, 2, 3, 5}, s ∈ {0, 1, 3},
  costs (a, b) ∈ {(1,0), (0,1), (1,7)}, and every n from 1 to 5m. (For n < m the theorem does not
  apply; OPT then misses all n requests, which is what the code returns.) The DP, which does not
  use the gap program, agrees on the 3,429 of these cases with n ≥ m and at most 24 blocks.
- *Check 2, both closed forms (180 cases).* `scripts/lower_bound.py` and
  `tests/test_lower_bound.py` compare the LRU and OPT costs with the simulator and the exact
  solvers on a smaller grid (see "Lower-bound family for LRU" in the adversarial chapter).

**Prefix closure is needed.** With holes the formula is false for depth-dependent costs: a
schedule can keep the deep, expensive blocks of every session and drop the cheap shallow ones.
In 1,422 of the 4,860 cases holes OPT is strictly lower, for example 21 against 27 for m = 3,
D = 2, s = 0, c(d) = d, n = 15. So the family's ratio is a statement about leaf-only engines.

**What the family does not show.** Depth does not raise the ratio: a session of depth D behaves
as one page, and m − 1 = (K − s)/D is the paging bound counted in sessions. FIFO, LFU,
cost_aware and `hardened` also missed every session block of every request in all 4,860 cases.
With D = 1 it is the construction of [randomization], whose leaf-LRU bound K − L + 1 is m − 1
[ST85 for classical paging]. Whether partial paths, overlap or a depth-dependent cost can beat
m − 1 at large D stays open. E4's amplified sequences (`docs/m4_findings.md`) are candidates, but
they are measured, not proved.

The references cited here are in the list at the end of the report.

## E1: validating the simulator on real traces

The PrefixSim numbers come from the benchmark runs of 23 Nov 2026.

**Question.** E1 asks whether our simulator behaves like published results on real traffic. We need its compute saving on real workloads to be in line with an independent, published simulator, and to know where and why the two disagree.

**Setup.** We use six real traces. Four come from the Qwen-Bailian release [bailian]: traceA (43,058 requests), traceB (172,800), thinking (10,812) and coder (43,011), each about two hours long. Two come from the Madsys release [madsys]: freeinference (327,548 requests over 7 days) and chutes (515,817 over 131 days). Blocks are 16 tokens. Our reference is PrefixSim [prefixsim], the simulator behind the trace study in [fancy]. We ran two benchmarks. The first, the PrefixSim grid, runs PrefixSim alone on the six full traces with 8 algorithms, 2 cost models and 9 cache sizes from 4k to 1M blocks; 600 of the 648 planned runs finished. The second, the slice comparison, replays the same requests through our simulator and through PrefixSim on 8 slices (traceA[:4000], traceA[:8000], traceB[:4000], thinking[:3000], coder[:3000], freeinference[:2000], chutes[:2000] and chutes[:5000]) at 0.5x, 1x, 2x, 4x and 8x each slice's peak pinned blocks, for 160 results in all. The peak pinned count is the largest number of blocks held by requests in flight at once, so 1x is the smallest capacity at which our simulator never overflows. Costs are uniform in the slice comparison, so compute saving equals block hit ratio. Bailian records have no end times, so we assign each request a duration of 1 ms plus 30 ms per output token; the Madsys traces carry real completion times. On our side the slice comparison runs the team's `lru` and `fifo` policies. A rerun on 10 Dec 2026 gave the same 160 values as the earlier run with test-only stand-ins.

**Agreement with PrefixSim.** For LRU the two simulators agree from 1x upwards: the difference in compute saving is within 0.025 on every slice, within 0.006 from 2x, and within 0.001 at 8x. Below 1x they diverge deliberately. At 0.5x the gap reaches -0.090 on thinking and -0.122 on coder, because our model keeps every block of a running request pinned and overflows when those blocks do not fit, whereas PrefixSim has no notion of requests overlapping in time. FIFO is slightly higher on our side, by 0.000 to 0.031 from 1x upwards. This is consistent with our cache always keeping a block's parent, while PrefixSim's FIFO can evict a parent and keep its children, but we have not tested that explanation.

![Our simulator against PrefixSim, per slice](../../experiments/figures/e1_compare_ours_vs_prefixsim.png)

*Difference in compute saving (ours minus PrefixSim) for LRU and FIFO on each slice, against capacity as a multiple of peak pinned blocks.*

**Which algorithm is best.** On the PrefixSim grid under uniform cost, comparing LRU, FIFO, LFU and random, LRU is the best in 33 of the 50 (trace, cache size) cells and FIFO wins none. LFU wins 15 cells and is strongly workload-dependent: it is best on traceB at all 9 sizes, yet on freeinference and chutes it is the worst by a wide margin, 0.344 and 0.352 below PrefixSim's offline Belady reference [Belady 1966; Mattson 1970] on average. Table 1 gives the per-trace picture, including the headroom between LRU and that reference. We treat Belady as the ceiling in PrefixSim's model only. The comparison leaves out PrefixSim's cost-aware algorithms, which were also run under uniform cost: its GDSF saves more than LRU in 30 of the 50 cells. The headroom is large on traceA and coder, where LRU is 0.128 and 0.125 below it on average, and small on freeinference and chutes, where LRU is within 0.02 by 64k and 256k blocks respectively.

| trace | cells | LRU wins | LFU wins | LRU mean distance to Belady | largest LRU gap (size) |
|---|---|---|---|---|---|
| traceA | 9 | 5 | 2 | 0.128 | 0.245 (32k) |
| traceB | 9 | 0 | 9 | 0.068 | 0.158 (4k) |
| thinking | 9 | 7 | 2 | 0.050 | 0.115 (4k) |
| coder | 9 | 7 | 2 | 0.125 | 0.196 (4k) |
| freeinference | 7 | 7 | 0 | 0.023 | 0.081 (16k) |
| chutes | 7 | 7 | 0 | 0.032 | 0.080 (16k) |

*Table 1. PrefixSim grid, uniform cost: cells won per algorithm and LRU's distance from Belady.*

![Compute saving against cache size, six traces](../../experiments/figures/e1_compare_algorithms.png)

*PrefixSim's compute saving against cache size for each algorithm on the six full traces under uniform cost.*

**A cost-aware policy.** Under the position-weighted Qwen3-Coder cost model, where deeper blocks cost more to recompute, GDSF [Cherkasova 1998] beats LRU on average on five traces, by +0.006 to +0.029, and loses by 0.007 on chutes.

![Compute saving under the weighted cost](../../experiments/figures/e1_compare_costaware.png)

*Compute saving under the position-weighted cost model. The curve labelled "sampled cost/recency" is PrefixSim's `random_compute`, which samples 128 blocks and evicts the one with the lowest cost over recency; it is not a random policy. "Belady" here is `belady_compute`, a sampled heuristic, not a proven optimum.*

**Why the simulators differ.** Ten hand-built sequences replayed in both simulators isolate six modelling differences. D1: we serve a request at its start, PrefixSim at its completion, one request at a time with no time model. D2: we count only the leading run of cached blocks as hits, PrefixSim counts every cached block, even after a miss. D3: we evict only leaves, so the cache stays prefix-closed, whereas PrefixSim may evict any block. D4: we pin every block of every running request, PrefixSim only the arriving request's blocks while it is added. D5 concerns requests larger than the cache. Our simulator admits the blocks that fit and counts the overflowed blocks as misses; PrefixSim skips such a request entirely and leaves it out of every count, so the two hit ratios average over different sets of requests. In the slice comparison this happens only on chutes at 0.5x, where PrefixSim skipped 49 requests on chutes[:2000] and 100 on chutes[:5000]. D6: our recency stamp is the request's start, PrefixSim's is its completion, applied deepest block first. For sequential requests without memory pressure the two LRUs agree exactly, and every gap above traces back to these six differences.

**A second duration model.** The plan's risk table asks for E1 under two duration models, because Bailian's end times are estimated. We reran the four Bailian slices of our simulator's E1 run (the six policies at 0.5x to 8x) with 10 ms per output token instead of 30 ms (`experiments/configs/e1_tpt10.yaml`). Shorter requests overlap less, so each slice's peak pinned count, and with it every capacity, falls to 45% to 55% of its 30 ms value (traceA: 13,334 to 7,276 blocks at 1x). LRU's compute saving at each multiple:

| slice | 0.5x | 1x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| traceA, 30 ms | 0.171 | 0.199 | 0.271 | 0.379 | 0.439 |
| traceA, 10 ms | 0.163 | 0.179 | 0.210 | 0.285 | 0.392 |
| traceB, 30 ms | 0.351 | 0.414 | 0.474 | 0.510 | 0.526 |
| traceB, 10 ms | 0.335 | 0.374 | 0.427 | 0.472 | 0.505 |
| thinking, 30 ms | 0.301 | 0.446 | 0.471 | 0.481 | 0.484 |
| thinking, 10 ms | 0.193 | 0.355 | 0.432 | 0.465 | 0.479 |
| coder, 30 ms | 0.214 | 0.373 | 0.449 | 0.503 | 0.531 |
| coder, 10 ms | 0.138 | 0.320 | 0.390 | 0.444 | 0.500 |

Savings at a given multiple are lower at 10 ms because the cache is smaller in blocks. At similar absolute sizes they are close (traceA: 0.199 at 13,334 blocks under 30 ms, 0.210 at 14,552 under 10 ms). The comparison between policies holds: FIFO stays within 0.003 of LRU, LFU is best on traceB at every multiple (at 8x under 30 ms all six policies are within 0.003 of each other), and on traceA LFU's lead over LRU at small caches ends between 13k and 29k blocks under both models. So the duration model moves the 1x point, as expected, but not the shape of the curves or the ranking. A rerun of the 30 ms slices on the current code reproduced all 120 values in `e1.jsonl`.

**Reproduction.** After `make setup` (docs/setup.md), the E1 configuration runs with `python -m prefixadv.experiments experiments/configs/e1.yaml --run` and produces the figure below. The numbers quoted above come instead from the full-trace grid and slice benchmarks, produced by `scripts/e1_prefixsim.py` and `scripts/e1_slices.py` and plotted by `scripts/e1_compare_plots.py`.

**Mooncake.** The Mooncake traces [Mooncake] are not among the six above. We use them in two
places: the OPT scaling runs in the problem chapter, and `experiments/configs/e1_mooncake.yaml`,
which runs our six policies on four Mooncake traces (conversation, toolagent, synthetic and
arxiv) at 0.5x to 8x their peak pinned blocks. Its figures are not reproduced here; they are the
`e1_mooncake_saving*` files in `experiments/figures/`. The delayed-reuse rerun of these traces is in the next chapter.

![Compute saving against cache size per policy, E1 configuration](../../experiments/figures/e1_saving.pdf)

*Compute saving against cache size for our six policies on the E1 configuration This run has no PrefixSim curves; the comparison with PrefixSim is in the figures above.*

## Delayed reuse on real traces (version 2)

This chapter reruns E1 under delayed reuse (`experiments/configs/e1_delayed.yaml` and
`e1_mooncake_delayed.yaml`). The version 2 search results (E7) are in the adversarial chapter.

LRU's compute saving, version 1 → version 2, with the cache as a multiple of the slice's peak
pinned blocks. The last column is the share of block accesses whose block was first computed by a
request still in flight, under our duration model (1 ms + 30 ms per output token).

| trace | 0.5× | 1× | 8× | accesses to a block still being computed |
|---|---|---|---|---|
| thinking | 0.301 → 0.237 | 0.446 → 0.376 | 0.484 → 0.439 | 5.2% |
| traceB | 0.351 → 0.304 | 0.414 → 0.375 | 0.526 → 0.503 | 2.4% |
| coder | 0.214 → 0.182 | 0.373 → 0.356 | 0.531 → 0.522 | 1.5% |
| traceA | 0.171 → 0.166 | 0.199 → 0.197 | 0.439 → 0.438 | 0.2% |
| chutes | 0.668 → 0.661 | 0.787 → 0.781 | 0.820 → 0.815 | |
| freeinference | 0.858 → 0.857 | 0.944 → 0.944 | 0.951 → 0.951 | |

Delayed reuse costs up to 0.07 of saving, mostly where requests are long and share prefixes while
running. A larger cache does not remove the loss, and the ranking of the policies is unchanged.

## Adversarial search, E2, E3 and E7

This chapter has the method, the E2, E3 and E7 results and measurements on the LRU lower-bound family.

### Policies under test

We test six eviction policies. Each sees only the current set of evictable leaves (resident, unpinned, no resident child) and picks one, so the same rule applies with or without overlapping requests (plan §4). Here t is the index of the current request start, shared by all blocks of a request.

- **LRU** evicts the leaf with the oldest last access; **FIFO** the leaf admitted earliest. Ties go to the deeper block, then the smaller id.
- **LFU** evicts the leaf with the fewest accesses since admission; ties go to the older last access.
- **cost_aware** evicts the leaf with the lowest c(depth) / (t − last access + 1): cheap blocks and blocks idle for a long time go first. Ties go to the older last access. Under a uniform cost it orders leaves exactly as LRU does.
- **random_leaf** is the randomised marking rule RLT of [randomization] (Algorithm 1). Every block a request touches is marked; the victim is drawn uniformly from the unmarked leaves; when the marked set reaches K + 1 blocks a new phase starts with only the latest block marked. The paper proves it Θ(log(K − L))-competitive, where L is the minimum path length, against Θ(K − L) for leaf LRU. The paper does not say what to do when every leaf is marked; like the authors' code, we then clear the marks.
- **random** evicts a uniformly random leaf, as a baseline.

Where the plan gives no final tie-break (LFU and cost_aware), we fall back to the deeper block, then the smaller id. The randomised policies draw from a sorted candidate list with a seeded generator, so every run depends only on its seed.

A seventh policy, `hardened`, is introduced and tested in E6.

### Adversarial search

**Objective.** For a timed request sequence σ and cache size K, the adversary maximises ρ(σ) = cost_policy(σ, K) / cost_OPT(σ, K). OPT obeys the same rules and sees the same start and end times, but knows the whole sequence. Costs are integers, so we keep ρ as an exact fraction and also record the gap cost_policy − cost_OPT. OPT comes from the solvers described in the OPT section: the state-space DP on universes of up to 24 blocks, and the gap ILP above that.

**Instances and moves.** Following plan §6.1, a universe is m sessions of depth D hanging off a shared prefix of length s, so it has mD + s blocks and any block can be requested. A move is a pair (block, duration): request i is the path from the root to that block, starts at tick i and lasts the chosen number of ticks. A sequence of length n is n moves. With every duration 1, requests are served one at a time; durations of 2 or 4 make requests overlap.

**Legality.** A sequence is legal if the pinned set (the union of the paths of the requests in flight) never exceeds K at any start. Illegal sequences are skipped, never scored. Random sequences are built one move at a time, each drawn uniformly from the moves that keep the sequence legal. This is exact: request i starts after every earlier request, so it can only change the pinned sets from its own start onward, and those are checked as they are built. A legal move always exists: if no request is in flight, any path fits because K ≥ D + s; otherwise, re-requesting the root of the latest request still in flight adds no new block. With every duration 1 nothing earlier is still in flight, so this is a uniform draw from all moves. Drawing whole sequences and rejecting illegal ones almost never succeeded when the cache was small and requests overlapped.

**Randomised policies.** The adversary is oblivious: it fixes the whole sequence before the policy flips any coins. A randomised policy's cost is therefore the mean over seeds. During a search every candidate is scored on the same seeds (10 in E2), so candidates are compared on equal terms. The best sequence is then scored again on 1,000 fresh seeds that the search never saw, and we report that mean with a 95% confidence interval (1.96 standard errors). A search method that reads the policy's cache state would break this rule, so cruel is not run on randomised policies.

**Budget.** Methods are compared on equal budgets of objective evaluations. Each evaluation is one OPT solve plus one simulation (one per seed for randomised policies). Scores are memoised by sequence, so revisiting a sequence costs nothing, and no method ever spends more than its budget.

**Search methods.**

- **random_search** scores random legal sequences and keeps the best. It is the floor that any real method should beat.
- **cruel** is the classic greedy adversary. At each step it requests the legal move with the highest immediate miss cost given the policy's current cache. Ties go to the deeper block, then the smaller id, then the shorter duration. It builds one sequence, so it uses one evaluation whatever the budget.
- **local_search** starts from a random legal sequence and repeatedly replaces one or two positions with random moves, keeping the change if the ratio does not drop. Accepting equal ratios lets it cross plateaus. It runs three restarts that share the budget.

- **beam** keeps the w best prefixes by their current ratio, extends each by every legal move, and keeps the best w again until the sequences reach full length. The width is the largest that fits the budget (length × w × alphabet size evaluations). Ties are broken in a seeded random order: every short prefix has ratio 1, because cold misses cost the policy and OPT the same, and breaking those ties by position kept near-identical prefixes.
- **mcts** is UCT over prefixes. Each iteration selects a promising prefix, adds one untried move, completes the sequence with random legal moves and scores it. A node's value is the best reward seen below it rather than the mean of standard UCT, because the adversary wants the single worst sequence; on the §6.4 instance this matched the mean for LRU and found much worse sequences for LFU (3.17–3.40 against 1.85–2.60 at 20,000 evaluations). Fully explored subtrees are skipped.

beam and mcts never read the cache, so both are valid for randomised policies. The plan suggests that they extend OPT incrementally with the DP's step function; ours call the full objective, which gives the same scores and budget accounting, only more slowly. 
- **exhaustive** scores every legal sequence, so it gives the true maximum, but only on short sequences over small universes. It skips sequences that differ only by renaming the sessions (they have the same OPT, and the same cost for every deterministic policy, since no policy ever breaks a tie between two sessions' leaves by block id), and it tries only the shortest of the durations that end after the last start (an end after the last start affects nothing). On three sessions this divides the count by about 6, and with durations {1, 2, 4} by about 4.5 more; a test checks that the pruned search finds the same maximum as scoring every legal sequence.

**Validation.** Plan §6.4 reports a scratch run on three sessions of depth 4 with K = 6, uniform cost, LRU and every duration 1. Our implementation reproduces it at seed 0 (`scripts/baseline_table.py`, about 10 s):

| length | random, mean of 200 | random, worst of 200 | local search, 3 × 1,200 |
|---|---|---|---|
| 10 | 1.09 (plan 1.09) | 1.36 (plan 1.36) | 1.60 (plan 1.60) |
| 20 | 1.16 (plan 1.17) | 1.43 (plan 1.44) | 1.67 (plan 1.65) |
| 40 | 1.21 (plan 1.21) | 1.41 (plan 1.41) | 1.80 (plan 1.72) |

*Table A. Best ratios on the plan §6.4 instance. Plan values come from an independent scratch implementation; exact values depend on the seed.*

The table is identical whether OPT comes from the DP or from brute force. Random sequences are rarely bad: their mean ratio stays close to 1 and grows slowly with length. Local search finds much worse sequences, and its advantage grows with length.

**What the ratios mean.** Every search here is a heuristic, so a ratio it finds is a lower bound on the policy's worst case for that instance: some sequence is at least that bad. Exhaustive search gives the true maximum on the smallest E3 instance, and there every method reaches it (E3).

### E2: Worst ratios per policy

**Question.** How badly can each policy be made to perform relative to OPT, and how does that depend on sequence length and cache size?

**Setup.** We run local search with 3,600 evaluations (the §6.4 budget) on a core grid of 3,744 cells:

- all 18 universe shapes of plan §6.1: m ∈ {2, 3, 4} sessions, depth D ∈ {2, 4, 8}, shared prefix s ∈ {0, 2};
- three cache sizes per universe: the smallest that fits one request (K = D + s), the largest that still forces evictions (K = mD + s − 1), and the midpoint (the tiny 2 × 2 universes have only two distinct sizes);
- lengths 10, 20 and 40;
- uniform cost and linear cost c(d) = 1 + d;
- durations {1} (no overlap) and {1, 2, 4} (overlap; used by E7);
- the six policies.

Randomised policies use 10 seeds during the search and 1,000 fresh seeds for the final score. The plan's full grid also has every cache size and length 80. We left those out for time: we measured up to six minutes per cell for the largest universes at length 80, about 12–20 hours for the whole grid. The full grid is one edit to `experiments/configs/e2.yaml`. Every result row stores the worst sequence found with its timing, both costs and the git commit, so the sequences can be replayed and passed to E4.

**Results.** All 3,744 cells found a legal sequence. Table B gives the worst ratio found for each policy.

| policy | worst overall | no overlap | overlap | uniform cost | linear cost | median (3+ sessions) |
|---|---|---|---|---|---|---|
| LFU | **8.727** (96/11) | 8.727 | 4.980 | 8.727 | 8.264 | 2.597 |
| cost_aware | 2.348 | 2.344 | 2.348 | 2.222 | 2.348 | 1.615 |
| LRU | 2.268 | 2.268 | 2.203 | 2.222 | 2.268 | 1.609 |
| FIFO | 2.245 | 2.195 | 2.245 | 2.167 | 2.245 | 1.600 |
| random_leaf | 2.071 ± 0.006 | 2.071 | 2.044 | 1.947 | 2.071 | 1.521 |
| random | 1.947 ± 0.012 | 1.947 | 1.850 | 1.802 | 1.947 | 1.387 |

*Table B. E2, worst ratio found per policy over the core grid. For the randomised policies, ± is the 95% interval over 1,000 fresh seeds, as a ratio. The median is over cells with three or four sessions (see below).*

- **LFU is by far the most exploitable.** Its worst ratio is almost four times the others', and it grows fastest with length: 3.0, 5.7 and 8.7 at lengths 10, 20 and 40 without overlap. The worst sequence (3 sessions of depth 8, K = 15, length 40) first requests one deep path four times, building up high access counts, then alternates between the two other sessions. LFU keeps the once-popular path because its counts are higher, and misses on almost every request of the two sessions actually in use. This is LFU's familiar weakness to stale popularity, and since its ratio still rises steeply at length 40, we expect it to keep growing with longer sequences.
- **LRU, FIFO and cost_aware are close together,** with worst ratios of 2.2–2.35 and medians of about 1.6. Under a uniform cost, cost_aware's worst ratio is exactly LRU's (2.222), as it should be, since the two pick the same victims. Under the linear cost it is slightly worse than LRU (2.348 against 2.268): scoring by recompute cost did not make it harder to exploit.
- **The randomised policies are the hardest to exploit.** random_leaf (RLT) reaches 2.07 and plain random 1.95, both below every deterministic policy, and their medians are lowest too. This agrees with the direction of [randomization]'s guarantee for RLT against leaf LRU. On instances this small the bounds themselves (logarithmic against linear in K − L) are far above anything we found, so the comparison is qualitative.
- **Longer sequences are worse for every policy.** LRU's worst ratio is 1.80, 2.09 and 2.27 at lengths 10, 20 and 40 (`experiments/figures/e2_length.pdf`). The search budget is the same at every length, so these are lower bounds that a larger budget would likely raise (see E3).
- **Mid-sized caches are the most exploitable** (`experiments/figures/e2_capacity.pdf`, with cache size as a share of the universe). For LRU, the median ratio is 1.60 at the smallest K, 1.68 at the middle K and 1.14 at the largest K (one block short of the whole universe), where there is little room to make a policy choose badly.
- **With two sessions, every policy is optimal.** All 1,152 cells on two-session universes have ratio exactly 1, for every policy, including random. This is not a search failure: an exhaustive check of every short sequence on small two-session universes (2 × 2, 2 × 3 and 2 × 2 + 1, all cache sizes, up to 43,000 sequences, with and without overlap) found no sequence on which LRU, FIFO, LFU or cost_aware pays more than OPT. The reason is simple: with two chains, when a request needs space the only evictable leaf is the tip of the other chain. The requested chain has nothing resident below the request (otherwise the request would not need to admit anything), and the shared prefix is pinned. Every eviction is forced, so every policy, OPT included, makes the same choices and pays the same. The two-session cells are therefore a sanity check, not a measurement.

The worst LRU sequence (4 sessions of depth 8, K = 19, length 40, linear cost, ratio 161/71) shows no simple repeating pattern; E4 analyses the worst sequences: the 50 worst per policy are in `experiments/handoff/e2_top50.jsonl` (`scripts/e2_top_sequences.py`), and every row in `experiments/results/e2.jsonl` carries its sequence.

#### The plan's full grid

E2's tables use a core grid: three cache sizes per universe and lengths up to 40. The plan's
default grid (§6.1) has every K from D + s to |U| − 1 and lengths up to 80. We ran it as a check
(`experiments/configs/e2_full.yaml`, otherwise identical to `e2.yaml`): 24,192 cells, 16,128 with
immediate reuse and 8,064 with delayed reuse. Every cell it shares with the core grid gave exactly
the core grid's row.

| policy | worst, core grid | worst, full grid, lengths ≤ 40 | worst at length 80 | worst by length, 10 / 20 / 40 / 80 (no overlap) | worst under delayed reuse, core / full |
|---|---|---|---|---|---|
| lfu | 8.727 | 10.000 | 19.333 | 3.02 / 6.33 / 10.00 / 19.33 | 6.000 / 8.000 |
| lru | 2.268 | 2.343 | 2.574 | 1.85 / 2.09 / 2.34 / 2.57 | 3.634 / 4.000 |
| cost_aware | 2.348 | 2.385 | 2.569 | 1.84 / 2.15 / 2.38 / 2.57 | 3.634 / 4.148 |
| fifo | 2.245 | 2.269 | 2.555 | 1.87 / 2.11 / 2.27 / 2.55 | 3.198 / 4.066 |
| random_leaf | 2.071 | 2.154 | 2.227 | 1.78 / 1.98 / 2.15 / 2.23 | 3.093 / 3.666 |
| random | 1.947 | 2.077 | 2.227 | 1.61 / 1.81 / 2.08 / 2.23 | 2.463 / 2.590 |

*Table B′. E2 on the full grid. The first three columns are under immediate reuse.*

- **The conclusions hold.** The policy ranking is unchanged, and every two-session cell (4,032) still
  has ratio 1.
- **The extra cache sizes add little.** At lengths up to 40, the worst ratios rise by at most 0.13
  for the non-LFU policies. LFU's rises from 8.7 to 10.0, at a cache size the core grid skips
  (3 sessions of depth 2, K = 4). Over three or four sessions, LRU's median ratio is about 1.75 to
  1.8 across the lower four-fifths of the range of K, and 1.46 in the top fifth. Small and middle
  caches are about equally exploitable; only caches near the whole universe are safer.
- **LFU's ratio grows linearly with length.** It roughly doubles with each doubling of length:
  3.0, 6.3, 10.0 and 19.3 at lengths 10 to 80. Its worst sequence (3 × 2, K = 4, uniform cost,
  ratio 58/3) has the same shape as at length 40: build up counts on one path, then alternate
  between the other two. As E2 expected, nothing bounds it on this grid. The other policies grow
  slowly, by 0.08 to 0.28 from 40 to 80.
- **Delayed reuse raises every worst ratio further on the full grid**, to 4.0–4.15 for LRU,
  cost_aware and FIFO and 8.0 for LFU. All of these come from cells outside the core grid.

E4, E6 and E7 remain built on the core grid's `e2.jsonl`.

### E3: Comparing search methods

**Question.** Which search method finds bad sequences fastest, and does more budget keep helping?

**Setup.** Three fixed instances, each without and with overlap, for LRU and LFU, uniform cost (plan §8):

- **small:** 3 sessions of depth 2, K = 3, length 6. Exhaustive search gives the true maximum: 7,808 sequences without overlap, 542,401 with.
- **the plan §6.4 instance:** 3 × 4, K = 6, length 20.
- **larger:** 4 sessions of depth 4 under a shared prefix of 2 (18 blocks), K = 11, length 20.

random_search, local_search, beam and mcts run at budgets of 10², 10³, 10⁴ and 10⁵ evaluations with 10 search seeds each. cruel and exhaustive depend on neither the budget nor the seed, so each runs once per instance; they are flat lines in the figures. In all, 1,936 runs. Figures `experiments/figures/e3_evaluations_lru.pdf` and `e3_evaluations_lfu.pdf` show the mean over the 10 seeds, with a band from the worst seed to the best.

**Results on the smallest instance: every method reaches the true maximum.** Exhaustive search finds 7/5 for LRU and 3/2 for LFU, the same with and without overlap. Without overlap, local search reaches it on every seed from 10³ evaluations (7 of 10 seeds for LRU at 10²), and beam and MCTS by 10⁴. With overlap, local search needs 10⁴ (8 of 10 for LRU at 10³), MCTS 10⁴ for LRU and 10⁵ for LFU, and beam 10⁵. cruel finds 6/5. So on an instance where we know the answer, the searches find it, and a search that has stopped improving is a reasonable sign that it is close.

| instance, policy, overlap | method | 10² | 10³ | 10⁴ | 10⁵ |
|---|---|---|---|---|---|
| 3 × 4, LRU, no | random_search | 1.40 ± 0.04 | 1.46 ± 0.04 | 1.53 ± 0.02 | 1.59 ± 0.02 |
| | local_search | **1.46 ± 0.05** | **1.64 ± 0.03** | **1.72 ± 0.03** | **1.79 ± 0.01** |
| | beam | 1.16 ± 0.08 | 1.38 ± 0.13 | 1.71 ± 0.01 | **1.79 ± 0.00** |
| | mcts | 1.42 ± 0.05 | 1.48 ± 0.03 | 1.54 ± 0.03 | 1.69 ± 0.05 |
| 3 × 4, LRU, yes | random_search | 1.28 ± 0.05 | 1.39 ± 0.06 | 1.43 ± 0.03 | 1.47 ± 0.02 |
| | local_search | **1.36 ± 0.03** | **1.55 ± 0.04** | **1.66 ± 0.03** | **1.76 ± 0.03** |
| | beam | 1.08 ± 0.10 | 1.11 ± 0.08 | 1.21 ± 0.09 | 1.38 ± 0.11 |
| | mcts | 1.32 ± 0.06 | 1.37 ± 0.04 | 1.43 ± 0.05 | 1.54 ± 0.07 |
| 3 × 4, LFU, no | random_search | 1.55 ± 0.06 | 1.74 ± 0.09 | 1.92 ± 0.12 | 2.34 ± 0.21 |
| | local_search | **1.85 ± 0.25** | **3.09 ± 0.42** | **5.21 ± 0.36** | **6.33 ± 0.00** |
| | beam | 1.16 ± 0.14 | 2.38 ± 1.54 | 4.18 ± 1.50 | 5.80 ± 0.60 |
| | mcts | 1.48 ± 0.11 | 1.73 ± 0.09 | 3.08 ± 0.48 | 3.30 ± 0.25 |
| 3 × 4, LFU, yes | random_search | 1.38 ± 0.15 | 1.48 ± 0.11 | 1.60 ± 0.06 | 1.77 ± 0.09 |
| | local_search | **1.44 ± 0.10** | **2.19 ± 0.32** | **4.16 ± 0.64** | **5.45 ± 0.70** |
| | beam | 1.10 ± 0.10 | 1.14 ± 0.10 | 1.53 ± 0.74 | 2.67 ± 1.56 |
| | mcts | 1.35 ± 0.08 | 1.48 ± 0.11 | 1.61 ± 0.08 | 3.23 ± 0.60 |
| 4 × 4 + 2, LRU, no | local_search | **1.53 ± 0.08** | **1.75 ± 0.06** | **1.95 ± 0.04** | **2.07 ± 0.03** |
| | beam | 1.18 ± 0.08 | 1.34 ± 0.22 | 1.76 ± 0.10 | 2.05 ± 0.09 |
| 4 × 4 + 2, LRU, yes | local_search | **1.39 ± 0.06** | **1.65 ± 0.07** | **1.87 ± 0.05** | **2.00 ± 0.04** |
| 4 × 4 + 2, LFU, no | local_search | **1.71 ± 0.23** | **2.50 ± 0.25** | **3.48 ± 0.32** | **3.78 ± 0.27** |
| | beam | 1.20 ± 0.12 | 1.99 ± 0.56 | 2.59 ± 0.71 | 3.55 ± 0.45 |
| 4 × 4 + 2, LFU, yes | local_search | **1.45 ± 0.11** | **1.96 ± 0.18** | **3.05 ± 0.35** | **3.54 ± 0.22** |

*Table C. E3, mean ± standard deviation of the ratio found over 10 search seeds. Bold: the highest mean at that budget. For the larger instance only local search and, where it comes close, beam are shown; the figures have every method. cruel finds 1.29 on 3 × 4 and 1.55 on 4 × 4 + 2 for both policies.*

- **Local search is the best method.** It has the highest mean at every budget on every instance, policy and overlap setting, with one exception (the smallest instance, LRU with overlap at 10², where MCTS has 1.253 against 1.248); beam matches it to two decimals at 10⁵ on 3 × 4 for LRU without overlap. Its spread over seeds is small for LRU (at most ±0.04 at 10⁵), and for LFU on 3 × 4 every seed reaches 6.33 at 10⁵.
- **More budget keeps helping.** Local search still improves from 10⁴ to 10⁵ on every instance but the smallest, so E2's ratios (3,600 evaluations, between the 10³ and 10⁴ columns) are lower bounds that more search would raise.
- **Beam is unreliable.** It can match local search without overlap at 10⁵, and its best seed is sometimes the best of all (4 × 4 + 2, LRU 2.15 against 2.12; LFU 4.36 against 4.27), but its spread is large (LFU on 3 × 4 at 10³: 2.38 ± 1.54) and with overlap it falls apart: on 4 × 4 + 2 with overlap it is below random search at every budget. With 54 moves, every short prefix ties at ratio 1, so the beam is filled by its random tie-break. Both policies' beams then follow the same random path: on that instance at 10⁵, LRU's and LFU's beams end on the same sequence for 9 of 10 seeds. It can also do worse with a larger budget (LFU with overlap on 4 × 4 + 2: 1.59 at 10⁴, 1.32 at 10⁵), because a wider beam keeps different prefixes and breaks ties differently.
- **MCTS is little better than random search until 10⁵ evaluations.** Up to 10⁴ its mean is within about 0.05 of random search's for LRU, sometimes below it; at 10⁵ it pulls ahead (LRU on 3 × 4: 1.69 against 1.59), and for LFU it jumps late (3.23 at 10⁵ on 3 × 4 with overlap, from 1.61 at 10⁴). With random rollouts, a prefix's reward is a noisy signal on these instances.
- **cruel is a weak baseline,** below random search at 10² on 3 × 4 and the small instance. On 4 × 4 + 2 it does better (1.55): above random search and MCTS at 10², about level with them at 10³, and above beam up to 10³, but far below local search. Making the policy miss now is not the same as setting up later misses.

### E7: Does overlap help the adversary?

**Question.** With overlapping requests, more blocks are pinned at once, and pinning restricts both the policy and OPT. Does the freedom to choose durations let the adversary find worse sequences?

**Setup.** Every E2 cell is run twice: with durations {1} and with {1, 2, 4}. E7 compares the best ratio per policy between the two. Plan §6.4 reports a first check in which overlap did not help: on 3 × 4 with K = 8, local search found 1.65 and 1.68 at lengths 10 and 20 without overlap, against 1.50 and 1.64 with it. Its explanation is that pinning restricts OPT as well, and the larger move set makes the search harder. We treat the effect as an open question.

**Results.** At E2's budget, overlap mostly does *not* help the adversary (`experiments/figures/e7_overlap.pdf`).

- Comparing each E2 cell with and without overlap, the ratio found with overlap is higher in 255 of 1,872 pairs, lower in 906 and equal in 711.
- The best ratio per policy barely changes, except for LFU, where it falls from 8.73 to 4.98 with overlap. For LRU it is 2.27 without and 2.20 with; for FIFO and cost_aware overlap is very slightly higher (2.25 against 2.20, and 2.348 against 2.344).
- random_leaf is the most neutral: overlap is higher in 103 cells and lower in 113.
- The drop grows with length: the mean difference per cell is −0.05 at length 10, −0.10 at 20 and −0.17 at 40.

This agrees with the plan's first check, but E3 suggests much of the drop comes from the search rather than from the model. With overlap, the move set is three times larger, and at a fixed budget local search finds less. Given 10⁵ evaluations, the best of ten local-search seeds on the §6.4 instance is the same with and without overlap (LRU 1.80, LFU 6.33), though the mean over seeds is still lower with overlap (LRU 1.76 against 1.79, LFU 5.45 against 6.33). On E3's smallest instance, where exhaustive search gives the exact answer, overlap does not change the true maximum at all (7/5 for LRU, 3/2 for LFU). So the honest conclusion is narrower: on these instances we found no evidence that overlap makes policies worse relative to OPT, and some of its apparent protective effect is a harder search, not a real protection.

#### Delayed reuse (version 2)

**Setup.** Under version 2 a block admitted by a miss is pending until the request that computed it ends, and a request that needs a pending block pays for it again (plan §2.5). Every overlapping E2 cell (durations {1, 2, 4}) is run again under delayed reuse, with the same search, budget and seed: 1,872 cells. Cells with every duration 1 are not rerun, because there each request ends before the next starts, every block is ready in time, and version 2 is version 1.

**Results.** Delayed reuse makes every policy much easier to exploit (`experiments/figures/e7_reuse.pdf`).

| policy | worst, immediate | worst, delayed | median, immediate | median, delayed | delayed higher / lower / equal |
|---|---|---|---|---|---|
| LRU | 2.203 | **3.634** (149/41) | 1.593 | 2.335 | 212 / 0 / 4 |
| cost_aware | 2.348 | 3.634 | 1.600 | 2.356 | 212 / 0 / 4 |
| FIFO | 2.245 | 3.198 | 1.568 | 2.333 | 210 / 0 / 6 |
| random_leaf | 2.044 | 3.093 | 1.520 | 2.134 | 211 / 1 / 4 |
| random | 1.850 | 2.463 | 1.374 | 1.738 | 212 / 0 / 4 |
| LFU | 4.980 | 6.000 | 2.333 | 2.725 | 190 / 16 / 10 |

*Table E. E7, overlapping cells with three or four sessions, immediate against delayed reuse. Worst is over every cell; medians and counts are over the 216 cells per policy with three or four sessions. Randomised policies are scored on 1,000 fresh seeds.*

- **Delayed reuse raises the ratio in 1,247 of the 1,296 cells** with three or four sessions, lowers it in 17 and leaves it equal in 32. The mean rise per cell is 0.59, and it grows with length: 0.42 at length 10, 0.61 at 20 and 0.73 at 40.
- **LRU's worst ratio rises from 2.20 to 3.63**, well above its no-overlap worst of 2.27. Under version 1, overlap gave the adversary nothing (above); under version 2 it gives a lot. With delayed reuse, overlapping sequences beat the best no-overlap sequence of the same cell in 1,150 of 1,296 cells.
- **Two sessions still give ratio 1**, as the forced-eviction argument in E2 predicts: delayed reuse changes what a miss costs, not which leaf can be evicted.
- **The mechanism is a miss paid several times.** OPT keeps the blocks that are about to be reused, so it rarely recomputes anything that several requests then need. A policy that evicts such a block makes the next request recompute it, and every request that starts before that one ends pays for it again. On the worst LRU sequence for 4 × 2 with K = 4 (uniform cost, length 40), OPT costs 9 under both versions, while LRU costs 16 under immediate reuse and 32 under delayed reuse. At one point four overlapping requests for the same block arrive at ticks 8–11: after LRU's eviction all four pay, where immediate reuse would charge only the first. With durations of at most 4 and one start per tick, one recomputation can be paid by at most four requests, which bounds this amplification on our grid.
- **The randomised policies suffer least.** The mean rise per cell is 0.35 for random and 0.58 for random_leaf, against 0.69–0.72 for LRU, FIFO and cost_aware (and 0.50 for LFU). LFU is still the most exploitable (6.00), and the randomised policies still the least (random_leaf 3.09, random 2.46). Among the others the order shifts: LRU and cost_aware tie at 3.63, ahead of FIFO at 3.20, where under immediate reuse cost_aware and FIFO were slightly worse than LRU.

This matters for real engines: SGLang and vLLM publish a prefix only once its prefill finishes (`docs/delayed_reuse.md`), so a burst of requests that share an evicted prefix all recompute it. Worst cases for those engines are measured better by version 2 than by version 1: on our grid the median ratio is about 1.5 times higher (LRU 2.34 against 1.59) and LRU's worst about 1.65 times higher.

### Lower-bound family for LRU

**The cycle family.** Theorem 3 (theory chapter) defines it and proves its costs: m sessions of depth D below a shared prefix of length s, a cache of K = s + (m − 1)D, and the sessions' full paths requested in a cycle. LRU misses every block of every request, so cost_LRU / cost_OPT → **m − 1 = (K − s)/D** as n grows, for any cost model c(d) = a + bd, and the ratio does not depend on D.

**Check 2 (180 cases).** Both closed forms, LRU's cost and OPT's, equal the simulator and the exact OPT solvers on every case of a smaller grid: m from 2 to 6, D ∈ {1, 2, 4}, s ∈ {0, 2}, n ∈ {m, 4m, 8m}, both cost models (`scripts/lower_bound.py`, `tests/test_lower_bound.py`). This is separate from Check 1 in the theory chapter, which tests only the OPT formula, against the gap solver, on 4,860 cases.

**Local search does not beat it.** On six instances of the family (m ∈ {3, 4}, D ∈ {1, 2, 4}, s ∈ {0, 2}, n = 8m), local search with 3 × 20,000 evaluations always came out slightly below the cycle (for example 20/11 = 1.818 against 24/13 = 1.846 for m = 3, D = 2), and the sequences it settled on were visibly cycles over the sessions. So on these instances the cycle family is, as far as our search can tell, the worst case.

**Every deterministic policy, but not the randomised ones.** On the cycle, FIFO, LFU and cost_aware also miss every request, so they reach exactly LRU's ratio. The randomised policies do much better and grow slowly (Table D, Figure `experiments/figures/lower_bound_cycle.pdf`), in line with [randomization]'s logarithmic bound for RLT against the linear bound for leaf LRU.

| m | limit m − 1 | LRU = FIFO = LFU = cost_aware | random_leaf | random |
|---|---|---|---|---|
| 3 | 2 | 1.920 | 1.464 | 1.315 |
| 4 | 3 | 2.667 | 1.695 | 1.408 |
| 5 | 4 | 3.478 | 1.891 | 1.506 |
| 6 | 5 | 4.000 | 1.965 | 1.481 |
| 8 | 7 | 5.120 | 2.085 | 1.503 |

*Table D. Ratio on the cycle family with D = 2, s = 0 and n = 16m. Randomised policies: mean over 300 fresh seeds. The deterministic ratios approach m − 1 as n grows; at n = 16m they are still below it.*

**What is still open.** Whether some other pattern (partial paths, overlap, or a depth-dependent cost that rewards deep misses) beats m − 1 when sessions are deep. The two-session result in E2 (ratio 1 for every policy) is the m = 2 end of this family, where m − 1 = 1.

## Anatomy, realism and a hardened policy (E4 to E6)

This chapter asks three questions about the bad sequences that E2 found. What do they have in
common (E4)? Do those patterns occur in real traces, and what can one extra user do to the others
(E5)? Can a small change to the policy remove the worst cases at no average cost (E6)?

In short:

- Repeating a bad sequence (amplification) does not make its ratio fade (in 284 of the 300 worst sequences the
  long-run ratio is at least the original), so it is not a warm-up effect.
- The two patterns we took from E4 were rarely or never detected in the trace slices, but the
  detectors have little or no power on much of the data. This is not evidence that real traffic is
  safe. Where P2 did match, on freeinference, LFU misses 1.3 to 1.5 times as often as LRU inside
  the matches and the same amount elsewhere.
- On the freeinference slice one extra user can raise the others' cost many times over if it can
  hold most of the cache pinned, and up to nearly three times by flooding the cache. On the four
  Bailian slices the increase is at most 33% from flooding and 72% from pinning, since they have
  far less reuse to destroy.
- Hardened LFU removes LFU's worst cases at no average cost on traces. On the E2 grid its worst
  ratio found is 2.44, against 8.73 for LFU (and 2.27 for LRU), and the fix holds under delayed
  reuse (3.88 against LFU's 6.00 and LRU's 3.63). Its mean saving on the trace cells is above
  LFU's, though LFU does better in 6 of 30. It is not better than LRU in the worst case, and
  against an attacker it behaves like LRU: it does not keep LFU's resistance to flooding.

### E4: what the bad sequences have in common

**Input.** `experiments/handoff/e2_top50.jsonl` holds the 50 worst E2 sequences of each of the
six policies, 300 in all, as the plan asks. They are ranked by ratio and taken from the immediate
reuse cells, so nothing here speaks about delayed reuse. 219 have length 40, 80 length 20 and one
length 10.

**Method.** Each feature of a found sequence is ranked among 40 random legal sequences of the same
instance (15 for the features that replay the policy next to an optimal schedule). A percentile of
1 means above all of them, 0 below all of them. The table gives the median percentile in each
group, and in brackets the number of sequences at 0.95 or higher.

| feature | LRU, FIFO, cost_aware (150) | LFU (50) | random, random_leaf (100) |
|---|---|---|---|
| evictions Belady would not make | 1.00 (150) | 1.00 (50) | 1.00 (91) |
| evicted blocks reused soon | 1.00 (150) | 1.00 (50) | 1.00 (65) |
| reuse at stack distance in (K, 1.5K] | 1.00 (143) | 0.00 (0) | 0.75 (24) |
| switches to the stalest session | 0.97 (104) | 0.00 (0) | 0.38 (3) |
| idle cache share, policy minus OPT | 0.53 (9) | 1.00 (50) | 0.73 (23) |
| periodicity (best-lag match) | 0.57 (20) | 0.97 (33) | 0.51 (8) |
| distinct blocks over K | 0.04 (0) | 0.03 (0) | 0.35 (2) |

- **LRU, FIFO and cost_aware** sequences have much more reuse just past the cache size than random
  ones, and return to the session left alone longest more often (median 0.57 of counted switches,
  against 0.35 for the random sequences of the same instances). The reuse feature is close to circular for LRU, because without
  overlap a reuse beyond K is by definition an LRU miss.
- **LFU** is hurt differently. Its sequences have almost no reuse in that band and rarely switch to
  the stalest session. LFU's cache holds many idle blocks (median share 0.29 of K, against 0
  for OPT), and its sequences are more periodic than random ones.
- **The randomised policies** show neither signature clearly: a quarter of their sequences have
  unusually much reuse just past K, and almost none switch to the stalest session.
- Every group's sequences touch fewer distinct blocks than random ones, the deterministic
  policies' far fewer. A bad sequence does not need a large working set.

The two eviction features are high partly because the sequences were selected for a high ratio.

**Amplification: is it warm-up?** Two repetitions test this. The *marginal ratio* is the cost the policy adds per
extra copy divided by the cost OPT adds, measured over the second half of the copies. If the
original ratio came from the cold start, the marginal ratio would fall to 1.

*Whole sequence repeated* (8 copies):

| policy | sequences | median original ratio | median marginal ratio | range | at least the original | median marginal ratio of random sequences |
|---|---|---|---|---|---|---|
| LFU | 50 | 5.20 | 7.39 | 1.40 to 14.62 | 44 of 50 | 1.14 |
| LRU | 50 | 2.00 | 2.48 | 2.00 to 2.98 | 50 of 50 | 1.34 |
| FIFO | 50 | 1.96 | 2.28 | 1.46 to 3.00 | 43 of 50 | 1.36 |
| cost_aware | 50 | 2.02 | 2.53 | 2.00 to 3.14 | 50 of 50 | 1.35 |
| random | 50 | 1.63 | 1.93 | 1.63 to 2.51 | 50 of 50 | 1.32 |
| random_leaf | 50 | 1.83 | 2.10 | 1.76 to 2.70 | 47 of 50 | 1.36 |

No marginal ratio is near 1; the lowest is 1.40, for one LFU sequence (ratio 5.5), and the next
1.46. In 294 of 300 cases it is above that of every one of the five random sequences repeated for
the same policy and instance; the six exceptions (five FIFO, one random_leaf) are within 0.15 of
the best random one. The answer is that the ratios are not warm-up: in 284 of 300 cases the
long-run ratio is at least the original one, and the 16 that fall are LFU, FIFO and random_leaf
sequences.

*Best segment repeated* (24 copies; the sequence up to the segment is kept):

| policy | median marginal ratio | range | note |
|---|---|---|---|
| LFU | unbounded | | all 50; the segment has 2 requests, and OPT pays nothing more over the last 12 copies while LFU keeps paying |
| LRU | 3.00 | 2.67 to 3.83 | |
| FIFO | 3.00 | 2.57 to 3.20 | |
| cost_aware | 3.00 | 2.29 to 3.75 | |
| random | 2.04 | 1.70 to 3.04 | |
| random_leaf | 2.25 | 1.92 to 3.07 | |

The segment is the best found by a heuristic screen over one sequence, so these are lower bounds
on what repetition can sustain. "Unbounded" describes the copies measured, not a proof.

**Annotated examples.** Three of the worst sequences, small enough to read, replayed request by
request below.

- *LRU, one at a time.* The requests cycle over the four sessions, so the blocks in use are
  just more than K = 4. LRU evicts the block that is asked for next: B1 at t = 6 (asked for at t = 7), A1 at
  t = 7 (t = 8), C1 at t = 8 (C2 at t = 9 needs it). OPT evicts the block needed furthest ahead
  and pays nothing at t = 6, 7 and 10. This is P1's pattern, reuse just past K.
- *LFU.* A1 is used three times and never again. Then B1 and C1 alternate with K = 2. LFU keeps
  A1 for its count, so the one slot left swaps between B1 and C1, and from t = 5 every request
  but one misses.
  LFU forgets a block's count when it evicts it, so neither ever catches up with A1's count of 3. OPT evicts A1 once
  (t = 5) and then pays nothing. This is P2's pattern: two sessions that fit in K next to a stale
  hot block.
- *LRU with overlapping requests.* The same cycling, with pinning. At t = 5, D1 is in flight
  (1–5), so it cannot be evicted; LRU evicts A2, asked for at t = 6, while OPT evicts B1. At
  t = 19 LRU evicts A1 and A2 just after the two A1 requests end, and A1 is asked for at t = 20.

<!-- e4-examples:start -->
Generated by `scripts/e4_examples.py` from the E4 handoff file. A request is named by its deepest block: session letter and depth, so B2 asks for B1 and B2. "Pays" is the cost of the blocks missed; "evicts" lists the blocks evicted to make room for that request. OPT is one optimal schedule (the DP's, traced back).

**LRU, ratio 23/11 (2.09).** 4 sessions of depth 2, K = 4, linear cost c(d) = 1 + d, 20 requests, one at a time.

| t | request | lru pays | lru evicts | OPT pays | OPT evicts |
|---|---|---|---|---|---|
| 1 | D2 | 5 | – | 5 | – |
| 2 | B1 | 2 | – | 2 | – |
| 3 | A1 | 2 | – | 2 | – |
| 4 | C1 | 2 | D2 | 2 | A1 |
| 5 | D1 | 0 | – | 0 | – |
| 6 | D2 | 3 | B1 | 0 | – |
| 7 | B1 | 2 | A1 | 0 | – |
| 8 | A1 | 2 | C1 | 2 | B1 |
| 9 | C2 | 5 | D1, D2 | 3 | A1 |
| 10 | D2 | 5 | A1, B1 | 0 | – |
| 11 | C2 | 0 | – | 0 | – |
| 12 | C1 | 0 | – | 0 | – |
| 13 | A1 | 2 | D2 | 2 | C2 |
| 14 | A1 | 0 | – | 0 | – |
| 15 | B1 | 2 | D1 | 2 | A1 |
| 16 | D2 | 5 | C1, C2 | 0 | – |
| 17 | C1 | 2 | A1 | 0 | – |
| 18 | A1 | 2 | B1 | 2 | C1 |
| 19 | B1 | 2 | D2 | 0 | – |
| 20 | D2 | 3 | C1 | 0 | – |
| total | | 46 | | 22 | |

**LFU, ratio 17/3 (5.67).** 3 sessions of depth 2, K = 2, linear cost c(d) = 1 + d, 20 requests, one at a time.

| t | request | lfu pays | lfu evicts | OPT pays | OPT evicts |
|---|---|---|---|---|---|
| 1 | A1 | 2 | – | 2 | – |
| 2 | A1 | 0 | – | 0 | – |
| 3 | A1 | 0 | – | 0 | – |
| 4 | C1 | 2 | – | 2 | – |
| 5 | B1 | 2 | C1 | 2 | A1 |
| 6 | C1 | 2 | B1 | 0 | – |
| 7 | B1 | 2 | C1 | 0 | – |
| 8 | C1 | 2 | B1 | 0 | – |
| 9 | B1 | 2 | C1 | 0 | – |
| 10 | C1 | 2 | B1 | 0 | – |
| 11 | C1 | 0 | – | 0 | – |
| 12 | B1 | 2 | C1 | 0 | – |
| 13 | C1 | 2 | B1 | 0 | – |
| 14 | B1 | 2 | C1 | 0 | – |
| 15 | C1 | 2 | B1 | 0 | – |
| 16 | B1 | 2 | C1 | 0 | – |
| 17 | C1 | 2 | B1 | 0 | – |
| 18 | B1 | 2 | C1 | 0 | – |
| 19 | C1 | 2 | B1 | 0 | – |
| 20 | B1 | 2 | C1 | 0 | – |
| total | | 34 | | 6 | |

**LRU, ratio 2 (2.00).** 4 sessions of depth 2, K = 4, linear cost c(d) = 1 + d, 20 requests, durations drawn from [1, 2, 4].

| t | request | in flight | lru pays | lru evicts | OPT pays | OPT evicts |
|---|---|---|---|---|---|---|
| 1 | A1 | 0–2 | 2 | – | 2 | – |
| 2 | D1 | 1–5 | 2 | – | 2 | – |
| 3 | A2 | 2–3 | 3 | – | 3 | – |
| 4 | B1 | 3–4 | 2 | – | 2 | – |
| 5 | C1 | 4–5 | 2 | A2 | 2 | B1 |
| 6 | A2 | 5–7 | 3 | D1 | 0 | – |
| 7 | D1 | 6–7 | 2 | B1 | 0 | – |
| 8 | B1 | 7–8 | 2 | C1 | 2 | D1 |
| 9 | C1 | 8–10 | 2 | A2 | 0 | – |
| 10 | A2 | 9–11 | 3 | D1 | 0 | – |
| 11 | B1 | 10–12 | 0 | – | 0 | – |
| 12 | C1 | 11–12 | 0 | – | 0 | – |
| 13 | C2 | 12–13 | 3 | A2 | 3 | B1 |
| 14 | A1 | 13–17 | 0 | – | 0 | – |
| 15 | A1 | 14–18 | 0 | – | 0 | – |
| 16 | A2 | 15–16 | 3 | B1 | 0 | – |
| 17 | D1 | 16–17 | 2 | C2 | 2 | A2 |
| 18 | B1 | 17–18 | 2 | C1 | 2 | D1 |
| 19 | C2 | 18–20 | 5 | A1, A2 | 0 | – |
| 20 | A1 | 19–21 | 2 | D1 | 0 | – |
| total | | | 40 | | 20 | |
<!-- e4-examples:end -->

### E5: do the patterns occur in real traces?

**What is counted.** Requests are taken in start order from the first 4000 requests of traceA and
traceB, 3000 of thinking and coder, and 2000 of freeinference and chutes. K is 0.5, 1, 2, 4 and 8
times the slice's peak pinned count. The cache is not simulated.

- **P1** (from the LRU, FIFO and cost_aware sequences): a window of 40 or 200 requests in which at
  least 30% of repeat block accesses have LRU stack distance in (K, 1.5K], *and* at least half of
  the session switches go to the stalest session (with at least 5 switches to judge).
- **P2** (a proxy for the LFU sequences): a run of 8 or 20 requests from exactly two sessions whose
  blocks fit in K, while blocks used at least 4 (or 16) times earlier, and not in the run, would
  not fit beside them.

**Positive controls.** On E4's own sequences, P1 (window 40, so only the sequences of length 40)
fires on 18 of 38 LRU, 9 of 35 FIFO and 20 of 40 cost_aware sequences. P2 (count 4) fires on 31
of 50 LFU sequences at window 8 and 10 of 50 at window 20. So both can fire, but they miss much of
what they were built from.

Each count is compared with 10 shuffled orders (whole requests reordered) and 10 interleaved orders
(sessions mixed at random, each keeping its own order).

**P1 was not detected.** No window matched in the observed order for any slice, capacity or window
size where the test is defined. traceB has no session with two requests, so it is undefined there
at every capacity. The shuffled and interleaved orders are not all zero: on freeinference at window
40 some had one or two matches.

"Not detected" is not "absent". A window can only be judged if it has 5 session switches:

| slice | windows of 40 that can be judged | windows of 200 that can be judged |
|---|---|---|
| traceA | 0 of 100 | 14 of 20 |
| thinking | 6 of 75 | 12 of 15 |
| coder | 0 of 75 | 13 of 15 |
| freeinference | 28 of 50 | 10 of 10 |
| chutes | 7 of 50 | 6 of 10 |

The windows are also fixed while the cycle needed to reuse blocks just past K grows with K. As a
check, we built an exact round robin of 200 sessions with 100 blocks each and K = 16,000: every
reuse lies in the band, yet no window of either size can be judged. Much of a real-size K is
therefore out of the test's reach.

The reuse half alone does not depend on sessions. No window of 200 requests in any slice reaches
the 30% share at any K, and over a whole slice the share is at most 14% (traceA at 2x). Some
windows of 40 do reach it (12 of 100 on traceA at 2x).

**P2 matched only on freeinference and chutes.** Matching runs at count 4:

| slice, window | 0.5x | 1x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| freeinference, 8 | 57 (22.8%) | 59 (23.6%) | 41 (16.4%) | 13 (5.2%) | 0 |
| freeinference, 20 | 5 (5%) | 6 (6%) | 3 (3%) | 1 (1%) | 0 |
| chutes, 8 | 9 (3.6%) | 11 (4.4%) | 11 (4.4%) | 7 (2.8%) | 0 |
| chutes, 20 | 1 (1%) | 1 (1%) | 1 (1%) | 1 (1%) | 0 |

The percentages are matches over the number of disjoint windows in the slice. These matches say
less than they seem to:

- traceA, thinking and coder have no run of 8 or 20 requests from exactly two sessions, so P2 is
  zero there before any block condition is looked at. This says nothing about stale blocks. On
  traceB P2 is undefined, as P1 is.
- No null order of freeinference or chutes has such a run either, so their zeros are no baseline.
- A run counts even if the second session sends a single request. Only 19, 22, 16 and 4 of the
  freeinference matches (window 8, 0.5x to 4x) change session at least four times, and at most one
  chutes match at any capacity.
- "Used earlier" counts every access since the start of the slice and never forgets, while LFU
  drops a block's count when it evicts it. At sampled positions these idle blocks (counted up to K)
  average 65% to 96% of K on freeinference and 79% to 93% on chutes (0.5x to 4x), so the condition that they not
  fit is easy to meet.

**A second duration model.** The plan asks for results under two duration models where end times
are estimated, as Bailian's are. The four Bailian slices were rerun at 10 ms per output token
instead of 30 ms (`experiments/configs/e5_tpt10.yaml`). Capacities fall to 45% to 55% of their
30 ms values, and nothing above changes. P1 still has no match at any capacity or window, and the
judgeable windows are the same, since session switches do not depend on durations. P2 is identical
(still zero on traceA, thinking and coder, undefined on traceB). The reuse half alone shifts with
the capacity: traceA's 12 windows of 40 that reach 30% now fall at 4x rather than 2x, which is
about the same number of blocks, and the largest whole-slice share is 14% (traceA at 4x).

**Does LFU lose on the P2 matches?** LFU, hardened and LRU were simulated on both slices, and
their misses read inside the matches and inside control windows: two-session runs that fit in K
but do not match, disjoint from the matches. The sharpest sign is a *repeat miss*, a block missed
twice inside one window. The window's blocks fit in K, so keeping them would have avoided it.
Window 8, count 4:

| freeinference | 0.5x | 1x | 2x | 4x |
|---|---|---|---|---|
| matches / control windows | 57 / 2 | 59 / 6 | 41 / 24 | 13 / 52 |
| repeat misses per access in matches, LFU | 0.33% | 0.25% | 0.37% | 0.75% |
| the same, hardened and LRU | 0.14%, 0.13% | 0 | 0 | 0 |
| misses per access in matches, LFU / LRU | 7.1% / 6.7% | 4.4% / 2.9% | 4.5% / 3.4% | 6.6% / 4.9% |
| misses per access in control windows, LFU / LRU | 8.7% / 8.7% | 5.4% / 5.4% | 3.0% / 3.0% | 2.9% / 2.9% |

On freeinference, LFU does lose on the matches. From 1x up, it misses 1.3 to 1.5 times as often
as LRU there, and only LFU repeats misses inside a window. In the control windows the three
policies miss exactly the same amount, and none of them repeats. Hardened behaves like LRU on the
matches. Repeat misses explain a sixth to under half of LFU's extra misses; the rest are first
misses of blocks LFU had evicted earlier while it kept stale popular ones. At 0.5x every policy
repeats a little, because K is below the peak pinned count. Count 16 and window 20 give the same
picture with fewer windows.

On chutes, no policy repeats a miss in any window. LFU misses more than LRU inside the matches at
2x and 4x (3.4% against 2.7%, and 3.2% against 2.3%) but less at 0.5x and 1x, so the matches there
are not a sign of the LFU failure. Figure `e5_p2_policies.pdf` shows the repeat misses.

The smallest K, 0.5x, is below the peak pinned count, so some requests cannot be fully cached there.
We conclude that bursts of two sessions that fit in the cache, next to much previously popular
data, occur in freeinference and chutes, and that on freeinference LFU pays for them where LRU
and hardened do not. The effect is small in absolute terms. Neither result shows that real
traffic, or the E1 trace costs, are safe from these failures.

### E5: what can an attacker do?

**Two attacks.** *Eviction pressure*: one extra user sends requests of new blocks, never reused,
spread evenly over the slice; each request has the trace's median or longest length. *Pin pressure*: the user holds new blocks pinned for the whole slice.
The damage is the increase in the other requests' cost (blocks recomputed) over the same run
without the attacker, so 1.0 means their cost doubled.

**Coverage.** The first 500 requests of freeinference (9 users) and the first 2000 of each Bailian
trace (traceA, traceB, thinking, coder), every Bailian slice under two duration models (30 and 10
ticks per output token). Policies LRU and LFU, K at 1 and 2 times peak pinned. The grid stops at
32K attacker blocks and 90% of K pinned. The attacker was not run on chutes, nor on FIFO or
cost_aware.

**freeinference.** The least attacker effort on the grid that raised the others' cost by each
amount. Eviction is in attacker blocks as a multiple of K, with the number of requests; pinning is
the share of K held.

| K | policy | eviction: +10% | +25% | +50% | pinning: +10% | +25% | +50% |
|---|---|---|---|---|---|---|---|
| 1x | LRU | 0.45K (1) | 2.1K (12) | 4.0K (9) | 5% | 10% | 25% |
| 1x | LFU | 0.90K (2) | 8.1K (18) | not reached | 25% | 25% | 25% |
| 2x | LRU | 4.0K (18) | 8.0K (93) | 8.0K (93) | 50% | 50% | 62.5% |
| 2x | LFU | 4.0K (47) | 15.9K (71) | not reached | 25% | 25% | 37.5% |

- The values are grid points, not minima. Some curves are not monotone, and some LFU points lower
  the others' cost (by up to 7%).
- Eviction pressure raised LRU's cost by at most 186% and LFU's by at most 46%. LFU resists a flood
  of never-reused blocks, but its cost without an attacker is higher on this slice (191,013 against
  117,379 blocks at 1x).
- At the top of the grid pinning does far more damage: holding 90% of K multiplies the others'
  recomputed blocks by 11.5 to 20. This assumes an attacker that can keep that much pinned for the
  whole slice.
- At 1x, K equals the peak pinned count, so any pin makes some victim requests exceed the capacity.
  Part of the damage there is that overflow, not eviction. At 2x this starts above 50% pinned. At
  90% pinned, pinned blocks exceed K at 442 of the 500 victim starts at 1x and 343 at 2x.

**traceA.** The damage is small under both duration models. The largest increase from eviction is
11.5% (LRU, 2x, 30 ticks) and from pinning 14.1% (the same setting, 90% pinned). The 10% mark is
reached only there for eviction (at 16K attacker blocks) and for pinning at 2x with 30 ticks (75%
pinned, both policies). This slice has few repeats to destroy: even if every victim block missed,
the cost would rise by only 22% to 36%.

**The other Bailian traces** (`experiments/configs/e5_attacker_bailian.yaml`). The largest increase
on the grid, over both policies and both capacities:

| slice | eviction, 30 ms | eviction, 10 ms | pinning, 30 ms | pinning, 10 ms | ceiling |
|---|---|---|---|---|---|
| traceB | 21.2% | 11.3% | 33.5% | 30.4% | 57% to 93% |
| thinking | 33.3% | 27.5% | 71.2% | 71.8% | 41% to 100% |
| coder | 23.8% | 16.4% | 55.9% | 57.8% | 45% to 77% |

The ceiling is the increase if every victim block missed; it differs by policy, capacity and
duration model.

- Eviction pressure needs a flood. The 10% mark is reached at 4K attacker blocks at the earliest
  (traceB, LRU, 2x, 30 ms), and otherwise at 8K to 32K, that is 8 to 32 times the cache in new
  blocks. The 25% mark is reached only on thinking under LRU (at 1x with 30 ms, at 1x and 2x with 10 ms),
  each time at 32K. 50% is never reached.
  As on freeinference, LFU resists the flood better than LRU: its eviction damage is lower in 11
  of the 12 settings.
- Pinning does more, but needs a large share of K. The 10% mark takes 25% to 75% of K pinned (10%
  once, on thinking at 1x and 10 ms). At 1x much of it is overflow again: when the mark is reached
  there, up to 1,960 of the 2,000 victim starts exceed the capacity. At 2x the mark takes 37.5% to
  62.5% of K, with at most 138 victim starts over capacity.
- The shorter duration model lowers the eviction damage on all three traces; the pinning damage
  is about the same (within 3 points).
- The damage is far below freeinference's (up to 186% from eviction there), because there is
  far less reuse to destroy: freeinference's ceiling is 13 to 30 (its victims' cost could rise
  13- to 30-fold), against at most 1.0 on these slices.

**Against hardened** (`experiments/configs/e5_attacker_hardened.yaml`, every slice above, E6's
policy). Largest increase on the grid, LRU / LFU / hardened:

| slice | K | eviction | pinning | cost without attacker |
|---|---|---|---|---|
| freeinference | 1x | 176% / 46% / 178% | 1774% / 1051% / 1789% | 117,379 / 191,013 / 116,419 |
| freeinference | 2x | 186% / 42% / 175% | 1914% / 1705% / 1913% | 84,995 / 94,917 / 85,070 |
| traceB | 2x | 21% / 11% / 22% | 31% / 34% / 32% | 56,412 / 55,370 / 56,015 |
| thinking | 1x | 33% / 20% / 31% | 71% / 58% / 71% | 226,038 / 244,362 / 225,558 |
| coder | 2x | 24% / 15% / 22% | 56% / 56% / 56% | 389,911 / 390,058 / 389,509 |

The other Bailian settings follow the same pattern. Hardened behaves like LRU against the attacker,
within 2.5 points of LRU's eviction damage on every Bailian setting and within 12 points on
freeinference. It does not keep LFU's resistance to a flood: on freeinference LFU's damage is a
quarter of theirs. With counts capped at 2 and aged, past use protects a block little, so
hardened ranks blocks much as LRU does (with a cap of 1 it is LRU), and the attacker's new blocks
displace old victim blocks as they would under LRU. In exchange it keeps LRU's cost without an attacker, while
LFU's is 63% higher on freeinference at 1x. Pinning hurts all three about equally, since pinned
blocks cannot be evicted by any policy.

### E6: hardened LFU

**The policy** (`src/prefixadv/policies/hardened.py`) is LFU with two changes. A block's count is
capped at 2, and priorities use dynamic ageing (LFU-DA): a block's priority is set to
`age + count` when it is accessed, and `age` rises to the priority of each evicted block. The leaf
with the lowest priority is evicted; ties go to the older last access. With the cap set to 1 the
rule is LRU (on a prefix-closed cache, without holes), so hardened is LRU plus one bit of frequency.

**Search.** Six cells (3 sessions of depth 2 with K = 4, and 4 sessions of depth 2 with K = 6; each
at lengths 40, 80 and 160), uniform cost, immediate reuse, no overlap. Local search with a budget
of 3600 evaluations, 3 restarts and one seed.

| policy | worst ratio found | median over the 6 cells |
|---|---|---|
| LFU | 19.33 | 9.50 |
| hardened | 2.71 | 2.32 |
| LRU | 2.61 | 2.09 |

These are lower bounds, and weak ones. Hardened is above LRU in all six cells, and the next table
shows sequences that the search did not find.

**E2 grid.** The 432 cells of the E2 grid with three or four sessions (immediate reuse, with and
without overlap, both cost models, lengths 10 to 40), local search at 3600 evaluations
(`experiments/configs/e6_grid.yaml`). LRU's figures are from Table B of the E2 chapter, over the
same cells.

| policy | worst ratio found | median | worst without overlap at length 10 / 20 / 40 |
|---|---|---|---|
| LFU | 8.73 (96/11) | 2.60 | 3.00 / 5.67 / 8.73 |
| hardened | 2.44 (470/193) | 1.69 | 1.86 / 2.12 / 2.44 |
| LRU | 2.27 | 1.61 | |

Hardened's ratio is below LFU's in 409 cells, equal in 20 and above it in 3 (by at most 0.19). It
is slightly above LRU in both worst case and median. The LFU rows reproduce all 50 LFU sequences
of the E2 handoff file exactly. As above, these are search results, and the search is known to
miss hardened's worst sequences.

**Fixed sequences.** With m one-session paths and room for m - 1 of them, a repeating sequence
called `reuse_cycle` is much worse for hardened than for LRU:

| m | length | hardened | LRU | LFU |
|---|---|---|---|---|
| 3 | 40 / 80 / 160 | 5/2, 30/11, 20/7 | 7/4, 41/22, 27/14 | 7/4, 41/22, 27/14 |
| 4 | 40 / 80 / 160 | 33/10, 33/8, 133/30 | 21/10, 5/2, 27/10 | 9/5, 15/8, 29/15 |

Hardened's ratios rise towards 3 (m = 3) and 5 (m = 4). Over all sequences of whole paths served
one at a time, those are the highest long-run ratios it can be forced to, against 2 and 3 for LRU.
This is checked exactly by a maximum
ratio cycle computation on one-block paths in `tests/test_hardened.py` (the m = 4 cases are marked
slow). The plain cycle over all sessions gives the same ratio for all three policies. Nothing is
proved for partial paths, overlap or larger m.

**What it fixes.** The sequence that requests path 0 twice and then alternates paths 1 and 2 (3
sessions of depth 2, K = 4) gives LFU ratios of 13, 79/3 and 53 at lengths 40, 80 and 160. On it
hardened stays at 4/3 and LRU at 1.

**Traces.** Compute saving on the same six slices and five capacities as above (30 cells,
immediate reuse, uniform cost), hardened minus the other policy, in percentage points:

| against | median | mean | range | higher / equal / lower |
|---|---|---|---|---|
| LRU | +0.10 | +0.16 | -0.08 to +0.85 | 24 / 2 / 4 |
| LFU | +0.59 | +1.32 | -3.17 to +7.46 | 20 / 4 / 6 |

The six losses to LFU are traceA at 0.5x and 1x and traceB at 0.5x to 4x. The largest is traceB at
1x, where LFU saves 45.4%, hardened 42.2% and LRU 41.4%. On traceB, hardened is 1.11 points below
LFU on average.

The design and the cap were chosen with the help of a search that misses the worst sequences, so we
do not claim it is the best variant.

**Delayed reuse.** E6's 216 overlapping grid cells (three or four sessions, durations {1, 2, 4})
were rerun for hardened and LFU with delayed reuse (`experiments/configs/e6_grid_delayed.yaml`);
LRU's rows on the same cells are from the E2 run.

| policy | worst, immediate | worst, delayed | median, immediate | median, delayed | worst delayed at length 10 / 20 / 40 |
|---|---|---|---|---|---|
| LFU | 4.98 | 6.00 | 2.33 | 2.73 | 3.00 / 4.57 / 6.00 |
| hardened | 2.25 | 3.88 | 1.66 | 2.33 | 3.10 / 3.59 / 3.88 |
| LRU | 2.20 | 3.63 | 1.59 | 2.34 | 2.86 / 3.14 / 3.63 |

Delayed reuse raises every policy's ratios, and hardened stays with LRU, well below LFU. Hardened
is below LFU in 181 of the 216 cells, equal in 21 and above it in 14 (by at most 0.52). Against LRU
it is now even: above in 76 cells, equal in 54, below in 86, with the same median, where under
immediate reuse on these cells it was above in 132 and below in 40. Its worst delayed ratio,
31/8, is on the smallest universe (3 sessions of depth 2, K = 3, uniform cost, length 40). So
the change does not lose its benefit under version 2, though it still gives nothing over LRU.

**Answer to the question: yes against LFU, not against LRU.** Hardened LFU removes LFU's worst
cases. On the stale path above, LFU's ratio grows with length while hardened's stays at 4/3, and
for whole paths with m = 3 and 4 its long-run ratio is bounded (checked exactly). On the E2 grid
the worst ratio found falls from 8.73 to 2.44, and hardened is below LFU in 409 of the 432 cells.
It does this at no average cost on traces: its mean saving is 1.32 points above LFU's (median
+0.59) and 0.16 above LRU's, although LFU does better in 6 of the 30 cells, by up to 3.17 points.
The fix holds under delayed reuse: a worst ratio of 3.88 against LFU's 6.00, and the same median
as LRU. Two limits remain. It is not better than LRU: practically tied on traces, slightly above
it on the E2 grid, and with a worse exact worst case on the small instances above. And it does
not keep LFU's resistance to a flooding attacker (E5): on freeinference, flooding raises the
victims' cost by 175–178% under hardened against 42–46% under LFU.

### Deviations from the plan, and what is pending

Deviations:

- freeinference is split by session, not by user id.
- E5's attacker covers five traces (not chutes) and three policies (LRU, LFU, hardened) at two
  capacities.
- E6 searches with one seed. Its grid leaves out the two-session universes (every policy has
  ratio 1 there) and takes LRU from the E2 run instead of repeating it.

Pending:

- A pattern test whose windows grow with K, so that P1 has power at trace scale, and a null order
  for P2 that keeps sessions bursty.
- The attacker on chutes, FIFO and cost_aware.

## Stretch B: unrestricted eviction (holes)

The plan's stretch goal B asks for "unrestricted eviction in the simulator, the ILP without the
prefix-closed constraint, and one suffix-preserving policy as a target" (plan §7, §2.7). All three
are built:

- **Simulator.** With `holes=True` any unpinned block may be evicted (rule 2 is dropped), and a
  request hits every resident block of its path, recomputing only the missing ones. Policies get
  an `on_hit` call for hits past the first miss. Holes are defined with immediate reuse only:
  delayed reuse is for prefix-closed caches (rule 14). This is the faithful model of vLLM
  (`docs/real_systems.md`).
- **OPT.** Every exact solver supports holes. With holes, OPT is a linear program whose optimum is
  integral (§3.1), so it is polynomial. OPT's `auto` method uses it whenever holes are on (about
  0.4 ms a solve on E2's universes).
- **Target policy.** `suffix_lru` is LRU with ties broken towards the shallower block. A request
  touches its whole path at one start, so the blocks of a path share one access time and the
  tie-break decides which end goes first. `lru` drops the deeper block (as vLLM frees a finished
  request's tail first), keeping prefixes. `suffix_lru` drops the root end, keeping the deep
  suffix. With holes a later request can still hit that suffix, and under a depth-increasing cost
  it is the part that costs most to recompute. On a prefix-closed cache only leaves can go, and
  `suffix_lru` scored exactly the same as `lru` in all 624 cells.

### Experiment

`experiments/configs/holes.yaml` runs E2's grid (all 18 universe shapes, the min, middle and max
cache sizes, lengths 10 to 40, both costs, durations {1} and {1, 2, 4}, local search at budget
3,600 with 3 restarts and one search seed; the random policies are averaged over 10 policy seeds
per evaluation and rescored on 1,000) with immediate reuse, once on
a prefix-closed cache and once with holes. It covers E2's six policies and `suffix_lru`:
8,736 cells. The ratio in each cell is against OPT for the same cache model. The prefix-closed rows
for E2's six policies reproduce `e2.jsonl` exactly (all 3,744 rows identical apart from the commit
stamp and timings).

| policy | worst, prefix-closed | worst, holes | median, closed (m ≥ 3) | median, holes (m ≥ 3) | holes higher / lower / equal (m ≥ 3) | worst, holes, m = 2 |
|---|---|---|---|---|---|---|
| lfu | 8.727 | 9.214 | 2.597 | 2.500 | 104 / 81 / 247 | 2.141 |
| suffix_lru | 2.268 | 3.099 | 1.609 | 1.867 | 391 / 23 / 18 | 2.857 |
| lru | 2.268 | 2.894 | 1.609 | 1.654 | 172 / 28 / 232 | 2.141 |
| cost_aware | 2.348 | 2.867 | 1.615 | 1.688 | 188 / 23 / 221 | 2.702 |
| fifo | 2.245 | 2.667 | 1.600 | 1.767 | 361 / 48 / 23 | 2.579 |
| random_leaf | 2.071 | 2.205 | 1.521 | 1.589 | 347 / 83 / 2 | 1.984 |
| random | 1.947 | 2.062 | 1.387 | 1.459 | 368 / 64 / 0 | 1.949 |

Each "m ≥ 3" column covers the 432 cells per policy with three or four sessions. The last column
covers the 192 two-session cells, which all have ratio 1 on a prefix-closed cache.

### Findings

- **Holes make every policy more exploitable, not less.** Every policy's worst ratio rises, from
  +0.12 for random to +0.83 for `suffix_lru`. The rise does not come from the old worst sequences
  getting worse. Rescored with holes, E2's prefix-closed worst sequences give the same ratio for
  LRU and LFU in all 432 cells with three or more sessions (both the policy and OPT pay the same).
  For FIFO the ratio falls in 267 of them. The search finds new sequences that use the freedom
  holes give OPT: keep a deep block and drop its cheap ancestors.
- **Two sessions are no longer trivial.** On a prefix-closed cache every eviction on two chains is
  forced, so every policy is optimal (E2). With holes it is not: any unpinned block may go, and
  choosing which one matters. The smallest example is on 2 × 2 with K = 3 and cost 1 + d: the
  sequence A, B, A, B, … of full paths. LRU drops the deep block of the other path each time and
  pays 3 per request; OPT keeps both deep blocks and recomputes only the roots, paying 2. Over ten
  requests LRU pays 34 against OPT's 26, ratio 17/13. `suffix_lru` pays 26 here: it makes exactly
  OPT's choice. FIFO pays 30. Every policy's worst two-session ratio is between 1.95 and 2.86.
- **The suffix-preserving target is the most exploitable LRU variant.** `suffix_lru` has the
  highest worst ratio after LFU (3.10 against LRU's 2.89). It is worse than LRU in 371 of the 432
  holes cells with three or more sessions and better in only 45, under both costs and with and
  without overlap. Its weakness is short requests. It drops roots first, but every request needs
  its path's root, and a request for only the root gains nothing from a resident suffix. Its worst
  two-session sequence (2 × 4, K = 7, cost 1 + d, length 40, ratio 20/7) mixes full paths with
  many one- and two-block requests, such as (0), (0, 1), (4), (4, 5). It wins only where requests
  repeat full paths, as in the alternating example above. LRU's prefix-preserving tie-break, the
  one vLLM uses, is the safer worst-case choice.
- **LFU stays the outlier.** Its worst ratio rises from 8.73 to 9.21 (length 40), and it still
  grows steeply with length (3.0, 5.7, 9.2 at lengths 10, 20 and 40 without overlap). Its median
  over three or more sessions is slightly lower with holes (2.50 against 2.60), the only policy
  where it falls. LFU's weakness is stale counts, and holes do not change that.

**Limits.** As in E2, every ratio is a lower bound from a heuristic search on a core grid (three
cache sizes, lengths up to 40, one search seed per cell), and the two cache models are each
measured against their own OPT. The comparison says which model gives the adversary more room,
not which cache is cheaper on a given sequence. Holes were not run on real traces (E1) or under
delayed reuse (excluded by rule 14).

## Limitations

**E1.** The algorithm ranking is a statement about PrefixSim's implementations, not ours: it tells us which algorithms do well on real traffic, not that our simulator reproduces each of them.

The slices are small, between 0.4% and 28% of each trace, and always the opening stretch, so they may not represent later traffic. The slice size is bounded by speed: in those runs our Python simulator managed only about 3,300 to 9,100 requests per minute depending on the trace, while PrefixSim was 8 to 45x faster on chutes and 70 to 300x on traceA. The grid is also incomplete. The 48 runs at 4,096 and 8,192 blocks on freeinference and chutes do not exist, because PrefixSim then loads the whole trace into memory and needs over 10 GB, so those panels start at 16k.

Bailian has no end times, and the request durations we assume have a large effect. traceA's peak in-flight blocks are 17,260 at 10 ms per output token, 33,649 at 30 ms and 83,168 at 100 ms. E1's main run ties every Bailian capacity to the 30 ms value. A rerun at 10 ms (above) moves the 1x point to about half the blocks but leaves the shape of the curves and the policy ranking unchanged; we did not try values above 30 ms.

The modelling differences D1 to D6 mean that the two simulators answer slightly different questions. Agreement from 1x upwards shows that they coincide where overlap and memory pressure play no role, not that either model is the right one for a serving engine. In the same spirit, Belady is the ceiling only within PrefixSim's model, where any block can be evicted and requests are served one at a time; we do not claim it bounds policies under our pinning and prefix-closure rules, and `docs/references_check.md` (note 9) gives the precise statement.

The simulator's trace readers do not keep session ids (the lcp reader keeps only the user id), and a request's first block is a poor proxy, since one first block covers 51% of traceA's requests. E5 reads sessions with its own loader (`analysis/trace_match.py`).

E1 measures average behaviour on real traffic and says nothing about worst cases. Those are the subject of E2 to E4.

**The model.** End times are inputs and do not react to hits, we model no scheduler, and the cache
is a single tree of equal-sized blocks. The mapping to SGLang and vLLM rests on reading their
source, not on measurements against a running engine. The plan's stretch goal A, cache-dependent
timing (end times computed from prefill and decode time, so that a miss keeps a request in flight
longer), was not done, so we cannot say whether the worst sequences survive once timing reacts to
the cache.

**Worst cases.** Apart from the exhaustive search on E3's smallest instance and the proved cycle
family, every adversarial ratio is a lower bound found by a heuristic search on small universes
(at most four sessions of depth 8), and more budget still raises them. E2's tables, E4, E6 and
E7 use a core grid; the plan's full grid was run as a check (Table B′), and changes no conclusion.

**Theory.** Hardness is shown for session-level eviction only; the block-level, prefix-closed case
is open. The lower-bound family does not use depth: its ratio is the paging bound counted in
sessions.

**Realism and the hardened policy.** The E5 pattern tests have little or no power on much of the
data, and the attacker was tried on five of the six traces and three policies (not FIFO or
cost_aware). The gaps of E4 to E6 are listed at the end of their chapter.

## Reproducibility

Where each number in the report comes from. Result files are in `experiments/results/`, configs
in `experiments/configs/` and figures in `experiments/figures/`. A config runs with
`python -m prefixadv.experiments <config> --run`; without `--run` only its figures are redrawn.

### E1 sources

- Request counts: docs/concurrency.md (concurrency table and Madsys notes); days and block size: docs/e1_findings.md ("What was run", terms).
- Grid and slice benchmark sizes (8, 2, 9, 648, 600, 160, slice names, 0.5x to 8x): docs/e1_findings.md ("What was run"); experiments/results/e1_slices_meta.json; line counts of e1_prefixsim.jsonl (600) and e1_slices.jsonl (160).
- Duration model: docs/concurrency.md (Bailian duration model).
- Agreement, divergence and FIFO paragraph: docs/e1_findings.md (bottom line and section 4).
- Table 1, LFU, headroom and GDSF: docs/e1_findings.md (sections 1 to 3).
- D1 to D6: docs/e1_findings.md (section 4) and docs/prefixsim_parity.md.
- Skipped requests 49 and 100: `prefixsim_skipped` at the 0.5x capacities in experiments/results/e1_slices_meta.json.
- E1 limitations (last chapter): docs/e1_findings.md (Limits, sections 5 and 6) and docs/concurrency.md (sensitivity table, throughput).
- GDSF against LRU under uniform cost (30 of 50) and the `random_compute` rule: experiments/results/e1_prefixsim.jsonl; external/PrefixSim, RandomCompute.c.

### Delayed-reuse trace runs

- Runs: `experiments/configs/e1_delayed.yaml` and `e1_mooncake_delayed.yaml`, with results in
  `e1_delayed.jsonl` and `e1_mooncake_delayed.jsonl`. The version 1 column agrees with the LRU
  rows of `e6.jsonl`.
- Source notes: `docs/e1_findings.md` ("Version 2: delayed reuse"). The PrefixSim comparison
  under delayed reuse is in `docs/prefixsim_parity.md`.

### Theorem 3 and cycle-family checks

- Check 1, Theorem 3's OPT formula against the exact solvers (4,860 cases):
  `python scripts/check_theorem3.py` (about 15 s). It also checks the DP, counts the cases where
  OPT with holes is lower, and checks that FIFO, LFU, cost_aware and `hardened` miss every request.
- Check 2, the LRU and OPT closed forms against the simulator and the exact solvers (180 cases),
  then Table D and its figure: `python scripts/lower_bound.py` (about 13 s).
- Tests: `tests/test_lower_bound.py`.

### E2, E3 and E7 runs

- The E2, E3 and E7 result files are committed in `experiments/results/` (`e2.jsonl`, `e3.jsonl`, `e7.jsonl`). Tables B, C and E and the counts in the E7 bullets were rechecked against them on 10 Dec 2026, and every value matches.
- Table B′: `python -m prefixadv.experiments experiments/configs/e2_full.yaml --run`, run 11 Dec 2026 at commit ed0ab63 (24,192 rows in `experiments/results/e2_full.jsonl`). The cells were run in parallel on rented CPU containers with the same Python and locked package versions, then written in cell order as the runner writes them; 40 sampled cells rerun locally gave identical rows, and the 5,616 cells shared with `e2.jsonl` match it apart from the commit stamp and timings (and a `holes: false` field the runner now writes).
- Table A: `python scripts/baseline_table.py` at commit 1c71ea5; seed 0.
- Table E and the version 2 counts: `python -m prefixadv.experiments experiments/configs/e2.yaml --run` then `e7.yaml`, run 10 Dec 2026 at commit cd78033 (5,616 rows: the 3,744 version 1 cells again and 1,872 version 2 cells). The version 1 rows reproduce the 9 Dec run exactly: Table B and every sequence in `experiments/handoff/e2_top50.jsonl` are identical.
- Table C and the E3 results: `python -m prefixadv.experiments experiments/configs/e3.yaml --run`, run 10 Dec 2026 at commit 298672d (1,936 rows, about 30 minutes on 15 cores).
- Table B and the E7 counts: `python -m prefixadv.experiments experiments/configs/{e2,e3,e7}.yaml --run`, run 9 Dec 2026. Results are in `experiments/results/`, one row per cell. E2 was interrupted by a reboot and resumed: 463 rows carry commit 1c71ea5 and 3,281 carry 0a36488, which differ only in the resume step of the runner, not in the search or the scoring.
- The two-session check: an exhaustive enumeration over every sequence of length 4–6 (about 20 s); the forced-eviction argument in E2 makes it a confirmation rather than the evidence.
- Lower-bound family, Table D and its figure: `python scripts/lower_bound.py` (about 13 s), which first checks the closed forms against the exact solvers.
- Timings used for the grid choice: local search on this machine (20 logical cores), measured 8–9 Dec.

### E4 to E6 runs

- Results: `experiments/results/e4.jsonl` (900 rows), `e5.jsonl` (240 rows), `e5_tpt10.jsonl`
  (160 rows), `e5_attacker.jsonl` (420 rows), `e5_attacker_bailian.jsonl` (878 rows), `e5_attacker_hardened.jsonl` (649 rows),
  `e5_p2_policies.jsonl` (240 rows), `e6.jsonl` (144 rows), `e6_grid.jsonl` (864
  rows), `e6_grid_delayed.jsonl` (432 rows, commit 9e6eb92). The E6 files were first written from trees with uncommitted changes; a rerun from a clean
  checkout of `06c0259` gave the same rows apart from the commit stamp and timings, and replaced
  them. `e5_attacker.jsonl`, `e5_attacker_bailian.jsonl` and `e5_attacker_hardened.jsonl` are concatenations of one run per
  slice, in config order, kept in `experiments/results/parts/`. Slices are independent and the
  rows carry no stamp, so this is the file a single run writes; a rerun of traceA on the current
  code reproduced its 146 rows exactly.
- Code: `analysis/patterns.py`, `adversary/amplify.py`, `analysis/trace_match.py`,
  `analysis/p2_policies.py`, `analysis/attacker.py`, `policies/hardened.py`,
  `analysis/hardened_eval.py` under `src/prefixadv/`.
- Run each of `experiments/configs/{e4,e5,e5_tpt10,e5_p2_policies,e5_attacker,e5_attacker_bailian,e5_attacker_hardened,e6,e6_grid,e6_grid_delayed}.yaml` with
  `python -m prefixadv.experiments <config> --run`; without `--run` only the figures are redrawn.
  The E4 input, `experiments/handoff/e2_top50.jsonl`, is written by `scripts/e2_top_sequences.py`
  from `e2.jsonl`, and the annotated examples by `scripts/e4_examples.py`.
- The positive controls, the round-robin check and the LFU sequence under "What it fixes" were
  computed with the code above, outside the experiment runners; they have no result file.
- Figures in `experiments/figures/`: `e4_features.pdf`, `e4_amplification.pdf`, `e5_patterns.pdf`,
  `e5_tpt10_patterns.pdf`, `e5_p2_policies.pdf`, `e5_attacker_requests.pdf`, `e5_attacker_pinned.pdf`,
  `e5_attacker_bailian_requests.pdf`, `e5_attacker_bailian_pinned.pdf`,
  `e5_attacker_hardened_requests.pdf`, `e5_attacker_hardened_pinned.pdf`, `e6_grid_delayed_length.pdf`, `e6_worst.pdf`, `e6_trace.pdf`, `e6_grid_length.pdf`, `e6_grid_capacity.pdf`.
  `e5_patterns.pdf` shows one setting only: K = 0.5x, P1 window 40, P2 window 20 and count 4.

### Stretch B runs

`experiments/results/holes.jsonl` (8,736 rows, commit 6ac5d66; config
`experiments/configs/holes.yaml`), figures `experiments/figures/holes_ratio.pdf` and
`holes_length.pdf`. The cells were run in parallel on rented CPU containers with the same Python
3.13.14 and locked package versions. Cells are deterministic given their seeds: 48 sampled cells
rerun locally (40 with holes, 8 without, every policy) gave identical rows. The E2 reproduction is
the check above. Tests: `tests/test_stretch_b.py`.

## References

- [Belady 1966] L. A. Belady. A study of replacement algorithms for a virtual-storage computer.
  *IBM Systems Journal* 5(2), 78–101, 1966.
- [Mattson 1970] R. L. Mattson, J. Gecsei, D. R. Slutz, I. L. Traiger. Evaluation techniques for
  storage hierarchies. *IBM Systems Journal* 9(2), 78–117, 1970. That it proves MIN optimal is as
  cited in Paschos et al. (arXiv:1912.12339, Thm 3.2).
- [bailian] J. Wang, J. Han, X. Wei, S. Shen, D. Zhang, C. Fang, R. Chen, W. Yu, H. Chen. KVCache
  Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider. USENIX
  ATC '25, 465–482. Traces: <https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon>
- [Cherkasova 1998] L. Cherkasova. Improving WWW proxies performance with
  Greedy-Dual-Size-Frequency caching policy. HP Laboratories Technical Report HPL-98-69 (R.1), 1998.
- [CWMX12] M. Chrobak, G. J. Woeginger, K. Makino, H. Xu. Caching is hard — even in the fault
  model. *Algorithmica* 63, 781–794, 2012.
  <https://link.springer.com/doi/10.1007/s00453-011-9502-9>
- [fancy] Y. Liu, M. Yu, J. Yang. When Fancy Eviction Fails: Rethinking Cache Replacement For LLM
  Prefix Reuse. arXiv:2609.28870, 2026.
- [HK56] A. J. Hoffman, J. B. Kruskal. Integral boundary points of convex polyhedra. In H. W. Kuhn,
  A. W. Tucker (eds.), *Linear Inequalities and Related Systems*, Annals of Mathematics Studies 38,
  Princeton University Press, 1956, 223–246. That interval matrices are totally unimodular is a
  textbook fact (A. Schrijver, *Theory of Linear and Integer Programming*, Wiley, 1986, ch. 19).
- [madsys] harvardMadsys/2026_prefixcache: the freeinference and chutes traces.
  <https://huggingface.co/datasets/harvardMadsys/2026_prefixcache>
- [Mooncake] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, X. Xu. Mooncake:
  Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM
  Chatbot. USENIX FAST '25, 155–170. Traces:
  <https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release>
- [prefixsim] PrefixSim, <https://github.com/cacheMon/PrefixSim>, commit 160d5f8.
- [randomization] F. Wu, S. Silwal, Q. Zhang. Randomization Boosts KV Caching, Learning Balances
  Query Load: A Joint Perspective. ICLR 2026. arXiv:2601.18999.
- [ST85] D. D. Sleator, R. E. Tarjan. Amortized efficiency of list update and paging rules.
  *CACM* 28(2), 202–208, 1985. The paging bound is as cited in Fiat et al.,
  Competitive paging algorithms, *Journal of Algorithms* 12(4), 685–699, 1991.
