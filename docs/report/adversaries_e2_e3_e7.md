# Adversarial search, E2, E3 and E7

Started 9 Dec 2026. This chapter has the method, the E2, E3 and E7 results (from the core run of 9 Dec) and measurements on the LRU lower-bound family.

## Policies under test

We test six eviction policies. Each sees only the current set of evictable leaves (resident, unpinned, no resident child) and picks one, so the same rule applies with or without overlapping requests (plan §4). Here t is the index of the current request start, shared by all blocks of a request.

- **LRU** evicts the leaf with the oldest last access; **FIFO** the leaf admitted earliest. Ties go to the deeper block, then the smaller id.
- **LFU** evicts the leaf with the fewest accesses since admission; ties go to the older last access.
- **cost_aware** evicts the leaf with the lowest c(depth) / (t − last access + 1): cheap blocks and blocks idle for a long time go first. Ties go to the older last access. Under a uniform cost it orders leaves exactly as LRU does.
- **random_leaf** is the randomised marking rule RLT of [randomization] (Algorithm 1). Every block a request touches is marked; the victim is drawn uniformly from the unmarked leaves; when the marked set reaches K + 1 blocks a new phase starts with only the latest block marked. The paper proves it Θ(log(K − L))-competitive, where L is the minimum path length, against Θ(K − L) for leaf LRU. The paper does not say what to do when every leaf is marked; like the authors' code, we then clear the marks.
- **random** evicts a uniformly random leaf, as a baseline.

Where the plan gives no final tie-break (LFU and cost_aware), we fall back to the deeper block, then the smaller id. The randomised policies draw from a sorted candidate list with a seeded generator, so every run depends only on its seed.

A seventh policy, `hardened`, is introduced and tested in E6.

## Adversarial search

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

## E2: Worst ratios per policy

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

### The plan's full grid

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

## E3: Comparing search methods

**Question.** Which search method finds bad sequences fastest, and does more budget keep helping?

**Setup.** Three fixed instances, each without and with overlap, for LRU and LFU, uniform cost (plan §8):

- **small:** 3 sessions of depth 2, K = 3, length 6. Exhaustive search gives the true maximum: 7,808 sequences without overlap, 542,401 with.
- **the plan §6.4 instance:** 3 × 4, K = 6, length 20.
- **larger:** 4 sessions of depth 4 under a shared prefix of 2 (18 blocks), K = 11, length 20.

random_search, local_search, beam and mcts run at budgets of 10², 10³, 10⁴ and 10⁵ evaluations with 10 search seeds each. cruel and exhaustive depend on neither the budget nor the seed, so each runs once per instance; they are flat lines in the figures. In all, 1,936 runs. The figures (`experiments/figures/e3_evaluations_lru.pdf`, `e3_evaluations_lfu.pdf`) show the mean over the 10 seeds, with a band from the worst seed to the best.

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

## E7: Does overlap help the adversary?

**Question.** With overlapping requests, more blocks are pinned at once, and pinning restricts both the policy and OPT. Does the freedom to choose durations let the adversary find worse sequences?

**Setup.** Every E2 cell is run twice: with durations {1} and with {1, 2, 4}. E7 compares the best ratio per policy between the two. Plan §6.4 reports a first check in which overlap did not help: on 3 × 4 with K = 8, local search found 1.65 and 1.68 at lengths 10 and 20 without overlap, against 1.50 and 1.64 with it. Its explanation is that pinning restricts OPT as well, and the larger move set makes the search harder. We treat the effect as an open question.

**Results.** At E2's budget, overlap mostly does *not* help the adversary (`experiments/figures/e7_overlap.pdf`).

- Comparing each E2 cell with and without overlap, the ratio found with overlap is higher in 255 of 1,872 pairs, lower in 906 and equal in 711.
- The best ratio per policy barely changes, except for LFU, where it falls from 8.73 to 4.98 with overlap. For LRU it is 2.27 without and 2.20 with; for FIFO and cost_aware overlap is very slightly higher (2.25 against 2.20, and 2.348 against 2.344).
- random_leaf is the most neutral: overlap is higher in 103 cells and lower in 113.
- The drop grows with length: the mean difference per cell is −0.05 at length 10, −0.10 at 20 and −0.17 at 40.

This agrees with the plan's first check, but E3 suggests much of the drop comes from the search rather than from the model. With overlap, the move set is three times larger, and at a fixed budget local search finds less. Given 10⁵ evaluations, the best of ten local-search seeds on the §6.4 instance is the same with and without overlap (LRU 1.80, LFU 6.33), though the mean over seeds is still lower with overlap (LRU 1.76 against 1.79, LFU 5.45 against 6.33). On E3's smallest instance, where exhaustive search gives the exact answer, overlap does not change the true maximum at all (7/5 for LRU, 3/2 for LFU). So the honest conclusion is narrower: on these instances we found no evidence that overlap makes policies worse relative to OPT, and some of its apparent protective effect is a harder search, not a real protection.

### Delayed reuse (version 2)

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

## Lower-bound family for LRU

**The cycle family.** Take m sessions of depth D below a shared prefix of length s, and a cache that holds the prefix and every session but one: K = s + (m − 1)D. Request the sessions' full paths in a cycle, 1, 2, …, m, 1, 2, …, one at a time, n requests in all. Every request uses the prefix, so the prefix is never evicted and each session acts like one page of size D in classical paging with m pages and m − 1 slots. Let P be the cost of the prefix and S the cost of one session's D blocks.

- LRU always evicts the session that is requested next, so it misses every block of every request: cost_LRU = P + nS.
- OPT misses whole sessions as Belady does on pages: after m − 1 cold misses, it misses once every m − 1 requests. So cost_OPT = P + F·S with F = (m − 1) + ⌈(n − m + 1)/(m − 1)⌉.
- Hence cost_LRU / cost_OPT → **m − 1 = (K − s)/D** as n grows, for any cost model c(d) = a + bd.

These closed forms equal the simulator and the exact OPT solvers on all 180 cases we checked: m from 2 to 6, D ∈ {1, 2, 4}, s ∈ {0, 2}, n up to 8m, both cost models, universes up to 26 blocks (`scripts/lower_bound.py`, `tests/test_lower_bound.py`). The OPT count is the classical Belady count; Theorem 3 (theory chapter) proves that it carries over to the prefix-closed model.

**Depth does not help the adversary here.** The ratio does not depend on D: a session of depth D behaves exactly like one page, and the bound is the paging bound in units of sessions. With D = 1 the family is the construction of [randomization] (paths that share a prefix and differ in their last block), and m − 1 = K − s is their leaf-LRU lower bound K − L + 1 with L = s + 1. Deeper sessions give the adversary a larger cache to work with but no larger ratio.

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

## Sources for the numbers

- The E2, E3 and E7 result files are committed in `experiments/results/` (`e2.jsonl`, `e3.jsonl`, `e7.jsonl`). Tables B, C and E and the counts in the E7 bullets were rechecked against them on 10 Dec 2026, and every value matches.
- Table B′: `python -m prefixadv.experiments experiments/configs/e2_full.yaml --run`, run 11 Dec 2026 at commit ed0ab63 (24,192 rows in `experiments/results/e2_full.jsonl`). The cells were run in parallel on rented CPU containers with the same Python and locked package versions, then written in cell order as the runner writes them; 40 sampled cells rerun locally gave identical rows, and the 5,616 cells shared with `e2.jsonl` match it apart from the commit stamp and timings (and a `holes: false` field the runner now writes).
- Table A: `python scripts/baseline_table.py` at commit 1c71ea5; seed 0.
- Table E and the version 2 counts: `python -m prefixadv.experiments experiments/configs/e2.yaml --run` then `e7.yaml`, run 10 Dec 2026 at commit cd78033 (5,616 rows: the 3,744 version 1 cells again and 1,872 version 2 cells). The version 1 rows reproduce the 9 Dec run exactly: Table B and every sequence in `experiments/handoff/e2_top50.jsonl` are identical.
- Table C and the E3 results: `python -m prefixadv.experiments experiments/configs/e3.yaml --run`, run 10 Dec 2026 at commit 298672d (1,936 rows, about 30 minutes on 15 cores).
- Table B and the E7 counts: `python -m prefixadv.experiments experiments/configs/{e2,e3,e7}.yaml --run`, run 9 Dec 2026. Results are in `experiments/results/`, one row per cell. E2 was interrupted by a reboot and resumed: 463 rows carry commit 1c71ea5 and 3,281 carry 0a36488, which differ only in the resume step of the runner, not in the search or the scoring.
- The two-session check: an exhaustive enumeration over every sequence of length 4–6 (about 20 s); the forced-eviction argument in E2 makes it a confirmation rather than the evidence.
- Lower-bound family, Table D and its figure: `python scripts/lower_bound.py` (about 13 s), which first checks the closed forms against the exact solvers.
- Timings used for the grid choice: local search on this machine (20 logical cores), measured 8–9 Dec.

[randomization] is in the reference list at the end of the report.
