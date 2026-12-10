# Stretch B: unrestricted eviction (holes)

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

## Experiment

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

## Findings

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

## Sources for the numbers

`experiments/results/holes.jsonl` (8,736 rows, commit 6ac5d66; config
`experiments/configs/holes.yaml`), figures `experiments/figures/holes_ratio.pdf` and
`holes_length.pdf`. The cells were run in parallel on rented CPU containers with the same Python
3.13.14 and locked package versions. Cells are deterministic given their seeds: 48 sampled cells
rerun locally (40 with holes, 8 without, every policy) gave identical rows. The E2 reproduction is
the check above. Tests: `tests/test_stretch_b.py`.
