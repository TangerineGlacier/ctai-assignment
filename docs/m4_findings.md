# Anatomy, realism and a hardened policy (E4 to E6)

This chapter asks three questions about the bad sequences that E2 found. What do they have in
common (E4)? Do those patterns occur in real traces, and what can one extra user do to the others
(E5)? Can a small change to the policy remove the worst cases at no average cost (E6)?

In short:

- Repeating a bad sequence does not make its ratio fade, so it is not a warm-up effect.
- The two patterns we took from E4 were rarely or never detected in the trace slices, but the
  detectors have little or no power on much of the data. This is not evidence that real traffic is
  safe.
- On the freeinference slice one extra user can raise the others' cost many times over if it can
  hold most of the cache pinned, and up to nearly three times by flooding the cache. On the one
  Bailian slice we tried (traceA), the increase is at most 14%.
- The hardened policy removes LFU's stale-count failure on the sequences we tried. It is not better
  than LRU in the worst case. On the trace cells it is higher than LFU on average but lower in 6 of
  30. On the E2 grid its worst ratio found is 2.44, against 8.73 for LFU and 2.27 for LRU.

## E4: what the bad sequences have in common

**Input.** `experiments/handoff/e2_top50.jsonl` holds 50 E2 sequences in total: the 10 worst for
each of LRU, FIFO, LFU and cost_aware, and the 5 worst for each of random and random_leaf. This
departs from the plan, which asks for the top 50 per policy. All 50 have length 40 and immediate
reuse, so nothing here speaks about delayed reuse.

**Method.** Each feature of a found sequence is ranked among 40 random legal sequences of the same
instance (15 for the features that replay the policy next to an optimal schedule). A percentile of
1 means above all of them, 0 below all of them. The table gives the median percentile in each
group, and in brackets the number of sequences at 0.95 or higher.

| feature | LRU, FIFO, cost_aware (30) | LFU (10) | random, random_leaf (10) |
|---|---|---|---|
| evictions Belady would not make | 1.00 (30) | 1.00 (10) | 1.00 (9) |
| evicted blocks reused soon | 1.00 (30) | 1.00 (10) | 1.00 (8) |
| reuse at stack distance in (K, 1.5K] | 1.00 (29) | 0.00 (0) | 0.63 (0) |
| switches to the stalest session | 0.98 (22) | 0.00 (0) | 0.34 (0) |
| idle cache share, policy minus OPT | 0.73 (4) | 1.00 (10) | 0.97 (5) |
| periodicity (best-lag match) | 0.68 (4) | 1.00 (8) | 0.46 (0) |
| distinct blocks over K | 0.01 (0) | 0.04 (0) | 0.22 (0) |

- **LRU, FIFO and cost_aware** sequences have much more reuse just past the cache size than random
  ones, and return to the session left alone longest more often (median 0.56 of counted switches,
  against 0.35 for the random sequences of the same instances). The reuse feature is close to circular for LRU, because without
  overlap a reuse beyond K is by definition an LRU miss.
- **LFU** is hurt differently. Its sequences have almost no reuse in that band and rarely switch to
  the stalest session. LFU's cache holds many idle blocks (median share 0.30 of K, against 0.005
  for OPT), and its sequences are more periodic than random ones.
- **The randomised policies** show neither signature clearly.
- Every group's sequences touch few distinct blocks compared with random ones. A bad sequence does
  not need a large working set.

The two eviction features are high partly because the sequences were selected for a high ratio.

**Is it warm-up?** Two repetitions test this. The *marginal ratio* is the cost the policy adds per
extra copy divided by the cost OPT adds, measured over the second half of the copies. If the
original ratio came from the cold start, the marginal ratio would fall to 1.

*Whole sequence repeated* (8 copies):

| policy | sequences | median original ratio | median marginal ratio | range | at least the original | median marginal ratio of random sequences |
|---|---|---|---|---|---|---|
| LFU | 10 | 7.14 | 11.07 | 6.00 to 13.14 | 9 of 10 | 1.18 |
| LRU | 10 | 2.20 | 2.70 | 2.57 to 2.94 | 10 of 10 | 1.50 |
| FIFO | 10 | 2.13 | 2.42 | 2.10 to 2.64 | 9 of 10 | 1.45 |
| cost_aware | 10 | 2.18 | 2.79 | 2.50 to 3.14 | 10 of 10 | 1.48 |
| random | 5 | 1.85 | 2.22 | 1.97 to 2.51 | 5 of 5 | 1.47 |
| random_leaf | 5 | 2.00 | 2.30 | 2.12 to 2.67 | 5 of 5 | 1.48 |

No marginal ratio is near 1; the lowest is 1.97. In all 50 cases it is above that of every one of
the five random sequences repeated for the same policy and instance. The answer is that the ratios
are not warm-up: in 48 of 50 cases the long-run ratio is at least the original one.

*Best segment repeated* (24 copies; the sequence up to the segment is kept):

| policy | median marginal ratio | range | note |
|---|---|---|---|
| LFU | unbounded | | all 10; the segment has 2 requests, and OPT pays nothing more over the last 12 copies while LFU keeps paying |
| LRU | 3.00 | 3.00 to 3.83 | |
| FIFO | 3.00 | 3.00 to 3.14 | |
| cost_aware | 3.00 | 3.00 to 3.75 | |
| random | 2.22 | 1.97 to 3.03 | |
| random_leaf | 2.47 | 2.14 to 2.71 | |

The segment is the best found by a heuristic screen over one sequence, so these are lower bounds
on what repetition can sustain. "Unbounded" describes the copies measured, not a proof.

## E5: do the patterns occur in real traces?

**What is counted.** Requests are taken in start order from the first 4000 requests of traceA and
traceB, 3000 of thinking and coder, and 2000 of freeinference and chutes. K is 0.5, 1, 2, 4 and 8
times the slice's peak pinned count. The cache is not simulated.

- **P1** (from the LRU, FIFO and cost_aware sequences): a window of 40 or 200 requests in which at
  least 30% of repeat block accesses have LRU stack distance in (K, 1.5K], *and* at least half of
  the session switches go to the stalest session (with at least 5 switches to judge).
- **P2** (a proxy for the LFU sequences): a run of 8 or 20 requests from exactly two sessions whose
  blocks fit in K, while blocks used at least 4 (or 16) times earlier, and not in the run, would
  not fit beside them.

**Positive controls.** On E4's own sequences, P1 (window 40) fires on 5 of 10 LRU, 5 of 10 FIFO and
7 of 10 cost_aware sequences. P2 (count 4) fires on 8 of 10 LFU sequences at window 8 and 5 of 10
at window 20. So both can fire, but they miss part of what they were built from.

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
- LFU was not simulated on the matched runs, so we do not know that it loses on them.

The smallest K, 0.5x, is below the peak pinned count, so some requests cannot be fully cached there.
We conclude only that bursts of two sessions that fit in the cache, next to much previously popular
data, occur in freeinference and chutes. Neither result shows that real traffic, or the E1 trace
costs, are safe from these failures.

## E5: what can an attacker do?

**Two attacks.** *Eviction pressure*: one extra user sends requests of new blocks, never reused,
spread evenly over the slice; each request has the trace's median or longest length. *Pin pressure*: the user holds new blocks pinned for the whole slice.
The damage is the increase in the other requests' cost (blocks recomputed) over the same run
without the attacker, so 1.0 means their cost doubled.

**Coverage.** Two traces: the first 500 requests of freeinference (9 users) and the first 2000 of
traceA, the latter under two duration models (30 and 10 ticks per output token). Policies LRU and
LFU, K at 1 and 2 times peak pinned. The grid stops at 32K attacker blocks and 90% of K pinned.
The attacker was not run on chutes or the other Bailian traces, nor on FIFO or cost_aware.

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

## E6: the hardened policy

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
is slightly above LRU in both worst case and median. The LFU rows reproduce all ten LFU sequences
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

**Answer to the question: only partly.** The change removes LFU's growth with length on the stale
path above, and for whole paths with m = 3 and 4 its ratio is bounded; elsewhere we only have
search results, in which the E2 grid's worst falls from 8.73 to 2.44. On these 30 cells it costs nothing on average: its mean saving is above both LFU's
and LRU's. It is not free cell by cell, since LFU does better in 6, by up to 3.17 points. Against
LRU it is practically tied on these traces and has a worse exact worst case on the small instances
above. Nothing here is a strong reason to prefer it to LRU.

The design and the cap were chosen with the help of a search that misses the worst sequences, so we
do not claim it is the best variant. E6 has no results under delayed reuse.

## Deviations from the plan, and what is pending

Deviations:

- E4 uses the 50-sequence handoff file, not the top 50 per policy.
- E5 counts patterns under one duration model for Bailian (30 ticks per token); the plan asks for
  two. freeinference is split by session, not by user id.
- E5's attacker covers two traces and two policies at two capacities.
- E6 searches with one seed. Its grid leaves out the two-session universes (every policy has
  ratio 1 there) and takes LRU from the E2 run instead of repeating it.

Pending:

- A pattern test whose windows grow with K, so that P1 has power at trace scale, and a null order
  for P2 that keeps sessions bursty. Simulating LFU on the P2 matches to see whether it loses.
- E4's annotated example sequences, which the plan lists as an output.
- The attacker on more traces and policies.
- Hardened under delayed reuse.

## Sources

- Results: `experiments/results/e4.jsonl` (150 rows), `e5.jsonl` (240 rows), `e5_attacker.jsonl`
  (420 rows), `e6.jsonl` (144 rows), `e6_grid.jsonl` (864 rows). The `e6.jsonl` rows are stamped `2c42023+dirty`, that is, they were
  written from a tree with uncommitted changes. `e5_attacker.jsonl` is the concatenation of three
  runs, one per slice, kept in `experiments/results/parts/`.
- Code: `analysis/patterns.py`, `adversary/amplify.py`, `analysis/trace_match.py`,
  `analysis/attacker.py`, `policies/hardened.py`, `analysis/hardened_eval.py` under
  `src/prefixadv/`.
- Run each of `experiments/configs/{e4,e5,e5_attacker,e6,e6_grid}.yaml` with
  `python -m prefixadv.experiments <config> --run`; without `--run` only the figures are redrawn.
- The positive controls, the round-robin check and the LFU sequence under "What it fixes" were
  computed with the code above, outside the experiment runners; they have no result file.
- Figures in `experiments/figures/`: `e4_features.pdf`, `e4_amplification.pdf`, `e5_patterns.pdf`,
  `e5_attacker_requests.pdf`, `e5_attacker_pinned.pdf`, `e6_worst.pdf`, `e6_trace.pdf`, `e6_grid_length.pdf`, `e6_grid_capacity.pdf`.
  `e5_patterns.pdf` shows one setting only: K = 0.5x, P1 window 40, P2 window 20 and count 4.
