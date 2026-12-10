# Anatomy, realism and a hardened policy (E4 to E6)

This chapter asks three questions about the bad sequences that E2 found. What do they have in
common (E4)? Do those patterns occur in real traces, and what can one extra user do to the others
(E5)? Can a small change to the policy remove the worst cases at no average cost (E6)?

In short:

- Repeating a bad sequence does not make its ratio fade (in 284 of the 300 worst sequences the
  long-run ratio is at least the original), so it is not a warm-up effect.
- The two patterns we took from E4 were rarely or never detected in the trace slices, but the
  detectors have little or no power on much of the data. This is not evidence that real traffic is
  safe. Where P2 did match, on freeinference, LFU misses 1.3 to 1.5 times as often as LRU inside
  the matches and the same amount elsewhere.
- On the freeinference slice one extra user can raise the others' cost many times over if it can
  hold most of the cache pinned, and up to nearly three times by flooding the cache. On the four
  Bailian slices the increase is at most 33% from flooding and 72% from pinning, since they have
  far less reuse to destroy.
- The hardened policy removes LFU's stale-count failure on the sequences we tried. It is not better
  than LRU in the worst case. On the trace cells it is higher than LFU on average but lower in 6 of
  30. On the E2 grid its worst ratio found is 2.44, against 8.73 for LFU and 2.27 for LRU, and it
  stays with LRU under delayed reuse (3.88 against 3.63; LFU 6.00). Against an attacker it behaves
  like LRU: it does not keep LFU's resistance to flooding.

## E4: what the bad sequences have in common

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

**Is it warm-up?** Two repetitions test this. The *marginal ratio* is the cost the policy adds per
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

## E5: what can an attacker do?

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

**Answer to the question: only partly.** The change removes LFU's growth with length on the stale
path above, and for whole paths with m = 3 and 4 its ratio is bounded; elsewhere we only have
search results, in which the E2 grid's worst falls from 8.73 to 2.44. On these 30 cells it costs nothing on average: its mean saving is above both LFU's
and LRU's. It is not free cell by cell, since LFU does better in 6, by up to 3.17 points. Against
LRU it is practically tied on these traces and has a worse exact worst case on the small instances
above. Nothing here is a strong reason to prefer it to LRU.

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

## Deviations from the plan, and what is pending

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

## Sources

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
