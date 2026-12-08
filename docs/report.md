# Report: theory and the model/OPT sections (working document)

What is left to write for the report on the model, OPT, version 2 and the theory (plan M5 and
M6), with the material each part draws on. Owner: Vyoman. Started 8 Dec 2026.

Other report drafts live in `docs/report/` (E1 and limitations: `docs/report/e1_and_limitations.md`).

| part | status | waits on |
|---|---|---|
| 1.1 On-demand eviction is optimal | sketch below; tests confirm it | nothing |
| 1.2 Session-level eviction is NP-hard | reduction sketched below; reference to verify | nothing |
| 1.3 Block-level eviction, holes: polynomial | proof below | nothing |
| 1.3 Block-level eviction, leaf-only: open | evidence collected below | nothing |
| 1.4 Lower-bound family for LRU | baseline below; prefix-specific family not started | Tejas's adversary search |
| 2 Report sections | sources mapped below | 1.1–1.4 |

## 1. Theory (plan M5)

### 1.1 On-demand eviction is optimal

**Claim.** Some optimal schedule evicts only at a start, only when space is needed, and only as
many blocks as needed (rule 8). So restricting OPT to such schedules loses nothing.

**Exchange argument (sketch, to write up).** Take an optimal schedule that evicts a block b
earlier than needed. Postpone that eviction to the next start at which space is short. In between,
the resident set only grows, so no request misses more than before, and the capacity holds
because nothing new needed that slot. At the next start where space is needed, evict b then.

**Point to settle in the write-up:** by then b may no longer be a leaf (a request may have
admitted a child below it). Then evict a block from b's subtree instead: the deepest postponed
block is always a leaf, and the number of blocks removed is unchanged. If a request uses b before
that point, b is now a hit where the original schedule paid for it, so drop the postponed eviction:
the schedule only gets cheaper.

**Covers:** version 1, holes (simpler: any unpinned block may go), and version 2 (pending blocks
are pinned, rule 13 in `docs/delayed_reuse.md`, so the argument is unchanged).

**Evidence already in the tests:** brute force that may evict any extra blocks at every start
(`brute_opt(lazy=False)`) always equals the lazy optimum:
`test_on_demand_eviction_loses_nothing`, `test_holes_on_demand_eviction_loses_nothing`
(`tests/test_opt.py`) and `test_dp_equals_brute_force` (`tests/test_delayed.py`). The gap ILP
allows eviction at any start and matches the lazy DP on every case tested (`docs/opt_solvers.md`).

### 1.2 Session-level eviction is NP-hard

**Claim.** If the unit of eviction is a whole session (a prompt of arbitrary size), offline OPT is
NP-hard.

**Reduction (sketch).** From offline caching with arbitrary page sizes. Map each page p of size
s_p to a session: a chain of s_p blocks. A request for p is a request for the whole chain, served
one at a time. Under uniform per-block cost, missing a session costs its size, which is the "bit
model" of general caching (cost proportional to size). A cache of K blocks holding whole sessions
is then exactly a cache of capacity K holding pages of sizes s_p.

**To verify before citing:** that offline general caching is NP-hard in the bit model (and in the
fault model, where every miss costs 1). Candidate reference: M. Chrobak, G. J. Woeginger,
K. Makino, H. Xu, "Caching is hard, even in the fault model", Algorithmica (2012). Not yet in
`docs/references_check.md`.

**Real example:** llama.cpp's server caches whole prompts and drops the oldest whole entry when
over its memory limit (`docs/real_systems.md`, "llama.cpp: whole-prompt caching").

### 1.3 Block-level eviction

**With holes: polynomial (proof).** In the gap program (`src/prefixadv/opt/gap.py`), each 0/1
variable says whether a block stays resident over one gap between two of its uses, and that gap
is a run of consecutive starts. With holes the only constraints are capacity rows, one per start,
plus 0 ≤ y ≤ 1. Each variable appears in a consecutive run of capacity rows, so the constraint
matrix has the consecutive-ones property in its columns: it is an interval matrix, which is
totally unimodular. With integer right-hand sides, every vertex of the LP is integral, so the LP
optimum is OPT. Solving an LP is polynomial, so holes OPT is polynomial.

- To verify before citing: interval matrices are totally unimodular, and TU with integer bounds
  gives integral vertices (Hoffman–Kruskal; standard in Schrijver, *Theory of Linear and Integer
  Programming*).
- Evidence: the LP alone gave the exact optimum in 600/600 random cases, and `gap.opt_cost`
  solves holes OPT as a plain LP (128 sessions × depth 16 × 2,560 requests in 1.1 s).
- This covers immediate reuse only. Version 2 adds hit variables bounded by several gap
  variables, which breaks the interval structure.

**Leaf-only: open.** Neither a reduction nor a polynomial algorithm. Evidence for the write-up:

- The prefix rows (child kept only if its parent is) break the interval structure. The LP
  relaxation is fractional in 13–19% of small random cases, below OPT by up to 12%
  (`docs/opt_solvers.md`).
- Exact solvers: the DP is exponential in practice (frontier 3,665 states and 18 s at 6 × 8 with
  80 requests). The gap ILP reaches about 60,000 variables (real trace slices of a few thousand
  requests) within a minute, and times out beyond.
- The LP bounds still met (proving OPT) on every real trace slice tried, and were never more than
  0.91% apart on random cases: hard instances, if they exist, are not common.

### 1.4 Lower-bound family for LRU's ratio

**Baseline (classical).** With one-block sessions (chains of depth 1) the model is classical
paging, where LRU's competitive ratio is K: cycling through K + 1 sessions makes LRU miss every
time, while OPT misses about once per K requests. To verify before citing: Sleator and Tarjan,
"Amortized efficiency of list update and paging rules", CACM 1985.

**What is new and still to do:** a family that uses the prefix tree (depth, shared prefixes,
overlap or the depth-dependent cost) to push the ratio past the paging bound, or to show where
prefix structure changes it. Plan: take the amplified sequences from the adversary search
(`amplify.py`, plan M4), parametrise them by K or by the number of sessions, prove the ratio as a
function of that parameter, and check it numerically with the gap ILP or `opt_bounds()` at sizes
the search cannot reach.

**Waits on:** Tejas's adversary search (exhaustive, beam and MCTS) and its amplification step.

## 2. Report sections

| section | content | sources |
|---|---|---|
| Model | rules 1–9; how the model maps to SGLang (leaf-only) and vLLM (holes); where it differs (admission under pressure, decode growth, end times as inputs) | plan §2, `docs/real_systems.md` |
| OPT | the solvers and when each is used; the gap program and why it is exact; holes as an LP; scaling numbers; LRU/OPT on real trace slices (1.003–1.29) | `docs/opt_solvers.md` |
| Version 2 | why it exists (SGLang publishes blocks after prefill); rules 5′ and 10–14; what it costs on real traces (up to 0.07 of saving, thinking trace most) | `docs/delayed_reuse.md`, `docs/e1_findings.md` ("Version 2: delayed reuse") |
| Theory | 1.1–1.4 above | this file |
| E1 and limitations | drafted by Nishumbh | `docs/report/e1_and_limitations.md`, `docs/e1_findings.md` |

Numbers to carry into the report, all from 8 Dec 2026:

- **Gap ILP:** 10–50× faster than the per-step ILP. 64 × 16 × 1,280 requests in 9 s, where the
  per-step ILP times out at 60 s.
- **LRU / OPT on real slices:** 1.003–1.146 at 1× peak pinned (1.08–1.15 on slices of 2,000
  requests or more), up to 1.286 at 4×.
- **Policies on real traces:** never more than 0.074 apart in compute saving; LFU is the outlier.
- **Delayed reuse:** costs up to 0.07 of saving; the loss doesn't shrink with cache size, and
  the policy ranking is unchanged.

## References to verify

- Chrobak, Woeginger, Makino, Xu: offline general caching is NP-hard (bit and fault models).
- Hoffman and Kruskal, or Schrijver: interval matrices are totally unimodular.
- Sleator and Tarjan 1985: LRU is K-competitive for paging, and no deterministic online
  algorithm does better.
- Belady 1966 and Mattson et al. 1970 are already checked in `docs/references_check.md`.
