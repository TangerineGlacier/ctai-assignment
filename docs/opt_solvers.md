# OPT solvers: what exists, how fast, and which to use

The exact offline optimum (plan §5) for version 1 (immediate reuse), with and without holes
(stretch B). Every solver lives in `src/prefixadv/opt/` and is reached through
`opt_cost(seq, instance, method=...)`. Measured 8 Dec 2026 on an Apple Silicon Mac (15 cores).

## Which to use

| method | what it is | use it for |
|---|---|---|
| `auto` | `dp` on universes of at most 24 blocks, `gap` above; always `gap` with holes (an LP there) | the default anywhere outside a tight loop; the CLI's default |
| `dp` | state-space DP over cache contents (`dp.py`, with an incremental `step()`) | search loops on small instances: 11,000 solves/s at 3×4 |
| `gap` | integer program, one 0/1 variable per gap between two uses of a block (`gap.py`) | the exact solver for anything past about 24 blocks |
| `opt_bounds()` | LP relaxation of the gap program plus a greedy rounding: `lower <= OPT <= upper` | real trace slices and anything too big to solve exactly; exact when the bounds meet |
| `ilp` | integer program, one variable per block per start (`ilp.py`) | cross-checking only: `gap` is faster everywhere measured |
| `sat` | SAT decision version plus binary search (`sat.py`) | cross-checking only |
| `brute` | exhaustive search (`brute.py`) | tests only |

All exact methods support `instance.holes`, and every one is checked against the DP (and the
DP against brute force) on random cases in `tests/test_opt.py`. Version 2 (delayed reuse) is
supported by `dp`, `gap` and `brute`, cross-checked in `tests/test_delayed.py`.

## Decisions

1. **`gap` is the default exact solver, through `auto`.** The `opt_cost` signature in plan §3.2
   still defaults to `method="dp"`: the plan lists it as stable, and at the §6.4 size (3×4,
   20 requests) `gap` manages only about 440 solves/s against the DP's 11,000 and the plan's
   target of 1,000. HiGHS costs about 2 ms per call however small the problem. Switching that
   default to `"auto"` is a one-word change if the team agrees.
2. **Holes OPT is a plain LP.** With holes the gap program's capacity rows form an interval matrix
   (each variable covers a run of consecutive starts), which is totally unimodular, so the LP
   optimum is already integral. `gap.opt_cost` solves the LP and falls back to the integer
   program only if the value is ever fractional (it never has been).
3. **Trace scale uses `opt_bounds`.** On six of the seven real-slice settings below the bounds met, which proves OPT; on the seventh they were 0.005% apart.
4. **CP-SAT stays out of the dependencies.** OR-Tools CP-SAT on the same gap program is 2–4×
   faster than `gap` on the largest leaf-only cases, but it is a new dependency, uses every core
   and is slower on holes. It is available in the benchmark through `uv run --with ortools`; add it
   to the package only if exact OPT on very large instances turns out to matter.

## The gap program

Number the starts 1..n. A block b is requested at starts r_1 < r_2 < ... and pinned for a run
of starts after each. Over the gap from r_i to r_{i+1} − 1, b is resident while pinned; after
that the only choice that matters is whether it stays until r_{i+1}. One 0/1 variable per gap
says "keep it" (a hit at r_{i+1}) or "drop it as soon as it is unpinned" (a miss there).

Nothing else matters because a block can only enter on a request: evicting it anywhere inside the
gap costs the same miss as evicting it at once, and evicting earlier only frees space. Prefix
closure survives because a child is only requested and pinned together with its parent, so the
constraint is "keep the child over a gap only if the parent is kept over every overlapping gap".
The full argument is in the docstring of `gap.py`.

The variable count drops from blocks × starts (the per-step `ilp`) to about the number of block
accesses: on a 2,000-request Bailian slice, 281 million against 59,000.

## Speed on random sequences

`benchmarks/bench_fast_opt.py`: random requests with durations {1, 2, 4}, K in the middle of
the plan's range, 2 sequences per cell, 60 s cap per solve. Every exact solver agreed wherever
more than one finished, and the bounds always bracketed them.

| sessions × depth × requests | ilp | gap | cpsat | LP bounds |
|---|---|---|---|---|
| 6×8×80 | 0.15 s | 0.015 s | 0.012 s | 0.002 s (within 0.9%) |
| 16×16×320 | 31 s | 0.9 s | 0.27 s | 0.03 s (within 0.2%) |
| 32×16×320 | 42 s | 0.9 s | 0.24 s | 0.04 s (exact) |
| 64×16×1,280 | over 60 s | 9 s | 3.7 s | 0.4 s (within 0.15%) |
| 128×16×2,560 | not run | 38 s | 10 s | 1.7 s (within 0.1%) |

With holes, after decision 2: 64×16×1,280 takes 0.26 s and 128×16×2,560 takes 1.1 s with `gap`
(they were 1.9 s and 14 s with the integer program; `ilp` takes 21 s and over 60 s).

Without holes the LP bounds met (proving OPT) in about 90% of small random cases and in half
the 320-request sequences, but in none of the 1,280- and 2,560-request ones; they were never
more than 0.91% apart. The DP is the fastest exact solver
up to about 20 blocks and unusable past about 48:

| universe (20 requests) | dp | gap |
|---|---|---|
| 3×4 (12 blocks) | 11,140 solves/s | 440 solves/s |
| 4×4 (16 blocks) | 2,420 solves/s | 491 solves/s |
| 5×4 (20 blocks) | 508 solves/s | 609 solves/s |
| 6×6 (36 blocks) | 13 solves/s | 1,283 solves/s |

Random sequences are a soft load: adversarial ones keep more choices open and will be slower.

## OPT on real traces

Trace mode of the same benchmark (first N requests, cache at a multiple of their peak pinned
blocks, uniform cost):

| slice | gap variables | exact OPT (fastest) | LP bounds | LRU / OPT |
|---|---|---|---|---|
| Mooncake toolagent, 2,000 requests, 1× | 6,251 | cpsat 1.4 s, gap 2.2 s | 0.8 s, proven | 1.080 |
| Mooncake toolagent, 8,000 requests, 1× | 34,015 | cpsat 25 s; gap over 60 s | 12 s, within 0.005% | 1.102 |
| Mooncake toolagent, 8,000 requests, 4× | 34,015 | cpsat 1.5 s | 2.3 s, proven | 1.237 |
| Mooncake conversation, 8,000 requests, 1× / 4× | 60,657 | over 60 s for both | 19 s / 6 s, proven | 1.109 / 1.286 |
| Bailian traceA, 2,000 requests, 1× / 4× | 58,637 | cpsat 18 s; gap over 60 s | 19 s / 2 s, proven | 1.146 / 1.112 |

LRU pays 8–29% more than OPT on these slices. Real traffic is mild; large ratios have to come
from adversarial sequences.

## Reproduce

```bash
uv run python benchmarks/bench_opt.py --solvers dp,ilp,sat          # the original scaling grid
uv run --with ortools python benchmarks/bench_fast_opt.py           # solver comparison grid
uv run --with ortools python benchmarks/bench_fast_opt.py --holes --solvers ilp,gap,cpsat,bounds
uv run --with ortools python benchmarks/bench_fast_opt.py --solvers gap,cpsat,bounds \
    --trace data/mooncake/toolagent_trace.jsonl --requests 500,2000,8000 --multiples 1,4
```

Drop `cpsat` from `--solvers` to run without OR-Tools. Pass `--out FILE.jsonl` to keep the
rows; results go under `experiments/results/`, which is never committed (plan §11).

## Open

- Version 2 (delayed reuse) is supported by `dp`, `gap`, `brute`, `opt_bounds()` and `auto`
  (rules in `docs/delayed_reuse.md`); `ilp` and `sat` raise `NotImplementedError` for it.
  Speed (`bench_fast_opt.py --reuse delayed`): the gap ILP is as fast as for version 1
  (16×16×320: 0.6 s, 64×16×1,280: 9 s) and the LP bounds stay within 0.5%; the DP is about 4×
  slower than for version 1 (6×8×80: 11.5 s), which `auto` already avoids by using gap there.
- Whether leaf-only OPT is NP-hard is open. The fractional LP optima without holes (in about
  10–20% of small cases) show that the prefix rule is what breaks the interval structure.
