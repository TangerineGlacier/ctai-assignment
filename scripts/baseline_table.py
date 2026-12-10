"""Reproduce the plan's section 6.4 baseline table.

Instance: three sessions of depth 4, K = 6, uniform cost, LRU, every duration 1. For each
length it reports the mean and the worst of random sequences, and the best ratio local search
finds with 3 restarts. The plan's table, from a scratch version, is printed alongside; exact
values depend on the seed.

Local search here spends 3 x 1,200 objective evaluations. The plan counts 1,200 steps per
restart; a step that revisits a sequence or breaks the capacity costs no evaluation here, so
this budget is at least as large.

    python scripts/baseline_table.py [--seed 0] [--samples 200] [--budget 3600] [--lengths 10 20 40]
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from typing import Any

from prefixadv.adversary.base import alphabet, build, random_legal
from prefixadv.adversary.local_search import LocalSearch
from prefixadv.adversary.objective import Objective
from prefixadv.model import CostModel, Instance, Universe

INSTANCE = Instance(Universe.chains(3, 4), 6, CostModel())
LENGTHS = (10, 20, 40)
PLAN = {  # length: (random mean of 200, random worst of 200, local search 3 x 1,200)
    10: (1.09, 1.36, 1.60),
    20: (1.17, 1.44, 1.65),
    40: (1.21, 1.41, 1.72),
}


def table(
    lengths: tuple[int, ...] = LENGTHS, samples: int = 200, budget: int = 3600, seed: int = 0
) -> list[dict[str, Any]]:
    uni = INSTANCE.universe
    moves = alphabet(uni, [1])
    rows = []
    for n in lengths:
        # Every draw counts, repeats included, as in the plan's mean of 200. The draws match
        # random_search's at the same seed, which skips repeats instead.
        rng, objective = random.Random(seed), Objective("lru", INSTANCE)
        rand = []
        for _ in range(samples):
            picked = random_legal(rng, uni, moves, n, INSTANCE.capacity)
            assert picked is not None  # every duration is 1, so every move is legal
            rand.append(float(objective(build(uni, picked)).ratio))
        local = LocalSearch(restarts=3).search("lru", INSTANCE, n, [1], budget, seed)
        rows.append({
            "length": n,
            "random_mean": statistics.mean(rand),
            "random_worst": max(rand),
            "local_search": float(local[0].result.ratio),
            "samples": len(rand),
        })  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=200, help="random sequences per length")
    ap.add_argument("--budget", type=int, default=3600, help="local search evaluations")
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    rows = table(tuple(args.lengths), args.samples, args.budget, args.seed)
    print("Plan section 6.4 baseline: chains 3x4, K=6, uniform cost, LRU, durations {1}")
    print(f"seed {args.seed}, {args.samples} random sequences, local search 3 restarts, "
          f"{args.budget} evaluations\n")  # fmt: skip
    print(f"{'length':>6}  {'random mean':>17}  {'random worst':>17}  {'local search':>17}")
    for r in rows:
        pm, pw, pl = PLAN.get(r["length"], (float("nan"),) * 3)
        print(
            f"{r['length']:>6}  {r['random_mean']:>6.2f} (plan {pm:.2f})  "
            f"{r['random_worst']:>6.2f} (plan {pw:.2f})  {r['local_search']:>6.2f} (plan {pl:.2f})"
        )
    print(f"\n{time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
