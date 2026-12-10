"""Check Theorem 3 (theory chapter) on the cycle family: the OPT formula against the exact solvers.

For m from 2 to 7, D in {1, 2, 3, 5}, s in {0, 1, 3}, cost models (a, b) in {(1, 0), (0, 1),
(1, 7)} and every n from 1 to 5m (4,860 cases), this checks that:

1. the gap program's OPT equals the formula cost_OPT = P + F S (for n < m the theorem does not
   apply; OPT then misses every request, which the formula also returns);
2. the DP, which does not use the gap program, agrees on every case with n >= m whose universe
   has at most DP_MAX_BLOCKS blocks;
3. FIFO, LFU, cost_aware and hardened miss every block of every request, like LRU;

and counts the cases where OPT with holes (stretch B) is strictly below the formula, which shows
that the theorem needs prefix closure.

    python scripts/check_theorem3.py
"""

from __future__ import annotations

import dataclasses
import sys
import time

from prefixadv.analysis import lower_bound as lb
from prefixadv.model import CostModel
from prefixadv.opt import AUTO_DP_MAX_BLOCKS, opt_cost
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate

COSTS = (CostModel(1, 0), CostModel(0, 1), CostModel(1, 7))
POLICIES = ("lru", "fifo", "lfu", "cost_aware", "hardened")
DP_MAX_BLOCKS = AUTO_DP_MAX_BLOCKS  # the size up to which "auto" picks the DP


def cases() -> list[lb.CycleCase]:
    return [lb.CycleCase(m, D, s, n, cost)
            for m in range(2, 8) for D in (1, 2, 3, 5) for s in (0, 1, 3) for cost in COSTS
            for n in range(1, 5 * m + 1)]  # fmt: skip


def main() -> int:
    t0 = time.perf_counter()
    total = dp_checked = holes_lower = 0
    example = None
    for case in cases():
        inst, seq = lb.build(case)
        formula = lb.opt_cost(case)
        got = opt_cost(seq, inst, method="gap")
        if got != formula:
            raise AssertionError(f"gap OPT {got} != formula {formula} on {case}")
        if case.length >= case.sessions and len(inst.universe) <= DP_MAX_BLOCKS:
            dp = opt_cost(seq, inst, method="dp")
            if dp != formula:
                raise AssertionError(f"DP OPT {dp} != formula {formula} on {case}")
            dp_checked += 1
        every_miss = lb.lru_cost(case)
        for p in POLICIES:
            cost = simulate(make_policy(p), seq, inst).cost
            if cost != every_miss:
                raise AssertionError(f"{p} cost {cost} != {every_miss} on {case}")
        holes = opt_cost(seq, dataclasses.replace(inst, holes=True), method="gap")
        if holes < formula:
            holes_lower += 1
            if example is None and case.cost == CostModel(0, 1):
                example = (case, holes, formula)
        total += 1
    print(f"{total} cases: the gap OPT equals the formula in all of them")
    print(f"the DP agrees on all {dp_checked} cases with n >= m and at most {DP_MAX_BLOCKS} blocks")
    print(f"{', '.join(POLICIES[1:])} miss every block of every request, like LRU, in all {total}")
    print(f"OPT with holes is strictly below the formula in {holes_lower} of {total} cases")
    if example:
        case, holes, formula = example
        print(f"  first with c(d) = d: m = {case.sessions}, D = {case.depth}, s = {case.shared}, "
              f"n = {case.length}: {holes} against {formula}")  # fmt: skip
    print(f"{time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
