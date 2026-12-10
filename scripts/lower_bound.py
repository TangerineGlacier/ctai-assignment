"""The cycle lower-bound family for LRU: check its formulas, score every policy, draw the figure.

1. Verification: on a grid of m, D, s, lengths and both cost models, the closed-form costs in
   analysis/lower_bound.py must equal the simulator (LRU) and the exact OPT solvers.
2. Table: every policy on the family at n = 16 m, for growing m. Randomised policies are
   scored on fresh seeds. OPT comes from the formula, checked in step 1.
3. Figure: experiments/figures/lower_bound_cycle.pdf, ratio against m - 1 = (K - s) / D.

    python scripts/lower_bound.py [--seeds 300]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv.adversary.objective import FRESH_SEED_START
from prefixadv.analysis import lower_bound as lb
from prefixadv.model import CostModel
from prefixadv.opt import opt_cost
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate

POLICIES = ("lru", "fifo", "lfu", "cost_aware", "random_leaf", "random")
FIGURE = Path("experiments/figures/lower_bound_cycle.pdf")


def verify() -> int:
    """Check the formulas against the simulator and exact OPT; return the number of cases."""
    count = 0
    for m in (2, 3, 4, 5, 6):
        for D in (1, 2, 4):
            for s in (0, 2):
                for n in (m, 4 * m, 8 * m):
                    for cost in (CostModel(), CostModel(1, 1)):
                        case = lb.CycleCase(m, D, s, n, cost)
                        inst, seq = lb.build(case)
                        got_lru = simulate(make_policy("lru"), seq, inst).cost
                        got_opt = opt_cost(seq, inst, method="auto")
                        if (got_lru, got_opt) != (lb.lru_cost(case), lb.opt_cost(case)):
                            raise AssertionError(f"formula disagrees on {case}: "
                                                 f"LRU {got_lru}, OPT {got_opt}")  # fmt: skip
                        count += 1
    return count


def policy_ratios(m: int, seeds: int) -> dict[str, tuple[float, float]]:
    """{policy: (ratio, 95% half-width)} on the family with D = 2, s = 0, n = 16 m."""
    case = lb.CycleCase(m, 2, 0, 16 * m)
    inst, seq = lb.build(case)
    opt = lb.opt_cost(case)
    out = {}
    for p in POLICIES:
        if make_policy(p).randomized:
            costs = [simulate(make_policy(p), seq, inst, seed=s).cost
                     for s in range(FRESH_SEED_START, FRESH_SEED_START + seeds)]  # fmt: skip
            half = 1.96 * statistics.stdev(costs) / seeds**0.5 / opt
            out[p] = (statistics.fmean(costs) / opt, half)
        else:
            out[p] = (float(Fraction(simulate(make_policy(p), seq, inst).cost, opt)), 0.0)
    # The figure draws one line for every deterministic policy, so they must agree.
    deterministic = {p: out[p][0] for p in POLICIES if not make_policy(p).randomized}
    if len(set(deterministic.values())) != 1:
        raise AssertionError(f"deterministic policies differ at m = {m}: {deterministic}")
    return out


def figure(rows: dict[int, dict[str, tuple[float, float]]]) -> Figure:
    fig = Figure(figsize=(5, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    xs = [m - 1 for m in rows]
    ax.plot(xs, xs, "k--", linewidth=1, label="limit m − 1")
    ax.plot(xs, [rows[m]["lru"][0] for m in rows], "o-", label="LRU = FIFO = LFU = cost_aware")
    for p in ("random_leaf", "random"):
        ax.errorbar(xs, [rows[m][p][0] for m in rows], yerr=[rows[m][p][1] for m in rows],
                    marker="s", capsize=2, label=p)  # fmt: skip
    ax.set_title("Cycle family: ratio against m − 1 = (K − s) / D")
    ax.set_xlabel("m − 1 (sessions minus one)")
    ax.set_ylabel("policy cost / OPT")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small")
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=300, help="fresh seeds per randomised policy")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    print(f"verified the closed forms against the simulator and exact OPT on {verify()} cases")
    rows = {m: policy_ratios(m, args.seeds) for m in (3, 4, 5, 6, 8)}
    print(f"\nratio at n = 16m, D = 2, s = 0 (randomised: mean over {args.seeds} fresh seeds)")
    print(f"{'m':>3} {'m-1':>4}  " + "  ".join(f"{p:>11}" for p in POLICIES))
    for m, r in rows.items():
        print(f"{m:>3} {m - 1:>4}  " + "  ".join(f"{r[p][0]:>11.3f}" for p in POLICIES))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure(rows).savefig(FIGURE, bbox_inches="tight")
    print(f"\n{FIGURE}\n{time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
