"""Exact offline optimum solvers (plan §5). Owned by Vyoman."""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.model import Instance, TimedRequest

METHODS = ("auto", "dp", "ilp", "gap", "sat", "brute")
AUTO_DP_MAX_BLOCKS = 24  # above this the DP's frontier blows up and the gap ILP is faster


def pick_method(instance: Instance) -> str:
    """What "auto" runs: the DP on small universes (about 10,000 solves/s at 3x4, where the
    gap ILP's fixed HiGHS overhead caps it near 500/s), the gap ILP above
    AUTO_DP_MAX_BLOCKS blocks (benchmarks/bench_fast_opt.py). With holes always the gap
    method: it is then a linear program whose optimum is integral (theory §3.1), about 0.4 ms
    per solve, while the DP's state becomes any set of at most K blocks (plan §5.7)."""
    if instance.holes:
        return "gap"
    return "dp" if len(instance.universe) <= AUTO_DP_MAX_BLOCKS else "gap"


def _check(seq: Sequence[TimedRequest], instance: Instance) -> None:
    if instance.reuse == "delayed" and instance.holes:
        raise ValueError("delayed reuse is defined for prefix-closed caches only (rule 14)")
    if not seq:
        raise ValueError("cannot solve an empty sequence")
    for i, r in enumerate(seq):
        if not instance.universe.is_path(r.blocks):
            raise ValueError(f"request {i} is not a root-to-block path: {r.blocks}")


def opt_cost(seq: Sequence[TimedRequest], instance: Instance, method: str = "dp") -> int:
    """Cost of the cheapest eviction schedule for the whole sequence known in advance.

    `method` is one of METHODS. Raises ValueError for an empty sequence, a request that is not
    a root-to-block path, or a sequence whose pinned set exceeds the capacity at some start
    (OPT is defined only for sequences that fit; rule 9 overflow is a trace-replay matter).
    Every method supports `instance.holes` (stretch B)."""
    _check(seq, instance)
    if method == "auto":
        method = pick_method(instance)
    if instance.reuse == "delayed" and method in ("ilp", "sat"):
        raise NotImplementedError(f"{method!r} does not support delayed reuse; use dp or gap")
    if method == "dp":
        from prefixadv.opt.dp import opt_cost as solve
    elif method == "ilp":
        from prefixadv.opt.ilp import opt_cost as solve
    elif method == "gap":
        from prefixadv.opt.gap import opt_cost as solve
    elif method == "sat":
        from prefixadv.opt.sat import opt_cost as solve
    elif method == "brute":
        from prefixadv.opt.brute import brute_opt as solve
    else:
        raise ValueError(f"unknown OPT method {method!r}; expected one of {METHODS}")
    return solve(seq, instance)


def opt_bounds(seq: Sequence[TimedRequest], instance: Instance) -> tuple[int, int]:
    """(lower, upper) with lower <= OPT <= upper, for instances too big to solve exactly (real
    trace slices): the gap program's LP relaxation and a greedy rounding of it. Equal bounds
    prove OPT; with holes they always meet. Same input checks as `opt_cost`."""
    _check(seq, instance)
    from prefixadv.opt.gap import lp_bounds

    return lp_bounds(seq, instance)
