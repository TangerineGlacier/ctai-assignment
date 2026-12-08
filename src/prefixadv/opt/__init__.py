"""Exact offline optimum solvers (plan §5). Owned by Vyoman."""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.model import Instance, TimedRequest

METHODS = ("dp", "ilp", "gap", "sat", "brute")


def opt_cost(seq: Sequence[TimedRequest], instance: Instance, method: str = "dp") -> int:
    """Cost of the cheapest eviction schedule for the whole sequence known in advance.

    `method` is one of METHODS. Raises ValueError for an empty sequence, a request that is not
    a root-to-block path, or a sequence whose pinned set exceeds the capacity at some start
    (OPT is defined only for sequences that fit; rule 9 overflow is a trace-replay matter).
    Every method supports `instance.holes` (stretch B)."""
    if instance.reuse != "immediate":
        raise NotImplementedError("delayed reuse (version 2) has no solver yet")
    if not seq:
        raise ValueError("cannot solve an empty sequence")
    for i, r in enumerate(seq):
        if not instance.universe.is_path(r.blocks):
            raise ValueError(f"request {i} is not a root-to-block path: {r.blocks}")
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
