"""Exact offline optimum solvers (plan §5). Owned by Vyoman after this stub."""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.model import Instance, TimedRequest


def opt_cost(seq: Sequence[TimedRequest], instance: Instance, method: str = "dp") -> int:
    """Cost of the cheapest eviction schedule for the whole sequence known in advance.
    `method` is "dp", "ilp", "brute" or (optionally) "sat"."""
    raise NotImplementedError
