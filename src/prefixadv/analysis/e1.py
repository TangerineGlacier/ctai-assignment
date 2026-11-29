"""E1 scaffold (N11): compute saving and hit ratio of one policy over one trace slice, at a
list of cache capacities. Rows follow the schema the E1 plots read:

    {"experiment": "E1", "trace": str, "policy": str, "capacity": int,
     "compute_saving": float, "hit_ratio": float}

compute_saving = 1 - policy cost / cost with every block missed (no cache at all);
hit_ratio = block_hits / (block_hits + block_misses).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate


def no_cache_cost(seq: Sequence[TimedRequest], cost: CostModel) -> int:
    """What the trace costs when every block of every request is recomputed."""
    return sum(cost.cost(d) for r in seq for d in range(1, len(r.blocks) + 1))


def run_e1(
    policy: str,
    trace: str,
    universe: Universe,
    seq: Sequence[TimedRequest],
    capacities: Iterable[int],
    cost: CostModel | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per capacity, in the order given. A fresh policy is made for every run."""
    cost = cost or CostModel()
    baseline = no_cache_cost(seq, cost)
    rows = []
    for capacity in capacities:
        res = simulate(make_policy(policy), seq, Instance(universe, capacity, cost), seed=seed)
        accesses = res.block_hits + res.block_misses
        rows.append(
            {
                "experiment": "E1",
                "trace": trace,
                "policy": policy,
                "capacity": int(capacity),
                "compute_saving": 1.0 - res.cost / baseline,
                "hit_ratio": res.block_hits / accesses,
            }
        )
    return rows
