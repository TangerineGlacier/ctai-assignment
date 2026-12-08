"""cost_aware: evict the leaf with the lowest recompute cost per unit of idle time (plan §4).

A leaf's score at start event t is c(depth) / (t - last_access + 1), where c is the
instance's cost model. Cheap blocks and blocks idle for a long time go first. As in LRU, a
block is accessed when a request hits it or admits it, and all blocks of one request share
the start-event index t.

Scores are compared as exact fractions, since costs are integers. Ties go to the older last
access (plan §4). Beyond that the plan gives no rule, so, as in lru and fifo, the deeper
block and then the smaller id go first. Under a uniform cost the score orders leaves exactly
as LRU does, so the two policies then pick the same victims.

PrefixSim's gdsf_compute is the reference to compare against, not the rule implemented here.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("cost_aware")
class CostAware(Policy):
    name = "cost_aware"
    randomized = False

    def __init__(self) -> None:
        self._depth: dict[BlockId, int] = {}
        self._cost_at: list[int] = []  # c(d) by depth, so eviction does no cost-model calls
        self._last: dict[BlockId, int] = {}

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth
        max_depth = max(self._depth.values(), default=0)
        self._cost_at = [0] + [instance.cost.cost(d) for d in range(1, max_depth + 1)]
        self._last = {}

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        last = self._last
        for b in request.blocks[:hit_len]:
            last[b] = t

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        self._last[block] = t  # holes: a hit past the first miss counts as an access too

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self._last[block] = t

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        # Exact c/w < c'/w' as c * w' < c' * w (both w positive), without building Fractions.
        last, depth, cost_at = self._last, self._depth, self._cost_at
        best: BlockId | None = None
        bc = bw = 0
        btie: tuple[int, int, BlockId] = (0, 0, 0)
        for b in leaves:
            c, w = cost_at[depth[b]], t - last[b] + 1
            tie = (last[b], -depth[b], b)
            if best is None or c * bw < bc * w or (c * bw == bc * w and tie < btie):
                best, bc, bw, btie = b, c, w, tie
        if best is None:
            raise ValueError("no leaf to evict")
        return best

    def on_evict(self, block: BlockId) -> None:
        del self._last[block]

    def clone(self) -> CostAware:
        new = CostAware()
        new._depth, new._cost_at = self._depth, self._cost_at  # read-only, shared
        new._last = dict(self._last)
        return new
