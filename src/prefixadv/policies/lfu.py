"""LFU: evict the leaf with the fewest accesses since its admission (plan §4).

Admission counts as the first access and every hit adds one. An evicted block's count is
dropped, so a block admitted again starts from one. Ties go to the older last access (plan
§4); beyond that the plan gives no rule, so, as in lru and fifo, the deeper block and then
the smaller id go first.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("lfu")
class LFU(Policy):
    name = "lfu"
    randomized = False

    def __init__(self) -> None:
        self._depth: dict[BlockId, int] = {}
        self._count: dict[BlockId, int] = {}
        self._last: dict[BlockId, int] = {}

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth
        self._count = {}
        self._last = {}

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        count, last = self._count, self._last
        for b in request.blocks[:hit_len]:
            count[b] += 1
            last[b] = t

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        self._count[block] += 1  # holes: a hit past the first miss counts as an access too
        self._last[block] = t

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self._count[block] = 1
        self._last[block] = t

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        count, last, depth = self._count, self._last, self._depth
        return min(leaves, key=lambda b: (count[b], last[b], -depth[b], b))

    def on_evict(self, block: BlockId) -> None:
        del self._count[block]
        del self._last[block]

    def clone(self) -> LFU:
        new = LFU()
        new._depth = self._depth  # read-only, shared with the instance
        new._count = dict(self._count)
        new._last = dict(self._last)
        return new
