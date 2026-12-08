"""LRU: evict the leaf whose last access is oldest (plan §4).

A block is accessed when a request hits it (`on_start`, its first `hit_len` blocks) or admits
it (`on_admit`). `t` is the start-event index, so every block of one request shares one access
time. Ties go to the deeper block, then the smaller id.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("lru")
class LRU(Policy):
    name = "lru"
    randomized = False

    def __init__(self) -> None:
        self._depth: dict[BlockId, int] = {}
        self._last: dict[BlockId, int] = {}

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth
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
        last, depth = self._last, self._depth
        return min(leaves, key=lambda b: (last[b], -depth[b], b))

    def on_evict(self, block: BlockId) -> None:
        del self._last[block]

    def clone(self) -> LRU:
        new = LRU()
        new._depth = self._depth  # read-only, shared with the instance
        new._last = dict(self._last)
        return new
