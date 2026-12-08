"""FIFO: evict the leaf that was admitted earliest (plan §4).

Hits do not refresh a block; only admission sets its time. `t` is the start-event index, so
every block one request admits shares one time. Ties go to the deeper block, then the
smaller id.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("fifo")
class FIFO(Policy):
    name = "fifo"
    randomized = False

    def __init__(self) -> None:
        self._depth: dict[BlockId, int] = {}
        self._admitted: dict[BlockId, int] = {}

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth
        self._admitted = {}

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        pass  # hits do not refresh a FIFO block

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        pass  # holes: hits do not refresh a FIFO block either

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self._admitted[block] = t

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        admitted, depth = self._admitted, self._depth
        return min(leaves, key=lambda b: (admitted[b], -depth[b], b))

    def on_evict(self, block: BlockId) -> None:
        del self._admitted[block]

    def clone(self) -> FIFO:
        new = FIFO()
        new._depth = self._depth  # read-only, shared with the instance
        new._admitted = dict(self._admitted)
        return new
