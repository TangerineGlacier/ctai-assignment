"""random: evict an evictable leaf chosen uniformly at random.

A baseline beside random_leaf (the paper's marking rule), matching PrefixSim's "random".
Candidates are sorted before the draw, so a run depends only on the seed. The module is not
named random.py so it cannot shadow the standard library.
"""

from __future__ import annotations

import random
from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("random")
class UniformRandom(Policy):
    name = "random"
    randomized = True

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, instance: Instance, seed: int) -> None:
        self._rng = random.Random(seed)

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        pass

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        pass

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        pass

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        return self._rng.choice(sorted(leaves))

    def on_evict(self, block: BlockId) -> None:
        pass

    def clone(self) -> UniformRandom:
        new = UniformRandom()
        new._rng.setstate(self._rng.getstate())
        return new
