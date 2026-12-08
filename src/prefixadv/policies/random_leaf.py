"""random_leaf: the randomised marking rule RLT of the ICLR 2026 paper (plan §4).

"Randomization Boosts KV Caching, Learning Balances Query Load" (Wu, Silwal, Zhang; ICLR 2026,
arXiv 2601.18999), Algorithm 1, with our blocks in place of the paper's tokens:
- Every block a request walks is marked, hit or miss, shallowest first.
- When a mark makes the marked set reach capacity + 1 blocks, a new phase starts and only
  that block stays marked.
- The victim is an unmarked evictable leaf, chosen uniformly at random.
The paper proves this Θ(log(K − L))-competitive (Theorem 6), against Θ(K − L) for leaf LRU.

Where the paper is silent:
- No unmarked leaf: the paper does not say. As in the authors' code (KVRouting,
  radix_cache_lrt.py), all marks are cleared and the victim is drawn from every leaf.
- The paper marks, evicts and loads one token at a time. Our simulator calls on_start once
  per request and then evicts for all its misses, so all of a request's blocks are marked
  before its evictions. Its earlier blocks are pinned while it runs, so this only changes
  which other blocks are marked when a phase ends inside a request.

Candidates are sorted before the draw, so a run depends only on the seed, never on set order.
"""

from __future__ import annotations

import random
from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register


@register("random_leaf")
class RandomLeaf(Policy):
    name = "random_leaf"
    randomized = True

    def __init__(self) -> None:
        self._capacity = 0
        self._marked: set[BlockId] = set()
        self._rng = random.Random(0)

    def reset(self, instance: Instance, seed: int) -> None:
        self._capacity = instance.capacity
        self._marked = set()
        self._rng = random.Random(seed)

    def _mark(self, block: BlockId) -> None:
        self._marked.add(block)
        if len(self._marked) == self._capacity + 1:
            self._marked = {block}  # new phase

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        for b in request.blocks:
            self._mark(b)

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        pass  # holes: on_start already marked every block of the request

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        pass  # marked in on_start

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        marked = self._marked
        candidates = sorted(b for b in leaves if b not in marked)
        if not candidates:
            marked.clear()  # as the authors' code does
            candidates = sorted(leaves)
        return self._rng.choice(candidates)

    def on_evict(self, block: BlockId) -> None:
        pass

    def clone(self) -> RandomLeaf:
        new = RandomLeaf()
        new._capacity = self._capacity
        new._marked = set(self._marked)
        new._rng.setstate(self._rng.getstate())
        return new
