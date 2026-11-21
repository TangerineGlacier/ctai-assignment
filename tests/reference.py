"""Test-only helpers: tiny policies, a naive one-at-a-time loop and a brute-force optimum.

These are deliberately simple second implementations to check the real ones against.
RefLRU and RefFIFO follow the plan's §4 rules so the golden examples can run before the
real policies land; the golden tests also run the registered "lru" and "fifo" once they exist.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Collection, Sequence

from prefixadv.model import BlockId, Instance, Request, TimedRequest, Universe
from prefixadv.policies.base import Policy
from prefixadv.timing import pinned_sets, start_order


class NoOpPolicy(Policy):
    name = "noop"
    randomized = False

    def reset(self, instance: Instance, seed: int) -> None:
        self.depth = instance.universe.depth

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        pass

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        pass

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        raise NotImplementedError

    def on_evict(self, block: BlockId) -> None:
        pass

    def clone(self) -> Policy:
        return copy.deepcopy(self)


class SmallestLeaf(NoOpPolicy):
    """Always evicts the leaf with the smallest id."""

    name = "test_smallest_leaf"

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        return min(leaves)


class SeededRandomLeaf(NoOpPolicy):
    name = "test_random_leaf"
    randomized = True

    def reset(self, instance: Instance, seed: int) -> None:
        super().reset(instance, seed)
        self.rng = random.Random(seed)

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        return self.rng.choice(sorted(leaves))


class RefLRU(NoOpPolicy):
    """Oldest last access; ties go to the deeper block, then the smaller id (plan §4)."""

    name = "ref_lru"

    def reset(self, instance: Instance, seed: int) -> None:
        super().reset(instance, seed)
        self.last: dict[BlockId, int] = {}

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        for b in request.blocks[:hit_len]:
            self.last[b] = t

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self.last[block] = t

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        return min(leaves, key=lambda b: (self.last[b], -self.depth[b], b))


class RefFIFO(NoOpPolicy):
    """Oldest admission; ties go to the deeper block, then the smaller id (plan §4)."""

    name = "ref_fifo"

    def reset(self, instance: Instance, seed: int) -> None:
        super().reset(instance, seed)
        self.admitted: dict[BlockId, int] = {}

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self.admitted[block] = t

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        return min(leaves, key=lambda b: (self.admitted[b], -self.depth[b], b))


def reference_sequential_cost(requests: Sequence[Request], instance: Instance) -> int:
    """One request at a time, no events and no pin counts, always evicting the smallest-id
    leaf that is not on the current request's hit path. Must agree with SmallestLeaf."""
    uni, k, cost = instance.universe, instance.capacity, instance.cost
    resident: set[BlockId] = set()
    total = 0
    for req in requests:
        h = 0
        while h < len(req) and req[h] in resident:
            h += 1
        total += sum(cost.cost(d) for d in range(h + 1, len(req) + 1))
        protected = set(req[:h])
        missing = len(req) - h
        while k - len(resident) < missing:
            leaves = [
                b
                for b in resident
                if b not in protected and not any(c in resident for c in uni.children[b])
            ]
            if not leaves:
                break
            resident.remove(min(leaves))
        room = k - len(resident)
        resident.update(req[h : h + min(missing, room)])
    return total


def brute_opt(seq: Sequence[TimedRequest], instance: Instance) -> int:
    """Cheapest schedule, found by trying every legal eviction at every start. Tiny inputs only.
    Assumes the sequence fits (no pinned set exceeds K)."""
    uni, k, cost = instance.universe, instance.capacity, instance.cost
    order = start_order(seq)
    pins = pinned_sets(seq)
    best: dict[tuple[int, frozenset[BlockId]], int] = {}

    def after_evictions(state: frozenset[BlockId], pinned: frozenset[BlockId]) -> set:
        if len(state) <= k:
            return {state}
        out: set[frozenset[BlockId]] = set()
        for b in state:
            if b in pinned or any(c in state for c in uni.children[b]):
                continue
            out |= after_evictions(state - {b}, pinned)
        return out

    def go(step: int, state: frozenset[BlockId]) -> int:
        if step == len(order):
            return 0
        key = (step, state)
        if key in best:
            return best[key]
        blocks = seq[order[step]].blocks
        h = 0
        while h < len(blocks) and blocks[h] in state:
            h += 1
        paid = sum(cost.cost(d) for d in range(h + 1, len(blocks) + 1))
        nexts = after_evictions(state | set(blocks), pins[step])
        best[key] = paid + min(go(step + 1, s) for s in nexts)
        return best[key]

    return go(0, frozenset())


def random_requests(uni: Universe, n: int, rng: random.Random) -> list[Request]:
    """n random root-to-block paths."""
    blocks = sorted(uni.parent)
    return [uni.path(rng.choice(blocks)) for _ in range(n)]
