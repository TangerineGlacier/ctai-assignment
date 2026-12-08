"""Test-only helpers: tiny policies, a naive one-at-a-time loop and random instances.
The brute-force optimum lives in prefixadv.opt.brute.

These are deliberately simple second implementations to check the real ones against.
RefLRU and RefFIFO follow the plan's §4 rules so the golden examples can run before the
real policies land; the golden tests also run the registered "lru" and "fifo" once they exist.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Collection, Sequence

from prefixadv.model import BlockId, CostModel, Instance, Request, TimedRequest, Universe
from prefixadv.policies.base import Policy
from prefixadv.timing import fits, sequential, with_durations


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

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        pass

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

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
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


def random_requests(uni: Universe, n: int, rng: random.Random) -> list[Request]:
    """n random root-to-block paths."""
    blocks = sorted(uni.parent)
    return [uni.path(rng.choice(blocks)) for _ in range(n)]


def random_case(
    rng: random.Random, overlap: bool, max_requests: int = 12
) -> tuple[Instance, list[TimedRequest]]:
    """A random chains instance in the plan §5.3 ranges (2-4 sessions, depth 2-4, shared prefix
    0-2, three cost models) and a sequence of 4..max_requests requests that fits. With
    `overlap`, durations come from {1, 2, 3, 5}, redrawn until the sequence fits."""
    uni = Universe.chains(rng.randint(2, 4), rng.randint(2, 4), rng.randint(0, 2))
    longest = max(uni.depth.values())
    k = rng.randint(longest, len(uni) - 1)
    cost = rng.choice([CostModel(), CostModel(1, 1), CostModel(0, 2)])
    reqs = random_requests(uni, rng.randint(4, max_requests), rng)
    seq = sequential(reqs)
    if overlap:
        for _ in range(50):
            cand = with_durations(reqs, [rng.choice([1, 2, 3, 5]) for _ in reqs])
            if fits(cand, k):
                seq = cand
                break
    return Instance(uni, k, cost), seq
