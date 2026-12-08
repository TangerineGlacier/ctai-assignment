"""Stretch B, holes (plan §2.7): the cache and simulator side, checked against the OPT solvers."""

import dataclasses
import random

import pytest
from reference import NoOpPolicy, RefFIFO, RefLRU, SeededRandomLeaf, SmallestLeaf, random_case

from prefixadv.cache import CacheError, PrefixCache
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import opt_cost
from prefixadv.policies.base import Policy, available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential

# chains(2, 2): session A is 0-1, session B is 2-3.
UNI = Universe.chains(2, 2)


def all_policies() -> list[Policy]:
    return [SmallestLeaf(), SeededRandomLeaf(), RefLRU(), RefFIFO()] + [
        make_policy(n) for n in available()
    ]


def holes_batch(seed: int, n: int, overlap: bool) -> list:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        inst, seq = random_case(rng, overlap, max_requests=8)
        out.append((dataclasses.replace(inst, holes=True), seq))
    return out


# --- the cache ---------------------------------------------------------------------------------


def test_cache_with_holes_admits_without_the_parent_and_evicts_inner_blocks() -> None:
    c = PrefixCache(UNI, 3, holes=True)
    c.admit(1)  # child before its parent: refused without holes
    c.admit(0)
    assert c.leaves == {0, 1}  # 0 has a resident child, yet it is evictable
    c.evict(0)
    assert c.resident == {1}
    c.pin(1)
    assert c.leaves == frozenset()
    with pytest.raises(CacheError, match="pinned"):
        c.evict(1)
    c.unpin(1)
    c.check_invariants()


def test_cache_without_holes_still_enforces_rule_2() -> None:
    c = PrefixCache(UNI, 3)
    with pytest.raises(CacheError, match="parent"):
        c.admit(1)


# --- the simulator -----------------------------------------------------------------------------

# K = 2, c(d) = d. (0,1) fills the cache; (2,) forces one eviction; (0,1) comes back.
#   evict 1 (the leaf):    (0,1) then hits 0, misses 1, pays 2   -> 3 + 1 + 2 = 6
#   evict 0 (needs holes): (0,1) then misses 0, hits 1, pays 1   -> 3 + 1 + 1 = 5 = OPT
HAND = Instance(UNI, 2, CostModel(0, 1), holes=True)
HAND_SEQ = sequential([(0, 1), (2,), (0, 1)])


def test_hand_example() -> None:
    assert opt_cost(HAND_SEQ, HAND) == 5
    smallest = simulate(SmallestLeaf(), HAND_SEQ, HAND, check=True)  # evicts 0
    assert (smallest.cost, smallest.per_request_cost) == (5, [3, 1, 1])
    assert (smallest.block_hits, smallest.block_misses) == (1, 4)
    for lru in (RefLRU(), make_policy("lru")):  # tie on time, so the deeper 1 goes
        assert simulate(lru, HAND_SEQ, HAND, check=True).per_request_cost == [3, 1, 2]


class NoHit(SmallestLeaf):
    on_hit = Policy.on_hit  # as a policy written before holes would have it


def test_policy_without_on_hit_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="on_hit"):
        simulate(NoHit(), HAND_SEQ, HAND)
    simulate(NoHit(), HAND_SEQ, dataclasses.replace(HAND, holes=False))  # fine without


class Recorder(SmallestLeaf):
    def reset(self, instance: Instance, seed: int) -> None:
        super().reset(instance, seed)
        self.calls: list[tuple] = []

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        self.calls.append(("start", t, hit_len))

    def on_hit(self, t: int, block: int, depth: int) -> None:
        self.calls.append(("hit", t, block, depth))


def test_on_hit_reports_exactly_the_hits_past_the_first_miss() -> None:
    p = Recorder()
    simulate(p, HAND_SEQ, HAND)
    # third request: 0 was evicted, so hit_len is 0 and block 1 (depth 2) is a later hit
    assert p.calls == [("start", 0, 0), ("start", 1, 0), ("start", 2, 0), ("hit", 2, 1, 2)]


@pytest.mark.parametrize("overlap", [False, True])
def test_invariants_hold_with_holes(overlap: bool) -> None:
    for n, (inst, seq) in enumerate(holes_batch(200 + overlap, 60, overlap)):
        for p in all_policies():
            r = simulate(p, seq, inst, seed=n, check=True)
            assert r.overflow_blocks == 0
            assert r.block_hits + r.block_misses == sum(len(x.blocks) for x in seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_no_policy_beats_opt_with_holes(overlap: bool) -> None:
    """The simulator and the solvers implement holes independently; this ties them together."""
    for n, (inst, seq) in enumerate(holes_batch(210 + overlap, 100, overlap)):
        best = opt_cost(seq, inst)
        for p in all_policies():
            assert simulate(p, seq, inst, seed=n).cost >= best, (p.name, inst, seq)


def test_big_cache_pays_each_distinct_block_once_with_holes() -> None:
    for inst, seq in holes_batch(220, 50, overlap=True):
        big = dataclasses.replace(inst, capacity=len(inst.universe))
        want = sum(inst.cost.cost(inst.universe.depth[b]) for b in {b for r in seq for b in r.blocks})
        for p in all_policies():
            assert simulate(p, seq, big).cost == want


def test_holes_match_leaf_only_when_eviction_never_happens() -> None:
    for inst, seq in holes_batch(230, 50, overlap=False):
        big = dataclasses.replace(inst, capacity=len(inst.universe))
        flat = dataclasses.replace(big, holes=False)
        for p in (RefLRU(), make_policy("lru")):
            assert simulate(p, seq, big) == simulate(p, seq, flat)


def test_noop_reference_supports_holes() -> None:
    assert type(NoOpPolicy()).on_hit is not Policy.on_hit
