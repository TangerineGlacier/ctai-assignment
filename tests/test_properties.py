"""SIM-10 and SIM-12: invariants after every event on random instances, plus checks against a
naive reference loop and a brute-force optimum (plan §9)."""

import random

from hypothesis import given, settings
from hypothesis import strategies as st
from reference import (
    RefFIFO,
    RefLRU,
    SeededRandomLeaf,
    SmallestLeaf,
    random_requests,
    reference_sequential_cost,
)

from prefixadv.model import CostModel, Instance, Universe
from prefixadv.opt.brute import brute_opt
from prefixadv.policies.cost_aware import CostAware
from prefixadv.policies.fifo import FIFO
from prefixadv.policies.lfu import LFU
from prefixadv.policies.lru import LRU
from prefixadv.policies.random_leaf import RandomLeaf
from prefixadv.policies.uniform_random import UniformRandom
from prefixadv.simulator import simulate
from prefixadv.timing import fits, sequential, with_durations

POLICIES = [
    SmallestLeaf, SeededRandomLeaf, RefLRU, RefFIFO,
    LRU, FIFO, LFU, CostAware, RandomLeaf, UniformRandom,
]  # fmt: skip


@st.composite
def instances(draw: st.DrawFn, max_requests: int = 8) -> tuple:
    """A small chains instance and a random timed sequence that fits."""
    m = draw(st.integers(1, 3))
    d = draw(st.integers(1, 3))
    s = draw(st.integers(0, 2))
    uni = Universe.chains(m, d, s)
    k = draw(st.integers(d + s, len(uni)))
    cost = draw(st.sampled_from([CostModel(), CostModel(1, 1), CostModel(0, 2)]))
    rng = random.Random(draw(st.integers(0, 10**6)))
    n = draw(st.integers(1, max_requests))
    reqs = random_requests(uni, n, rng)
    durs = [rng.choice([1, 1, 2, 3]) for _ in reqs]
    seq = with_durations(reqs, durs)
    if not fits(seq, k):
        seq = sequential(reqs)
    return Instance(uni, k, cost), seq


@settings(max_examples=150, deadline=None)
@given(instances(), st.sampled_from(POLICIES), st.integers(0, 50))
def test_invariants_hold_after_every_event(case: tuple, policy: type, seed: int) -> None:
    inst, seq = case
    r = simulate(policy(), seq, inst, seed=seed, check=True)
    assert r.overflow_blocks == 0  # generated instances always fit
    assert r.block_hits + r.block_misses == sum(len(x.blocks) for x in seq)
    assert sum(r.per_request_cost) == r.cost


@settings(max_examples=100, deadline=None)
@given(instances(max_requests=6), st.sampled_from(POLICIES), st.integers(0, 50))
def test_policy_cost_is_never_below_opt(case: tuple, policy: type, seed: int) -> None:
    inst, seq = case
    assert simulate(policy(), seq, inst, seed=seed).cost >= brute_opt(seq, inst)


@settings(max_examples=150, deadline=None)
@given(instances())
def test_sequential_matches_the_reference_loop(case: tuple) -> None:
    inst, seq = case
    plain = sequential([r.blocks for r in seq])
    want = reference_sequential_cost([r.blocks for r in plain], inst)
    assert simulate(SmallestLeaf(), plain, inst).cost == want


@settings(max_examples=100, deadline=None)
@given(instances(), st.sampled_from(POLICIES))
def test_big_cache_pays_each_distinct_block_once(case: tuple, policy: type) -> None:
    inst, seq = case
    big = Instance(inst.universe, len(inst.universe), inst.cost)
    distinct = {b for r in seq for b in r.blocks}
    want = sum(inst.cost.cost(inst.universe.depth[b]) for b in distinct)
    assert simulate(policy(), seq, big).cost == want


@settings(max_examples=100, deadline=None)
@given(instances(), st.sampled_from(POLICIES), st.integers(0, 50))
def test_same_inputs_give_identical_results(case: tuple, policy: type, seed: int) -> None:
    inst, seq = case
    assert simulate(policy(), seq, inst, seed=seed) == simulate(policy(), seq, inst, seed=seed)
