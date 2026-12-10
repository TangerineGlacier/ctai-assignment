"""exhaustive search (plan §6.3): the pruned enumeration finds the true maximum."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest

from prefixadv.adversary.base import alphabet, build
from prefixadv.adversary.exhaustive import Exhaustive, count, sequences, sessions_of
from prefixadv.adversary.local_search import LocalSearch
from prefixadv.adversary.objective import ratio
from prefixadv.model import CostModel, Instance, Universe
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits

DETERMINISTIC = ["lru", "fifo", "lfu", "cost_aware"]


def _every_legal(inst: Instance, length: int, durations: list[int]):
    """Every legal sequence, no pruning at all."""
    moves = alphabet(inst.universe, durations)
    for picked in itertools.product(moves, repeat=length):
        seq = build(inst.universe, picked)
        if fits(seq, inst.capacity):
            yield seq


def test_sessions_are_found_from_the_shape() -> None:
    assert sessions_of(Universe.chains(3, 2)) == {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
    assert sessions_of(Universe.chains(2, 2, 1)) == {1: 0, 2: 0, 3: 1, 4: 1}
    assert sessions_of(Universe.chains(1, 3)) is None  # one session: nothing to relabel
    lopsided = Universe({0: None, 1: 0, 2: None}, {0: 1, 1: 2, 2: 1})
    assert sessions_of(lopsided) is None  # a depth-2 chain and a depth-1 chain


@pytest.mark.parametrize("policy", DETERMINISTIC)
@pytest.mark.parametrize(
    "shape, capacity, length, durations",
    [((3, 2, 0), 3, 4, [1]), ((3, 2, 0), 4, 3, [1, 2, 4]), ((2, 2, 1), 4, 4, [1, 2]),
     ((3, 1, 1), 2, 5, [1])],
)  # fmt: skip
def test_pruned_search_finds_the_unpruned_maximum(
    policy: str, shape: tuple, capacity: int, length: int, durations: list[int]
) -> None:
    inst = Instance(Universe.chains(*shape), capacity, CostModel(1, 1))
    truth = max(ratio(policy, seq, inst).ratio for seq in _every_legal(inst, length, durations))
    (found,) = Exhaustive(keep=1).search(policy, inst, length, durations, 10**6, 0)
    assert found.result.ratio == truth
    assert fits(found.seq, inst.capacity)


def test_pruning_keeps_one_sequence_per_class() -> None:
    inst = Instance(Universe.chains(3, 2), 3, CostModel())
    pruned = count(inst, 4, [1])
    total = sum(1 for _ in _every_legal(inst, 4, [1]))
    assert total == 6**4  # every duration 1: everything is legal
    assert pruned < total
    seen = [tuple(m) for m in sequences(inst, 4, [1])]
    assert len(seen) == len(set(seen)) == pruned


@pytest.mark.parametrize("policy", DETERMINISTIC)
def test_relabelling_sessions_never_changes_a_deterministic_cost(policy: str) -> None:
    """What the session pruning relies on."""
    rng = random.Random(0)
    uni = Universe.chains(3, 3, 1)
    inst = Instance(uni, 6, CostModel(1, 1))
    moves = alphabet(uni, [1, 2, 4])
    session = sessions_of(uni)
    assert session is not None
    checked = 0
    while checked < 60:
        picked = [rng.choice(moves) for _ in range(10)]
        perm = rng.sample(range(3), 3)

        def rename(b: int, perm: list[int] = perm) -> int:
            s = session.get(b)
            return b if s is None else b + (perm[s] - s) * 3

        seq = build(uni, picked)
        renamed = build(uni, [(rename(b), d) for b, d in picked])
        if not fits(seq, inst.capacity):
            continue
        assert simulate(make_policy(policy), seq, inst).cost == simulate(
            make_policy(policy), renamed, inst
        ).cost
        checked += 1


def test_it_refuses_a_budget_below_the_count() -> None:
    inst = Instance(Universe.chains(3, 2), 3, CostModel())
    with pytest.raises(ValueError, match="needs 7808 evaluations"):
        Exhaustive().search("lru", inst, 6, [1], 1000, 0)


def test_no_heuristic_beats_it() -> None:
    inst = Instance(Universe.chains(3, 2), 3, CostModel())
    (truth,) = Exhaustive(keep=1).search("lfu", inst, 6, [1], 10**5, 0)
    local = LocalSearch().search("lfu", inst, 6, [1], 2000, 0)
    assert local[0].result.ratio <= truth.result.ratio
    assert truth.result.ratio > Fraction(1)


def test_a_randomised_policy_uses_the_search_seeds() -> None:
    inst = Instance(Universe.chains(3, 1), 2, CostModel())
    (found,) = Exhaustive(keep=1, seeds=3).search("random", inst, 4, [1], 10**4, 0)
    assert found.result.seeds == 3
