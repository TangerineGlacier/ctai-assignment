"""random_search, cruel and local_search (plan §6.1-6.3), scored with the real opt_cost."""

from __future__ import annotations

import pytest

from prefixadv.adversary.base import alphabet, build
from prefixadv.adversary.cruel import Cruel
from prefixadv.adversary.local_search import LocalSearch
from prefixadv.adversary.objective import ratio
from prefixadv.adversary.random_search import RandomSearch
from prefixadv.model import CostModel, Instance, Universe
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits

BASELINE = Instance(Universe.chains(3, 4), 6, CostModel())  # the plan §6.4 instance


def test_alphabet_is_every_block_with_every_duration() -> None:
    uni = Universe.chains(2, 2, 1)
    moves = alphabet(uni, [4, 1, 1])
    assert len(moves) == len(uni) * 2 and moves == sorted(moves)
    with pytest.raises(ValueError):
        alphabet(uni, [0])


def test_build_starts_request_i_at_tick_i() -> None:
    uni = Universe.chains(2, 2)
    b = max(uni.parent)
    seq = build(uni, [(b, 1), (b, 4)])
    assert [(r.start, r.end) for r in seq] == [(0, 1), (1, 5)]
    assert seq[0].blocks == uni.path(b)


def _check_finds(finds: list, inst: Instance, length: int, budget: int) -> None:
    assert finds
    ratios = [f.result.ratio for f in finds]
    assert ratios == sorted(ratios, reverse=True)
    for f in finds:
        assert len(f.seq) == length and fits(f.seq, inst.capacity)
        assert 1 <= f.evaluations <= budget
        assert f.result == ratio("lru", f.seq, inst)  # the score is real


@pytest.mark.parametrize("durations", [[1], [1, 2, 4]])
def test_random_search_returns_legal_scored_sequences_within_budget(durations: list) -> None:
    finds = RandomSearch(keep=5).search("lru", BASELINE, 10, durations, 50, 0)
    assert len(finds) == 5
    _check_finds(finds, BASELINE, 10, 50)


def test_searches_depend_only_on_the_seed() -> None:
    for method in (RandomSearch(), LocalSearch()):
        a = method.search("lru", BASELINE, 10, [1, 2], 60, 3)
        assert a == method.search("lru", BASELINE, 10, [1, 2], 60, 3)
        assert a != method.search("lru", BASELINE, 10, [1, 2], 60, 4)


def test_cruel_always_takes_the_most_expensive_move_right_now() -> None:
    inst = BASELINE
    [found] = Cruel().search("lru", inst, 8, [1], 0, 0)
    _check_finds([found], inst, 8, 1)
    uni = inst.universe
    played = [(r.blocks[-1], r.end - r.start) for r in found.seq]
    for i, chosen in enumerate(played):
        costs = {
            m: simulate(make_policy("lru"), build(uni, [*played[:i], m]), inst).per_request_cost[-1]
            for m in alphabet(uni, [1])
        }
        assert costs[chosen] == max(costs.values())


def test_cruel_makes_lru_miss_every_request_on_a_loop() -> None:
    # Three one-block sessions and room for two: cruel always asks for the block LRU just
    # evicted, so every request misses. OPT does better, so the ratio is above 1.
    inst = Instance(Universe.chains(3, 1), 2, CostModel())
    [found] = Cruel().search("lru", inst, 12, [1], 0, 0)
    assert found.result.policy_cost == 12
    assert found.result.ratio > 1


def test_cruel_refuses_a_randomised_policy() -> None:
    with pytest.raises(ValueError, match="oblivious"):
        Cruel().search("random_leaf", BASELINE, 5, [1], 0, 0)


def test_local_search_beats_random_search_on_the_same_budget() -> None:
    rs = RandomSearch().search("lru", BASELINE, 10, [1], 600, 0)
    ls = LocalSearch().search("lru", BASELINE, 10, [1], 600, 0)
    _check_finds(ls, BASELINE, 10, 600)
    assert len(ls) == 3  # one per restart
    assert ls[0].result.ratio > rs[0].result.ratio


def test_local_search_handles_a_randomised_policy_with_fixed_seeds() -> None:
    finds = LocalSearch(seeds=4).search("random_leaf", BASELINE, 8, [1], 60, 0)
    best = finds[0]
    assert best.result.seeds == 4
    assert best.result == ratio("random_leaf", best.seq, BASELINE, 4)


@pytest.mark.parametrize("budget", [0, 1, 2, 5, 40])
def test_searches_never_spend_more_than_the_budget(
    budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prefixadv.adversary.objective as objective_module

    calls = []
    real = objective_module.ratio

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(objective_module, "ratio", counted)
    for method in (RandomSearch(), LocalSearch(restarts=3)):
        calls.clear()
        method.search("lru", BASELINE, 6, [1, 2], budget, 0)
        assert len(calls) <= budget


def test_random_legal_always_fits_and_matches_plain_draws_without_overlap() -> None:
    import random

    from prefixadv.adversary.base import random_legal

    uni = Universe.chains(3, 4)
    moves = alphabet(uni, [1, 2, 4])
    for seed in range(30):
        picked = random_legal(random.Random(seed), uni, moves, 20, 4)  # the tightest K
        assert picked is not None and fits(build(uni, picked), 4)
    plain = alphabet(uni, [1])
    a, b = random.Random(5), random.Random(5)
    assert random_legal(a, uni, plain, 15, 6) == [b.choice(plain) for _ in range(15)]


def test_searches_find_sequences_with_a_tight_cache_and_overlap() -> None:
    inst = Instance(Universe.chains(2, 2), 2, CostModel())  # K = D: overlap rarely fits
    for method in (RandomSearch(), LocalSearch()):
        finds = method.search("lru", inst, 20, [1, 2, 4], 30, 0)
        assert finds and all(fits(f.seq, 2) for f in finds)
