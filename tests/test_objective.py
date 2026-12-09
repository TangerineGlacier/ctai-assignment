"""The adversary objective (plan §2.4, §6.2), scored with the real opt_cost."""

from __future__ import annotations

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_properties import instances

import prefixadv.opt
from prefixadv.adversary.objective import FRESH_SEED_START, Objective, ratio
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt.brute import brute_opt
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential


def _abx() -> tuple[Instance, list[TimedRequest]]:
    """Room for two; a, b, x, a. LRU evicts a for x and misses it again (cost 4); OPT evicts b
    and hits a (cost 3)."""
    uni = Universe.chains(3, 1)
    a, b, x = sorted(uni.parent)
    return Instance(uni, 2, CostModel()), sequential([(a,), (b,), (x,), (a,)])


def test_deterministic_ratio_is_exact() -> None:
    inst, seq = _abx()
    r = ratio("lru", seq, inst)
    assert (r.policy_cost, r.opt_cost, r.gap) == (4, 3, 1)
    assert r.ratio == Fraction(4, 3) and isinstance(r.ratio, Fraction)
    assert (r.seeds, r.ci95) == (1, 0.0)


def test_seeds_are_ignored_for_a_deterministic_policy() -> None:
    inst, seq = _abx()
    assert ratio("lru", seq, inst, seeds=50) == ratio("lru", seq, inst)


def test_randomised_cost_is_the_exact_mean_over_the_given_seeds() -> None:
    uni = Universe.chains(3, 1)
    inst = Instance(uni, 2, CostModel())
    seq = sequential([(b,) for b in sorted(uni.parent)] * 6)
    costs = [simulate(make_policy("random_leaf"), seq, inst, seed=s).cost for s in range(5, 25)]
    r = ratio("random_leaf", seq, inst, seeds=20, first_seed=5)
    assert r.seeds == 20
    assert r.ratio == Fraction(sum(costs), 20 * r.opt_cost)
    assert r.policy_cost == pytest.approx(sum(costs) / 20)
    assert len(set(costs)) > 1 and r.ci95 > 0  # the seeds really do differ here


def test_illegal_and_empty_sequences_are_refused() -> None:
    uni = Universe.chains(3, 1)
    a, b, x = sorted(uni.parent)
    inst = Instance(uni, 2, CostModel())
    overlapping = [TimedRequest((a,), 0, 3), TimedRequest((b,), 1, 3), TimedRequest((x,), 2, 3)]
    with pytest.raises(ValueError, match="capacity"):
        ratio("lru", overlapping, inst)
    with pytest.raises(ValueError, match="empty"):
        ratio("lru", [], inst)


def test_default_solver_is_opt_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    inst, seq = _abx()
    monkeypatch.setattr(prefixadv.opt, "opt_cost", lambda s, i, method="dp": 3)
    assert ratio("lru", seq, inst).ratio == Fraction(4, 3)


def test_another_exact_solver_can_be_passed() -> None:
    inst, seq = _abx()
    calls = []

    def counting_brute(s, i) -> int:
        calls.append(1)
        return brute_opt(s, i)

    assert ratio("lru", seq, inst, opt=counting_brute) == ratio("lru", seq, inst)
    assert Objective("lru", inst, opt=counting_brute)(seq).ratio == Fraction(4, 3)
    assert len(calls) == 2


def test_objective_memoises_and_counts_only_new_sequences() -> None:
    inst, seq = _abx()
    obj = Objective("lru", inst)
    first = obj(seq)
    assert obj(list(seq)) is first  # same sequence, any container: memoised
    assert obj.evaluations == 1
    obj(seq[:3])
    assert obj.evaluations == 2


def test_objective_uses_fixed_search_seeds_and_fresh_final_seeds() -> None:
    uni = Universe.chains(3, 1)
    inst = Instance(uni, 2, CostModel())
    seq = sequential([(b,) for b in sorted(uni.parent)] * 6)
    obj = Objective("random_leaf", inst, seeds=10)
    assert obj(seq) == ratio("random_leaf", seq, inst, seeds=10)
    final = obj.reevaluate(seq, seeds=30)
    want = ratio("random_leaf", seq, inst, 30, first_seed=FRESH_SEED_START)
    assert final == want and final.seeds == 30
    assert obj.evaluations == 1  # re-evaluation is not part of the search budget


def test_objective_for_a_deterministic_policy_uses_one_seed() -> None:
    inst, _ = _abx()
    assert Objective("lru", inst, seeds=50).seeds == 1


@settings(max_examples=100, deadline=None)
@given(instances(max_requests=6), st.sampled_from(sorted(available())))
def test_every_policy_ratio_is_at_least_one(case: tuple, name: str) -> None:
    inst, seq = case
    r = ratio(name, seq, inst, seeds=3)
    assert r.ratio >= 1 and r.gap >= 0


@pytest.mark.parametrize(
    "variant", [{"reuse": "delayed"}, {"holes": True}], ids=["delayed_reuse", "holes"]
)
def test_objective_works_on_the_version_2_and_holes_instances(variant: dict) -> None:
    uni = Universe.chains(2, 3)
    inst = Instance(uni, 4, CostModel(), **variant)
    seq = sequential([uni.path(b) for b in sorted(uni.parent)] * 2)
    r = ratio("lru", seq, inst)
    assert r.opt_cost == brute_opt(seq, inst)
    assert r.ratio >= 1
