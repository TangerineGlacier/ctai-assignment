"""Amplification: the cycle family is the oracle, and the exact solvers the cross-check."""

import random
from fractions import Fraction

import pytest

from prefixadv.adversary import amplify
from prefixadv.adversary.base import alphabet, build, random_legal
from prefixadv.adversary.objective import FRESH_SEED_START, ratio
from prefixadv.analysis import lower_bound
from prefixadv.model import CostModel, Instance, Universe
from prefixadv.opt import opt_cost
from prefixadv.policies.base import available
from prefixadv.timing import fits


@pytest.mark.parametrize("cost", [CostModel(), CostModel(1, 1)])
@pytest.mark.parametrize("m,depth,shared", [(3, 1, 0), (4, 2, 1)])
def test_amplified_cycle_family_matches_the_formulas(m, depth, shared, cost):
    instance, seq = lower_bound.build(lower_bound.CycleCase(m, depth, shared, m, cost))
    curve = amplify.whole("lru", instance, amplify.moves_of(seq), 2 * (m - 1) * 3)
    for k, n in enumerate(curve.lengths):
        case = lower_bound.CycleCase(m, depth, shared, n, cost)
        assert n == (k + 1) * m
        assert curve.policy[k] == lower_bound.lru_cost(case)
        assert curve.opt[k] == lower_bound.opt_cost(case)
    # The span is a multiple of OPT's period (m - 1 copies), so the slope is the limit ratio.
    assert curve.slope == m - 1


def test_marginals_oscillate_around_the_slope():
    instance, seq = lower_bound.build(lower_bound.CycleCase(3, 1, 0, 3))
    curve = amplify.whole("lru", instance, amplify.moves_of(seq), 8)
    assert set(curve.marginals) == {Fraction(3), Fraction(3, 2)}
    assert curve.slope == 2


UNI = Universe.chains(3, 2)
MOVES = [(0, 4), (3, 2), (5, 4), (1, 1), (3, 1), (5, 2), (0, 4)]


def test_clamping_changes_no_cost():
    instance = Instance(UNI, 5, CostModel(1, 1))
    assert amplify.clamp(MOVES) != MOVES
    for policy in ("lru", "fifo", "lfu", "random"):
        a = ratio(policy, build(UNI, MOVES), instance, 5)
        b = ratio(policy, build(UNI, amplify.clamp(MOVES)), instance, 5)
        assert (a.ratio, a.opt_cost) == (b.ratio, b.opt_cost)


@pytest.mark.parametrize("seed", range(20))
def test_clamped_repeats_always_fit(seed):
    moves = random_legal(random.Random(seed), UNI, alphabet(UNI, [1, 2, 4]), 12, 4)
    assert fits(build(UNI, amplify.clamp(moves) * 5), 4)


def test_curve_matches_scoring_each_length_on_its_own():
    instance = Instance(UNI, 5, CostModel(1, 1))
    curve = amplify.whole("fifo", instance, MOVES, 3)
    for k in range(1, 4):
        seq = build(UNI, amplify.clamp(MOVES) * k)
        assert fits(seq, instance.capacity)
        assert curve.ratios[k - 1] == ratio("fifo", seq, instance).ratio
        assert curve.opt[k - 1] == opt_cost(seq, instance, method="gap")


def test_cycle_matches_the_exact_solvers_and_skips_overfull_seams():
    instance = Instance(UNI, 5, CostModel())
    curve = amplify.cycle("lru", instance, MOVES, 1, 3, 4)
    for k in range(1, 5):
        seq = build(UNI, amplify.cycle_moves(MOVES, 1, 3, k))
        assert curve.opt[k - 1] == opt_cost(seq, instance, method="gap")
        assert curve.ratios[k - 1] == ratio("lru", seq, instance).ratio
    # The last request outlives the segment [1, 3), so a repeat of it pins two blocks in 1 slot.
    tight = Instance(Universe.chains(2, 1), 1, CostModel())
    assert amplify.cycle("lru", tight, [(0, 1), (1, 1), (0, 2)], 1, 2, 4) is None


def test_randomised_policy_uses_the_fresh_seeds():
    instance, seq = lower_bound.build(lower_bound.CycleCase(4, 1, 0, 8))
    curve = amplify.whole("random", instance, amplify.moves_of(seq), 3, seeds=30)
    want = ratio("random", seq, instance, 30, first_seed=FRESH_SEED_START)
    assert curve.ratios[0] == want.ratio
    assert curve.seeds == 30 and curve.slope_ci95 > 0


def test_canonical_ignores_session_names_and_segments_drops_rotations():
    uni = Universe.chains(3, 2)
    assert amplify.canonical(uni, [(1, 1), (2, 1)]) == amplify.canonical(uni, [(5, 1), (0, 1)])
    moves = [(1, 1), (3, 1), (5, 1), (1, 1)]
    # All three pairs of two different full sessions are one candidate.
    assert amplify.segments(uni, moves, 2) == [(0, 2)]


def test_lfu_stale_counts_give_an_unbounded_cycle():
    # Block 0 is used often and then never again, so LFU keeps it and thrashes the other slot,
    # while OPT keeps the two live blocks and pays nothing more.
    instance = Instance(Universe.chains(3, 1), 2, CostModel())
    moves = [(0, 1)] * 40 + [(1, 1), (2, 1)]
    curve = amplify.cycle("lfu", instance, moves, 40, 2, 20)
    assert curve.unbounded and curve.slope is None and curve.added_opt == 0
    best = amplify.best_cycle("lfu", instance, moves, copies=20)
    assert best.curve.unbounded and best.curve.rate == 1
    # LRU forgets the stale block: its best is the ordinary round robin, with ratio m - 1.
    assert amplify.best_cycle("lru", instance, moves, copies=20).curve.slope == 2


def test_best_cycle_finds_the_round_robin():
    instance, seq = lower_bound.build(lower_bound.CycleCase(4, 1, 0, 12))
    best = amplify.best_cycle("lru", instance, amplify.moves_of(seq), copies=12)
    assert best.curve.slope == 3


def test_only_policies_known_to_forget_the_head_are_pruned():
    assert "lfu" not in amplify.FORGETS_HEAD
    assert set(available()) - amplify.FORGETS_HEAD >= {"lfu"}


def test_best_cycle_fitting_ratios_are_computable():
    # Regression: the fitting branch used to set offline to zeros, which would make
    # Curve.ratios divide by zero. A fitting cycle for a non-forgetting policy must
    # still yield a curve whose ratios are computable.
    instance = Instance(Universe.chains(3, 1), 2, CostModel())
    moves = [(0, 1)] * 10 + [(1, 1), (2, 1)]
    best = amplify.best_cycle("lfu", instance, moves, copies=12)
    assert best is not None
    ratios = best.curve.ratios  # must not raise ZeroDivisionError
    assert all(isinstance(r, Fraction) for r in ratios)
    assert all(o > 0 for o in best.curve.opt)


def test_whole_delayed_reuse_matches_per_length_scoring():
    instance = Instance(UNI, 5, CostModel(1, 1), reuse="delayed")
    curve = amplify.whole("fifo", instance, MOVES, 3)
    for k in range(1, 4):
        seq = build(UNI, amplify.clamp(MOVES) * k)
        assert fits(seq, instance.capacity)
        assert curve.ratios[k - 1] == ratio("fifo", seq, instance).ratio
        assert curve.opt[k - 1] == opt_cost(seq, instance, method="gap")
