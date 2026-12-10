"""OPT solvers (plan §5, §9): DP against brute force on random tiny instances, with and without
overlap, plus the properties every optimum must have."""

import dataclasses
import random

import pytest
from reference import RefLRU, SmallestLeaf, random_case

from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import AUTO_DP_MAX_BLOCKS, dp, gap, ilp, opt_bounds, opt_cost, pick_method, sat
from prefixadv.opt.brute import brute_opt
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import pinned_sets, sequential, start_order


def _batch(seed: int, n: int, overlap: bool, max_requests: int = 12) -> list:
    rng = random.Random(seed)
    return [random_case(rng, overlap, max_requests) for _ in range(n)]


@pytest.mark.parametrize("overlap", [False, True])
def test_dp_equals_brute_force(overlap: bool) -> None:
    """M1: 200 random tiny instances each way."""
    for inst, seq in _batch(1 + overlap, 200, overlap):
        assert dp.opt_cost(seq, inst) == brute_opt(seq, inst), (inst, seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_ilp_equals_dp(overlap: bool) -> None:
    for inst, seq in _batch(70 + overlap, 50, overlap):
        assert ilp.opt_cost(seq, inst) == dp.opt_cost(seq, inst), (inst, seq)


@pytest.mark.slow
@pytest.mark.parametrize("overlap", [False, True])
def test_all_solvers_agree(overlap: bool) -> None:
    """Plan §5.3 and M2: DP, ILP, SAT and brute force on 300 random instances each way."""
    for inst, seq in _batch(80 + overlap, 300, overlap):
        want = brute_opt(seq, inst)
        assert dp.opt_cost(seq, inst) == want, (inst, seq)
        assert ilp.opt_cost(seq, inst) == want, (inst, seq)
        assert sat.opt_cost(seq, inst) == want, (inst, seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_sat_equals_dp(overlap: bool) -> None:
    for inst, seq in _batch(90 + overlap, 50, overlap):
        assert sat.opt_cost(seq, inst) == dp.opt_cost(seq, inst), (inst, seq)


# --- stretch B: holes (plan §2.7, §5.7) ------------------------------------------------------


def _holes_batch(seed: int, n: int, overlap: bool) -> list:
    """Holes blow up the DP and brute-force state spaces, so keep sequences to 8 requests."""
    return [(dataclasses.replace(inst, holes=True), seq)
            for inst, seq in _batch(seed, n, overlap, max_requests=8)]


def test_holes_keep_a_deep_block_whose_parent_was_evicted() -> None:
    """chains(2, 2): session A is 0-1, B is 2-3. K = 2, c(d) = d.

      (0,1)  miss both, pay 1 + 2 = 3                  cache {0,1}
      (2,)   miss, pay 1; one block must go.
             leaf-only: only 1 is a leaf -> {0,2}      with holes: evict 0 -> {1,2}
      (0,1)  leaf-only: hit 0, miss 1, pay 2           with holes: miss 0, hit 1, pay 1
    OPT is 6 without holes and 5 with them."""
    inst = Instance(Universe.chains(2, 2), 2, CostModel(0, 1))
    seq = sequential([(0, 1), (2,), (0, 1)])
    holed = dataclasses.replace(inst, holes=True)
    for method in ("dp", "ilp", "gap", "sat", "brute"):
        assert opt_cost(seq, inst, method=method) == 6, method
        assert opt_cost(seq, holed, method=method) == 5, method


@pytest.mark.parametrize("overlap", [False, True])
def test_holes_solvers_agree(overlap: bool) -> None:
    for inst, seq in _holes_batch(100 + overlap, 60, overlap):
        want = brute_opt(seq, inst)
        assert dp.opt_cost(seq, inst) == want, (inst, seq)
        assert ilp.opt_cost(seq, inst) == want, (inst, seq)
        assert sat.opt_cost(seq, inst) == want, (inst, seq)


@pytest.mark.slow
@pytest.mark.parametrize("overlap", [False, True])
def test_holes_all_solvers_agree(overlap: bool) -> None:
    """The stretch B cross-check plan §5.7 asks for before any holes ratio is reported."""
    for inst, seq in _holes_batch(110 + overlap, 300, overlap):
        want = brute_opt(seq, inst)
        assert dp.opt_cost(seq, inst) == want, (inst, seq)
        assert ilp.opt_cost(seq, inst) == want, (inst, seq)
        assert sat.opt_cost(seq, inst) == want, (inst, seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_holes_never_cost_more(overlap: bool) -> None:
    """Holes only add eviction choices, so OPT with holes is at most OPT without."""
    for inst, seq in _holes_batch(120 + overlap, 100, overlap):
        assert dp.opt_cost(seq, inst) <= dp.opt_cost(seq, dataclasses.replace(inst, holes=False))


@pytest.mark.parametrize("overlap", [False, True])
def test_holes_on_demand_eviction_loses_nothing(overlap: bool) -> None:
    for inst, seq in _holes_batch(130 + overlap, 40, overlap):
        assert brute_opt(seq, inst, lazy=False) == brute_opt(seq, inst), (inst, seq)



def test_the_overlap_batch_really_overlaps() -> None:
    cases = _batch(2, 200, overlap=True)
    overlapping = sum(any(len(p) > len(seq[i].blocks) for i, p in
                          zip(start_order(seq), pinned_sets(seq))) for _, seq in cases)
    assert overlapping >= 100


@pytest.mark.parametrize("overlap", [False, True])
def test_on_demand_eviction_loses_nothing(overlap: bool) -> None:
    """The exchange argument of plan §5.1, checked: evicting extra leaves never helps."""
    for inst, seq in _batch(10 + overlap, 60, overlap, max_requests=6):
        assert brute_opt(seq, inst, lazy=False) == brute_opt(seq, inst), (inst, seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_policies_never_beat_opt(overlap: bool) -> None:
    """Every registered policy, plus the test-only ones, on every seed tried."""
    names = available()
    assert names, "no policies registered"
    for n, (inst, seq) in enumerate(_batch(20 + overlap, 100, overlap)):
        best = opt_cost(seq, inst)
        for policy in [RefLRU(), SmallestLeaf()] + [make_policy(name) for name in names]:
            cost = simulate(policy, seq, inst, seed=n).cost
            assert cost >= best, (policy.name, inst, seq)


@pytest.mark.parametrize("overlap", [False, True])
def test_opt_never_rises_with_capacity(overlap: bool) -> None:
    for inst, seq in _batch(30 + overlap, 60, overlap):
        costs = [
            opt_cost(seq, Instance(inst.universe, k, inst.cost))
            for k in range(inst.capacity, len(inst.universe) + 1)
        ]
        assert costs == sorted(costs, reverse=True)


def test_shortening_a_request_never_raises_opt() -> None:
    rng = random.Random(40)
    for inst, seq in _batch(41, 100, overlap=True):
        i = rng.randrange(len(seq))
        r = seq[i]
        if r.end - r.start < 2:
            continue
        shorter = list(seq)
        shorter[i] = TimedRequest(r.blocks, r.start, r.end - 1)
        assert opt_cost(shorter, inst) <= opt_cost(seq, inst)


def test_big_cache_pays_each_distinct_block_once() -> None:
    for inst, seq in _batch(50, 50, overlap=True):
        big = Instance(inst.universe, len(inst.universe), inst.cost)
        distinct = {b for r in seq for b in r.blocks}
        assert opt_cost(seq, big) == sum(inst.cost.cost(inst.universe.depth[b]) for b in distinct)


def test_step_by_step_matches_the_whole_solve() -> None:
    """Search methods extend a stored frontier one start at a time."""
    for inst, seq in _batch(60, 30, overlap=True):
        frontier = dp.initial_frontier()
        for idx, pinned in zip(start_order(seq), pinned_sets(seq)):
            frontier = dp.step(frontier, seq[idx].blocks, pinned, inst)
        assert min(frontier.values()) == opt_cost(seq, inst)


def test_classic_paging_is_beladys_count() -> None:
    """Single-block sessions are ordinary paging, where Belady's rule is optimal."""
    inst = Instance(Universe.chains(4, 1), 2, CostModel())
    seq = sequential([(0,), (1,), (2,), (0,), (1,), (3,), (0,), (2,), (1,)])
    # Belady: 0 1 | 2 evicts 1 (next use furthest) | 0 hit | 1 miss, evict 2 | 3 miss, evict 1
    # | 0 hit | 2 miss | 1 miss -> 7 misses
    assert opt_cost(seq, inst) == 7


@pytest.mark.parametrize("method", ["auto", "dp", "ilp", "gap", "sat", "brute"])
def test_overflowing_sequence_is_refused(method: str) -> None:
    inst = Instance(Universe.chains(2, 2), 3, CostModel())
    seq = [TimedRequest((0, 1), 0, 5), TimedRequest((2, 3), 1, 2)]  # pins 4 > 3
    with pytest.raises(ValueError, match="capacity"):
        opt_cost(seq, inst, method=method)


def test_bad_inputs_are_refused() -> None:
    inst = Instance(Universe.chains(2, 2), 3, CostModel())
    with pytest.raises(ValueError, match="empty"):
        opt_cost([], inst)
    with pytest.raises(ValueError, match="not a root-to-block path"):
        opt_cost(sequential([(1,)]), inst)
    with pytest.raises(ValueError, match="unknown OPT method"):
        opt_cost(sequential([(0,)]), inst, method="magic")
    delayed = Instance(inst.universe, 3, inst.cost, reuse="delayed")
    for method in ("ilp", "sat"):
        with pytest.raises(NotImplementedError):
            opt_cost(sequential([(0,)]), delayed, method=method)
    with pytest.raises(ValueError, match="rule 14"):
        opt_cost(sequential([(0,)]), dataclasses.replace(delayed, holes=True))


@pytest.mark.parametrize("holes", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_gap_equals_dp(overlap: bool, holes: bool) -> None:
    for inst, seq in _batch(31 + overlap + 2 * holes, 150, overlap):
        inst = dataclasses.replace(inst, holes=holes)
        assert gap.opt_cost(seq, inst) == dp.opt_cost(seq, inst), (inst, seq)


@pytest.mark.parametrize("holes", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_lp_bounds_sandwich_opt(overlap: bool, holes: bool) -> None:
    for inst, seq in _batch(41 + overlap + 2 * holes, 150, overlap):
        inst = dataclasses.replace(inst, holes=holes)
        lower, upper = gap.lp_bounds(seq, inst)
        want = dp.opt_cost(seq, inst)
        assert lower <= want <= upper, (inst, seq, lower, upper)
        if holes:  # an interval matrix: the LP is integral, so the bounds meet
            assert lower == upper == want, (inst, seq)


def test_auto_picks_dp_small_and_gap_large() -> None:
    small = Instance(Universe.chains(3, 4), 6, CostModel())
    large = Instance(Universe.chains(6, 8), 27, CostModel())
    assert len(small.universe) <= AUTO_DP_MAX_BLOCKS < len(large.universe)
    assert pick_method(small) == "dp"
    assert pick_method(large) == "gap"
    assert pick_method(Instance(Universe.chains(3, 4), 6, CostModel(), holes=True)) == "gap"
    for inst, seq in _batch(51, 40, overlap=True):
        assert opt_cost(seq, inst, method="auto") == dp.opt_cost(seq, inst), (inst, seq)


def test_opt_bounds_checks_inputs_and_brackets_opt() -> None:
    inst = Instance(Universe.chains(3, 4), 6, CostModel())
    with pytest.raises(ValueError):
        opt_bounds([], inst)
    for inst, seq in _batch(61, 60, overlap=True):
        lower, upper = opt_bounds(seq, inst)
        assert lower <= dp.opt_cost(seq, inst) <= upper, (inst, seq)
