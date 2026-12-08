"""Version 2, delayed reuse: rules 5' and 10-14 of docs/delayed_reuse.md, in the simulator and
the exact solvers (plan V2 milestone)."""

import dataclasses
import random

import pytest
from reference import random_case

from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import dp, gap, opt_cost
from prefixadv.opt.brute import brute_opt
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential, start_order

U = Universe.chains(1, 2)  # one session, blocks 0-1
BIG = Instance(U, 4, CostModel())
DELAYED = dataclasses.replace(BIG, reuse="delayed")


def _batch(seed: int, n: int, overlap: bool, max_requests: int = 12) -> list:
    rng = random.Random(seed)
    return [random_case(rng, overlap, max_requests) for _ in range(n)]


def _delayed(inst: Instance) -> Instance:
    return dataclasses.replace(inst, reuse="delayed")


# A computes 0,1 over [0, 5); B starts at 1 while they are pending and pays again (rule 11),
# which makes them ready at B's end, 3; C starts at 3 and hits (rule 12: ends before starts).
#   version 1: A pays 2, B and C hit       -> 2
#   version 2: A pays 2, B pays 2, C hits  -> 4
HAND = [TimedRequest((0, 1), 0, 5), TimedRequest((0, 1), 1, 3), TimedRequest((0, 1), 3, 4)]


@pytest.mark.parametrize("method", ["dp", "gap", "brute"])
def test_hand_example(method: str) -> None:
    assert opt_cost(HAND, BIG, method="dp") == 2
    assert opt_cost(HAND, DELAYED, method=method) == 4


def test_hand_example_in_the_simulator() -> None:
    for name in available():
        got = simulate(make_policy(name), HAND, DELAYED, check=True)
        assert (got.cost, got.block_hits, got.block_misses) == (4, 2, 4), name
        assert got.per_request_cost == [2, 2, 0], name


def test_recomputing_a_pending_block_takes_no_new_slot() -> None:
    # K = 2 holds A's two blocks; B recomputes both, and needs no eviction or overflow
    tight = Instance(U, 2, CostModel(), "delayed")
    got = simulate(make_policy("lru"), HAND[:2], tight, check=True)
    assert (got.cost, got.evictions, got.overflow_blocks) == (4, 0, 0)
    assert opt_cost(HAND[:2], tight) == 4


def test_same_start_time_sees_pending_blocks() -> None:
    # rule 12: the later of two same-time starts (in file order) pays again
    seq = [TimedRequest((0,), 0, 2), TimedRequest((0,), 0, 2)]
    assert opt_cost(seq, DELAYED) == 2
    assert opt_cost(seq, BIG) == 1


def test_ready_at_the_earliest_end() -> None:
    # A ends at 9, B recomputes and ends at 2: ready at 2, so C at 2 hits
    seq = [TimedRequest((0,), 0, 9), TimedRequest((0,), 1, 2), TimedRequest((0,), 2, 3)]
    assert opt_cost(seq, DELAYED) == 2
    assert simulate(make_policy("lru"), seq, DELAYED, check=True).cost == 2


@pytest.mark.parametrize("overlap", [False, True])
def test_dp_equals_brute_force(overlap: bool) -> None:
    for inst, seq in _batch(71 + overlap, 200, overlap, max_requests=8):
        inst = _delayed(inst)
        want = brute_opt(seq, inst)
        assert dp.opt_cost(seq, inst) == want, (inst, seq)
        assert brute_opt(seq, inst, lazy=False) == want, (inst, seq)  # on-demand loses nothing


@pytest.mark.parametrize("overlap", [False, True])
def test_gap_equals_dp(overlap: bool) -> None:
    for inst, seq in _batch(81 + overlap, 300, overlap):
        inst = _delayed(inst)
        assert gap.opt_cost(seq, inst) == dp.opt_cost(seq, inst), (inst, seq)


@pytest.mark.slow
@pytest.mark.parametrize("overlap", [False, True])
def test_all_solvers_agree_300(overlap: bool) -> None:
    for inst, seq in _batch(91 + overlap, 300, overlap, max_requests=8):
        inst = _delayed(inst)
        want = brute_opt(seq, inst)
        assert dp.opt_cost(seq, inst) == want, (inst, seq)
        assert gap.opt_cost(seq, inst) == want, (inst, seq)


def test_lp_bounds_bracket_opt() -> None:
    for inst, seq in _batch(101, 200, overlap=True):
        inst = _delayed(inst)
        lower, upper = gap.lp_bounds(seq, inst)
        assert lower <= dp.opt_cost(seq, inst) <= upper, (inst, seq)


def test_never_cheaper_than_version_1() -> None:
    for inst, seq in _batch(111, 200, overlap=True):
        assert dp.opt_cost(seq, _delayed(inst)) >= dp.opt_cost(seq, inst), (inst, seq)


def _shares_with_an_overlapping_request(seq: list[TimedRequest]) -> bool:
    for i, a in enumerate(seq):
        for b in seq[i + 1:]:
            if a.start < b.end and b.start < a.end and set(a.blocks) & set(b.blocks):
                return True
    return False


@pytest.mark.parametrize("overlap", [False, True])
def test_equals_version_1_without_shared_overlap(overlap: bool) -> None:
    """Plan §2.5: the versions agree when no two overlapping requests share a block."""
    checked = 0
    for inst, seq in _batch(121 + overlap, 300, overlap):
        if _shares_with_an_overlapping_request(seq):
            continue
        checked += 1
        assert dp.opt_cost(seq, _delayed(inst)) == dp.opt_cost(seq, inst), (inst, seq)
        for name in available():
            v1 = simulate(make_policy(name), seq, inst, seed=1)
            v2 = simulate(make_policy(name), seq, _delayed(inst), seed=1, check=True)
            assert v1 == v2, (name, inst, seq)
    assert checked >= 30


def test_policies_never_beat_opt() -> None:
    for inst, seq in _batch(131, 150, overlap=True):
        inst = _delayed(inst)
        best = dp.opt_cost(seq, inst)
        for name in available():
            got = simulate(make_policy(name), seq, inst, seed=3, check=True)
            assert got.cost >= best, (name, inst, seq)


def test_step_by_step_matches_the_whole_solve() -> None:
    from prefixadv.timing import pinned_sets

    for inst, seq in _batch(141, 50, overlap=True):
        inst = _delayed(inst)
        frontier = dp.initial_frontier(inst)
        for idx, pinned in zip(start_order(seq), pinned_sets(seq)):
            r = seq[idx]
            frontier = dp.step(frontier, r.blocks, pinned, inst, r.start, r.end)
        assert min(frontier.values()) == dp.opt_cost(seq, inst)


def test_step_needs_the_times() -> None:
    with pytest.raises(ValueError, match="start and end"):
        dp.step(dp.initial_frontier(DELAYED), (0, 1), {0, 1}, DELAYED)


def test_sequential_timing_is_version_1() -> None:
    seq = sequential([(0, 1), (0,), (0, 1)])
    assert opt_cost(seq, DELAYED) == opt_cost(seq, BIG) == 2
