"""N5: session sampling and time-window slicing.

A slice keeps the trace's requests unchanged (only times shift), so it passes the parent rule
whenever the trace does; the tests below check the blocks directly."""

import pytest

from prefixadv import slicing
from prefixadv.timing import with_durations

# Sessions keyed by their first block: 0 owns requests 0 and 2, 5 owns 1 and 3, 9 owns 4.
REQS = [(0, 1), (5, 6), (0, 1, 2), (5, 6, 7), (9,)]


def _seq():  # request i starts at tick i and lasts 2 ticks
    return with_durations(REQS, [2] * len(REQS))


# --- sample_sessions --------------------------------------------------------------------------


def test_asking_for_at_least_all_sessions_returns_everything() -> None:
    assert slicing.sample_sessions(_seq(), 3, seed=1) == _seq()
    assert slicing.sample_sessions(_seq(), 10, seed=1) == _seq()


def test_sample_keeps_whole_sessions_in_file_order() -> None:
    seq = _seq()
    out = slicing.sample_sessions(seq, 2, seed=11)
    keys = {r.blocks[0] for r in out}
    assert len(keys) == 2
    # every request of the chosen sessions is kept, and only those
    assert out == [r for r in seq if r.blocks[0] in keys]


def test_sample_is_reproducible_from_the_seed() -> None:
    assert slicing.sample_sessions(_seq(), 2, seed=4) == slicing.sample_sessions(
        _seq(), 2, seed=4
    )


def test_sample_with_custom_key() -> None:
    # grouping everything under one key makes any k >= 1 keep the whole trace
    assert slicing.sample_sessions(_seq(), 1, seed=0, key=lambda r: 0) == _seq()


def test_sample_rejects_k_below_one() -> None:
    with pytest.raises(ValueError):
        slicing.sample_sessions(_seq(), 0, seed=0)


# --- time_window ------------------------------------------------------------------------------


def test_window_keeps_requests_starting_inside_and_rebases_to_zero() -> None:
    out = slicing.time_window(_seq(), 1, 3)
    assert [(r.start, r.end) for r in out] == [(0, 2), (1, 3)]
    assert [r.blocks for r in out] == [REQS[1], REQS[2]]


def test_window_excludes_a_request_that_started_before_it() -> None:
    seq = with_durations(REQS, [5] * len(REQS))  # request 0 runs 0..5
    out = slicing.time_window(seq, 1, 3)
    assert all(r.blocks != REQS[0] for r in out)


def test_window_with_no_requests_is_empty() -> None:
    assert slicing.time_window(_seq(), 10, 12) == []


@pytest.mark.parametrize(("t0", "t1"), [(3, 3), (4, 1)])
def test_window_rejects_empty_or_reversed_ranges(t0: int, t1: int) -> None:
    with pytest.raises(ValueError):
        slicing.time_window(_seq(), t0, t1)
