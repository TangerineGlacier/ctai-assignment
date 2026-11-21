import pytest

from prefixadv.model import TimedRequest
from prefixadv.timing import fits, pinned_sets, sequential, start_order, with_durations

REQS = [(0, 1), (2,), (0,), (2, 3)]


# --- SIM-06 ----------------------------------------------------------------------------------


def test_sequential_starts_at_i_and_ends_at_i_plus_one() -> None:
    seq = sequential(REQS)
    assert [(r.start, r.end) for r in seq] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert [r.blocks for r in seq] == REQS


def test_unit_durations_are_sequential() -> None:
    assert with_durations(REQS, [1] * len(REQS)) == sequential(REQS)


def test_durations_set_end_times() -> None:
    seq = with_durations(REQS, [3, 1, 2, 1])
    assert [r.end for r in seq] == [3, 2, 4, 4]


@pytest.mark.parametrize("durations", [[1, 1, 1], [1, 0, 1, 1]])
def test_bad_durations_raise(durations: list[int]) -> None:
    with pytest.raises(ValueError):
        with_durations(REQS, durations)


# --- SIM-07 ----------------------------------------------------------------------------------


def test_sequential_pins_only_the_starting_path() -> None:
    assert pinned_sets(sequential(REQS)) == [frozenset(r) for r in REQS]


def test_overlap_pins_the_union() -> None:
    seq = with_durations(REQS, [3, 1, 2, 1])  # request 0 runs 0..3, request 2 runs 2..4
    assert pinned_sets(seq) == [
        frozenset({0, 1}),
        frozenset({0, 1, 2}),
        frozenset({0, 1}),  # request 1 ended at tick 2, before request 2 started at tick 2
        frozenset({0, 2, 3}),  # request 0 ended at tick 3
    ]


def test_ends_come_before_starts_at_equal_times() -> None:
    seq = [TimedRequest((0,), 0, 5), TimedRequest((1,), 5, 6)]
    assert pinned_sets(seq)[1] == frozenset({1})


def test_starts_keep_file_order_at_equal_times() -> None:
    seq = [TimedRequest((0,), 2, 3), TimedRequest((1,), 0, 3), TimedRequest((2,), 2, 3)]
    assert start_order(seq) == [1, 0, 2]


def test_fits_is_false_once_any_pinned_set_is_too_big() -> None:
    seq = with_durations(REQS, [3, 1, 2, 1])
    assert fits(seq, 3)
    assert not fits(seq, 2)
