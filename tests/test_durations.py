"""N4: duration models for traces that have no end_timestamp. Integer ticks, at least 1."""

import pytest

from prefixadv import durations
from prefixadv.model import TimedRequest


def test_fixed_durations() -> None:
    assert durations.fixed(3, 2) == [2, 2, 2]


@pytest.mark.parametrize("ticks", [0, -1])
def test_fixed_rejects_non_positive(ticks: int) -> None:
    with pytest.raises(ValueError):
        durations.fixed(3, ticks)


def test_from_output_length_is_base_plus_per_token() -> None:
    assert durations.from_output_length([0, 5, 10], ticks_per_token=1, base=1) == [1, 6, 11]
    assert durations.from_output_length([4, 4], ticks_per_token=3, base=2) == [14, 14]


def test_from_output_length_never_below_one_tick() -> None:
    assert durations.from_output_length([0], ticks_per_token=1, base=0) == [1]


def test_from_output_length_rejects_negative_lengths() -> None:
    with pytest.raises(ValueError):
        durations.from_output_length([3, -1])


def test_sampled_durations_are_integers_in_range() -> None:
    ds = durations.sampled(1000, 1, 5, seed=7)
    assert len(ds) == 1000
    assert all(type(d) is int for d in ds)
    assert all(1 <= d <= 5 for d in ds)
    assert set(ds) == {1, 2, 3, 4, 5}


def test_sampled_is_reproducible_from_the_seed() -> None:
    assert durations.sampled(50, 1, 9, seed=3) == durations.sampled(50, 1, 9, seed=3)


def test_sampled_with_equal_bounds_is_constant() -> None:
    assert durations.sampled(4, 2, 2, seed=0) == [2, 2, 2, 2]


@pytest.mark.parametrize(("low", "high"), [(0, 3), (3, 2)])
def test_sampled_rejects_bad_bounds(low: int, high: int) -> None:
    with pytest.raises(ValueError):
        durations.sampled(5, low, high, seed=0)


def test_redurate_resets_end_from_output_length() -> None:
    seq = [TimedRequest((1, 2), 5, 6, 3), TimedRequest((4,), 0, 100, 0, user=2)]
    got = durations.redurate(seq, 30)
    assert [(r.blocks, r.start, r.end, r.output_length) for r in got] == [
        ((1, 2), 5, 5 + 91, 3), ((4,), 0, 1, 0)
    ]
    got = durations.redurate(seq, 10, base=4)
    assert [r.end for r in got] == [5 + 34, 4]


def test_redurate_empty() -> None:
    assert durations.redurate([], 30) == []


def test_redurate_rejects_negative_output_length() -> None:
    with pytest.raises(ValueError):
        durations.redurate([TimedRequest((1,), 0, 1, -1)], 30)
