"""N6: concurrency per trace. Requests in flight and pinned blocks, and the capacity they imply."""

import random
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import random_requests

from prefixadv import trace_io
from prefixadv.analysis.concurrency import Concurrency, pinned_counts, profile, suggest_capacity
from prefixadv.model import TimedRequest, Universe
from prefixadv.timing import fits, pinned_sets, with_durations

EXAMPLE = Path(__file__).resolve().parents[1] / "example.jsonl"


def test_example_profile_matches_hand_count() -> None:
    # Worked by hand from example.jsonl: in flight after each start is 1 almost everywhere,
    # 2 at starts 3 and 7; pinned blocks peak at 6 at start 7 (blocks 0-3 plus 4-5).
    _, seq = trace_io.read_trace(EXAMPLE)
    assert profile(seq) == Concurrency(
        max_in_flight=2,
        p50_in_flight=1,
        p99_in_flight=2,
        max_pinned=6,
        p50_pinned=4,
        p99_pinned=6,
    )


def test_suggested_capacity_is_the_smallest_that_never_overflows() -> None:
    _, seq = trace_io.read_trace(EXAMPLE)
    cap = suggest_capacity(seq)
    assert cap == 6
    assert fits(seq, cap)
    assert not fits(seq, cap - 1)


def test_sequential_trace_has_one_request_in_flight() -> None:
    seq = with_durations([(0,), (0, 1), (2,)], [1, 1, 1])
    stats = profile(seq)
    assert stats.max_in_flight == 1
    assert stats.max_pinned == 2


def test_overlapping_requests_add_up() -> None:
    # three requests all alive at tick 2
    seq = with_durations([(0,), (1,), (2,)], [5, 5, 5])
    stats = profile(seq)
    assert stats.max_in_flight == 3
    assert stats.max_pinned == 3


def test_empty_trace_is_rejected() -> None:
    with pytest.raises(ValueError):
        profile([])


@settings(max_examples=200, deadline=None)
@given(
    uni_shape=st.tuples(st.integers(1, 4), st.integers(1, 4), st.integers(0, 3)),
    n=st.integers(1, 30),
    seed=st.integers(0, 10**6),
)
def test_fast_pinned_counts_agree_with_pinned_sets(
    uni_shape: tuple[int, int, int], n: int, seed: int
) -> None:
    # random overlapping requests with ties in start and end times
    uni = Universe.chains(*uni_shape)
    rng = random.Random(seed)
    reqs = random_requests(uni, n, rng)
    seq = []
    for r in reqs:
        start = rng.randint(0, 10)
        seq.append(TimedRequest(r, start, start + rng.randint(1, 6)))
    want = [len(p) for p in pinned_sets(seq)]
    assert pinned_counts(seq) == want
    stats = profile(seq)
    assert stats.max_pinned == max(want)
    assert suggest_capacity(seq) == max(want)
    assert fits(seq, stats.max_pinned)
