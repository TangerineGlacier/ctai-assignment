"""Session sampling and time-window slicing for real traces (N5).

A slice is a subset of the trace's requests, so it stays a valid trace over the same universe.
For a smaller universe that holds only the slice's blocks, use
`trace_io.build_universe(r.blocks for r in slice)`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from prefixadv.model import BlockId, TimedRequest


def _root(r: TimedRequest) -> BlockId:
    return r.blocks[0]


def sample_sessions(
    seq: Sequence[TimedRequest],
    k: int,
    seed: int,
    key: Callable[[TimedRequest], object] = _root,
) -> list[TimedRequest]:
    """Keep every request of k randomly chosen sessions, in file order.

    A session is the set of requests with the same `key`. The default key is the first block.
    A trace where many sessions share a system prompt needs a different key, or the whole
    trace lands in one session."""
    if k < 1:
        raise ValueError(f"need at least one session, got k={k}")
    sessions = sorted({key(r) for r in seq}, key=repr)
    if k >= len(sessions):
        return list(seq)
    rng = random.Random(seed)
    chosen = set(rng.sample(sessions, k))
    return [r for r in seq if key(r) in chosen]


def time_window(seq: Sequence[TimedRequest], t0: int, t1: int) -> list[TimedRequest]:
    """Requests that start in [t0, t1), shifted so t0 becomes tick 0.

    A request that started before t0 is left out even if it is still running at t0."""
    if t1 <= t0:
        raise ValueError(f"window [{t0}, {t1}) is empty")
    return [
        TimedRequest(r.blocks, r.start - t0, r.end - t0, r.output_length, r.user)
        for r in seq
        if t0 <= r.start < t1
    ]
