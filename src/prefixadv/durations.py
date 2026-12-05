"""Duration models for traces that have no end_timestamp (N4). Every duration is an integer
number of ticks, at least 1."""

from __future__ import annotations

import random
from collections.abc import Sequence

from prefixadv.model import TimedRequest


def fixed(n: int, ticks: int) -> list[int]:
    """Every request lasts `ticks`."""
    if ticks < 1:
        raise ValueError(f"duration must be at least 1 tick, got {ticks}")
    return [ticks] * n


def from_output_length(
    output_lengths: Sequence[int], ticks_per_token: int = 1, base: int = 1
) -> list[int]:
    """Duration = base + ticks_per_token * output_length, never below one tick."""
    if any(length < 0 for length in output_lengths):
        raise ValueError("output lengths cannot be negative")
    return [max(1, base + ticks_per_token * length) for length in output_lengths]


def redurate(
    seq: Sequence[TimedRequest], ticks_per_token: int, base: int = 1
) -> list[TimedRequest]:
    """The same requests with end = start + from_output_length's duration."""
    durs = from_output_length([r.output_length for r in seq], ticks_per_token, base)
    return [
        TimedRequest(r.blocks, r.start, r.start + d, r.output_length) for r, d in zip(seq, durs)
    ]


def sampled(n: int, low: int, high: int, seed: int) -> list[int]:
    """Durations drawn uniformly from [low, high], reproducible from the seed."""
    if low < 1:
        raise ValueError(f"low must be at least 1 tick, got {low}")
    if high < low:
        raise ValueError(f"high ({high}) must be at least low ({low})")
    rng = random.Random(seed)
    return [rng.randint(low, high) for _ in range(n)]
