"""Requests in flight and pinned blocks per trace (N6). Pinned blocks set the capacity a trace
needs: a capacity below the peak pinned count overflows under rule 9."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from prefixadv.model import BlockId, TimedRequest
from prefixadv.timing import START, events


@dataclass(frozen=True)
class Concurrency:
    max_in_flight: int
    p50_in_flight: int
    p99_in_flight: int
    max_pinned: int
    p50_pinned: int
    p99_pinned: int


def _percentile(values: Sequence[int], p: int) -> int:
    """Nearest-rank percentile: the value at rank ceil(p/100 * n) of the sorted values."""
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _counts(seq: Sequence[TimedRequest]) -> tuple[list[int], list[int]]:
    """Requests in flight and distinct pinned blocks at every start, in start order.

    Same numbers as `len(p) for p in timing.pinned_sets(seq)`, but kept incrementally: a pin
    count per block plus a running count of blocks whose pin count is above zero, so each
    event costs the length of its request instead of the size of the whole pinned set."""
    pins: dict[BlockId, int] = {}
    distinct = alive = 0
    in_flight: list[int] = []
    pinned: list[int] = []
    for _, kind, i in events(seq):
        if kind == START:
            for b in seq[i].blocks:
                c = pins.get(b, 0)
                if c == 0:
                    distinct += 1
                pins[b] = c + 1
            alive += 1
            in_flight.append(alive)
            pinned.append(distinct)
        else:
            for b in seq[i].blocks:
                c = pins[b] - 1
                if c == 0:
                    del pins[b]
                    distinct -= 1
                else:
                    pins[b] = c
            alive -= 1
    return in_flight, pinned


def pinned_counts(seq: Sequence[TimedRequest]) -> list[int]:
    """Distinct pinned blocks at every start, in start order (the sizes of the pinned sets)."""
    return _counts(seq)[1]


def profile(seq: Sequence[TimedRequest]) -> Concurrency:
    """Concurrency measured at every start event, in processing order."""
    if not seq:
        raise ValueError("cannot measure an empty trace")
    in_flight, pinned = _counts(seq)
    return Concurrency(
        max_in_flight=max(in_flight),
        p50_in_flight=_percentile(in_flight, 50),
        p99_in_flight=_percentile(in_flight, 99),
        max_pinned=max(pinned),
        p50_pinned=_percentile(pinned, 50),
        p99_pinned=_percentile(pinned, 99),
    )


def suggest_capacity(seq: Sequence[TimedRequest]) -> int:
    """The smallest cache capacity at which the trace never overflows."""
    return profile(seq).max_pinned
