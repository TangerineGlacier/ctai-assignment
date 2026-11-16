"""Start and end times, and the pinned set they imply (plan §2.2 rules 3-4, §3.2)."""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.model import BlockId, Request, TimedRequest


def sequential(requests: Sequence[Request]) -> list[TimedRequest]:
    """One request at a time: request i starts at tick i and ends at tick i + 1."""
    raise NotImplementedError


def with_durations(requests: Sequence[Request], durations: Sequence[int]) -> list[TimedRequest]:
    """Request i starts at tick i and lasts durations[i] ticks."""
    raise NotImplementedError


def pinned_sets(seq: Sequence[TimedRequest]) -> list[frozenset[BlockId]]:
    """One set per start, in start order: the union of the paths of every request in flight
    at that start, including the one starting. At equal times, ends come before starts."""
    raise NotImplementedError


def fits(seq: Sequence[TimedRequest], capacity: int) -> bool:
    """True when no pinned set exceeds the capacity."""
    raise NotImplementedError
