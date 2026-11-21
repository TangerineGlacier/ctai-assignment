"""Start and end times, and the pinned set they imply (plan §2.2 rules 3-4, §3.2)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from prefixadv.model import BlockId, Request, TimedRequest

END, START = 0, 1  # at equal times, ends come before starts


def sequential(requests: Sequence[Request]) -> list[TimedRequest]:
    """One request at a time: request i starts at tick i and ends at tick i + 1."""
    return [TimedRequest(tuple(r), i, i + 1) for i, r in enumerate(requests)]


def with_durations(requests: Sequence[Request], durations: Sequence[int]) -> list[TimedRequest]:
    """Request i starts at tick i and lasts durations[i] ticks."""
    if len(requests) != len(durations):
        raise ValueError(f"{len(requests)} requests but {len(durations)} durations")
    if any(d < 1 for d in durations):
        raise ValueError("every duration must be at least 1 tick")
    return [TimedRequest(tuple(r), i, i + d) for i, (r, d) in enumerate(zip(requests, durations))]


def events(seq: Sequence[TimedRequest]) -> list[tuple[int, int, int]]:
    """Every start and end as (time, kind, request index), in processing order: by time,
    ends before starts at equal times, then file order (rule 3)."""
    evs = [(r.start, START, i) for i, r in enumerate(seq)]
    evs += [(r.end, END, i) for i, r in enumerate(seq)]
    evs.sort()
    return evs


def start_order(seq: Sequence[TimedRequest]) -> list[int]:
    """Request indices in the order their starts are processed."""
    return [i for _, kind, i in events(seq) if kind == START]


def pinned_sets(seq: Sequence[TimedRequest]) -> list[frozenset[BlockId]]:
    """One set per start, in start order: the union of the paths of every request in flight
    at that start, including the one starting. At equal times, ends come before starts."""
    pins: Counter[BlockId] = Counter()
    out: list[frozenset[BlockId]] = []
    for _, kind, i in events(seq):
        if kind == START:
            pins.update(seq[i].blocks)
            out.append(frozenset(pins))
        else:
            pins.subtract(seq[i].blocks)
            pins = +pins  # drop the zero counts
    return out


def fits(seq: Sequence[TimedRequest], capacity: int) -> bool:
    """True when no pinned set exceeds the capacity."""
    return all(len(p) <= capacity for p in pinned_sets(seq))
