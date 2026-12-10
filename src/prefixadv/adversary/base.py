"""The Adversary protocol every search method implements (plan §3.2, §6.3).
Owned by Tejas after this stub."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from prefixadv.adversary.objective import RatioResult
from prefixadv.model import BlockId, Instance, TimedRequest, Universe
from prefixadv.policies.base import make_policy


@dataclass(frozen=True)
class Found:
    seq: tuple[TimedRequest, ...]
    result: RatioResult
    method: str
    evaluations: int  # objective calls spent when this was found
    seed: int


class Adversary(Protocol):
    def search(
        self,
        policy_name: str,
        instance: Instance,
        length: int,
        durations: Sequence[int],
        budget: int,
        seed: int,
    ) -> list[Found]: ...


Move = tuple[BlockId, int]  # (the block a request ends at, its duration in ticks)


def alphabet(universe: Universe, durations: Sequence[int]) -> list[Move]:
    """Every move (plan §6.1): any block of the universe, with any allowed duration. Sorted, so
    a seeded search draws the same moves on every machine."""
    if not durations or min(durations) < 1:
        raise ValueError(f"durations must be positive ticks, got {list(durations)}")
    return [(b, d) for b in sorted(universe.parent) for d in sorted(set(durations))]


def build(universe: Universe, moves: Sequence[Move]) -> tuple[TimedRequest, ...]:
    """The timed sequence for these moves: request i is the path to its block, starting at tick
    i and lasting its duration (plan §6.1)."""
    return tuple(
        TimedRequest(universe.path(b), start=i, end=i + d) for i, (b, d) in enumerate(moves)
    )


def require_deterministic(policy_name: str, method: str) -> None:
    """Methods that look at the cache state break the oblivious rule for randomised policies
    (plan §6.2), so they refuse them."""
    if make_policy(policy_name).randomized:
        raise ValueError(
            f"{method} looks at the cache state, so it is invalid for the randomised policy "
            f"{policy_name!r} (plan §6.2: the adversary is oblivious)"
        )


def ranked(found: Sequence[Found], keep: int) -> list[Found]:
    """The `keep` best finds: highest ratio first, then the larger gap, then the earlier find."""
    return sorted(found, key=lambda f: (-f.result.ratio, -f.result.gap, f.evaluations))[:keep]


def block_paths(universe: Universe, moves: Sequence[Move]) -> dict[BlockId, frozenset[BlockId]]:
    """The path of every block the moves end at, computed once for `legal_next`."""
    return {bl: frozenset(universe.path(bl)) for bl, _ in moves}


def legal_next(
    universe: Universe,
    moves: Sequence[Move],
    chosen: Sequence[Move],
    capacity: int,
    paths: dict[BlockId, frozenset[BlockId]] | None = None,
) -> list[Move]:
    """The moves that keep the sequence legal if appended after `chosen`: the new request's
    pinned set (its path plus those of the requests still in flight) stays within the
    capacity. Earlier starts are unaffected, so checking this one start is enough. Pass
    `paths` from `block_paths` when calling this many times."""
    paths = paths if paths is not None else block_paths(universe, moves)
    i = len(chosen)
    pinned: set[BlockId] = set()
    for j, (bl, d) in enumerate(chosen):
        if j + d > i:
            pinned |= paths[bl]
    return [m for m in moves if len(pinned | paths[m[0]]) <= capacity]


def random_legal(
    rng: random.Random,
    universe: Universe,
    moves: Sequence[Move],
    length: int,
    capacity: int,
    start: Sequence[Move] = (),
) -> list[Move] | None:
    """A random sequence of moves that fits, built one move at a time (after `start`, if
    given): each step draws uniformly from the moves that keep the pinned set within the
    capacity at that start.

    This is exact: request i starts after every earlier one, so it can only change the pinned
    sets from its own start on, and those are checked as they are built. With every duration
    1 nothing earlier is still in flight, every move is legal, and this draws exactly as
    `rng.choice(moves)` would. Drawing whole sequences and rejecting illegal ones instead
    almost never succeeds when the cache is small and requests overlap. Returns None if some
    step has no legal move, which cannot happen when every single path fits: the root of the
    latest request still in flight adds no new block."""
    paths = block_paths(universe, moves)
    chosen: list[Move] = list(start)
    while len(chosen) < length:
        legal = legal_next(universe, moves, chosen, capacity, paths)
        if not legal:
            return None
        chosen.append(rng.choice(legal))
    return chosen
