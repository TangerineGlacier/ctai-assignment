"""Amplification: does a found ratio survive repetition, or is it warm-up (plan M4, E4)?

A found sequence is lengthened in two ways, both re-timed by `adversary.base.build` from
(last block, end - start) moves:

- whole: the sequence repeated k times. Durations are first clamped to the end of the sequence
  (`clamp`), which changes no cost of one copy (a request ending after the last start unpins
  nothing anybody sees) and means nothing is in flight across a seam, so the pinned sets of
  every copy equal the original's and the result always fits.
- cycle: the sequence up to the end of a segment moves[j:j+p], then more copies of that
  segment. The head is kept because the state it builds (for LFU, the high counts of blocks
  that are then left idle) can be what makes the segment hurt. A candidate whose seam would
  pin more than K blocks is skipped.

Costs are read at every copy boundary from one run over the longest sequence: a start's cost
depends only on earlier events, so the cost of the first n requests is the cost of the
sequence cut at n, for the policy and for the DP's frontier alike. OPT is the DP, which stays
small on a universe of a few chains.

The headline is the marginal ratio, (P(k2) - P(k1)) / (O(k2) - O(k1)): what each added copy
costs the policy over what it costs OPT. A warm-up effect shows as a marginal ratio of 1.
A single added copy (`marginals`) oscillates, since OPT's misses per copy need not be
constant, so `slope` takes the difference over the second half of the copies. When OPT pays
nothing for the added copies and the policy does, the ratio grows without bound and the slope
is None (`unbounded`).

A randomised policy is run on the fresh seeds of `Objective.reevaluate`, the same seeds at
every boundary, so the marginal costs are paired differences.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_right
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from fractions import Fraction

from prefixadv.adversary.base import Move, build
from prefixadv.adversary.exhaustive import sessions_of
from prefixadv.adversary.objective import FRESH_SEED_START
from prefixadv.model import BlockId, Instance, TimedRequest, Universe
from prefixadv.opt import dp
from prefixadv.policies.base import Policy, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits, pinned_sets, start_order


def moves_of(seq: Sequence[TimedRequest]) -> list[Move]:
    """The moves behind a generated sequence (request i starting at tick i)."""
    if any(r.start != i for i, r in enumerate(seq)):
        raise ValueError("amplification needs a generated sequence: request i starting at tick i")
    return [(r.blocks[-1], r.end - r.start) for r in seq]


def clamp(moves: Sequence[Move]) -> list[Move]:
    """No request outlives the sequence; the cost of every policy and of OPT is unchanged."""
    n = len(moves)
    return [(b, min(d, n - i)) for i, (b, d) in enumerate(moves)]


@dataclass(frozen=True)
class Curve:
    """Cumulative costs at each copy boundary; index 0 is the first copy (or the head)."""

    lengths: tuple[int, ...]  # requests up to each boundary
    policy: tuple[Fraction, ...]  # mean over seeds for randomised policies
    opt: tuple[int, ...]
    seeds: int = 1
    slope_ci95: float = 0.0  # 95% half-width on the policy's added cost over the slope's span

    @property
    def ratios(self) -> tuple[Fraction, ...]:
        return tuple(p / o for p, o in zip(self.policy, self.opt, strict=True))

    @property
    def marginals(self) -> tuple[Fraction | None, ...]:
        """Added policy cost over added OPT cost for each single copy; None if OPT adds 0."""
        return tuple(
            (self.policy[i] - self.policy[i - 1]) / (self.opt[i] - self.opt[i - 1])
            if self.opt[i] > self.opt[i - 1]
            else None
            for i in range(1, len(self.policy))
        )

    @property
    def span(self) -> int:
        """How many copies `slope` is taken over: the second half."""
        return max(1, len(self.policy) // 2)

    @property
    def added_policy(self) -> Fraction:
        return self.policy[-1] - self.policy[-1 - self.span]

    @property
    def added_opt(self) -> int:
        return self.opt[-1] - self.opt[-1 - self.span]

    @property
    def unbounded(self) -> bool:
        """The policy keeps paying over the span and OPT does not."""
        return self.added_opt == 0 and self.added_policy > 0

    @property
    def slope(self) -> Fraction | None:
        """The marginal ratio over the span. None when OPT adds nothing: see `unbounded`.
        When neither adds anything the repeats are free, which is a ratio of 1."""
        if self.added_opt:
            return self.added_policy / self.added_opt
        return None if self.added_policy > 0 else Fraction(1)

    @property
    def rate(self) -> Fraction:
        """The policy's added cost per added request over the span."""
        return self.added_policy / (self.lengths[-1] - self.lengths[-1 - self.span])


def _policy_costs(
    policy_name: str,
    seq: Sequence[TimedRequest],
    instance: Instance,
    lengths: Sequence[int],
    seeds: int,
    first_seed: int,
) -> list[list[int]]:
    """Per seed, the policy's cost of the first n requests for each n in `lengths`."""
    randomized = make_policy(policy_name).randomized
    out = []
    for s in range(first_seed, first_seed + (seeds if randomized else 1)):
        res = simulate(make_policy(policy_name), seq, instance, seed=s if randomized else 0)
        total, at = 0, []
        done = 0
        for n in lengths:
            total += sum(res.per_request_cost[done:n])
            done = n
            at.append(total)
        out.append(at)
    return out


def _opt_costs(
    seq: Sequence[TimedRequest], instance: Instance, lengths: Sequence[int]
) -> list[int]:
    """OPT of the first n requests for each n in `lengths` (generated sequences only)."""
    pins = pinned_sets(seq)
    want = set(lengths)
    frontier = dp.initial_frontier(instance)
    at: dict[int, int] = {}
    for n, (i, pinned) in enumerate(zip(start_order(seq), pins, strict=True), start=1):
        r = seq[i]
        frontier = dp.step(frontier, r.blocks, pinned, instance, r.start, r.end)
        if n in want:
            at[n] = min(frontier.values())
    return [at[n] for n in lengths]


def _curve(
    policy_name: str,
    instance: Instance,
    moves: Sequence[Move],
    lengths: Sequence[int],
    seeds: int,
    first_seed: int,
    opt: Sequence[int] | None = None,
) -> Curve:
    seq = build(instance.universe, moves)
    per_seed = _policy_costs(policy_name, seq, instance, lengths, seeds, first_seed)
    n = len(per_seed)
    means = tuple(Fraction(sum(col), n) for col in zip(*per_seed))
    opts = tuple(opt if opt is not None else _opt_costs(seq, instance, lengths))
    ci = 0.0
    if n > 1:
        span = max(1, len(lengths) // 2)
        diffs = [c[-1] - c[-1 - span] for c in per_seed]
        ci = 1.96 * statistics.stdev(diffs) / math.sqrt(n)
    return Curve(tuple(lengths), means, opts, n, ci)


def whole(
    policy_name: str,
    instance: Instance,
    moves: Sequence[Move],
    copies: int,
    seeds: int = 200,
    first_seed: int = FRESH_SEED_START,
) -> Curve:
    """The sequence repeated 1 .. `copies` times."""
    if copies < 2:
        raise ValueError("amplification needs at least 2 copies")
    one = clamp(moves)
    p = len(one)
    return _curve(
        policy_name, instance, one * copies, [p * k for k in range(1, copies + 1)],
        seeds, first_seed,
    )  # fmt: skip


def cycle_moves(moves: Sequence[Move], start: int, period: int, copies: int) -> list[Move]:
    """moves[:start + period] followed by copies - 1 more of moves[start:start + period]."""
    if period < 1 or start < 0 or start + period > len(moves):
        raise ValueError(f"segment [{start}, {start + period}) is outside the sequence")
    return list(moves[: start + period]) + list(moves[start : start + period]) * (copies - 1)


def cycle_lengths(start: int, period: int, copies: int) -> list[int]:
    return [start + period * k for k in range(1, copies + 1)]


def cycle(
    policy_name: str,
    instance: Instance,
    moves: Sequence[Move],
    start: int,
    period: int,
    copies: int,
    seeds: int = 200,
    first_seed: int = FRESH_SEED_START,
) -> Curve | None:
    """The head up to the segment's end, then the segment repeated; `copies` counts the one in
    the head. None if the repeated form pins more than the capacity somewhere."""
    full = cycle_moves(moves, start, period, copies)
    if not fits(build(instance.universe, full), instance.capacity):
        return None
    return _curve(
        policy_name, instance, full, cycle_lengths(start, period, copies), seeds, first_seed
    )


def canonical(universe: Universe, moves: Sequence[Move]) -> tuple[tuple[int, int, int], ...]:
    """The moves with sessions renamed in order of first appearance, as (session, depth,
    duration); shared-prefix blocks are session -1. Equal results are the same sequence up to
    relabelling. A universe without the session symmetry keeps its block ids."""
    session = sessions_of(universe)
    if session is None:
        return tuple((b, universe.depth[b], d) for b, d in moves)
    names: dict[int, int] = {}
    return tuple(
        (names.setdefault(session[b], len(names)) if b in session else -1, universe.depth[b], d)
        for b, d in moves
    )


def segments(
    universe: Universe,
    moves: Sequence[Move],
    max_period: int,
    min_period: int = 2,
    relabel: bool = True,
) -> list[tuple[int, int]]:
    """(start, period) of the distinct candidate cycles, the earliest occurrence of each. With
    `relabel`, segments that differ only by renaming sessions or rotating the cycle are one;
    without it only identical segments are, which matters when the head's state outlives the
    repeats (LFU's counts) and so which sessions the segment names is not arbitrary."""
    seen: set[tuple] = set()
    out = []
    for p in range(min_period, min(max_period, len(moves)) + 1):
        for j in range(len(moves) - p + 1):
            seg = list(moves[j : j + p])
            if relabel:
                key = min(canonical(universe, seg[r:] + seg[:r]) for r in range(p))
            else:
                key = tuple(seg)
            if key not in seen:
                seen.add(key)
                out.append((j, p))
    return out


@dataclass(frozen=True)
class Cycle:
    start: int
    period: int
    curve: Curve


def _score(curve: Curve) -> tuple[int, Fraction]:
    """Unbounded cycles first, by the cost they add per request; then by marginal ratio."""
    slope = curve.slope
    return (1, curve.rate) if slope is None else (0, slope)


# Policies whose steady state under a repeated cycle does not depend on what the head left
# behind: once the cycle is resident nothing old holds a slot for good, and session names are
# arbitrary. LFU is not one (stale counts). A policy not listed is treated like LFU.
FORGETS_HEAD = frozenset({"lru", "fifo", "cost_aware", "random", "random_leaf"})


class _Furthest(Policy):
    """Offline, for screening only: evict the leaf whose next use is furthest ahead. It is not
    optimal for a prefix tree with depth costs, so its cost is an upper bound on OPT's."""

    name = "furthest"
    randomized = False

    def __init__(self, seq: Sequence[TimedRequest]) -> None:
        self._uses: dict[BlockId, list[int]] = {}
        for t, r in enumerate(seq):
            for b in r.blocks:
                self._uses.setdefault(b, []).append(t)

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        pass

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        pass

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        def key(b: BlockId) -> tuple[int, int, BlockId]:
            uses = self._uses[b]
            i = bisect_right(uses, t)
            return (uses[i] if i < len(uses) else len(self._uses) + 10**9, self._depth[b], b)

        return max(leaves, key=key)

    def on_evict(self, block: BlockId) -> None:
        pass

    def clone(self) -> _Furthest:
        return self


def best_cycle(
    policy_name: str,
    instance: Instance,
    moves: Sequence[Move],
    *,
    max_period: int = 16,
    screen_copies: int = 8,
    copies: int = 24,
    shortlist: int = 25,
    seeds: int = 200,
    screen_seeds: int = 4,
) -> Cycle | None:
    """The segment whose repetition sustains the highest marginal ratio found.

    Two stages. Every distinct segment is screened over `screen_copies` copies against a
    furthest-next-use eviction in place of OPT (randomised policies on seeds 0.., never the
    fresh ones). The best `shortlist` are then measured against the exact DP over `copies`,
    and the winner is run on the fresh seeds. None if no segment keeps costing the policy
    anything. This searches the segments of one sequence with a heuristic screen, so it is a
    lower bound on what repetition can sustain, not the maximum."""
    uni = instance.universe
    forgets = policy_name in FORGETS_HEAD
    screened: list[tuple[tuple[int, Fraction], int, int]] = []
    for j, p in segments(uni, moves, max_period, relabel=forgets):
        seq = build(uni, cycle_moves(moves, j, p, screen_copies))
        if not fits(seq, instance.capacity):
            continue
        lengths = cycle_lengths(j, p, screen_copies)
        footprint = {b for bl, _ in moves[j : j + p] for b in uni.path(bl)}
        fitting = len(footprint) <= instance.capacity and instance.reuse == "immediate"
        if fitting and forgets:
            continue  # nothing is evicted once the cycle is resident
        per_seed = _policy_costs(policy_name, seq, instance, lengths, screen_seeds, 0)
        span = screen_copies // 2
        if all(c[-1] == c[-1 - span] for c in per_seed):
            continue  # the repeats are free for the policy
        res = simulate(_Furthest(seq), seq, instance)
        offline = [sum(res.per_request_cost[:n]) for n in lengths]
        means = tuple(Fraction(sum(col), len(per_seed)) for col in zip(*per_seed))
        curve = Curve(tuple(lengths), means, tuple(offline), len(per_seed))
        screened.append((_score(curve), j, p))
    screened.sort(key=lambda s: (-s[0][0], -s[0][1], s[2], s[1]))
    best: Cycle | None = None
    for _, j, p in screened[:shortlist]:
        curve = cycle(
            policy_name, instance, moves, j, p, copies, screen_seeds, first_seed=0
        )
        if curve is None or curve.added_policy <= 0:
            continue
        if best is None or _score(curve) > _score(best.curve):
            best = Cycle(j, p, curve)
    if best is None or not make_policy(policy_name).randomized:
        return best
    final = cycle(policy_name, instance, moves, best.start, best.period, copies, seeds)
    return None if final is None else Cycle(best.start, best.period, final)
