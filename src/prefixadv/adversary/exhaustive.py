"""exhaustive: score every legal sequence, up to relabelling the sessions (plan §6.3, ground
truth for short lengths).

A depth-first search over moves builds every sequence that keeps the pinned set within the
capacity (plan §6.1), skipping illegal moves rather than scoring them. Sessions of a chains
universe are interchangeable, so a sequence and the same sequence with sessions renamed have
the same OPT, and the same cost for every deterministic policy. The search therefore keeps
one sequence per relabelling class: sessions must first appear in index order (the first
session requested is session 0, the next new one session 1, and so on). Moves into the shared
prefix touch no session and are always allowed. This divides the count by about m! for m
sessions.

Durations have a second symmetry. A request that ends after the last start affects nothing,
since an end only unpins blocks for later starts. So at position i of n, every duration of
n - i or more is equivalent, and only the shortest of those is tried. On the last request
only the shortest duration is tried at all.

Why relabelling cannot change a deterministic policy's cost: every policy breaks ties by
block id only after last access, admission time or access count, and two leaves of different
sessions never agree on those, because each start event is one request on one session's path.
tests/test_exhaustive.py checks this on random sequences. For randomised policies a renamed
sequence draws different leaves on the same seed, so the pruning is exact only in
expectation; with few search seeds, a renamed copy could score slightly differently.

The universe's symmetry is found from its shape: the sessions are the children of the one
node (or of the root) where the tree branches, and they are interchangeable when every one is
a chain of the same depth, as in `Universe.chains`. Any other universe is searched without
pruning.

`budget` is a cap, not a target: the search first counts the sequences it would score and
raises ValueError if there are more than `budget`, so a run never stops half-way with a
misleading "best". The count is cheap next to scoring; `count` exposes it for choosing
instances. The seed is unused: the result does not depend on it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from prefixadv.adversary.base import Found, Move, alphabet, block_paths, build, legal_next, ranked
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import BlockId, Instance, Universe


def sessions_of(universe: Universe) -> dict[BlockId, int] | None:
    """{block: session index} for the interchangeable sessions, shared-prefix blocks left out;
    None if the universe has no such symmetry (fewer than two sessions, or sessions that are
    not chains of one depth)."""
    children: dict[BlockId | None, list[BlockId]] = {}
    for b, p in universe.parent.items():
        children.setdefault(p, []).append(b)
    branching = [p for p, kids in children.items() if len(kids) > 1]
    if len(branching) != 1:
        return None
    heads = sorted(children[branching[0]])
    out: dict[BlockId, int] = {}
    lengths = set()
    for i, head in enumerate(heads):
        b, n = head, 0
        while True:
            out[b] = i
            n += 1
            kids = children.get(b, [])
            if not kids:
                break
            if len(kids) > 1:
                return None
            b = kids[0]
        lengths.add(n)
    if len(lengths) != 1 or len(out) + _prefix_len(universe, branching[0]) != len(universe):
        return None
    return out


def _prefix_len(universe: Universe, node: BlockId | None) -> int:
    return 0 if node is None else universe.depth[node]


def sequences(
    instance: Instance, length: int, durations: Sequence[int]
) -> Iterator[list[Move]]:
    """Every legal move sequence of `length`, one per relabelling class, in a fixed order."""
    uni, k = instance.universe, instance.capacity
    moves = alphabet(uni, durations)
    paths = block_paths(uni, moves)
    session = sessions_of(uni) or {}
    durs = sorted(set(durations))
    # Per position, the durations worth trying: those ending before the last start, and the
    # shortest one that does not.
    useful = [
        {d for d in durs if d < length - i} | {min((d for d in durs if d >= length - i),
                                                   default=durs[-1])}
        for i in range(length)
    ]  # fmt: skip
    chosen: list[Move] = []

    def walk(used: int) -> Iterator[list[Move]]:
        if len(chosen) == length:
            yield list(chosen)
            return
        allowed = useful[len(chosen)]
        for m in legal_next(uni, moves, chosen, k, paths):
            if m[1] not in allowed:
                continue  # it ends after the last start, like a shorter one already tried
            s = session.get(m[0])
            if s is not None and s > used:
                continue  # a new session must be the lowest unused one
            chosen.append(m)
            yield from walk(used + 1 if s == used else used)
            chosen.pop()

    if length >= 1:
        yield from walk(0)


def count(instance: Instance, length: int, durations: Sequence[int]) -> int:
    """How many sequences `Exhaustive` would score."""
    return sum(1 for _ in sequences(instance, length, durations))


class Exhaustive:
    method = "exhaustive"

    def __init__(self, keep: int = 10, seeds: int = 1, opt: OptSolver | None = None) -> None:
        self.keep = keep
        self.seeds = seeds  # policy seeds per evaluation, for randomised policies
        self.opt = opt

    def search(
        self,
        policy_name: str,
        instance: Instance,
        length: int,
        durations: Sequence[int],
        budget: int,
        seed: int,
    ) -> list[Found]:
        total = count(instance, length, durations)
        if total > budget:
            raise ValueError(
                f"exhaustive search needs {total} evaluations, more than the budget {budget}"
            )
        uni = instance.universe
        objective = Objective(policy_name, instance, self.seeds, self.opt)
        best: list[Found] = []
        for moves in sequences(instance, length, durations):
            seq = build(uni, moves)
            found = Found(seq, objective(seq), self.method, objective.evaluations, seed)
            best = ranked([*best, found], self.keep)
        return best
