"""State-space DP for OPT, version 1 (plan §5.1).

The state is the resident set. The frontier maps each state reachable so far to the cheapest
cost of reaching it, starting from {empty set: 0}. One step per start event, in start order:

    for each state S: pay c(d) for the blocks of the request P not in S,
    U = S | P; if |U| <= K the successor is U, otherwise every way to get back down to K by
    removing unpinned leaves one at a time.

End events change no state; they only shrink the pinned sets that later starts see, and those
come precomputed from `timing.pinned_sets`. Evicting only when space is needed loses nothing
(the exchange argument; `brute_opt(lazy=False)` checks it in the tests).

With `instance.holes` (stretch B, plan §5.7) the state may be any set of at most K blocks, every
non-resident block of the request is paid for, and any unpinned block may be evicted. The
frontier grows much faster, so use it on tiny cases only.

`step` is exposed on its own so search methods can keep a frontier per search node and extend it
one request at a time.

Version 2 (`instance.reuse == "delayed"`, docs/delayed_reuse.md): a state is the resident set
plus the ready time of each pending block, and `step` needs the request's start and end. A
block is a hit only when resident and ready (ready at its time or earlier, rule 12). Pending
blocks are pinned, so the extra state is a subset of the pinned set and stays small.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from itertools import combinations

from prefixadv.model import BlockId, Instance, Request, TimedRequest, Universe
from prefixadv.timing import pinned_sets, start_order

State = frozenset[BlockId]
Pending = frozenset[tuple[BlockId, int]]  # (block, ready time) for each pending block
Frontier = dict  # State -> cost; with delayed reuse, (State, Pending) -> cost


def initial_frontier(instance: Instance | None = None) -> Frontier:
    if instance is not None and instance.reuse == "delayed":
        return {(frozenset(), frozenset()): 0}
    return {frozenset(): 0}


def _shrink(
    state: State, excess: int, pinned: Collection[BlockId], universe: Universe, holes: bool
) -> set[State] | list[State]:
    """Every subset of `state` with `excess` fewer blocks that keeps `pinned` and, without
    holes, stays prefix-closed.

    Without holes, blocks go one unpinned leaf at a time, level by level with duplicates merged,
    so each subset is generated once per level instead of once per removal order. With holes
    any `excess` unpinned blocks may go, so the subsets are plain combinations."""
    if holes:
        free = sorted(b for b in state if b not in pinned)
        return [state.difference(gone) for gone in combinations(free, excess)]
    children = universe.children
    level = {state}
    for _ in range(excess):
        nxt: set[State] = set()
        for s in level:
            for b in s:
                if b in pinned or any(c in s for c in children[b]):
                    continue
                nxt.add(s - {b})
        level = nxt
    return level


def step(
    frontier: Frontier,
    request: Request,
    pinned: Collection[BlockId],
    instance: Instance,
    start: int | None = None,
    end: int | None = None,
) -> Frontier:
    """The frontier after one more start. `pinned` is that start's pinned set, which must
    contain the request's blocks and fit in the capacity. With delayed reuse, `start` and
    `end` are the request's times and the frontier must come from `initial_frontier(instance)`."""
    uni, k, cost, holes = instance.universe, instance.capacity, instance.cost, instance.holes
    if len(pinned) > k:
        raise ValueError(f"pinned set of {len(pinned)} blocks exceeds the capacity {k}")
    miss_cost = [cost.cost(d) for d in range(1, len(request) + 1)]
    if instance.reuse == "delayed":
        if start is None or end is None:
            raise ValueError("delayed reuse needs the request's start and end")
        if holes:
            raise ValueError("delayed reuse is defined for prefix-closed caches only (rule 14)")
        return _step_delayed(frontier, request, pinned, uni, k, miss_cost, start, end)
    out: Frontier = {}
    for s, c in frontier.items():
        if holes:
            missing = [i for i, b in enumerate(request) if b not in s]
            paid = c + sum(miss_cost[i] for i in missing)
            u = s.union(request[i] for i in missing) if missing else s
        else:
            h = 0
            while h < len(request) and request[h] in s:
                h += 1
            paid = c + sum(miss_cost[h:])
            u = s.union(request[h:]) if h < len(request) else s
        succ = (u,) if len(u) <= k else _shrink(u, len(u) - k, pinned, uni, holes)
        for t in succ:
            if paid < out.get(t, paid + 1):
                out[t] = paid
    return out


def _step_delayed(
    frontier: Frontier,
    request: Request,
    pinned: Collection[BlockId],
    uni: Universe,
    k: int,
    miss_cost: list[int],
    start: int,
    end: int,
) -> Frontier:
    out: Frontier = {}
    for (s, pending), c in frontier.items():
        ready_at = {b: r for b, r in pending if r > start}  # the rest are ready now (rule 12)
        h = 0
        while h < len(request) and request[h] in s and request[h] not in ready_at:
            h += 1
        paid = c + sum(miss_cost[h:])
        for b in request[h:]:  # rules 10 and 11
            if b in ready_at:
                ready_at[b] = min(ready_at[b], end)
            elif b not in s:
                ready_at[b] = end
        u = s.union(request[h:]) if h < len(request) else s
        key_pending = frozenset(ready_at.items())
        succ = (u,) if len(u) <= k else _shrink(u, len(u) - k, pinned, uni, False)
        for t in succ:  # pending blocks are pinned, so every successor keeps them
            key = (t, key_pending)
            if paid < out.get(key, paid + 1):
                out[key] = paid
    return out


def opt_cost(seq: Sequence[TimedRequest], instance: Instance) -> int:
    """OPT by the DP. Raises ValueError if some pinned set exceeds the capacity."""
    pins = pinned_sets(seq)
    for i, p in enumerate(pins):
        if len(p) > instance.capacity:
            raise ValueError(
                f"start {i} pins {len(p)} blocks, more than the capacity {instance.capacity}"
            )
    frontier = initial_frontier(instance)
    for idx, pinned in zip(start_order(seq), pins):
        r = seq[idx]
        frontier = step(frontier, r.blocks, pinned, instance, r.start, r.end)
    return min(frontier.values())
