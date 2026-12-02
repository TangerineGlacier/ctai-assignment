"""State-space DP for OPT, version 1 (plan §5.1).

The state is the resident set. The frontier maps each state reachable so far to the cheapest
cost of reaching it, starting from {empty set: 0}. One step per start event, in start order:

    for each state S: pay c(d) for the blocks of the request P not in S,
    U = S | P; if |U| <= K the successor is U, otherwise every way to get back down to K by
    removing unpinned leaves one at a time.

End events change no state; they only shrink the pinned sets that later starts see, and those
come precomputed from `timing.pinned_sets`. Evicting only when space is needed loses nothing
(the exchange argument; `brute_opt(lazy=False)` checks it in the tests).

`step` is exposed on its own so search methods can keep a frontier per search node and extend it
one request at a time.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from prefixadv.model import BlockId, Instance, Request, TimedRequest, Universe
from prefixadv.timing import pinned_sets, start_order

State = frozenset[BlockId]
Frontier = dict[State, int]


def initial_frontier() -> Frontier:
    return {frozenset(): 0}


def _shrink(
    state: State, excess: int, pinned: Collection[BlockId], universe: Universe
) -> set[State]:
    """Every prefix-closed subset of `state` with `excess` fewer blocks that keeps `pinned`.

    Removed one unpinned leaf at a time, level by level with duplicates merged, so each subset
    is generated once per level instead of once per removal order."""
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
    frontier: Frontier, request: Request, pinned: Collection[BlockId], instance: Instance
) -> Frontier:
    """The frontier after one more start. `pinned` is that start's pinned set, which must
    contain the request's blocks and fit in the capacity."""
    uni, k, cost = instance.universe, instance.capacity, instance.cost
    if len(pinned) > k:
        raise ValueError(f"pinned set of {len(pinned)} blocks exceeds the capacity {k}")
    miss_cost = [cost.cost(d) for d in range(1, len(request) + 1)]
    out: Frontier = {}
    for s, c in frontier.items():
        h = 0
        while h < len(request) and request[h] in s:
            h += 1
        paid = c + sum(miss_cost[h:])
        u = s.union(request[h:]) if h < len(request) else s
        succ = (u,) if len(u) <= k else _shrink(u, len(u) - k, pinned, uni)
        for t in succ:
            if paid < out.get(t, paid + 1):
                out[t] = paid
    return out


def opt_cost(seq: Sequence[TimedRequest], instance: Instance) -> int:
    """OPT by the DP. Raises ValueError if some pinned set exceeds the capacity."""
    pins = pinned_sets(seq)
    for i, p in enumerate(pins):
        if len(p) > instance.capacity:
            raise ValueError(
                f"start {i} pins {len(p)} blocks, more than the capacity {instance.capacity}"
            )
    frontier = initial_frontier()
    for idx, pinned in zip(start_order(seq), pins):
        frontier = step(frontier, seq[idx].blocks, pinned, instance)
    return min(frontier.values())
