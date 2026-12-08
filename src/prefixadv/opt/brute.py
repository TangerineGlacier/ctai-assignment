"""Brute-force OPT: try every legal eviction at every start (plan §5.5). Tiny inputs only.

Deliberately independent of the DP: it works out which requests are in flight straight from
the start and end times instead of using `timing.pinned_sets`, and removes victims one leaf at
a time, as the simulator does. Memoising on (start index, resident set) keeps it usable up to
about 8 requests without changing what it explores.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

from prefixadv.model import BlockId, Instance, TimedRequest


def _start_order(seq: Sequence[TimedRequest]) -> list[int]:
    """Starts by time, then file order (rule 3)."""
    return sorted(range(len(seq)), key=lambda i: (seq[i].start, i))


def _in_flight(seq: Sequence[TimedRequest], order: list[int], step: int) -> list[int]:
    """Requests in flight at the `step`-th start, including the one starting. Ends come before
    starts at equal times, so a request ending exactly then is not in flight."""
    now = order[step]
    t = seq[now].start
    started = set(order[: step + 1])
    return [j for j in started if seq[j].end > t]


def brute_opt(seq: Sequence[TimedRequest], instance: Instance, lazy: bool = True) -> int:
    """Cheapest schedule over every sequence of leaf evictions. Raises ValueError when some
    pinned set exceeds the capacity (rule 9 would apply, and OPT is not defined for that).

    `lazy=True` follows rule 8: evict only at a start and only as much as space needs.
    `lazy=False` may also evict any further unpinned leaves at every start. The two agree
    (the exchange argument of plan §5.1); tests check that.

    With `instance.holes` (stretch B) any unpinned block may be evicted, not only a leaf.

    With `instance.reuse == "delayed"` (version 2, rules 5' and 10-13 in docs/delayed_reuse.md)
    the state also carries each pending block's ready time; a block is a hit only once ready."""
    uni, k, cost, holes = instance.universe, instance.capacity, instance.cost, instance.holes
    delayed = instance.reuse == "delayed"
    if delayed and holes:
        raise ValueError("delayed reuse is defined for prefix-closed caches only (rule 14)")
    order = _start_order(seq)
    pins: list[frozenset[BlockId]] = []
    for step in range(len(order)):
        pinned = frozenset(b for j in _in_flight(seq, order, step) for b in seq[j].blocks)
        if len(pinned) > k:
            raise ValueError(f"start {step} pins {len(pinned)} blocks, more than the capacity {k}")
        pins.append(pinned)

    def shrink(state: frozenset[BlockId], pinned: frozenset[BlockId]) -> set[frozenset[BlockId]]:
        """Every state reachable by evicting one unpinned leaf at a time down to K blocks
        (or, when not lazy, to any size at most K). A depth-first walk over single evictions
        that skips states already seen, so it costs the number of states, not of orders."""
        out: set[frozenset[BlockId]] = set()
        seen = {state}
        todo = [state]
        while todo:
            cur = todo.pop()
            if len(cur) <= k:
                out.add(cur)
                if lazy:
                    continue
            for b in cur:
                if b in pinned or (not holes and any(c in cur for c in uni.children[b])):
                    continue
                nxt = cur - {b}
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return out

    @cache
    def go_delayed(
        step: int, state: frozenset[BlockId], pending: frozenset[tuple[BlockId, int]]
    ) -> int:
        if step == len(order):
            return 0
        req = seq[order[step]]
        ready_at = {b: r for b, r in pending if r > req.start}  # rule 12: ready at r means r too
        h = 0
        while h < len(req.blocks) and req.blocks[h] in state and req.blocks[h] not in ready_at:
            h += 1
        paid = sum(cost.cost(d) for d in range(h + 1, len(req.blocks) + 1))
        for b in req.blocks[h:]:  # rules 10 and 11
            if b in ready_at:
                ready_at[b] = min(ready_at[b], req.end)
            elif b not in state:
                ready_at[b] = req.end
        best = None
        for s in shrink(state | set(req.blocks), pins[step]):
            if any(b not in s for b in ready_at):
                raise AssertionError("a pending block was evicted, but it should be pinned")
            c = go_delayed(step + 1, s, frozenset(ready_at.items()))
            best = c if best is None or c < best else best
        assert best is not None
        return paid + best

    @cache
    def go(step: int, state: frozenset[BlockId]) -> int:
        if step == len(order):
            return 0
        blocks = seq[order[step]].blocks
        # every block not resident is paid for; without holes that is exactly the suffix
        # after the hit length, because the resident set is prefix-closed
        paid = sum(cost.cost(d) for d, b in enumerate(blocks, start=1) if b not in state)
        return paid + min(go(step + 1, s) for s in shrink(state | set(blocks), pins[step]))

    if delayed:
        return go_delayed(0, frozenset(), frozenset())
    return go(0, frozenset())
