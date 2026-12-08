"""The prefix cache: resident set, pin counts and an incrementally kept leaf set (plan §2.2
rules 1, 2, 4 and 8; §3.3).

The cache owns the rules, so a policy can never break them: it only ranks the leaves this
class hands out. An evictable leaf is resident, has pin count 0 and has no resident child.

With `holes=True` (stretch B, plan §2.7) rule 2 is dropped: a block may be admitted without its
parent, and every resident block with pin count 0 is evictable. The "leaf" names are kept, and
then mean "evictable block".
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet

from prefixadv.model import BlockId, Universe


class CacheError(RuntimeError):
    """An operation would break a cache rule."""


class PrefixCache:
    def __init__(self, universe: Universe, capacity: int, holes: bool = False) -> None:
        self.universe = universe
        self.capacity = capacity
        self.holes = holes
        self._resident: set[BlockId] = set()
        self._pins: dict[BlockId, int] = {}
        self._resident_children: dict[BlockId, int] = {}
        self._leaves: set[BlockId] = set()

    # --- queries ---------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._resident)

    def __contains__(self, block: object) -> bool:
        return block in self._resident

    @property
    def free(self) -> int:
        return self.capacity - len(self._resident)

    @property
    def resident(self) -> frozenset[BlockId]:
        return frozenset(self._resident)

    @property
    def leaves(self) -> frozenset[BlockId]:
        """Blocks a policy may evict right now."""
        return frozenset(self._leaves)

    @property
    def leaf_view(self) -> AbstractSet[BlockId]:
        """The live leaf set, not a copy: O(1), and it changes as the cache does. Read it, never
        mutate it, and do not keep it past the call it was handed to (the simulator's hot path)."""
        return self._leaves

    def has_leaves(self) -> bool:
        return bool(self._leaves)

    def pin_count(self, block: BlockId) -> int:
        return self._pins.get(block, 0)

    def hit_length(self, blocks: tuple[BlockId, ...]) -> int:
        """How many leading blocks of a request are resident (rule 5)."""
        h = 0
        for b in blocks:
            if b not in self._resident:
                break
            h += 1
        return h

    # --- updates ---------------------------------------------------------------------------

    def _refresh(self, block: BlockId) -> None:
        if (
            block in self._resident
            and self._pins.get(block, 0) == 0
            and (self.holes or self._resident_children[block] == 0)
        ):
            self._leaves.add(block)
        else:
            self._leaves.discard(block)

    def admit(self, block: BlockId) -> None:
        """Make a block resident. Its parent must already be resident (rule 2), unless holes."""
        if block in self._resident:
            raise CacheError(f"block {block} is already resident")
        if self.free <= 0:
            raise CacheError(f"cache is full ({self.capacity} blocks)")
        if self.holes:
            self._resident.add(block)
            self._refresh(block)
            return
        parent = self.universe.parent[block]
        if parent is not None and parent not in self._resident:
            raise CacheError(f"cannot admit block {block} before its parent {parent}")
        self._resident.add(block)
        self._resident_children[block] = 0
        if parent is not None:
            self._resident_children[parent] += 1
            self._leaves.discard(parent)
        self._refresh(block)

    def evict(self, block: BlockId) -> None:
        """Remove an evictable leaf (rule 8), or with holes any unpinned resident block."""
        if block not in self._leaves:
            if block not in self._resident:
                raise CacheError(f"block {block} is not resident")
            if self._pins.get(block, 0) > 0:
                raise CacheError(f"block {block} is pinned")
            raise CacheError(f"block {block} has a resident child, so it is not a leaf")
        self._resident.remove(block)
        self._leaves.remove(block)
        if self.holes:
            return
        del self._resident_children[block]
        parent = self.universe.parent[block]
        if parent is not None:
            self._resident_children[parent] -= 1
            self._refresh(parent)

    def pin(self, block: BlockId) -> None:
        if block not in self._resident:
            raise CacheError(f"cannot pin block {block}: it is not resident")
        self._pins[block] = self._pins.get(block, 0) + 1
        self._leaves.discard(block)

    def unpin(self, block: BlockId) -> None:
        count = self._pins.get(block, 0)
        if count == 0:
            raise CacheError(f"block {block} is not pinned")
        if count == 1:
            del self._pins[block]
        else:
            self._pins[block] = count - 1
        self._refresh(block)

    # --- checking --------------------------------------------------------------------------

    def check_invariants(self) -> None:
        """Recompute everything from scratch and compare. Slow; for tests and debug runs."""
        res = self._resident
        if len(res) > self.capacity:
            raise CacheError(f"{len(res)} blocks resident, capacity {self.capacity}")
        for b in self._pins:
            if b not in res:
                raise CacheError(f"block {b} is pinned but not resident")
        if self.holes:
            want = {b for b in res if self._pins.get(b, 0) == 0}
            if want != self._leaves:
                raise CacheError(
                    f"evictable set is {sorted(self._leaves)}, should be {sorted(want)}"
                )
            return
        for b in res:
            p = self.universe.parent[b]
            if p is not None and p not in res:
                raise CacheError(f"block {b} is resident but its parent {p} is not")
        kids = {b: sum(1 for c in self.universe.children[b] if c in res) for b in res}
        if kids != self._resident_children:
            raise CacheError("resident-child counts are out of date")
        want = {b for b in res if self._pins.get(b, 0) == 0 and kids[b] == 0}
        if want != self._leaves:
            raise CacheError(f"leaf set is {sorted(self._leaves)}, should be {sorted(want)}")
