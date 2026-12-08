"""Core data types: blocks, requests, cost models, universes and instances (plan §3.2)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

BlockId = int
Request = tuple[BlockId, ...]  # prefix order, shallowest first

REUSE_MODES = ("immediate", "delayed")


@dataclass(frozen=True)
class TimedRequest:
    blocks: Request
    start: int  # integer ticks; traces are converted on load
    end: int  # end > start
    output_length: int = 0  # used only by stretch A
    user: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if not self.blocks:
            raise ValueError("a request needs at least one block")
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be after start ({self.start})")


@dataclass(frozen=True)
class CostModel:
    """Recompute cost of a missed block at depth d: c(d) = a + b * d (plan §2.3).
    Integer a and b keep every cost, and so every ratio, exact."""

    a: int = 1
    b: int = 0

    def cost(self, depth: int) -> int:
        """Cost of missing the block at this 1-based depth."""
        if depth < 1:
            raise ValueError(f"depth is 1-based, got {depth}")
        return self.a + self.b * depth

    @staticmethod
    def parse(spec: str) -> CostModel:
        """Build from "uniform" or "linear:A,B". ("table:FILE" is not supported yet.)"""
        if spec == "uniform":
            return CostModel(1, 0)
        if spec.startswith("linear:"):
            parts = spec.removeprefix("linear:").split(",")
            if len(parts) != 2:
                raise ValueError(f"expected linear:A,B, got {spec!r}")
            a, b = (int(p) for p in parts)
            return CostModel(a, b)
        raise ValueError(f"unknown cost model {spec!r}; use 'uniform' or 'linear:A,B'")


@dataclass(frozen=True)
class Universe:
    """The prefix tree every request walks down. Roots have parent None and depth 1.

    The dict fields make the default dataclass hash fail, so equality and hashing go through
    a sorted tuple of (block, parent) pairs instead. That lets an Instance be a dict key."""

    parent: dict[BlockId, BlockId | None]
    depth: dict[BlockId, int]

    def __post_init__(self) -> None:
        if self.parent.keys() != self.depth.keys():
            raise ValueError("parent and depth must cover the same blocks")
        for b, p in self.parent.items():
            want = 1 if p is None else self.depth.get(p, 0) + 1
            if p is not None and p not in self.parent:
                raise ValueError(f"block {b} has unknown parent {p}")
            if self.depth[b] != want:
                raise ValueError(f"block {b} has depth {self.depth[b]}, expected {want}")

    @cached_property
    def _key(self) -> tuple[tuple[BlockId, BlockId | None], ...]:
        return tuple(sorted(self.parent.items(), key=lambda kv: kv[0]))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Universe):
            return NotImplemented
        return self._key == other._key

    @cached_property
    def children(self) -> dict[BlockId, tuple[BlockId, ...]]:
        """Children of every block, sorted by id."""
        kids: dict[BlockId, list[BlockId]] = {b: [] for b in self.parent}
        for b, p in self.parent.items():
            if p is not None:
                kids[p].append(b)
        return {b: tuple(sorted(c)) for b, c in kids.items()}

    def __len__(self) -> int:
        return len(self.parent)

    def path(self, block: BlockId) -> Request:
        """The request that ends at this block: its ancestors, shallowest first, then itself."""
        out: list[BlockId] = []
        cur: BlockId | None = block
        while cur is not None:
            out.append(cur)
            cur = self.parent[cur]
        return tuple(reversed(out))

    def is_path(self, blocks: Request) -> bool:
        """True when the blocks start at a root and each one is the parent of the next."""
        if not blocks or blocks[0] not in self.parent or self.parent[blocks[0]] is not None:
            return False
        return all(self.parent.get(b) == p for p, b in pairwise(blocks))

    @staticmethod
    def chains(sessions: int, depth: int, shared: int = 0) -> Universe:
        """`sessions` chains of length `depth` hanging off a shared prefix of length `shared`.

        Ids are deterministic: the shared prefix is 0..shared-1, then session i owns
        shared + i*depth .. shared + (i+1)*depth - 1, shallowest first."""
        if sessions < 1 or depth < 1 or shared < 0:
            raise ValueError("need sessions >= 1, depth >= 1 and shared >= 0")
        parent: dict[BlockId, BlockId | None] = {}
        dep: dict[BlockId, int] = {}
        for i in range(shared):
            parent[i] = i - 1 if i > 0 else None
            dep[i] = i + 1
        for s in range(sessions):
            for j in range(depth):
                b = shared + s * depth + j
                if j > 0:
                    parent[b] = b - 1
                else:
                    parent[b] = shared - 1 if shared > 0 else None
                dep[b] = shared + j + 1
        return Universe(parent, dep)


@dataclass(frozen=True)
class Instance:
    universe: Universe
    capacity: int
    cost: CostModel
    reuse: str = "immediate"  # "immediate" is version 1, "delayed" is version 2
    holes: bool = False  # stretch B (plan §2.7): drop rule 2, any unpinned block may be evicted

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {self.capacity}")
        if self.reuse not in REUSE_MODES:
            raise ValueError(f"reuse must be one of {REUSE_MODES}, got {self.reuse!r}")
