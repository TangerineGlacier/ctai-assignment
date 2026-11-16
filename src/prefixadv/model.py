"""Core data types: blocks, requests, cost models, universes and instances (plan §3.2)."""

from __future__ import annotations

from dataclasses import dataclass

BlockId = int
Request = tuple[BlockId, ...]  # prefix order, shallowest first


@dataclass(frozen=True)
class TimedRequest:
    blocks: Request
    start: int  # integer ticks; traces are converted on load
    end: int  # end > start
    output_length: int = 0  # used only by stretch A
    user: int = 0


@dataclass(frozen=True)
class CostModel:
    """Recompute cost of a missed block at depth d: c(d) = a + b * d (plan §2.3)."""

    a: int = 1
    b: int = 0

    def cost(self, depth: int) -> int:
        """Cost of missing the block at this 1-based depth."""
        raise NotImplementedError

    @staticmethod
    def parse(spec: str) -> CostModel:
        """Build from "uniform" or "linear:A,B"."""
        raise NotImplementedError


@dataclass(frozen=True)
class Universe:
    """The prefix tree every request walks down. Roots have parent None."""

    parent: dict[BlockId, BlockId | None]
    depth: dict[BlockId, int]

    def path(self, block: BlockId) -> Request:
        """The request that ends at this block: its ancestors, shallowest first, then itself."""
        raise NotImplementedError

    @staticmethod
    def chains(sessions: int, depth: int, shared: int = 0) -> Universe:
        """`sessions` chains of length `depth` hanging off a shared prefix of length `shared`."""
        raise NotImplementedError


@dataclass(frozen=True)
class Instance:
    universe: Universe
    capacity: int
    cost: CostModel
    reuse: str = "immediate"  # "immediate" is version 1, "delayed" is version 2
