"""The Policy protocol and the name registry (plan §3.2, §4). Owned by Tejas after this stub."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Protocol

from prefixadv.model import BlockId, Instance, TimedRequest


class Policy(Protocol):
    """An online rule that picks which leaf to evict. It only ranks leaves; the simulator owns
    the cache, so a policy never mutates it. Subclass this explicitly to inherit the on_end no-op."""

    name: str
    randomized: bool

    def reset(self, instance: Instance, seed: int) -> None: ...

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None: ...

    def on_admit(self, t: int, block: BlockId, depth: int) -> None: ...

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId: ...

    def on_evict(self, block: BlockId) -> None: ...

    def on_end(self, t: int, request: TimedRequest) -> None:
        """Optional hook; the default does nothing."""

    def clone(self) -> Policy: ...  # needed by beam search and MCTS


_REGISTRY: dict[str, Callable[[], Policy]] = {}


def register(name: str) -> Callable[[Callable[[], Policy]], Callable[[], Policy]]:
    """Class decorator: `@register("lru")` makes the policy available by name."""
    raise NotImplementedError


def make_policy(name: str) -> Policy:
    """A fresh policy by its registered name. Unknown names raise, listing the known ones."""
    raise NotImplementedError


def available() -> list[str]:
    """Registered policy names, sorted."""
    raise NotImplementedError
