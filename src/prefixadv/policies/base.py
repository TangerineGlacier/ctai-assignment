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

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        """Holes only (stretch B): a hit on a block past the request's first miss, which
        on_start's hit_len does not cover. Called after on_start, before any eviction.
        A policy must define it to run with holes; the simulator refuses one that does not."""
        raise NotImplementedError(f"policy {self.name!r} does not support holes")

    def clone(self) -> Policy: ...  # needed by beam search and MCTS


_REGISTRY: dict[str, Callable[[], Policy]] = {}


def register(name: str) -> Callable[[Callable[[], Policy]], Callable[[], Policy]]:
    """Class decorator: `@register("lru")` makes the policy available by name."""

    def deco(factory: Callable[[], Policy]) -> Callable[[], Policy]:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"a policy named {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def make_policy(name: str) -> Policy:
    """A fresh policy by its registered name. Unknown names raise, listing the known ones."""
    _load_builtin_policies()
    if name not in _REGISTRY:
        known = ", ".join(available()) or "none registered yet"
        raise KeyError(f"unknown policy {name!r}; known policies: {known}")
    return _REGISTRY[name]()


def available() -> list[str]:
    """Registered policy names, sorted."""
    _load_builtin_policies()
    return sorted(_REGISTRY)


_builtins_loaded = False


def _load_builtin_policies() -> None:
    """Import every module in prefixadv.policies so their @register calls run. Only the first
    call scans the package: the scan reads the disk, and searches call make_policy once per
    evaluation."""
    global _builtins_loaded
    if _builtins_loaded:
        return
    import importlib
    import pkgutil

    import prefixadv.policies as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name != "base":
            importlib.import_module(f"prefixadv.policies.{mod.name}")
    _builtins_loaded = True
