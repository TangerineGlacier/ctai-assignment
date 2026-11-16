"""The Adversary protocol every search method implements (plan §3.2, §6.3).
Owned by Tejas after this stub."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from prefixadv.adversary.objective import RatioResult
from prefixadv.model import Instance, TimedRequest


@dataclass(frozen=True)
class Found:
    seq: tuple[TimedRequest, ...]
    result: RatioResult
    method: str
    evaluations: int  # objective calls spent when this was found
    seed: int


class Adversary(Protocol):
    def search(
        self,
        policy_name: str,
        instance: Instance,
        length: int,
        durations: Sequence[int],
        budget: int,
        seed: int,
    ) -> list[Found]: ...
