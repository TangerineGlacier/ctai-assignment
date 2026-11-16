"""The quantity every adversary maximises: policy cost / OPT cost (plan §2.4, §6.2).
Owned by Tejas after this stub."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from prefixadv.model import Instance, TimedRequest


@dataclass(frozen=True)
class RatioResult:
    policy_cost: float  # mean over seeds for randomised policies
    opt_cost: int
    ratio: Fraction | float  # exact Fraction for deterministic policies
    gap: float  # policy cost minus OPT cost
    seeds: int = 1


def ratio(
    policy_name: str, seq: Sequence[TimedRequest], instance: Instance, seeds: int = 1
) -> RatioResult:
    raise NotImplementedError
