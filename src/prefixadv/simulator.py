"""The event loop over request starts and ends (plan §2.2 rules 1-9, §3.2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from prefixadv.model import Instance, TimedRequest
from prefixadv.policies.base import Policy


@dataclass
class SimResult:
    cost: int
    block_hits: int
    block_misses: int
    evictions: int
    overflow_blocks: int  # rule 9; always 0 on generated instances
    per_request_cost: list[int] = field(default_factory=list)


def simulate(
    policy: Policy, seq: Sequence[TimedRequest], instance: Instance, seed: int = 0
) -> SimResult:
    """Run the policy over the timed sequence and return what it paid."""
    raise NotImplementedError
