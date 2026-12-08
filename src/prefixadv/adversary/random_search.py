"""random_search: score uniformly random sequences and keep the best (plan §6.3, the floor).

Each sequence is `length` moves drawn uniformly from the alphabet. A draw whose pinned set
would exceed the capacity is redrawn, not scored (plan §6.1). The budget counts objective
evaluations of new sequences.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from prefixadv.adversary.base import Found, alphabet, build, ranked
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import Instance
from prefixadv.timing import fits


class RandomSearch:
    method = "random_search"

    def __init__(self, keep: int = 10, seeds: int = 1, opt: OptSolver | None = None) -> None:
        self.keep = keep  # how many of the best sequences to return
        self.seeds = seeds  # policy seeds per evaluation, for randomised policies
        self.opt = opt

    def search(
        self,
        policy_name: str,
        instance: Instance,
        length: int,
        durations: Sequence[int],
        budget: int,
        seed: int,
    ) -> list[Found]:
        rng = random.Random(seed)
        moves = alphabet(instance.universe, durations)
        objective = Objective(policy_name, instance, self.seeds, self.opt)
        found: dict[tuple, Found] = {}
        draws = 0
        while objective.evaluations < budget and draws < 100 * budget:
            draws += 1
            seq = build(instance.universe, [rng.choice(moves) for _ in range(length)])
            if not fits(seq, instance.capacity) or seq in found:
                continue
            found[seq] = Found(seq, objective(seq), self.method, objective.evaluations, seed)
        return ranked(list(found.values()), self.keep)

