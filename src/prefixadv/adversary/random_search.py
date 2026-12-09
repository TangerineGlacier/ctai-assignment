"""random_search: score uniformly random sequences and keep the best (plan §6.3, the floor).

Each sequence is built one move at a time, each drawn uniformly from the moves that keep the
pinned set within the capacity (`base.random_legal`); with every duration 1 that is a uniform
draw from the whole alphabet. Illegal sequences are never scored (plan §6.1). The budget
counts objective evaluations of new sequences.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from prefixadv.adversary.base import Found, alphabet, build, random_legal, ranked
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import Instance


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
            picked = random_legal(rng, instance.universe, moves, length, instance.capacity)
            if picked is None:
                break  # a guard: cannot happen when every single path fits in the cache
            seq = build(instance.universe, picked)
            if seq in found:
                continue
            found[seq] = Found(seq, objective(seq), self.method, objective.evaluations, seed)
        return ranked(list(found.values()), self.keep)

