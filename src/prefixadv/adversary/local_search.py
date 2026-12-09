"""local_search: hill climbing over moves with restarts (plan §6.3, the cheap strong baseline).

Each restart starts from a random legal sequence and repeatedly changes one or two positions
to random moves, keeping the change if the ratio does not drop. Accepting equal ratios lets
it walk across plateaus. The budget of objective evaluations is split evenly across the
restarts; the plan's §6.4 baseline is 3 restarts of 1,200 steps.

Returns each restart's final sequence, best first. Since a change is only kept when the
ratio does not drop, that final sequence is the restart's best.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from prefixadv.adversary.base import Found, Move, alphabet, build, ranked
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import Instance, Universe
from prefixadv.timing import fits


class LocalSearch:
    method = "local_search"

    def __init__(
        self, restarts: int = 3, seeds: int = 1, opt: OptSolver | None = None
    ) -> None:
        if restarts < 1:
            raise ValueError("local search needs at least one restart")
        self.restarts = restarts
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
        uni, k = instance.universe, instance.capacity
        moves = alphabet(uni, durations)
        objective = Objective(policy_name, instance, self.seeds, self.opt)
        found: list[Found] = []

        for r in range(self.restarts):
            if objective.evaluations >= budget:
                break  # scoring another start would overspend a budget smaller than restarts
            limit = budget * (r + 1) // self.restarts  # this restart's share ends here
            cur = _random_legal(rng, uni, moves, length, k)
            if cur is None:
                break
            cur_res = objective(build(uni, cur))
            cur_at = objective.evaluations
            steps = 0
            while objective.evaluations < limit and steps < 50 * budget:
                steps += 1
                cand = list(cur)
                for pos in rng.sample(range(length), min(rng.choice((1, 2)), length)):
                    cand[pos] = rng.choice(moves)
                seq = build(uni, cand)
                if not fits(seq, k):
                    continue  # illegal moves are skipped, not scored (plan §6.1)
                res = objective(seq)
                if res.ratio >= cur_res.ratio:
                    if res.ratio > cur_res.ratio:
                        cur_at = objective.evaluations
                    cur, cur_res = cand, res
            found.append(Found(build(uni, cur), cur_res, self.method, cur_at, seed))
        return ranked(found, len(found))


def _random_legal(
    rng: random.Random,
    uni: Universe,
    moves: list[Move],
    length: int,
    capacity: int,
    tries: int = 1000,
) -> list[Move] | None:
    """A uniformly random sequence of moves whose pinned set fits, or None after `tries`."""
    for _ in range(tries):
        cand = [rng.choice(moves) for _ in range(length)]
        if fits(build(uni, cand), capacity):
            return cand
    return None
