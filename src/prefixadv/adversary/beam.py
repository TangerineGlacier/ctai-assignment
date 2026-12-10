"""beam: keep the w best prefixes by their current ratio, extend each by every legal move
(plan §6.3, a main method).

Starting from the empty sequence, each step extends every kept prefix by every legal move,
scores each extension (the ratio of that prefix so far), and keeps the w best distinct ones.
After `length` steps the kept prefixes are full sequences. Ties go to the larger gap, then to
a seeded random order. Random tie-breaking matters: for the first several steps every prefix
has ratio 1 (cold misses cost the policy and OPT the same), and breaking those ties by
position kept near-identical prefixes and found nothing. A run depends only on the seed.

The width adapts to the budget: a full run costs at most length × w × |alphabet| evaluations,
so w is the largest width that fits (capped at `max_width`). If even width 1 does not fit,
the first steps run greedily and the rest of the sequence is completed at random from the
seed, and only the full sequence is scored. No run spends more than its budget.

It never reads the policy's cache, only scores, so it is valid for randomised policies (the
oblivious rule, plan §6.2). Scores go through the same counted `Objective` as the other
methods. The plan suggests extending OPT incrementally with the DP's step(); this uses the
full objective instead, which gives the same scores and budget accounting, only more slowly.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from prefixadv.adversary.base import (
    Found,
    Move,
    alphabet,
    block_paths,
    build,
    legal_next,
    random_legal,
    ranked,
)  # fmt: skip
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import Instance


class Beam:
    method = "beam"

    def __init__(
        self, max_width: int = 1000, keep: int = 10, seeds: int = 1, opt: OptSolver | None = None
    ) -> None:
        if max_width < 1:
            raise ValueError("beam width must be at least 1")
        self.max_width = max_width
        self.keep = keep  # how many final sequences to return
        self.seeds = seeds  # policy seeds per evaluation, for randomised policies
        self.opt = opt

    def width(self, length: int, alphabet_size: int, budget: int) -> int:
        """The widest beam whose full run fits the budget; 0 if not even width 1 fits."""
        return min(self.max_width, budget // max(1, length * alphabet_size))

    def search(
        self,
        policy_name: str,
        instance: Instance,
        length: int,
        durations: Sequence[int],
        budget: int,
        seed: int,
    ) -> list[Found]:
        uni, k = instance.universe, instance.capacity
        moves = alphabet(uni, durations)
        objective = Objective(policy_name, instance, self.seeds, self.opt)
        if budget < 1 or length < 1:
            return []
        w = self.width(length, len(moves), budget)
        greedy_steps = length if w >= 1 else (budget - 1) // len(moves)
        w = max(w, 1)

        rng = random.Random(seed)
        paths = block_paths(uni, moves)
        beams: list[list[Move]] = [[]]
        found: dict[tuple, Found] = {}
        for step in range(greedy_steps):
            scored = []
            for prefix in beams:
                for m in legal_next(uni, moves, prefix, k, paths):
                    cand = [*prefix, m]
                    seq = build(uni, cand)
                    res = objective(seq)
                    scored.append((res.ratio, res.gap, rng.random(), cand, seq, res))
                    if step == length - 1:
                        found.setdefault(seq, Found(seq, res, self.method,
                                                    objective.evaluations, seed))  # fmt: skip
            if not scored:
                return []
            scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            beams = [x[3] for x in scored[:w]]

        if greedy_steps < length:  # the budget did not allow a full beam: finish at random
            done = random_legal(rng, uni, moves, length, k, start=beams[0])
            if done is None:
                return []
            seq = build(uni, done)
            found[seq] = Found(seq, objective(seq), self.method, objective.evaluations, seed)
        return ranked(list(found.values()), self.keep)
