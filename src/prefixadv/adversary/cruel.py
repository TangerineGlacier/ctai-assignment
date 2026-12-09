"""cruel: the classic greedy adversary (plan §6.3, the baseline).

At each step it requests whatever would cost the policy most right now, given the policy's
cache after the moves so far: the legal move with the highest immediate miss cost. Ties go
to the deeper block, then the smaller id, then the shorter duration (the plan says only "by
depth"; deeper is chosen because a longer path can miss more later).

It needs the policy's cache state, so it is valid only for deterministic policies (plan
§6.2). It builds one sequence, so `budget` is unused; the result counts one evaluation.
The immediate cost of a move is the last per-request cost of simulating the prefix plus
that move, so each step costs one simulation per legal move.
"""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.adversary.base import Found, Move, alphabet, build, require_deterministic
from prefixadv.adversary.objective import Objective, OptSolver
from prefixadv.model import Instance
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits


class Cruel:
    method = "cruel"

    def __init__(self, opt: OptSolver | None = None) -> None:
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
        require_deterministic(policy_name, self.method)
        uni = instance.universe
        moves = alphabet(uni, durations)
        chosen: list[Move] = []
        for _ in range(length):
            best: tuple | None = None
            for b, d in moves:
                seq = build(uni, [*chosen, (b, d)])
                if not fits(seq, instance.capacity):
                    continue
                now = simulate(make_policy(policy_name), seq, instance).per_request_cost[-1]
                key = (now, uni.depth[b], -b, -d)
                if best is None or key > best[0]:
                    best = (key, (b, d))
            if best is None:
                raise ValueError("no legal move: every request would overflow the capacity")
            chosen.append(best[1])
        seq = build(uni, chosen)
        objective = Objective(policy_name, instance, opt=self.opt)
        return [Found(seq, objective(seq), self.method, objective.evaluations, seed)]
