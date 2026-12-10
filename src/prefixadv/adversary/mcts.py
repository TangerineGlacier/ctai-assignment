"""mcts: Monte Carlo tree search (UCT) over sequence prefixes (plan §6.3, a main method).

Each node of the tree is a prefix; its children are the prefix extended by one legal move.
One iteration:
1. Selection: from the root, follow the child with the best UCT score
   value + c × sqrt(ln N(parent) / N(child)) while every child has been tried, skipping
   subtrees in which every full sequence has already been scored.
2. Expansion: add one untried child (chosen at random from the seed).
3. Rollout: complete the prefix to full length with random legal moves.
4. Back-propagation: score the full sequence and record its ratio, minus 1, on every node on
   the path. Subtracting 1 keeps the reward on a scale where c = 1 is a reasonable default.

A node's value is the best reward seen below it (`backup="max"`, the default) or the mean of
standard UCT (`backup="mean"`). The adversary wants the single worst sequence rather than a
good average. On the plan §6.4 instance at 20,000 evaluations (three seeds), max matched mean
for LRU (1.57-1.61 against 1.53-1.60) and beat it for LFU (3.17-3.40 against 1.85-2.60).

The best full sequences seen in rollouts are returned. Every rollout is one objective call;
the budget counts new sequences, so a rollout that repeats an earlier sequence is free, and a
cap on iterations ends the run if almost every rollout repeats. Rollouts are random rather
than cruel: cruel reads the cache, which would break the oblivious rule for randomised
policies (plan §6.2), so this method is valid for every policy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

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


@dataclass
class _Node:
    prefix: tuple[Move, ...]
    untried: list[Move]
    children: dict[Move, _Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0.0
    best: float = 0.0
    done: bool = False  # every sequence below has been scored: nothing left to explore here


class MCTS:
    method = "mcts"

    def __init__(
        self,
        c: float = 1.0,
        backup: str = "max",
        keep: int = 10,
        seeds: int = 1,
        opt: OptSolver | None = None,
    ) -> None:
        if backup not in ("max", "mean"):
            raise ValueError(f"backup must be 'max' or 'mean', got {backup!r}")
        self.c = c  # exploration constant
        self.backup = backup
        self.keep = keep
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
        if budget < 1 or length < 1:
            return []

        paths = block_paths(uni, moves)

        def node(prefix: tuple[Move, ...]) -> _Node:
            untried = legal_next(uni, moves, prefix, k, paths) if len(prefix) < length else []
            rng.shuffle(untried)
            return _Node(prefix, untried)

        root = node(())
        found: dict[tuple, Found] = {}
        iterations = 0
        while objective.evaluations < budget and iterations < 50 * budget:
            iterations += 1
            path = [root]
            cur = root
            while not cur.untried and cur.children:  # selection, skipping explored subtrees
                log_n = math.log(cur.visits)
                cur = max((ch for ch in cur.children.values() if not ch.done), key=lambda ch: (
                    self._value(ch) + self.c * math.sqrt(log_n / ch.visits)
                ))  # fmt: skip
                path.append(cur)
            if cur.untried:  # expansion
                m = cur.untried.pop()
                child = node((*cur.prefix, m))
                cur.children[m] = child
                cur = child
                path.append(cur)
            full = random_legal(rng, uni, moves, length, k, start=cur.prefix)  # rollout
            if full is None:
                break
            seq = build(uni, full)
            res = objective(seq)
            if seq not in found:
                found[seq] = Found(seq, res, self.method, objective.evaluations, seed)
            reward = float(res.ratio) - 1.0
            for n in path:  # back-propagation
                n.visits += 1
                n.total += reward
                n.best = max(n.best, reward)
            if len(cur.prefix) == length:
                cur.done = True  # a full sequence: scoring it again would teach nothing
            for n in reversed(path[:-1]):
                if n.untried or not all(ch.done for ch in n.children.values()):
                    break
                n.done = True
            if root.done:
                break  # the whole tree has been explored
        return ranked(list(found.values()), self.keep)

    def _value(self, n: _Node) -> float:
        return n.best if self.backup == "max" else n.total / n.visits
