"""The quantity every adversary maximises: policy cost / OPT cost (plan §2.4, §6.2).

`ratio` scores one sequence. `Objective` is what a search method holds: it fixes the policy,
instance, seeds and OPT solver, memoises by sequence, and counts evaluations so methods are
compared on equal budgets. Only new sequences count; a memoised one is free.

Randomised policies (plan §6.2): the adversary is oblivious, so it fixes the whole sequence
before the policy flips a coin, and the policy cost is the mean over seeds. During a search
every candidate uses the same seeds 0..seeds-1; `reevaluate` then scores the final sequences
on 1,000 fresh seeds and reports a 95% confidence interval.

Every ratio is an exact Fraction: costs are integers, so even a mean over seeds is rational.

OPT comes from `prefixadv.opt.opt_cost` with method "auto" (the DP on small universes, the gap
ILP on larger ones), unless another exact solver is passed as `opt`.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from prefixadv.model import Instance, TimedRequest
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits

OptSolver = Callable[[Sequence[TimedRequest], Instance], int]

FRESH_SEED_START = 1_000_000  # final re-evaluation seeds never overlap the search seeds
FINAL_SEEDS = 1_000


@dataclass(frozen=True)
class RatioResult:
    policy_cost: float  # mean over seeds for randomised policies
    opt_cost: int
    ratio: Fraction | float  # exact Fraction for deterministic policies
    gap: float  # policy cost minus OPT cost
    seeds: int = 1
    ci95: float = 0.0  # half-width of the 95% interval on policy_cost; 0 when deterministic


def _default_opt(seq: Sequence[TimedRequest], instance: Instance) -> int:
    from prefixadv.opt import opt_cost

    return opt_cost(seq, instance, method="auto")


def ratio(
    policy_name: str,
    seq: Sequence[TimedRequest],
    instance: Instance,
    seeds: int = 1,
    *,
    first_seed: int = 0,
    opt: OptSolver | None = None,
) -> RatioResult:
    """Policy cost over OPT cost for one sequence.

    A deterministic policy runs once and `seeds` is ignored. A randomised one runs on seeds
    first_seed .. first_seed + seeds - 1 and its cost is the mean."""
    if not seq:
        raise ValueError("an empty sequence has no ratio")
    if not fits(seq, instance.capacity):
        raise ValueError("the pinned set exceeds the capacity; search methods must skip this")
    opt_value = (opt or _default_opt)(seq, instance)
    if opt_value <= 0:
        raise ValueError(f"OPT cost must be positive, got {opt_value}; check the cost model")

    if not make_policy(policy_name).randomized:
        cost = simulate(make_policy(policy_name), seq, instance).cost
        return RatioResult(float(cost), opt_value, Fraction(cost, opt_value), cost - opt_value)

    if seeds < 1:
        raise ValueError("a randomised policy needs at least one seed")
    costs = [
        simulate(make_policy(policy_name), seq, instance, seed=s).cost
        for s in range(first_seed, first_seed + seeds)
    ]
    mean = Fraction(sum(costs), seeds)
    ci95 = 1.96 * statistics.stdev(costs) / math.sqrt(seeds) if seeds > 1 else 0.0
    return RatioResult(
        float(mean), opt_value, mean / opt_value, float(mean - opt_value), seeds, ci95
    )


class Objective:
    """A memoised, counted `ratio` for one policy and instance: what a search method holds."""

    def __init__(
        self,
        policy_name: str,
        instance: Instance,
        seeds: int = 1,
        opt: OptSolver | None = None,
    ) -> None:
        self.policy_name = policy_name
        self.instance = instance
        self.randomized = make_policy(policy_name).randomized
        self.seeds = seeds if self.randomized else 1
        self.opt = opt
        self.evaluations = 0
        self._memo: dict[tuple[TimedRequest, ...], RatioResult] = {}

    def __call__(self, seq: Sequence[TimedRequest]) -> RatioResult:
        key = tuple(seq)
        found = self._memo.get(key)
        if found is None:
            found = ratio(self.policy_name, key, self.instance, self.seeds, opt=self.opt)
            self._memo[key] = found
            self.evaluations += 1
        return found

    def reevaluate(self, seq: Sequence[TimedRequest], seeds: int = FINAL_SEEDS) -> RatioResult:
        """Score a final sequence on fresh seeds (plan §6.2). Not memoised or counted."""
        return ratio(
            self.policy_name, seq, self.instance, seeds,
            first_seed=FRESH_SEED_START, opt=self.opt,
        )  # fmt: skip
