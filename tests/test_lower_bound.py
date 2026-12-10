"""The cycle family (analysis/lower_bound.py): its closed-form costs against the simulator and
the exact OPT solvers."""

from __future__ import annotations

from fractions import Fraction

import pytest

from prefixadv.analysis import lower_bound as lb
from prefixadv.model import CostModel
from prefixadv.opt import opt_cost
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate

CASES = [
    lb.CycleCase(m, D, s, n, cost)
    for m in (2, 3, 4)
    for D in (1, 2, 3)
    for s in (0, 2)
    for n in (1, m, 2 * m + 1, 5 * m)
    for cost in (CostModel(), CostModel(1, 1))
]


@pytest.mark.parametrize("case", CASES, ids=str)
def test_closed_forms_match_the_simulator_and_exact_opt(case: lb.CycleCase) -> None:
    inst, seq = lb.build(case)
    assert simulate(make_policy("lru"), seq, inst, check=True).cost == lb.lru_cost(case)
    assert opt_cost(seq, inst, method="auto") == lb.opt_cost(case)


def test_the_ratio_rises_towards_m_minus_1() -> None:
    for m in (3, 4, 5):
        ratios = [Fraction(lb.lru_cost(c), lb.opt_cost(c))
                  for c in (lb.CycleCase(m, 2, 0, n) for n in (m, 4 * m, 16 * m, 256 * m))]  # fmt: skip
        assert ratios == sorted(ratios) and ratios[-1] < m - 1
        assert m - 1 - ratios[-1] < Fraction(1, 10)


def test_depth_does_not_change_the_ratio() -> None:
    def ratio(D: int) -> Fraction:
        c = lb.CycleCase(4, D, 0, 40)
        return Fraction(lb.lru_cost(c), lb.opt_cost(c))

    assert ratio(1) == Fraction(40, 16)  # 3 cold misses, then one every 3 requests: 3 + 13
    assert {ratio(D) for D in (1, 2, 4, 8)} == {ratio(1)}


def test_build_rejects_degenerate_cases() -> None:
    with pytest.raises(ValueError):
        lb.build(lb.CycleCase(1, 2, 0, 5))
    with pytest.raises(ValueError):
        lb.build(lb.CycleCase(3, 0, 0, 5))
