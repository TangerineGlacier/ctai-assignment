"""SIM-11: three hand-worked sequences with LRU, FIFO and OPT costs written out step by step.

Each runs against the reference LRU/FIFO in tests/reference.py and, once Tejas's policies are
registered, against the real "lru" and "fifo" too. OPT is checked with every solver.
"""

import pytest
from reference import RefFIFO, RefLRU

from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import opt_cost
from prefixadv.policies.base import Policy, available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits, sequential


def lru_policies() -> list[Policy]:
    return [RefLRU()] + ([make_policy("lru")] if "lru" in available() else [])


def fifo_policies() -> list[Policy]:
    return [RefFIFO()] + ([make_policy("fifo")] if "fifo" in available() else [])


# G1 — prefix closure, partial hits and linear cost.
# Universe chains(2, 2): session A is 0-1, session B is 2-3. K = 3, c(d) = 1 + d, so
# c(1) = 2 and c(2) = 3. One request at a time. Every eviction here is forced.
#
#   t0  (0,1)  miss 0,1 -> pay 2+3 = 5                     cache {0,1}
#   t1  (2,3)  miss 2,3; need 2, free 1. Leaves {1} (0 has a child) -> evict 1;
#              now free 2 -> admit 2,3; pay 5            cache {0,2,3}
#   t2  (0,1)  hit 0 (pinned); miss 1, free 0. Leaves {3} (2 has a child, 0 pinned)
#              -> evict 3, admit 1; pay 3                cache {0,1,2}
#   t3  (0,)   hit; pay 0
#   LRU = FIFO = OPT = 13
G1_INSTANCE = Instance(Universe.chains(2, 2), 3, CostModel(1, 1))
G1_SEQ = sequential([(0, 1), (2, 3), (0, 1), (0,)])


# G2 — LRU and FIFO disagree. Classic paging on chains(3, 1): three single blocks 0, 1, 2.
# K = 2, uniform cost, one request at a time. Sequence 0 1 0 2 0 1.
#
#        LRU                              FIFO                           OPT
#   t0  0 miss {0}                       0 miss {0}                     0 miss {0}
#   t1  1 miss {0,1}                     1 miss {0,1}                   1 miss {0,1}
#   t2  0 hit (last use of 0 = t2)       0 hit                          0 hit
#   t3  2 miss, evict 1 (oldest use)     2 miss, evict 0 (oldest in)    2 miss, evict 1
#   t4  0 hit                            0 miss, evict 1                0 hit
#   t5  1 miss, evict 2 (used t3)        1 miss, evict 2                1 miss
#   cost 4                               cost 5                         cost 4
G2_INSTANCE = Instance(Universe.chains(3, 1), 2, CostModel())
G2_SEQ = sequential([(0,), (1,), (0,), (2,), (0,), (1,)])


# G3 — overlap: a pinned block takes away LRU's preferred victim. Same universe and K as G2.
#   request   blocks  start  end
#   r0        0       0      3     (long-running)
#   r1        1       1      2
#   r2        2       2      3
#   r3        1       3      4
#
#   t=0  start r0: 0 miss                                    cache {0}   pinned {0}
#   t=1  start r1: 1 miss                                    cache {0,1} pinned {0,1}
#   t=2  end r1, then start r2: 2 miss, free 0. LRU wants 0 (oldest) but r0 pins it;
#        leaves {1} -> evict 1                               cache {0,2} pinned {0,2}
#   t=3  end r0, end r2, then start r3: 1 miss, leaves {0,2} -> evict 0
#   LRU = FIFO = OPT = 4 (every eviction is forced or harmless)
#   With one-at-a-time timing the same requests cost LRU only 3: it evicts 0 at t2 and hits 1.
G3_INSTANCE = G2_INSTANCE
G3_SEQ = [
    TimedRequest((0,), 0, 3),
    TimedRequest((1,), 1, 2),
    TimedRequest((2,), 2, 3),
    TimedRequest((1,), 3, 4),
]

CASES = {
    "g1": (G1_INSTANCE, G1_SEQ, 13, 13, 13),
    "g2": (G2_INSTANCE, G2_SEQ, 4, 5, 4),
    "g3": (G3_INSTANCE, G3_SEQ, 4, 4, 4),
}


@pytest.mark.parametrize("case", CASES)
def test_golden_lru(case: str) -> None:
    inst, seq, lru, _, _ = CASES[case]
    for p in lru_policies():
        assert simulate(p, seq, inst, check=True).cost == lru, p.name


@pytest.mark.parametrize("case", CASES)
def test_golden_fifo(case: str) -> None:
    inst, seq, _, fifo, _ = CASES[case]
    for p in fifo_policies():
        assert simulate(p, seq, inst, check=True).cost == fifo, p.name


@pytest.mark.parametrize("method", ["auto", "dp", "ilp", "gap", "sat", "brute"])
@pytest.mark.parametrize("case", CASES)
def test_golden_opt(case: str, method: str) -> None:
    inst, seq, _, _, opt = CASES[case]
    assert fits(seq, inst.capacity)
    assert opt_cost(seq, inst, method=method) == opt


def test_g1_step_costs() -> None:
    r = simulate(RefLRU(), G1_SEQ, G1_INSTANCE, check=True)
    assert r.per_request_cost == [5, 5, 3, 0]
    assert r.evictions == 2


def test_g3_overlap_costs_lru_more_than_sequential() -> None:
    plain = sequential([r.blocks for r in G3_SEQ])
    assert simulate(RefLRU(), plain, G3_INSTANCE).cost == 3
    assert simulate(RefLRU(), G3_SEQ, G3_INSTANCE).cost == 4
