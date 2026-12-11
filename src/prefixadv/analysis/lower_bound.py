"""The cycle family: a lower-bound family for LRU's ratio (plan M4/M5).

Universe: m sessions of depth D below a shared prefix of length s (`Universe.chains`). Cache:
K = s + (m - 1) D, room for the prefix and every session but one. Sequence: the full paths of
sessions 1, 2, ..., m, 1, 2, ..., one at a time, n requests in all.

With every request touching the prefix, the prefix is never evicted, so each session behaves
like one page of size D in classical paging with m pages and m - 1 slots:

- LRU always evicts the session requested next, so it misses all D blocks of every request:
  cost_LRU = P + n S, where P is the cost of the prefix and S the cost of one session's blocks
  (S = sum of c(d) for d = s+1 .. s+D).
- OPT misses whole sessions, like Belady on pages: after the m - 1 cold misses it misses once
  every m - 1 requests, so cost_OPT = P + F S with F = (m - 1) + ceil((n - m + 1) / (m - 1)).

So LRU/OPT -> m - 1 = (K - s) / D as n grows, for any cost model c(d) = a + b d. Depth does not
help the adversary here: a session of depth D is one page of size D. With D = 1 this is the
construction of [randomization] (paths sharing a prefix and differing in their last block),
whose leaf-LRU bound K - L + 1 is exactly m - 1.

The formulas are checked against the exact solvers in tests/test_lower_bound.py and by
scripts/lower_bound.py. The OPT formula is the classical Belady count; that it holds in the
prefix-closed model is Theorem 3 of the report, Appendix A.4 (it fails with holes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.timing import sequential


@dataclass(frozen=True)
class CycleCase:
    sessions: int  # m >= 2
    depth: int  # D >= 1
    shared: int  # s >= 0
    length: int  # n, number of requests
    cost: CostModel = field(default_factory=CostModel)

    @property
    def capacity(self) -> int:
        return self.shared + (self.sessions - 1) * self.depth


def build(case: CycleCase) -> tuple[Instance, list[TimedRequest]]:
    """The instance and the cyclic sequence of full session paths."""
    m, D, s = case.sessions, case.depth, case.shared
    if m < 2 or D < 1 or s < 0 or case.length < 1:
        raise ValueError(f"need m >= 2, D >= 1, s >= 0 and n >= 1, got {case}")
    uni = Universe.chains(m, D, s)
    ends = sorted(b for b in uni.parent if uni.depth[b] == s + D)
    seq = sequential([uni.path(ends[i % m]) for i in range(case.length)])
    return Instance(uni, case.capacity, case.cost), seq


def prefix_and_session_cost(case: CycleCase) -> tuple[int, int]:
    """(P, S): the cost of missing the shared prefix, and of missing one session's blocks."""
    c = case.cost.cost
    prefix = sum(c(d) for d in range(1, case.shared + 1))
    session = sum(c(d) for d in range(case.shared + 1, case.shared + case.depth + 1))
    return prefix, session


def opt_session_misses(m: int, n: int) -> int:
    """Belady's misses for n cyclic requests over m pages with m - 1 slots."""
    if n <= m - 1:
        return n
    return (m - 1) + math.ceil((n - (m - 1)) / (m - 1))


def lru_cost(case: CycleCase) -> int:
    prefix, session = prefix_and_session_cost(case)
    return prefix + case.length * session


def opt_cost(case: CycleCase) -> int:
    prefix, session = prefix_and_session_cost(case)
    return prefix + opt_session_misses(case.sessions, case.length) * session


def limit_ratio(case: CycleCase) -> int:
    """LRU/OPT as n grows: m - 1 = (K - s) / D."""
    return case.sessions - 1
