"""SAT decision version of OPT (plan §5.4), the third independent check and the link to the
course's SAT material. Uses python-sat, a project dependency.

Same variables as the ILP, as Booleans: x[b,t] says block b is resident after start t, with
x[b,0] false. The rules become clauses:

    x[b,t]                           b in Pin_t             (admission and pinning)
    -x[b,t] or x[b,t-1]              b not in P_t, t >= 2   (only requested blocks enter)
    -x[b,1]                          b not in P_1
    -x[b,t] or x[parent(b),t]        all b, unless holes    (prefix-closed)
    at most K of x[.,t] true                                (capacity; a cardinality encoding)

The decision question is "is there a schedule of cost at most C?". Every block of P_1 is a miss.
For t >= 2, block b of P_t is a miss exactly when -x[b,t-1], so the variable part of the cost
is a weighted sum of those literals. A literal of weight w enters a totalizer w times, through
w fresh copies, and "cost at most C" becomes one assumption on the totalizer's outputs. One
incremental solver then answers every C of the binary search.
"""

from __future__ import annotations

from collections.abc import Sequence

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.timing import pinned_sets, start_order

SOLVER = "cadical153"


def opt_cost(seq: Sequence[TimedRequest], instance: Instance) -> int:
    """OPT by binary search over the SAT decision version. Raises ValueError if some pinned
    set exceeds the capacity."""
    from pysat.card import CardEnc, EncType, ITotalizer  # imported here: only SAT needs it
    from pysat.formula import IDPool
    from pysat.solvers import Solver

    uni, k, cost = instance.universe, instance.capacity, instance.cost
    pins = pinned_sets(seq)
    for i, p in enumerate(pins):
        if len(p) > k:
            raise ValueError(f"start {i} pins {len(p)} blocks, more than the capacity {k}")
    paths = [seq[i].blocks for i in start_order(seq)]
    n = len(paths)
    blocks: list[BlockId] = sorted({b for p in paths for b in p})

    pool = IDPool()

    def x(b: BlockId, t: int) -> int:
        return pool.id(("x", b, t))

    clauses: list[list[int]] = []
    for t in range(1, n + 1):
        entering = set(paths[t - 1])
        for b in pins[t - 1]:
            clauses.append([x(b, t)])
        for b in blocks:
            if b not in entering:
                clauses.append([-x(b, t)] if t == 1 else [-x(b, t), x(b, t - 1)])
            p = uni.parent[b]
            if p is not None and not instance.holes:
                clauses.append([-x(b, t), x(p, t)])
        if len(blocks) > k:
            card = CardEnc.atmost(
                [x(b, t) for b in blocks], bound=k, vpool=pool, encoding=EncType.seqcounter
            )
            clauses.extend(card.clauses)

    constant = sum(cost.cost(d) for d in range(1, len(paths[0]) + 1))
    weighted: list[int] = []  # one literal per unit of cost: copies of "b missed at t"
    for t in range(2, n + 1):
        for d, b in enumerate(paths[t - 1], start=1):
            w = cost.cost(d)
            if w == 0:
                continue
            miss = -x(b, t - 1)
            for j in range(w):
                copy = pool.id(("copy", b, t, j))
                clauses += [[-copy, miss], [copy, -miss]]
                weighted.append(copy)

    with Solver(name=SOLVER, bootstrap_with=clauses) as solver:
        if not solver.solve():
            raise RuntimeError("no schedule satisfies the rules; the pinned sets must be wrong")
        if not weighted:
            return constant
        tot = ITotalizer(lits=weighted, ubound=len(weighted), top_id=pool.top)
        solver.append_formula(tot.cnf.clauses)

        def feasible(bound: int) -> bool:
            """Is there a schedule whose variable cost is at most `bound`?"""
            if bound >= len(weighted):
                return True
            return solver.solve(assumptions=[-tot.rhs[bound]])

        lo, hi = 0, len(weighted)  # hi is always feasible: it is every unit of cost
        while lo < hi:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid + 1
        tot.delete()
    return constant + lo
