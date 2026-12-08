"""Integer program for OPT, version 1 (plan §5.2), solved with SciPy's HiGHS (`scipy.optimize.milp`).

Number the starts t = 1..n in start order. Binary x[b,t] says block b is resident after start t,
with x[b,0] = 0. P_t is the path of the request starting at t, Pin_t the pinned set then.

    min  sum_t sum_{b in P_t} c(d_b) * (1 - x[b,t-1])
    s.t. x[b,t] = 1                     b in Pin_t       (admission and pinning)
         x[b,t] <= x[b,t-1]             b not in P_t     (only requested blocks enter)
         x[b,t] <= x[parent(b),t]       all b            (prefix-closed)
         sum_b x[b,t] <= K                               (capacity)

Prefix closure makes the resident part of P_t a prefix of it, so "not resident before t" is
exactly a miss and the objective needs no extra variables. The program may evict at any start,
not only when space is needed; that does not change the optimum (plan §5.1).

With `instance.holes` (stretch B, plan §5.7) the prefix-closed constraint is dropped. The
objective stays right, because each non-resident block on the path is paid for wherever it
sits.

Only blocks that some request uses get variables; any other block would stay at 0 anyway.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.timing import pinned_sets, start_order


def opt_cost(seq: Sequence[TimedRequest], instance: Instance, time_limit: float | None = None) -> int:
    """OPT by the integer program. Raises ValueError if some pinned set exceeds the capacity,
    and RuntimeError if HiGHS does not prove an optimum (for example on hitting `time_limit`)."""
    uni, k, cost = instance.universe, instance.capacity, instance.cost
    pins = pinned_sets(seq)
    for i, p in enumerate(pins):
        if len(p) > k:
            raise ValueError(f"start {i} pins {len(p)} blocks, more than the capacity {k}")
    paths = [seq[i].blocks for i in start_order(seq)]
    n = len(paths)

    blocks: list[BlockId] = sorted({b for p in paths for b in p})
    col = {b: j for j, b in enumerate(blocks)}
    nb = len(blocks)

    def var(b: BlockId, t: int) -> int:  # x[b,t] for t = 1..n
        return (t - 1) * nb + col[b]

    nvar = n * nb
    c = np.zeros(nvar)
    constant = 0
    for t, path in enumerate(paths, start=1):
        for b in path:
            w = cost.cost(uni.depth[b])
            constant += w
            if t > 1:
                c[var(b, t - 1)] -= w

    lb = np.zeros(nvar)
    ub = np.ones(nvar)
    for t, pinned in enumerate(pins, start=1):
        for b in pinned:
            lb[var(b, t)] = 1
    for b in blocks:  # x[b,0] = 0, so at t = 1 only P_1 can be resident
        if b not in paths[0]:
            ub[var(b, 1)] = 0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    r = 0

    def le_zero(pos: int, neg: int) -> None:  # x[pos] - x[neg] <= 0
        nonlocal r
        rows.extend((r, r))
        cols.extend((pos, neg))
        vals.extend((1.0, -1.0))
        r += 1

    for t in range(2, n + 1):
        entering = set(paths[t - 1])
        for b in blocks:
            if b not in entering:
                le_zero(var(b, t), var(b, t - 1))
    for t in range(1, n + 1):
        if instance.holes:
            break  # stretch B drops prefix closure; the objective is unchanged
        for b in blocks:
            p = uni.parent[b]
            if p is not None:
                le_zero(var(b, t), var(p, t))
    n_order = r
    for t in range(1, n + 1):
        for b in blocks:
            rows.append(r)
            cols.append(var(b, t))
            vals.append(1.0)
        r += 1

    a = coo_array((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    upper = np.concatenate([np.zeros(n_order), np.full(r - n_order, float(k))])
    options: dict[str, float] = {"mip_rel_gap": 0.0}
    if time_limit is not None:
        options["time_limit"] = time_limit
    res = milp(
        c,
        constraints=LinearConstraint(a, -np.inf, upper),
        integrality=np.ones(nvar),
        bounds=Bounds(lb, ub),
        options=options,
    )
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS did not prove an optimum: {res.message}")
    total = constant + res.fun
    best = round(total)
    if abs(total - best) > 1e-6:
        raise RuntimeError(f"ILP optimum {total} is not an integer")
    return int(best)
