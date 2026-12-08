"""OPT, version 1, as a smaller integer program: one variable per gap between uses of a block.

Number the starts t = 1..n as in `ilp.py`. Block b is requested at starts r_1 < ... < r_m (the
starts whose path contains b) and pinned at a run of starts [r_i, e_i] after each of them. Over
gap i, from r_i to r_{i+1} - 1, b is resident while pinned; after that, the only choice that
matters is whether it stays until r_{i+1}. Binary y[b,i] = 1 keeps it to r_{i+1} (a hit there),
y[b,i] = 0 evicts it at e_i + 1 (a miss there).

Why nothing else matters: a block can only enter on a request, so evicting it anywhere inside
the gap costs the same miss at r_{i+1} as evicting it at e_i + 1, and evicting earlier only
frees space. Prefix closure survives too: a child is only ever requested and pinned together
with its parent, so its forced residency sits inside the parent's.

    min  sum_b c(d_b) * (1 + sum_i (1 - y[b,i]))          (first fetch, then each gap's miss)
    s.t. F_t + sum_{gaps (b,i) with e_i < t < r_{i+1}} y[b,i] <= K     every start t
         y[c,j] <= y[parent(c),i]   for each parent gap i overlapping child gap j's optional part

F_t is the number of blocks pinned at start t. With `instance.holes` the prefix rows go, and
what is left is an interval matrix (each variable covers a run of consecutive capacity rows),
which is totally unimodular: the LP relaxation is then already integral.

Size against `ilp.py`: about one variable per block access instead of one per block per start.

Version 2 (delayed reuse, docs/delayed_reuse.md): being resident at the next use is no longer
enough. b is ready at use u only if it has stayed resident since some earlier use j whose request
has ended by u's start (rule 12), so the hit at u needs every gap from the latest such j up to u
kept. Each later use gets a hit variable h <= y for each of those gaps, saving c(d_b) when 1;
the gaps themselves save nothing directly. h needs no integrality: it is maximised and bounded
by 0/1 variables.

`lp_bounds` solves only the LP relaxation and rounds it into a feasible schedule, giving
lower <= OPT <= upper for instances too big to solve exactly.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, vstack

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.timing import pinned_sets, start_order


@dataclass
class GapModel:
    """The program, in the arrays HiGHS (or any other 0/1 solver) needs."""

    constant: int  # cost if every gap is a miss
    weight: np.ndarray  # saving per variable (cost of the block it keeps)
    span: list[tuple[int, int]]  # optional part [s, e] of each variable, 1-based starts
    depth: list[int]  # depth of each variable's block
    room: np.ndarray  # K - F_t for t = 1..n (index t - 1)
    prefix: list[tuple[int, int]]  # (child var, parent var): y[child] <= y[parent]
    # delayed reuse only: (saving, gap vars that must all be kept) per possible hit
    hits: list[tuple[int, list[int]]] | None = None

    @property
    def nvar(self) -> int:
        return len(self.weight)


def build(seq: Sequence[TimedRequest], instance: Instance) -> GapModel:
    """The gap program for `seq`. Raises ValueError if some pinned set exceeds the capacity."""
    uni, k, cost = instance.universe, instance.capacity, instance.cost
    delayed = instance.reuse == "delayed"
    if delayed and instance.holes:
        raise ValueError("delayed reuse is defined for prefix-closed caches only (rule 14)")
    pins = pinned_sets(seq)
    for i, p in enumerate(pins):
        if len(p) > k:
            raise ValueError(f"start {i} pins {len(p)} blocks, more than the capacity {k}")
    order = start_order(seq)
    paths = [seq[i].blocks for i in order]
    starts = [seq[i].start for i in order]  # index t - 1 for start t
    ends = [seq[i].end for i in order]

    uses: dict[BlockId, list[int]] = {}
    for t, path in enumerate(paths, start=1):
        for b in path:
            uses.setdefault(b, []).append(t)

    pinned_count = np.array([len(p) for p in pins], dtype=np.int64)
    constant = 0
    weight: list[int] = []
    span: list[tuple[int, int]] = []
    depth: list[int] = []
    # per block: (gap start r_i, optional start s, optional end e, var or None if always kept)
    gaps: dict[BlockId, list[tuple[int, int, int, int | None]]] = {}
    hits: list[tuple[int, list[int]]] = []
    delayed_constant = 0
    for b, rs in uses.items():
        w = cost.cost(uni.depth[b])
        constant += w  # the first fetch is always a miss
        mine: list[tuple[int, int, int, int | None]] = []
        for i, r in enumerate(rs[:-1]):
            nxt = rs[i + 1]
            e = r
            while e + 1 < nxt and b in pins[e]:  # pins[e] is start e + 1
                e += 1
            if e + 1 >= nxt:  # pinned all the way to the next use: always a hit
                mine.append((r, nxt, nxt - 1, None))
                continue
            constant += w
            v = len(weight)
            weight.append(w)
            span.append((e + 1, nxt - 1))
            depth.append(uni.depth[b])
            mine.append((r, e + 1, nxt - 1, v))
        gaps[b] = mine
        if delayed:
            delayed_constant += w * len(rs)  # every use a miss, minus the hits below
            for u in range(1, len(rs)):
                j = u - 1  # latest earlier use whose request has ended by this start
                while j >= 0 and ends[rs[j] - 1] > starts[rs[u] - 1]:
                    j -= 1
                if j < 0:
                    continue  # nothing computed b and finished yet: a miss whatever we keep
                need = [g[3] for g in mine[j:u] if g[3] is not None]
                if need:
                    hits.append((w, need))
                else:
                    delayed_constant -= w  # pinned throughout and ready: always a hit

    prefix: list[tuple[int, int]] = []
    if not instance.holes:
        for c, mine in gaps.items():
            p = uni.parent[c]
            if p is None:
                continue
            pg = gaps.get(p, [])
            starts = [g[0] for g in pg]
            for _, s, e, v in mine:
                if v is None:
                    continue
                # The parent's gaps cover [s, e]: it is requested at the child's next use too.
                # Each of its optional parts that overlaps [s, e] must be kept for the child.
                lo = max(bisect_right(starts, s) - 1, 0)
                for r, ps, pe, pv in pg[lo:]:
                    if r > e:
                        break
                    if pv is not None and pe >= s and ps <= e:
                        prefix.append((v, pv))
    if delayed:
        return GapModel(delayed_constant, np.zeros(len(weight)), span, depth,
                        k - pinned_count, prefix, hits)  # fmt: skip
    return GapModel(constant, np.array(weight, dtype=float), span, depth,
                    k - pinned_count, prefix)  # fmt: skip


def _program(m: GapModel, n: int):
    """(objective, constraints, bounds, integrality) for HiGHS. Variables are the gap variables,
    then (delayed reuse) one hit variable per entry of m.hits."""
    nh = len(m.hits) if m.hits is not None else 0
    nv = m.nvar + nh
    rows: list[int] = []
    cols: list[int] = []
    for v, (s, e) in enumerate(m.span):
        rows.extend(range(s - 1, e))
        cols.extend([v] * (e - s + 1))
    cap = coo_array((np.ones(len(rows)), (rows, cols)), shape=(n, nv)).tocsr()
    cover = np.asarray(cap.sum(axis=1)).ravel()
    keep = np.flatnonzero(cover > m.room)  # rows that can never bind are dropped
    blocks = [cap[keep]]
    upper = [m.room[keep].astype(float)]
    pairs = list(m.prefix)  # x <= z as (x, z)
    if m.hits is not None:
        for i, (_, need) in enumerate(m.hits):
            pairs.extend((m.nvar + i, v) for v in need)
    if pairs:
        pr = np.arange(len(pairs))
        lo = [x for x, _ in pairs]
        hi = [z for _, z in pairs]
        blocks.append(coo_array((np.concatenate([np.ones(len(pr)), -np.ones(len(pr))]),
                                 (np.concatenate([pr, pr]), lo + hi)),
                                shape=(len(pr), nv)).tocsr())  # fmt: skip
        upper.append(np.zeros(len(pr)))
    a = vstack(blocks).tocsr()
    cons = LinearConstraint(a, -np.inf, np.concatenate(upper)) if a.shape[0] else None
    c = -np.concatenate([m.weight, [w for w, _ in (m.hits or [])]])
    integrality = np.concatenate([np.ones(m.nvar), np.zeros(nh)])
    return c, cons, Bounds(np.zeros(nv), np.ones(nv)), integrality


def opt_cost(
    seq: Sequence[TimedRequest], instance: Instance, time_limit: float | None = None
) -> int:
    """OPT by the gap program. Raises ValueError if some pinned set exceeds the capacity, and
    RuntimeError if HiGHS does not prove an optimum (for example on hitting `time_limit`).

    With holes the LP relaxation is integral (interval matrix), so its optimum is OPT and no
    branching is needed; the integer program is still run if the LP value is ever fractional."""
    m = build(seq, instance)
    if m.nvar == 0:
        return m.constant
    c, cons, bounds, integrality = _program(m, len(seq))
    if instance.holes:
        lp = milp(c, constraints=cons, bounds=bounds)
        if lp.status == 0 and lp.x is not None:
            total = m.constant + lp.fun
            if abs(total - round(total)) <= 1e-6:
                return round(total)
    options: dict[str, float] = {"mip_rel_gap": 0.0}
    if time_limit is not None:
        options["time_limit"] = time_limit
    res = milp(c, constraints=cons, integrality=integrality, bounds=bounds, options=options)
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS did not prove an optimum: {res.message}")
    total = m.constant + res.fun
    best = round(total)
    if abs(total - best) > 1e-6:
        raise RuntimeError(f"gap ILP optimum {total} is not an integer")
    return int(best)


def round_schedule(m: GapModel, y: np.ndarray, n: int) -> int:
    """Cost of a feasible schedule built from fractional y: keep every gap with y = 1, then add
    gaps greedily (highest y first, shallow first) while capacity and prefix closure allow."""
    load = np.zeros(n, dtype=np.int64)
    kept = np.zeros(m.nvar, dtype=bool)
    needs: list[list[int]] = [[] for _ in range(m.nvar)]
    for c, p in m.prefix:
        needs[c].append(p)
    order = sorted(
        range(m.nvar), key=lambda v: (-round(y[v], 6), m.depth[v], m.span[v][1] - m.span[v][0])
    )
    for _ in range(3):  # a child can come before its parent at equal y; a few passes catch it
        changed = False
        for v in order:
            if kept[v] or not all(kept[p] for p in needs[v]):
                continue
            s, e = m.span[v]
            if (load[s - 1 : e] + 1 <= m.room[s - 1 : e]).all():
                load[s - 1 : e] += 1
                kept[v] = True
                changed = True
        if not changed:
            break
    if m.hits is None:
        return int(m.constant - m.weight[kept].sum())
    return int(m.constant - sum(w for w, need in m.hits if kept[need].all()))


def lp_bounds(seq: Sequence[TimedRequest], instance: Instance) -> tuple[int, int]:
    """(lower, upper) with lower <= OPT <= upper, from the LP relaxation of the gap program and
    a greedy rounding of it. Equal bounds prove OPT. Costs are integers, so lower is rounded up."""
    m = build(seq, instance)
    if m.nvar == 0:
        return m.constant, m.constant
    c, cons, bounds, _ = _program(m, len(seq))
    res = milp(c, constraints=cons, bounds=bounds)  # no integrality: just the LP
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS could not solve the LP: {res.message}")
    lower = math.ceil(m.constant + res.fun - 1e-6)
    upper = round_schedule(m, res.x, len(seq))
    if upper < lower:
        raise RuntimeError(f"rounded schedule {upper} beats the LP bound {lower}: a bug")
    return lower, upper
