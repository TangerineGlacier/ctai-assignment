"""Faster OPT: compare the exact solvers and the LP bounds on the same instances.

    python benchmarks/bench_fast_opt.py                              # default grid
    python benchmarks/bench_fast_opt.py --cells 8x8x320,16x16x320 --solvers ilp,gap,bounds
    uv run --with ortools python benchmarks/bench_fast_opt.py --solvers gap,cpsat
    python benchmarks/bench_fast_opt.py --trace data/mooncake/toolagent_trace.jsonl \\
        --requests 500,2000 --multiples 1,4 --solvers gap,bounds

Solvers:
    dp      state-space DP (opt/dp.py); only for universes of at most --dp-max blocks
    sat     SAT decision version + binary search (opt/sat.py); same size limit
    ilp     one 0/1 variable per block per start, HiGHS (opt/ilp.py)
    gap     one 0/1 variable per gap between uses of a block, HiGHS (opt/gap.py)
    cpsat   the gap program in OR-Tools CP-SAT, all cores (needs `--with ortools`)
    bounds  LP relaxation of the gap program + greedy rounding: lower <= OPT <= upper

Grid mode: a cell "MxDxN" is M sessions of depth D (no shared prefix), N random requests, K in
the middle of the plan's range (as bench_opt.py). Trace mode: the first N requests of a real
trace at multiples of their peak pinned blocks, with LRU's cost, so the LRU/OPT ratio is
bracketed by the bounds. A solver that times out on a cell is skipped for larger cells.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_opt import make_seq

from prefixadv.model import CostModel, Instance, Universe
from prefixadv.opt import dp, gap, ilp, sat

TIMEOUT = "TIMEOUT"


def cpsat_cost(seq, inst, budget: float) -> int:
    from ortools.sat.python import cp_model

    m = gap.build(seq, inst)
    if m.nvar == 0:
        return m.constant
    model = cp_model.CpModel()
    y = [model.NewBoolVar(f"y{v}") for v in range(m.nvar)]
    cover: list[list[int]] = [[] for _ in range(len(seq))]
    for v, (s, e) in enumerate(m.span):
        for t in range(s - 1, e):
            cover[t].append(v)
    for t, vs in enumerate(cover):
        if len(vs) > m.room[t]:
            model.Add(sum(y[v] for v in vs) <= int(m.room[t]))
    for c, p in m.prefix:
        model.AddImplication(y[c], y[p])
    model.Maximize(sum(int(w) * y[v] for v, w in enumerate(m.weight)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = budget
    solver.parameters.num_workers = 0  # all cores
    status = solver.Solve(model)
    if status != cp_model.OPTIMAL:
        raise RuntimeError("CP-SAT: time limit reached")
    return int(m.constant - round(solver.ObjectiveValue()))


def solve(name: str, seq, inst, budget: float):
    """(cost, extra) or raises RuntimeError on a time-out."""
    if name == "dp":
        return dp.opt_cost(seq, inst), {}
    if name == "sat":
        return sat.opt_cost(seq, inst), {}
    if name == "ilp":
        return ilp.opt_cost(seq, inst, time_limit=budget), {}
    if name == "gap":
        return gap.opt_cost(seq, inst, time_limit=budget), {}
    if name == "cpsat":
        return cpsat_cost(seq, inst, budget), {}
    if name == "bounds":
        lo, hi = gap.lp_bounds(seq, inst)
        return None, {"lower": lo, "upper": hi}
    raise ValueError(name)


def sizes(seq, inst) -> dict:
    nb = len({b for r in seq for b in r.blocks})
    m = gap.build(seq, inst)
    return {
        "ilp_vars": nb * len(seq),
        "gap_vars": m.nvar,
        "accesses": sum(len(r.blocks) for r in seq),
    }


def run_cell(label, seqs, inst, solvers, args, blown, out, policy_cost=None):
    sz = sizes(seqs[0], inst)
    costs: dict[str, list[int]] = {}
    bounds: list[tuple[int, int]] = []
    for name in solvers:
        if name in blown or (name in ("dp", "sat") and len(inst.universe) > args.dp_max):
            continue
        times, got, extra = [], [], []
        timed_out = False
        for seq in seqs:
            t0 = time.perf_counter()
            try:
                c, ex = solve(name, seq, inst, args.budget)
            except RuntimeError as e:
                if "time limit" not in str(e).lower():
                    raise
                timed_out = True
            times.append(time.perf_counter() - t0)
            if timed_out or times[-1] > args.budget:
                timed_out = True
                blown.add(name)
                break
            got.append(c)
            extra.append(ex)
        if got and got[0] is not None:
            costs[name] = got
        row = {"cell": label, "solver": name, "K": inst.capacity, "holes": inst.holes, **sz,
               "mean_s": sum(times) / len(times), "max_s": max(times), "timed_out": timed_out,
               "costs": got}  # fmt: skip
        note = ""
        if name == "bounds" and not timed_out:
            lo = [e["lower"] for e in extra]
            hi = [e["upper"] for e in extra]
            row |= {"lower": lo, "upper": hi}
            bounds = list(zip(lo, hi))
            worst = max((h - lw) / lw for lw, h in zip(lo, hi))
            proven = sum(lw == h for lw, h in zip(lo, hi))
            note = f"gap ≤ {worst:.2%}, OPT proven {proven}/{len(lo)}"
            if policy_cost is not None:
                pc = policy_cost[: len(lo)]
                row["lru_cost"] = pc
                note += "; LRU/OPT in " + ", ".join(f"[{p / h:.3f}, {p / lw:.3f}]"
                                                    for p, lw, h in zip(pc, lo, hi))  # fmt: skip
        elif got and policy_cost is not None and got[0] is not None:
            row["lru_cost"] = policy_cost[: len(got)]
            note = "LRU/OPT " + ", ".join(f"{p / c:.3f}" for p, c in zip(policy_cost, got))
        t = TIMEOUT if timed_out else f"{row['mean_s']:.3f}"
        print(f"| {label} | {name} | {inst.capacity} | {sz['ilp_vars']:,} | {sz['gap_vars']:,} | "
              f"{t} | {row['max_s']:.3f} | {note} |", flush=True)  # fmt: skip
        if out:
            out.write(json.dumps(row) + "\n")
    done = [c for c in costs.values() if len(c) == len(seqs)]
    assert all(c == done[0] for c in done), (label, costs)
    if done and bounds:
        assert all(lw <= c <= h for c, (lw, h) in zip(done[0], bounds)), (label, done, bounds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="4x4x40,6x8x80,8x8x320,16x8x320,16x16x320,32x16x320,"
                    "8x8x1280,64x16x1280,128x16x2560")  # fmt: skip
    ap.add_argument("--solvers", default="dp,sat,ilp,gap,bounds")
    ap.add_argument("--durations", default="1,2,4", help="random durations per request")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--dp-max", type=int, default=48, help="largest universe for dp and sat")
    ap.add_argument("--holes", action="store_true")
    ap.add_argument("--reuse", default="immediate", choices=["immediate", "delayed"])
    ap.add_argument("--cost", default="uniform", help="uniform or linear:A,B")
    ap.add_argument("--trace", type=Path, help="real trace (trace mode)")
    ap.add_argument("--requests", default="500,2000", help="trace mode: slice lengths")
    ap.add_argument("--multiples", default="1,4", help="trace mode: K / peak pinned blocks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    solvers = args.solvers.split(",")
    cost = CostModel.parse(args.cost)
    out = args.out.open("a") if args.out else None
    print("| cell | solver | K | ilp vars | gap vars | mean s | max s | notes |")
    print("|---|---|---|---|---|---|---|---|")
    blown: set[str] = set()
    if args.trace:
        from prefixadv.analysis.concurrency import suggest_capacity
        from prefixadv.analysis.e1 import load_slice
        from prefixadv.policies.base import make_policy
        from prefixadv.simulator import simulate

        for n in map(int, args.requests.split(",")):
            # same reader settings as the E1 configs: Bailian has seconds and needs interning
            kw = {"ticks_per_token": 30, "base": 1}
            if "bailian" in args.trace.parts:
                kw |= {"tick_seconds": 0.001, "intern": True}
            uni, seq = load_slice(args.trace, n, **kw)
            peak = suggest_capacity(seq)
            for mult in map(float, args.multiples.split(",")):
                inst = Instance(uni, max(peak, round(mult * peak)), cost, args.reuse,
                                holes=args.holes)  # fmt: skip
                lru = simulate(make_policy("lru"), seq, inst).cost
                run_cell(f"{args.trace.stem}[:{n}] {mult:g}x", [seq], inst, solvers, args,
                         blown, out, policy_cost=[lru])  # fmt: skip
    else:
        durs = [int(x) for x in args.durations.split(",")]
        for cell in args.cells.split(","):
            m, d, n = map(int, cell.split("x"))
            uni = Universe.chains(m, d)
            k = (d + len(uni) - 1) // 2
            rng = random.Random(args.seed)
            seqs = [make_seq(uni, k, n, durs, rng) for _ in range(args.reps)]
            run_cell(cell, seqs, Instance(uni, k, cost, args.reuse, holes=args.holes), solvers, args,
                     blown, out)  # fmt: skip
    if out:
        out.close()


if __name__ == "__main__":
    main()
