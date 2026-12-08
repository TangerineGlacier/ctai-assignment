"""OPT solver scaling (plan §5.6): where do the DP and the ILP stop being practical?

    python benchmarks/bench_opt.py                     # throughput check + default grid
    python benchmarks/bench_opt.py --sessions 2,3,4,5,6 --depths 2,4,8 --lengths 20,80
    python benchmarks/bench_opt.py --out experiments/results/opt_scaling.jsonl

For every cell (sessions m, depth D, shared prefix s, length n, duration set) it solves a few
random sequences with each solver and reports the mean and worst time and the DP's largest
frontier. K is the middle of the plan's range, D + s .. universe - 1. A solver that goes past
`--budget` seconds on one sequence (the ILP stops itself there) is reported as TIMEOUT and
skipped for every larger cell of the same shape.

Random sequences are a soft load: adversarial ones keep more states alive. Treat the frontier
sizes here as a floor, and rerun on the adversary's output once it exists.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from prefixadv.model import CostModel, Instance, Universe
from prefixadv.opt import dp, ilp, sat
from prefixadv.timing import fits, pinned_sets, sequential, start_order, with_durations

TARGET = 1_000  # ratio evaluations per second (plan §11); OPT must leave room for the simulator


def make_seq(uni: Universe, k: int, length: int, durations: list[int], rng: random.Random):
    blocks = sorted(uni.parent)
    reqs = [uni.path(rng.choice(blocks)) for _ in range(length)]
    if durations == [1]:
        return sequential(reqs)
    for _ in range(50):
        seq = with_durations(reqs, [rng.choice(durations) for _ in reqs])
        if fits(seq, k):
            return seq
    return sequential(reqs)


def dp_run(seq, inst) -> tuple[int, int]:
    frontier, peak = dp.initial_frontier(), 1
    for idx, pinned in zip(start_order(seq), pinned_sets(seq)):
        frontier = dp.step(frontier, seq[idx].blocks, pinned, inst)
        peak = max(peak, len(frontier))
    return min(frontier.values()), peak


def throughput() -> None:
    uni = Universe.chains(3, 4)
    inst = Instance(uni, 6, CostModel())
    rng = random.Random(0)
    seqs = [make_seq(uni, 6, 20, [1], rng) for _ in range(500)]
    start = time.perf_counter()
    for s in seqs:
        dp.opt_cost(s, inst)
    rate = len(seqs) / (time.perf_counter() - start)
    verdict = "ok" if rate >= 2 * TARGET else "TOO SLOW"
    print(f"DP on the §6.4 instance (3x4, K=6, n=20): {rate:,.0f} solves/s "
          f"(want >= {2 * TARGET:,} so the simulator fits too) {verdict}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ints = lambda s: [int(x) for x in s.split(",")]
    ap.add_argument("--sessions", type=ints, default=[2, 3, 4, 5, 6])
    ap.add_argument("--depths", type=ints, default=[2, 4, 8])
    ap.add_argument("--shared", type=ints, default=[0, 2])
    ap.add_argument("--lengths", type=ints, default=[20, 80])
    ap.add_argument("--durations", default="1;1,2,4", help="duration sets, ';'-separated")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--budget", type=float, default=20.0, help="seconds per solve before skipping")
    ap.add_argument("--solvers", default="dp,ilp", help="any of dp, ilp, sat")
    ap.add_argument("--holes", action="store_true", help="stretch B: any unpinned block may go")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    dur_sets = [ints(d) for d in args.durations.split(";")]
    solvers = args.solvers.split(",")

    throughput()
    print("| solver | m | D | s | K | n | durations | mean s | max s | DP peak frontier |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    out = args.out.open("a") if args.out else None
    blown: set[tuple] = set()  # (solver, D, s, n, durations) shapes that went past the budget
    for d in args.depths:
        for s in args.shared:
            for n in args.lengths:
                for durs in dur_sets:
                    for m in args.sessions:
                        uni = Universe.chains(m, d, s)
                        k = (d + s + len(uni) - 1) // 2
                        rng = random.Random(args.seed)
                        seqs = [make_seq(uni, k, n, durs, rng) for _ in range(args.reps)]
                        inst = Instance(uni, k, CostModel(), holes=args.holes)
                        costs: dict[str, list[int]] = {}
                        for solver in solvers:
                            shape = (solver, d, s, n, tuple(durs))
                            if shape in blown:
                                continue
                            times, peaks, cs = [], [], []
                            timed_out = False
                            for seq in seqs:
                                t0 = time.perf_counter()
                                try:
                                    if solver == "dp":
                                        c, peak = dp_run(seq, inst)
                                        peaks.append(peak)
                                    elif solver == "ilp":
                                        c = ilp.opt_cost(seq, inst, time_limit=args.budget)
                                    else:
                                        c = sat.opt_cost(seq, inst)
                                except RuntimeError as e:  # the ILP's time limit
                                    if "time limit" not in str(e).lower():
                                        raise
                                    timed_out = True
                                times.append(time.perf_counter() - t0)
                                if timed_out or times[-1] > args.budget:
                                    blown.add(shape)
                                    timed_out = True
                                    break
                                cs.append(c)
                            costs[solver] = cs
                            row = {
                                "solver": solver, "sessions": m, "depth": d, "shared": s,
                                "capacity": k, "length": n, "durations": durs,
                                "mean_s": sum(times) / len(times), "max_s": max(times),
                                "dp_peak_frontier": max(peaks) if peaks else None,
                                "solved": len(cs), "timed_out": timed_out,
                                "seed": args.seed, "holes": args.holes,
                            }
                            mean = "TIMEOUT" if timed_out else f"{row['mean_s']:.4f}"
                            print(f"| {solver} | {m} | {d} | {s} | {k} | {n} | "
                                  f"{','.join(map(str, durs))} | {mean} | "
                                  f"{row['max_s']:.4f} | {row['dp_peak_frontier'] or ''} |",
                                  flush=True)
                            if out:
                                out.write(json.dumps(row) + "\n")
                        done = [c for c in costs.values() if len(c) == len(seqs)]
                        assert all(c == done[0] for c in done), (m, d, s, n, durs, costs)
    if out:
        out.close()


if __name__ == "__main__":
    main()
