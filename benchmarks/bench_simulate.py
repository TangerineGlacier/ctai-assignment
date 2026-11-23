"""SIM-15 benchmark: how many simulate() calls per second on the plan's §6.4 instance.

Instance: 3 sessions of depth 4 (`--chains 3x4`), K = 6, uniform cost, LRU, sequences of
length 20. The target is 1,000 ratio evaluations per second, so the simulator side alone must
run well above that to leave room for the exact optimum.

    python benchmarks/bench_simulate.py            # sequential and overlapping timing
    python benchmarks/bench_simulate.py --profile  # cProfile of the sequential run

Uses the registered "lru" policy once it exists, else the test reference LRU.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import random
import sys
import time
from pathlib import Path

from prefixadv.model import CostModel, Instance, Universe
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential, with_durations

TARGET = 1_000  # ratio evaluations per second (plan §11)


def lru_policy():
    if "lru" in available():
        return make_policy("lru")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from reference import RefLRU

    return RefLRU()


def make_sequences(uni: Universe, n_seqs: int, length: int, overlap: bool, seed: int):
    rng = random.Random(seed)
    blocks = sorted(uni.parent)
    seqs = []
    for _ in range(n_seqs):
        reqs = [uni.path(rng.choice(blocks)) for _ in range(length)]
        if overlap:
            seqs.append(with_durations(reqs, [rng.randint(1, 2) for _ in reqs]))
        else:
            seqs.append(sequential(reqs))
    return seqs


def run(policy, seqs, instance) -> float:
    """Evaluations per second over all sequences (best of three passes)."""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for s in seqs:
            simulate(policy, s, instance)
        best = min(best, time.perf_counter() - start)
    return len(seqs) / best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=2_000, help="sequences per run")
    ap.add_argument("--length", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chains", default="3x4", help="SESSIONSxDEPTH, as in the CLI")
    ap.add_argument("--capacity", type=int, default=6)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args(argv)

    m, d = (int(x) for x in args.chains.lower().split("x"))
    uni = Universe.chains(m, d)
    instance = Instance(uni, args.capacity, CostModel.parse("uniform"))
    policy = lru_policy()
    seq_runs = make_sequences(uni, args.n, args.length, overlap=False, seed=args.seed)

    if args.profile:
        prof = cProfile.Profile()
        prof.enable()
        for s in seq_runs:
            simulate(policy, s, instance)
        prof.disable()
        pstats.Stats(prof).sort_stats("tottime").print_stats(15)
        return 0

    print(
        f"policy {policy.name}, chains {args.chains}, K={args.capacity}, length {args.length}, {args.n} sequences"
    )
    ok = True
    for label, overlap in (("sequential", False), ("overlapping", True)):
        seqs = (
            seq_runs
            if not overlap
            else make_sequences(uni, args.n, args.length, overlap=True, seed=args.seed)
        )
        rate = run(policy, seqs, instance)
        print(f"  {label:<12} {rate:>9,.0f} simulate/s  ({rate / TARGET:.1f}x the target)")
        ok &= rate >= TARGET
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
