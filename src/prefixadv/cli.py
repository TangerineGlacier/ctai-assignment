"""Command line (plan §11).

    python -m prefixadv.cli ratio --policy lru --chains 3x4 --capacity 6 --seq-file example.jsonl
    python -m prefixadv.cli search --policy lru --chains 3x4 --capacity 6 --length 20 \
        --durations 1,2,4 --method local_search --budget 5000 --seed 0 \
        --out experiments/results/demo.jsonl

`search` runs one adversary on one instance and prints the worst sequence it found. With
--out it appends one JSONL record, the same row E2 and E3 write (plan §3.3: instance, policy,
sequence with its timing, both costs, method, budget, seed and git commit).

The sequence file is JSON Lines with `hash_ids`, `timestamp` and optionally `end_timestamp`
(plan §2.1). Times must be whole ticks here; a missing end means one tick after the start.
This is a minimal reader until trace_io.py lands.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from prefixadv import opt
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits


def parse_chains_shape(spec: str) -> tuple[int, int, int]:
    """"3x4" is (3 sessions, depth 4, no shared prefix); "3x4+2" adds a shared prefix of 2."""
    try:
        body, _, shared = spec.partition("+")
        sessions, depth = (int(x) for x in body.lower().split("x"))
        Universe.chains(sessions, depth, int(shared or 0))  # validates the numbers
        return sessions, depth, int(shared or 0)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected MxD or MxD+S, got {spec!r}") from e


def parse_chains(spec: str) -> Universe:
    """"3x4" is 3 sessions of depth 4; "3x4+2" adds a shared prefix of 2 blocks."""
    return Universe.chains(*parse_chains_shape(spec))


def parse_durations(spec: str) -> tuple[int, ...]:
    try:
        durs = tuple(sorted({int(x) for x in spec.split(",")}))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected ticks like 1,2,4, got {spec!r}") from e
    if not durs or durs[0] < 1:
        raise argparse.ArgumentTypeError(f"durations must be positive ticks, got {spec!r}")
    return durs


def _tick(value: object, what: str, line: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float) or value != int(value):
        raise ValueError(f"line {line}: {what} must be a whole number of ticks, got {value!r}")
    return int(value)


def read_sequence(path: Path, universe: Universe) -> list[TimedRequest]:
    seq: list[TimedRequest] = []
    with path.open() as f:
        for n, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            rec = json.loads(raw)
            blocks = tuple(rec["hash_ids"])
            if not universe.is_path(blocks):
                raise ValueError(f"line {n}: hash_ids {list(blocks)} is not a path in the universe")
            start = _tick(rec["timestamp"], "timestamp", n)
            end = _tick(rec.get("end_timestamp", start + 1), "end_timestamp", n)
            seq.append(TimedRequest(blocks, start, end, rec.get("output_length", 0)))
    if not seq:
        raise ValueError(f"{path} has no requests")
    return seq


def cmd_ratio(args: argparse.Namespace) -> int:
    instance = Instance(args.chains, args.capacity, CostModel.parse(args.cost), args.reuse,
                        holes=args.holes)  # fmt: skip
    seq = read_sequence(args.seq_file, instance.universe)
    if not fits(seq, instance.capacity):
        print("warning: some pinned set exceeds the capacity; rule 9 overflow applies",
              file=sys.stderr)
    policy = make_policy(args.policy)
    result = simulate(policy, seq, instance, seed=args.seed)
    try:
        best = opt.opt_cost(seq, instance, method=args.opt)
    except NotImplementedError as e:  # a solver without delayed reuse
        print(f"policy cost: {result.cost}")
        print(f"OPT cost:    not available ({e})")
        return 2
    except ValueError as e:
        if not fits(seq, instance.capacity):  # OPT is undefined once rule 9 applies
            print(f"policy cost: {result.cost}")
            print("OPT cost:    not defined (a pinned set exceeds the capacity)")
            return 2
        raise ValueError(e) from e
    ratio = Fraction(result.cost, best)
    print(f"policy:      {args.policy}")
    print(f"policy cost: {result.cost}")
    print(f"OPT cost:    {best}")
    print(f"ratio:       {ratio} = {float(ratio):.4f}")
    print(f"gap:         {result.cost - best}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from prefixadv.analysis import adversarial

    sessions, depth, shared = args.chains
    if args.method not in adversarial.METHODS:
        raise ValueError(f"unknown method {args.method!r}; expected one of "
                         f"{', '.join(adversarial.METHODS)}")  # fmt: skip
    if args.method == "cruel" and make_policy(args.policy).randomized:
        raise ValueError(f"cruel reads the cache, so it is invalid for the randomised policy "
                         f"{args.policy!r} (plan §6.2)")  # fmt: skip
    CostModel.parse(args.cost)
    cell = adversarial.Cell(sessions, depth, shared, args.capacity, args.length, args.cost,
                            args.durations, args.policy, args.method, args.budget, args.seed,
                            args.reuse)  # fmt: skip
    run = {"restarts": args.restarts, "search_seeds": args.search_seeds,
           "final_seeds": args.final_seeds}  # fmt: skip
    row = adversarial.run_cell(cell, run, "search", adversarial.git_commit())
    if row is None:
        raise ValueError("no legal sequence: every request would overflow the capacity")
    print(f"policy:      {row['policy']} ({row['method']}, budget {row['evaluations']}, "
          f"seed {row['seed']})")  # fmt: skip
    print(f"ratio:       {row['ratio_exact']} = {row['ratio']:.4f}"
          + (f" ± {row['ci95'] / row['opt_cost']:.4f}" if row["ci95"] else ""))
    print(f"policy cost: {row['policy_cost']:g}")
    print(f"OPT cost:    {row['opt_cost']}")
    print(f"found after: {row['found_at']} evaluations, {row['seconds']:.1f}s")
    print("sequence (path end block, start, end):")
    print("  " + " ".join(f"{b[-1]}@{s}-{e}" for b, s, e in row["sequence"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"appended to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prefixadv")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("ratio", help="policy cost against OPT for one sequence")
    r.add_argument("--policy", required=True)
    r.add_argument("--chains", required=True, type=parse_chains, help="MxD or MxD+S")
    r.add_argument("--capacity", required=True, type=int)
    r.add_argument("--seq-file", required=True, type=Path)
    r.add_argument("--cost", default="uniform", help="uniform or linear:A,B")
    r.add_argument("--opt", default="auto",
                   help="OPT solver: auto (default: dp on small universes, else gap), "
                        "dp, gap, ilp, sat or brute")  # fmt: skip
    r.add_argument("--seed", default=0, type=int)
    r.add_argument("--holes", action="store_true", help="stretch B: any unpinned block may go")
    r.add_argument("--reuse", default="immediate", choices=["immediate", "delayed"],
                   help="immediate (version 1, default) or delayed (version 2)")  # fmt: skip
    r.set_defaults(func=cmd_ratio)

    s = sub.add_parser("search", help="search for the worst sequence on one instance")
    s.add_argument("--policy", required=True)
    s.add_argument("--chains", required=True, type=parse_chains_shape, help="MxD or MxD+S")
    s.add_argument("--capacity", required=True, type=int)
    s.add_argument("--length", required=True, type=int)
    s.add_argument("--durations", default=(1,), type=parse_durations,
                   help="allowed request durations in ticks, e.g. 1,2,4 (default 1)")  # fmt: skip
    s.add_argument("--method", default="local_search",
                   help="random_search, cruel, local_search, beam, mcts or exhaustive")
    s.add_argument("--budget", default=3600, type=int, help="objective evaluations")
    s.add_argument("--seed", default=0, type=int)
    s.add_argument("--cost", default="uniform", help="uniform or linear:A,B")
    s.add_argument("--reuse", default="immediate", choices=["immediate", "delayed"])
    s.add_argument("--restarts", default=3, type=int, help="local search restarts")
    s.add_argument("--search-seeds", default=10, type=int,
                   help="policy seeds per evaluation, for randomised policies")  # fmt: skip
    s.add_argument("--final-seeds", default=1000, type=int,
                   help="fresh seeds to re-score the best sequence of a randomised policy")
    s.add_argument("--out", type=Path, help="append the result as one JSONL record")
    s.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError) as e:
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"error: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
