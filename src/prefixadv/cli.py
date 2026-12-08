"""Command line (plan §11).

    python -m prefixadv.cli ratio --policy lru --chains 3x4 --capacity 6 --seq-file example.jsonl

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


def parse_chains(spec: str) -> Universe:
    """"3x4" is 3 sessions of depth 4; "3x4+2" adds a shared prefix of 2 blocks."""
    try:
        body, _, shared = spec.partition("+")
        sessions, depth = (int(x) for x in body.lower().split("x"))
        return Universe.chains(sessions, depth, int(shared or 0))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected MxD or MxD+S, got {spec!r}") from e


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
