"""Write E4's annotated example sequences into docs/notes/m4_findings.md (plan §8, E4 output).

Each example is one E2 sequence from the E4 handoff file, replayed step by step: what each
request asks for, what the policy pays and evicts, and what one optimal schedule pays and
evicts. The tables replace the text between the two marker comments in the findings file, so
running this again regenerates them; the prose around them is written by hand.

    python scripts/e4_examples.py [--handoff experiments/handoff/e2_top50.jsonl]
                                  [--out docs/notes/m4_findings.md] [--check]

--check exits 1 if the file's tables differ from what would be written, without writing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from prefixadv.analysis.patterns import instance_of, opt_schedule, sequence_of
from prefixadv.model import Instance, TimedRequest
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate

START, END = "<!-- e4-examples:start -->", "<!-- e4-examples:end -->"

# (policy, ratio_exact, sessions, depth, capacity, durations): picked for being small enough
# to read while showing each failure, from the 50 worst sequences of each policy.
EXAMPLES = (
    ("lru", "23/11", 4, 2, 4, [1]),
    ("lfu", "17/3", 3, 2, 2, [1]),
    ("lru", "2", 4, 2, 4, [1, 2, 4]),
)


def find(rows: Sequence[Mapping[str, Any]], key: tuple) -> Mapping[str, Any]:
    fields = ("policy", "ratio_exact", "sessions", "depth", "capacity", "durations")
    for row in rows:
        if tuple(row[f] for f in fields) == key and row["shared"] == 0:
            return row
    raise LookupError(f"no handoff row with {dict(zip(fields, key, strict=True))}")


def name(block: int, depth: int) -> str:
    """Session letter and 1-based depth: block 5 with depth 2 is C2."""
    return f"{chr(ord('A') + block // depth)}{block % depth + 1}"


def names(blocks: Sequence[int] | set[int] | frozenset[int], depth: int) -> str:
    return ", ".join(name(b, depth) for b in sorted(blocks)) or "–"


def replay(policy: str, seq: Sequence[TimedRequest], instance: Instance) -> list[dict[str, Any]]:
    """Per start: the policy's cost and the blocks it evicted during that start."""
    pol = make_policy(policy)
    evicted: dict[int, list[int]] = {}
    current = {"t": -1}
    inner_start, inner_evict = pol.on_start, pol.on_evict

    def on_start(t: int, request: TimedRequest, hit_len: int) -> None:
        current["t"] = t
        inner_start(t, request, hit_len)

    def on_evict(block: int) -> None:
        evicted.setdefault(current["t"], []).append(block)
        inner_evict(block)

    pol.on_start, pol.on_evict = on_start, on_evict  # type: ignore[method-assign]
    res = simulate(pol, seq, instance)
    return [{"cost": c, "evicted": evicted.get(t, [])} for t, c in enumerate(res.per_request_cost)]


def table(row: Mapping[str, Any]) -> str:
    instance, seq = instance_of(row), sequence_of(row)
    depth = row["depth"]
    steps = replay(row["policy"], seq, instance)
    schedule = opt_schedule(seq, instance)
    policy_total = sum(s["cost"] for s in steps)
    opt_total = sum(c for c, _ in schedule)
    assert Fraction(policy_total, opt_total) == Fraction(row["ratio_exact"]), "replay differs"
    overlap = any(r.end - r.start > 1 for r in seq)
    head = ["t", "request"] + (["in flight"] if overlap else [])
    head += [f"{row['policy']} pays", f"{row['policy']} evicts", "OPT pays", "OPT evicts"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    before: frozenset[int] = frozenset()
    for t, (r, step, (paid, after)) in enumerate(zip(seq, steps, schedule, strict=True)):
        leaf = max(r.blocks, key=lambda b: instance.universe.depth[b])
        cells = [str(t + 1), name(leaf, depth)]
        if overlap:
            cells.append(f"{r.start}–{r.end}")
        cells += [str(step["cost"]), names(step["evicted"], depth), str(paid),
                  names(before - after, depth)]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
        before = after
    lines.append(f"| total | | {'| ' if overlap else ''}{policy_total} | | {opt_total} | |")
    if row["cost"].startswith("linear:"):
        a, b = row["cost"].removeprefix("linear:").split(",")
        cost = f"linear cost c(d) = {a} + {'' if b == '1' else b}d"
    else:
        cost = f"{row['cost']} cost"
    title = (
        f"**{row['policy'].upper()}, ratio {row['ratio_exact']} "
        f"({float(Fraction(row['ratio_exact'])):.2f}).** {row['sessions']} sessions of depth "
        f"{depth}, K = {row['capacity']}, {cost}, {len(seq)} requests"
        + (f", durations drawn from {row['durations']}" if overlap else ", one at a time")
        + "."
    )
    return title + "\n\n" + "\n".join(lines)


def render(rows: Sequence[Mapping[str, Any]]) -> str:
    intro = (
        "Generated by `scripts/e4_examples.py` from the E4 handoff file. A request is named by "
        "its deepest block: session letter and depth, so B2 asks for B1 and B2. "
        '"Pays" is the cost of the blocks missed; "evicts" lists the blocks evicted to make '
        "room for that request. OPT is one optimal schedule (the DP's, traced back)."
    )
    return "\n\n".join([intro, *(table(find(rows, key)) for key in EXAMPLES)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--handoff", type=Path, default=Path("experiments/handoff/e2_top50.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("docs/notes/m4_findings.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.handoff.read_text().splitlines() if line.strip()]
    text = args.out.read_text()
    if text.count(START) != 1 or text.count(END) != 1:
        print(f"error: {args.out} needs one {START} and one {END}", file=sys.stderr)
        return 1
    head, rest = text.split(START)
    _, tail = rest.split(END)
    new = f"{head}{START}\n{render(rows)}\n{END}{tail}"
    if args.check:
        return 0 if new == text else 1
    args.out.write_text(new)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
