"""Pick the worst E2 sequences per policy for E4 (plan: "send the top 50 E2 sequences").

Taking the 50 worst overall would be almost all LFU, whose ratios are far higher than the
other policies', so this takes the worst few per policy instead: by default 10 each for the
deterministic policies and 5 each for the randomised ones, 50 in all. Within a policy, rows are
ranked by ratio, then by gap. Each output row is the full E2 results row, so it carries the
instance (sessions, depth, shared, capacity, cost, durations), both costs, the ratio and the
sequence with its timing. Only rows with immediate reuse (version 1) are taken, unless
--reuse says otherwise; rows written before E2 had a reuse axis count as immediate.

    python scripts/e2_top_sequences.py [--results experiments/results/e2.jsonl]
                                       [--out experiments/handoff/e2_top50.jsonl]
                                       [--reuse immediate|delayed]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PER_POLICY = {"lru": 10, "fifo": 10, "lfu": 10, "cost_aware": 10, "random_leaf": 5, "random": 5}


def top_rows(
    rows: list[dict], per_policy: dict[str, int] = PER_POLICY, reuse: str = "immediate"
) -> list[dict]:
    """The worst rows per policy, in the order of `per_policy`, each policy's worst first."""
    out = []
    for policy, k in per_policy.items():
        mine = [r for r in rows if r["policy"] == policy and r.get("experiment") == "E2"
                and r.get("reuse", "immediate") == reuse]  # fmt: skip
        mine.sort(key=lambda r: (-r["ratio"], -r["gap"]))
        out.extend(mine[:k])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("experiments/results/e2.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("experiments/handoff/e2_top50.jsonl"))
    ap.add_argument("--reuse", choices=("immediate", "delayed"), default="immediate")
    args = ap.parse_args(argv)
    if not args.results.exists():
        print(f"error: {args.results} not found; run E2 first", file=sys.stderr)
        return 1
    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    picked = top_rows(rows, reuse=args.reuse)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in picked))
    counts = Counter(r["policy"] for r in picked)
    print(f"{len(picked)} rows -> {args.out}: " + ", ".join(f"{p} {n}" for p, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
