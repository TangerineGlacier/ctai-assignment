"""N6: concurrency of every real trace, and simulator throughput on real slices.

    python scripts/concurrency_table.py                  # both parts
    python scripts/concurrency_table.py --part concurrency
    python scripts/concurrency_table.py --part throughput

Writes the generated tables into docs/concurrency.md between the BEGIN/END markers and leaves
the hand-written text around them alone. Every parameter used is printed into the tables.
Throughput uses the test-only RefLRU (tests/reference.py) until the real policies land.
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from prefixadv import durations, trace_io
from prefixadv.analysis.concurrency import Concurrency, profile
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.simulator import simulate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from reference import RefLRU

BAILIAN = ["traceA", "traceB", "thinking", "coder"]
TICK_SECONDS = 0.001  # Bailian: 1 tick = 1 ms
TICKS_PER_TOKEN = 30  # Bailian duration model: base + 30 ms per output token
SENSITIVITY_TPT = [10, 100]
BASE = 1
TICK_US = 1000  # Madsys: 1 tick = 1 ms, so both families share a time unit
MADSYS_LIMIT = {"freeinference": 20_000, "chutes": 40_000}  # bounded by memory, ~200 MB/1k

# throughput: (trace, first n requests) slices, capacities as multiples of the slice's need
SIM_SLICES = [
    ("traceA", 1_000),
    ("traceA", 5_000),
    ("coder", 1_000),
    ("coder", 5_000),
    ("freeinference", 500),
    ("freeinference", 2_000),
    ("chutes", 1_000),
    ("chutes", 5_000),
]
SIM_MULTIPLES = [1, 2, 4]
BUDGET_S = 60.0  # "practical": one simulate run within this many seconds


def bailian_path(name: str) -> Path:
    return ROOT / "data" / "bailian" / f"qwen_{name}_blksz_16.jsonl"


def madsys_path(name: str) -> Path:
    return ROOT / "data" / "madsys" / f"{name}.lcp.zst"


def load(name: str, limit: int | None = None) -> tuple[Universe, list[TimedRequest], str]:
    """A trace (or its first `limit` requests) and how it was selected."""
    if name in BAILIAN:
        uni, seq = trace_io.read_trace(
            bailian_path(name),
            tick_seconds=TICK_SECONDS,
            intern=True,
            ticks_per_token=TICKS_PER_TOKEN,
            base=BASE,
        )
        if limit is not None:
            seq = seq[:limit]
            uni = trace_io.build_universe(r.blocks for r in seq)
        return uni, seq, "whole trace" if limit is None else f"first {limit:,} requests"
    n = limit or MADSYS_LIMIT[name]
    uni, seq = trace_io.read_lcp(madsys_path(name), tick_us=TICK_US, limit=n)
    return uni, seq, f"first {n:,} requests in file order"


def redurate(seq: Sequence[TimedRequest], ticks_per_token: int) -> list[TimedRequest]:
    """The same requests under another output-length duration model."""
    durs = durations.from_output_length([r.output_length for r in seq], ticks_per_token, BASE)
    return [
        TimedRequest(r.blocks, r.start, r.start + d, r.output_length) for r, d in zip(seq, durs)
    ]


def _hours(seq: Sequence[TimedRequest]) -> float:
    return (max(r.end for r in seq) - min(r.start for r in seq)) * 1e-3 / 3600  # 1 tick = 1 ms


def _row(c: Concurrency) -> str:
    return (
        f"{c.max_in_flight:,} | {c.p50_in_flight:,} | {c.p99_in_flight:,} | "
        f"{c.max_pinned:,} | {c.p50_pinned:,} | {c.p99_pinned:,} | **{c.max_pinned:,}**"
    )


def concurrency_part() -> str:
    head = (
        "| trace | requests used | selection | span (h) | blocks accessed | universe | "
        "max in flight | p50 | p99 | max pinned | p50 | p99 | suggested capacity |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows, sens = [], []
    for name in BAILIAN + list(MADSYS_LIMIT):
        t0 = time.time()
        uni, seq, how = load(name)
        c = profile(seq)
        nblocks = sum(len(r.blocks) for r in seq)
        rows.append(
            f"| {name} | {len(seq):,} | {how} | {_hours(seq):.2f} | {nblocks:,} | {len(uni):,} | "
            f"{_row(c)} |"
        )
        if name in BAILIAN:
            sens.append(f"| {name} | {TICKS_PER_TOKEN} | {_row(c)} |")
            for tpt in SENSITIVITY_TPT:
                sens.append(f"| {name} | {tpt} | {_row(profile(redurate(seq, tpt)))} |")
        print(f"{name}: {len(seq)} requests, {time.time() - t0:.1f}s, {c}", flush=True)
        del uni, seq
        gc.collect()
    params = (
        f"Parameters: Bailian `read_trace(tick_seconds={TICK_SECONDS}, intern=True, "
        f"ticks_per_token={TICKS_PER_TOKEN}, base={BASE})`, i.e. 1 tick = 1 ms and duration = "
        f"{BASE} + {TICKS_PER_TOKEN} x output_length ms. Madsys `read_lcp(tick_us={TICK_US}, "
        f"limit=N)`, 1 tick = 1 ms, real start and completion times. Statistics are taken at "
        "every start event (ends before starts at equal ticks); percentiles are nearest-rank; "
        "suggested capacity = max pinned.\n\n"
    )
    sens_head = (
        "Bailian sensitivity to the duration model (same requests, ticks_per_token varied, "
        f"base={BASE}):\n\n"
        "| trace | ticks_per_token (ms/token) | max in flight | p50 | p99 | max pinned | p50 | "
        "p99 | suggested capacity |\n|---|---|---|---|---|---|---|---|---|\n"
    )
    return params + head + "\n".join(rows) + "\n\n" + sens_head + "\n".join(sens) + "\n"


def practical_size(
    n1: int, t1: float, n2: int, t2: float, budget: float = BUDGET_S
) -> tuple[float, int]:
    """(k, requests that fit in `budget` seconds), fitting t = c * n^k through two slices.

    k comes from the two slices (at least 1: time never grows slower than the requests), so
    the estimate follows the superlinear growth measured instead of assuming a fixed rate."""
    k = max(1.0, math.log(t2 / t1) / math.log(n2 / n1)) if t1 > 0 and n2 > n1 else 1.0
    n = n2 * (budget / t2) ** (1 / k)
    digits = 10 ** max(0, int(math.log10(n)) - 1)  # two significant figures, rounded down
    return k, int(n // digits * digits)


def throughput_part() -> str:
    head = (
        "Policy: RefLRU (tests/reference.py), uniform cost, immediate reuse, `check=False`. "
        "Slice = first n requests of the loaded trace (Bailian: whole file loaded with the "
        "parameters above; Madsys: `read_lcp(limit=n_max)`); universe built from the slice "
        "with `trace_io.build_universe`. Suggested cap = the slice's own peak pinned count; "
        f"capacity = {', '.join(f'{m}x' for m in SIM_MULTIPLES)} that. Wall time of "
        "`simulate` only (loading, universe and profiling excluded), one run each, "
        "single-threaded CPython.\n\n"
        "| trace | requests | blocks | suggested cap | capacity | seconds | blocks/s | "
        "requests/s | evictions | hit ratio |\n|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    worst: dict[str, list[tuple[int, float]]] = {}  # trace -> (n, slowest seconds over caps)
    cache: dict[str, tuple[Universe, list[TimedRequest]]] = {}
    for name, n in SIM_SLICES:
        if name not in cache:
            cache.clear()
            gc.collect()
            limit = max(k for t, k in SIM_SLICES if t == name)
            uni, seq, _ = load(name, None if name in BAILIAN else limit)
            cache[name] = (uni, seq)
        seq = cache[name][1][:n]
        uni = trace_io.build_universe(r.blocks for r in seq)
        need = profile(seq).max_pinned
        nblocks = sum(len(r.blocks) for r in seq)
        slowest = 0.0
        for m in SIM_MULTIPLES:
            t0 = time.perf_counter()
            res = simulate(RefLRU(), seq, Instance(uni, need * m, CostModel()))
            dt = time.perf_counter() - t0
            hit = res.block_hits / (res.block_hits + res.block_misses)
            rows.append(
                f"| {name} | {n:,} | {nblocks:,} | {need:,} | {m}x = {need * m:,} | {dt:.1f} | "
                f"{nblocks / dt:,.0f} | {n / dt:,.0f} | {res.evictions:,} | {hit:.3f} |"
            )
            print(rows[-1], flush=True)
            slowest = max(slowest, dt)
        worst.setdefault(name, []).append((n, slowest))
    size_head = (
        f"\nPractical slice size: the most requests one `simulate` run finishes in "
        f"{BUDGET_S:.0f} s at the slowest capacity above, from t = c n^k fitted through the "
        "trace's two slices (k >= 1), rounded down to two significant figures. Values past "
        "the largest measured slice are extrapolations.\n\n"
        "| trace | slowest run, small slice | slowest run, large slice | fitted k | "
        f"requests in {BUDGET_S:.0f} s |\n|---|---|---|---|---|\n"
    )
    size_rows = []
    for name, pts in worst.items():
        (n1, t1), (n2, t2) = pts[0], pts[-1]
        k, fit = practical_size(n1, t1, n2, t2)
        size_rows.append(
            f"| {name} | {n1:,} in {t1:.1f} s | {n2:,} in {t2:.1f} s | {k:.2f} | **{fit:,}** |"
        )
    return head + "\n".join(rows) + "\n" + size_head + "\n".join(size_rows) + "\n"


def splice(doc: str, part: str, body: str) -> str:
    begin, end = f"<!-- BEGIN generated:{part} -->", f"<!-- END generated:{part} -->"
    block = f"{begin}\n{body}{end}"
    if begin not in doc:
        return doc.rstrip("\n") + f"\n\n{block}\n"
    return re.sub(re.escape(begin) + ".*?" + re.escape(end), lambda _: block, doc, flags=re.DOTALL)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["concurrency", "throughput", "all"], default="all")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "concurrency.md")
    args = ap.parse_args(argv)
    parts = ["concurrency", "throughput"] if args.part == "all" else [args.part]
    for part in parts:
        body = concurrency_part() if part == "concurrency" else throughput_part()
        doc = args.out.read_text() if args.out.exists() else "# Concurrency of the real traces\n"
        args.out.write_text(splice(doc, part, body))
        print(f"wrote {part} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
