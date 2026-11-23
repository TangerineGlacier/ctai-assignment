"""E1 at trace scale: our simulator against PrefixSim on the same real trace slices.

    python scripts/e1_slices.py                  # every slice in SLICES, 3 workers
    python scripts/e1_slices.py --only coder:2000 --jobs 1   # one slice, e.g. to time it

Each job takes one (trace, first n requests) slice, sets capacities to multiples of the slice's
own peak pinned count, and runs our simulator (LRU and FIFO) and the PrefixSim binary (lru,
fifo) on exactly those requests at exactly those capacities, uniform cost. Rows go to
experiments/results/e1_slices.jsonl in the E1 schema plus "source" and "cost_model"; per-run
diagnostics (PrefixSim's skipped requests, wall times, peak memory) to e1_slices_meta.json.
`--table` prints the markdown tables of docs/e1_slices.md from an existing rows file.

Our side uses the test-only stand-ins RefLRU/RefFIFO (tests/reference.py) until the registered
"lru"/"fifo" land; the policy label says which ("lru (stand-in)" vs "lru (ours)"). PrefixSim's
JSONL export, binary path and RESULT parser come from scripts/prefixsim_parity.py.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prefixsim_parity import BIN, our_policy, parse_results, write_prefixsim_jsonl

from prefixadv import trace_io
from prefixadv.analysis.concurrency import suggest_capacity
from prefixadv.analysis.e1 import run_e1
from prefixadv.model import TimedRequest
from prefixadv.policies.base import available, register

OUT = ROOT / "experiments" / "results"
BAILIAN = ["traceA", "traceB", "thinking", "coder"]
MADSYS = ["freeinference", "chutes"]
# (trace, first n requests): one slice per trace, plus a larger one for traceA and chutes
SLICES = [
    ("traceA", 4_000),
    ("traceA", 8_000),
    ("traceB", 4_000),
    ("thinking", 3_000),
    ("coder", 3_000),
    ("freeinference", 2_000),
    ("chutes", 2_000),
    ("chutes", 5_000),
]
MULTIPLES = [0.5, 1, 2, 4, 8]  # x the slice's peak pinned count; 0.5x is the overflow regime
COST_MODEL = "uniform"
# Bailian has no end times: duration = base + ticks_per_token x output_length (docs/concurrency.md)
BAILIAN_READ = {"tick_seconds": 0.001, "intern": True, "ticks_per_token": 30, "base": 1}
TICK_US = 1000  # Madsys: 1 tick = 1 ms


def our_label(policy: str) -> str:
    """The row label of our simulator's policy, registered so run_e1 can make it by name."""
    real = policy in available()
    label = f"{policy} (ours)" if real else f"{policy} (stand-in)"
    if label not in available():
        register(label)(lambda: our_policy(policy))
    return label


def load_slice(trace: str, n: int, workdir: Path) -> list[TimedRequest]:
    """The first n requests of a trace in file order (Bailian: by start; lcp: by completion)."""
    if trace in BAILIAN:
        # read_trace has no limit, so read the first n lines from a copy, not the whole file
        part = workdir / f"{trace}_{n}.jsonl"
        src = ROOT / "data" / "bailian" / f"qwen_{trace}_blksz_16.jsonl"
        with src.open() as f, part.open("w") as g:
            g.writelines(itertools.islice((ln for ln in f if ln.strip()), n))
        _, seq = trace_io.read_trace(part, **BAILIAN_READ)
        part.unlink()
        return seq
    _, seq = trace_io.read_lcp(ROOT / "data" / "madsys" / f"{trace}.lcp.zst", TICK_US, limit=n)
    return seq


def capacities(peak: int, multiples: Sequence[float]) -> list[int]:
    return [max(1, round(m * peak)) for m in multiples]


def run_ours(name: str, seq: Sequence[TimedRequest], caps: Sequence[int]) -> list[dict]:
    uni = trace_io.build_universe(r.blocks for r in seq)
    rows = []
    for policy in ("lru", "fifo"):
        for row in run_e1(our_label(policy), name, uni, seq, caps):
            rows.append({**row, "source": "ours", "cost_model": COST_MODEL})
    return rows


def run_prefixsim(
    name: str, seq: Sequence[TimedRequest], caps: Sequence[int], workdir: Path
) -> tuple[list[dict], dict[int, dict[str, int]]]:
    """Rows for PrefixSim's lru and fifo, and its skipped-request count per capacity."""
    jsonl, lcp = workdir / f"{name}.jsonl", workdir / f"{name}.lcp"
    write_prefixsim_jsonl(seq, jsonl)
    subprocess.run([BIN / "traceConvLLM", "--input", jsonl, "--output", lcp],
                   check=True, capture_output=True)  # fmt: skip
    jsonl.unlink()
    rows, skipped = [], {}
    for k in caps:
        run = subprocess.run(
            [BIN / "prefixsim", "--trace", f"{lcp}.zst", "--cache-size", str(k),
             "--algo", "lru,fifo", "--cost-model", COST_MODEL],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
        res = parse_results(run.stdout)
        skipped[k] = {a: int(res[a]["n_req_skipped"]) for a in ("lru", "fifo")}
        for algo in ("lru", "fifo"):
            rows.append({"experiment": "E1", "trace": name, "policy": f"{algo} (PrefixSim)",
                         "capacity": int(k), "compute_saving": float(res[algo]["compute_saving_ratio"]),
                         "hit_ratio": float(res[algo]["block_hit_ratio"]),
                         "source": "prefixsim", "cost_model": COST_MODEL})  # fmt: skip
    Path(f"{lcp}.zst").unlink()
    return rows, skipped


def have_prefixsim() -> bool:
    return (BIN / "prefixsim").exists() and (BIN / "traceConvLLM").exists()


def job(trace: str, n: int, multiples: Sequence[float] = MULTIPLES) -> dict[str, Any]:
    """One slice: load, size, run both simulators. Runs in a spawned worker."""
    name = f"{trace}[:{n}]"
    workdir = OUT / "e1_slices"
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seq = load_slice(trace, n, workdir)
    peak = suggest_capacity(seq)
    caps = capacities(peak, multiples)
    t1 = time.perf_counter()
    rows = run_ours(name, seq, caps)
    t2 = time.perf_counter()
    ps_rows, skipped = run_prefixsim(name, seq, caps, workdir) if have_prefixsim() else ([], {})
    t3 = time.perf_counter()
    kb = 1024
    return {
        "rows": rows + ps_rows,
        "meta": {
            "trace": name, "requests": len(seq), "blocks": sum(len(r.blocks) for r in seq),
            "universe": len({b for r in seq for b in r.blocks}), "peak_pinned": peak,
            "multiples": list(multiples), "capacities": caps, "prefixsim_skipped": skipped,
            "load_s": round(t1 - t0, 1), "ours_s": round(t2 - t1, 1),
            "prefixsim_s": round(t3 - t2, 1),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // kb,
        },
    }  # fmt: skip


# --- tables for docs/e1_slices.md ---------------------------------------------------------


def gap_table(rows: Sequence[dict], trace: str, peak: int | None = None) -> str:
    """One trace: per capacity and policy, ours vs PrefixSim and the gap (ours - PrefixSim)."""
    by = {(r["source"], r["policy"].split()[0], r["capacity"]): r
          for r in rows if r["trace"] == trace}  # fmt: skip
    caps = sorted({c for _, _, c in by})
    out = [("| capacity | policy | saving ours | saving PrefixSim | gap | hit ours | "
           "hit PrefixSim | gap |"), "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in caps:
        mult = f" ({k / peak:g}x)" if peak else ""
        for p in ("lru", "fifo"):
            o, s = by.get(("ours", p, k)), by.get(("prefixsim", p, k))
            if o is None:
                continue
            cells = [f"{k:,}{mult}", p]
            for key in ("compute_saving", "hit_ratio"):
                cells.append(f"{o[key]:.4f}")
                cells += [f"{s[key]:.4f}", f"{o[key] - s[key]:+.4f}"] if s else ["n/a", "n/a"]
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def tables(rows: Sequence[dict], meta: Sequence[dict]) -> str:
    peaks = {m["trace"]: m["peak_pinned"] for m in meta}
    traces = list(dict.fromkeys(r["trace"] for r in rows))
    return "\n\n".join(f"### {t}\n\n{gap_table(rows, t, peaks.get(t))}" for t in traces)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=3, help="worker processes (default 3)")
    ap.add_argument("--only", nargs="*", help="slices as trace:n, instead of SLICES")
    ap.add_argument("--table", action="store_true", help="print tables from the rows file")
    args = ap.parse_args()
    rows_path, meta_path = OUT / "e1_slices.jsonl", OUT / "e1_slices_meta.json"
    if args.table:
        rows = [json.loads(ln) for ln in rows_path.open()]
        print(tables(rows, json.loads(meta_path.read_text())))
        return 0
    slices = [(t, int(n)) for t, n in (s.split(":") for s in args.only)] if args.only else SLICES
    if not have_prefixsim():
        print("prefixsim binary not built: running our side only")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
        futs = {pool.submit(job, t, n): (t, n) for t, n in slices}
        for fut in as_completed(futs):
            res = fut.result()
            rows += res["rows"]
            meta.append(res["meta"])
            print(json.dumps(res["meta"]), flush=True)
    order = {f"{t}[:{n}]": i for i, (t, n) in enumerate(slices)}
    rows.sort(key=lambda r: (order[r["trace"]], r["source"], r["policy"], r["capacity"]))
    meta.sort(key=lambda m: order[m["trace"]])
    with rows_path.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(rows)} rows to {rows_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
