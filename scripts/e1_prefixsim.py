"""E1, PrefixSim half: reference compute-saving numbers on the six real traces.

    python scripts/e1_prefixsim.py [--jobs 8] [--traces a,b] [--costs uniform]

Runs external/PrefixSim/_build/bin/prefixsim over every trace x capacity x algorithm x cost
model, one process per run (prefixsim runs the algorithms of one `--algo` list one after
another, each streaming the trace again, so one process per run loses nothing and spreads over
cores). The four Bailian JSONL traces are converted to lcp once with traceConvLLM. Each run's
stdout goes to experiments/results/e1_prefixsim/logs/ and a finished log is not rerun, so the
script resumes. All RESULT lines are then turned into E1 rows in
experiments/results/e1_prefixsim.jsonl. See docs/e1_prefixsim.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "external" / "PrefixSim" / "_build" / "bin"
OUT = ROOT / "experiments" / "results" / "e1_prefixsim"
ROWS = ROOT / "experiments" / "results" / "e1_prefixsim.jsonl"

TRACES = {
    "traceA": ROOT / "data/bailian/qwen_traceA_blksz_16.jsonl",
    "traceB": ROOT / "data/bailian/qwen_traceB_blksz_16.jsonl",
    "thinking": ROOT / "data/bailian/qwen_thinking_blksz_16.jsonl",
    "coder": ROOT / "data/bailian/qwen_coder_blksz_16.jsonl",
    "freeinference": ROOT / "data/madsys/freeinference.lcp.zst",
    "chutes": ROOT / "data/madsys/chutes.lcp.zst",
}
CAPACITIES = [4096 * 2**i for i in range(9)]  # 4k .. 1m blocks, doubling
MAX_ADDRESS_SPACE = 2 * 1024**3  # bytes per prefixsim run; see run_one
# Our policy set -> PrefixSim's closest algorithms (docs/e1_prefixsim.md has the caveats).
ALGOS = {
    "uniform": ["lru", "fifo", "lfu", "random", "random_compute", "gdsf_compute", "belady"],
    # Under a non-uniform cost only the cost-aware rules and the cost-aware oracle change
    # their decisions; lru and fifo are rerun as the baseline the saving is measured against.
    "qwen3coder30b_blksz_16": ["lru", "fifo", "random_compute", "gdsf_compute",
                               "belady_compute"],
}


# --- parsing (tested in tests/test_e1_prefixsim.py) ----------------------------------------


def _value(s: str) -> int | float | str:
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def parse_results(text: str) -> list[dict]:
    """Every `RESULT k=v ...` line of prefixsim's output, as a dict with numbers converted."""
    out = []
    for line in text.splitlines():
        if line.startswith("RESULT "):
            out.append({k: _value(v) for k, v in (f.split("=", 1) for f in line.split()[1:])})
    return out


def e1_row(trace: str, result: dict) -> dict:
    """One E1 row. The policy names PrefixSim, so plots never mix it into our own series."""
    if result.get("n_unexpected_eviction", 0) != 0:
        raise ValueError(f"untrustworthy run (n_unexpected_eviction != 0): {result}")
    return {
        "experiment": "E1",
        "trace": trace,
        "policy": f"{result['algo']} (PrefixSim)",
        "capacity": int(result["cache_size"]),
        "compute_saving": float(result["compute_saving_ratio"]),
        "hit_ratio": float(result["block_hit_ratio"]),
        "source": "prefixsim",
        "cost_model": str(result["cost_model"]),
    }


# --- running -------------------------------------------------------------------------------


def lcp_path(trace: str) -> Path:
    src = TRACES[trace]
    if ".lcp" in src.name:
        return src
    dst = OUT / f"qwen_{trace}.lcp.zst"
    if not dst.exists():
        subprocess.run([str(BIN / "traceConvLLM"), "--input", str(src),
                        "--output", str(dst.with_suffix(""))], check=True)
    return dst


def log_path(trace: str, cost: str, cap: int, algo: str) -> Path:
    return OUT / "logs" / f"{trace}__{cost.replace(':', '_')}__{cap}__{algo}.txt"


def run_one(trace: str, lcp: Path, cost: str, cap: int, algo: str) -> tuple[Path, float]:
    log = log_path(trace, cost, cap, algo)
    if log.exists() and parse_results(log.read_text()):
        return log, 0.0
    # A healthy run needs about 400 MB of address space. PrefixSim loads the whole trace into
    # memory when the cache is smaller than the trace's largest request (4k and 8k blocks on
    # chutes and freeinference), and then takes over 10 GB, enough to bring the machine down.
    # The limit makes such a run fail at once instead.
    cmd = ["prlimit", f"--as={MAX_ADDRESS_SPACE}",
           "/usr/bin/time", "-f", "TIME elapsed_s=%e max_rss_kb=%M", str(BIN / "prefixsim"),
           "--trace", str(lcp), "--cache-size", str(cap), "--algo", algo, "--cost-model", cost]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    log.write_text(proc.stdout + proc.stderr)
    return log, dt


def run_all(jobs: list[tuple[str, str, int, str]], run, workers: int) -> list[tuple[str, str, int, str]]:
    """Run every job on a thread pool and return the jobs whose run failed. One failed run
    (a RuntimeError from `run`) is reported and does not stop the others."""
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(run, job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            job = futs[fut]
            try:
                _, dt = fut.result()
            except RuntimeError as e:
                failed.append(job)
                print(f"[{i}/{len(jobs)}] {' '.join(map(str, job))} FAILED: "
                      f"{str(e).splitlines()[-1][:120]}", flush=True)
            else:
                print(f"[{i}/{len(jobs)}] {' '.join(map(str, job))} {dt:.0f}s", flush=True)
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--traces", default=",".join(TRACES))
    ap.add_argument("--costs", default=",".join(ALGOS))
    ap.add_argument("--capacities", default=",".join(map(str, CAPACITIES)))
    args = ap.parse_args()
    traces = args.traces.split(",")
    costs = args.costs.split(",")
    caps = [int(c) for c in args.capacities.split(",")]

    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    lcps = {t: lcp_path(t) for t in traces}
    # Biggest traces and caches first, so the long runs do not end up alone at the tail.
    jobs = sorted(((t, c, k, a) for t in traces for c in costs for k in caps for a in ALGOS[c]),
                  key=lambda j: (-lcps[j[0]].stat().st_size, -j[2]))
    failed = run_all(jobs, lambda j: run_one(j[0], lcps[j[0]], j[1], j[2], j[3]), args.jobs)

    # Every finished log, not only this call's, so a partial rerun keeps the other rows.
    rows = []
    for log in (OUT / "logs").glob("*.txt"):
        (res,) = parse_results(log.read_text())
        rows.append(e1_row(log.name.split("__")[0], res))
    rows.sort(key=lambda r: (r["trace"], r["cost_model"], r["policy"], r["capacity"]))
    ROWS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {ROWS.relative_to(ROOT)}")
    if failed:
        print(f"{len(failed)} runs failed and have no row:")
        for t, c, k, a in sorted(failed):
            print(f"  {t} {c} cache={k} {a}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
