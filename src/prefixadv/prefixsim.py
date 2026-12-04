"""I/O around the PrefixSim binaries (external/PrefixSim): export a timed sequence as
PrefixSim's JSONL, convert it with traceConvLLM, run prefixsim and parse its RESULT lines."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from prefixadv.model import TimedRequest


def write_jsonl(seq: Sequence[TimedRequest], path: Path) -> None:
    """PrefixSim's JSONL: `timestamp` is the completion time and `timestamp_arrival` the
    arrival (our write_trace uses `timestamp` for the start), sorted by completion as lcp
    requires. Block ids are shifted by one so none is 0."""
    with Path(path).open("w") as f:
        for i in sorted(range(len(seq)), key=lambda i: (seq[i].end, i)):
            r = seq[i]
            rec = {"timestamp": r.end, "timestamp_arrival": r.start,
                   "hash_ids": [blk + 1 for blk in r.blocks], "output_length": r.output_length}  # fmt: skip
            f.write(json.dumps(rec) + "\n")


def _value(s: str) -> int | float | str:
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def parse_results(text: str) -> list[dict[str, int | float | str]]:
    """Every `RESULT k=v ...` line of prefixsim's output, as a dict with numbers converted."""
    out = []
    for line in text.splitlines():
        if line.startswith("RESULT "):
            out.append({k: _value(v) for k, v in (f.split("=", 1) for f in line.split()[1:])})
    return out


def have_binaries(bin_dir: Path) -> bool:
    return (Path(bin_dir) / "prefixsim").exists() and (Path(bin_dir) / "traceConvLLM").exists()


def run(
    bin_dir: Path,
    seq: Sequence[TimedRequest],
    capacities: Sequence[int],
    algos: Sequence[str],
    cost_model: str = "uniform",
) -> list[dict[str, int | float | str]]:
    """prefixsim's RESULT dicts for `seq` at every capacity, in capacity then algo order."""
    bin_dir = Path(bin_dir)
    if not have_binaries(bin_dir):
        raise FileNotFoundError(f"prefixsim and traceConvLLM not found in {bin_dir}")
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        jsonl, lcp = Path(tmp) / "x.jsonl", Path(tmp) / "x.lcp"
        write_jsonl(seq, jsonl)
        subprocess.run([bin_dir / "traceConvLLM", "--input", jsonl, "--output", lcp],
                       check=True, capture_output=True)  # fmt: skip
        for k in capacities:
            proc = subprocess.run(
                [bin_dir / "prefixsim", "--trace", f"{lcp}.zst", "--cache-size", str(k),
                 "--algo", ",".join(algos), "--cost-model", cost_model],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
            out += parse_results(proc.stdout)
    return out
