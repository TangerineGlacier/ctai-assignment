"""Tests for scripts/e1_slices.py on tiny synthetic slices: no data/ and, unless it is built, no
PrefixSim binary needed. The script is not a package, so it is loaded from its path."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from prefixadv.model import TimedRequest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "e1_slices.py"
_spec = importlib.util.spec_from_file_location("e1_slices", _PATH)
e1s = importlib.util.module_from_spec(_spec)
sys.modules["e1_slices"] = e1s
_spec.loader.exec_module(e1s)
parity = sys.modules["prefixsim_parity"]  # imported by the script

KEYS = {"experiment", "trace", "policy", "capacity", "compute_saving", "hit_ratio", "reuse",
        "source", "cost_model"}  # fmt: skip


def T(blocks, start, end):
    return TimedRequest(tuple(blocks), start, end)


SEQUENTIAL = [T(p, i, i + 1) for i, p in enumerate(
    [[1, 2, 3], [4, 5], [1, 2, 3], [4, 5, 6], [1, 2], [1, 7], [4, 5, 6], [1, 2, 3]])]  # fmt: skip


def test_capacities_are_multiples_of_the_peak_and_at_least_one() -> None:
    assert e1s.capacities(10, [0.5, 1, 2, 8]) == [5, 10, 20, 80]
    assert e1s.capacities(1, [0.25]) == [1]


def test_our_rows_have_the_schema_and_say_which_simulator() -> None:
    rows = e1s.run_ours("tiny", SEQUENTIAL, [3, 6])
    assert len(rows) == 4
    for r in rows:
        assert set(r) == KEYS
        assert r["source"] == "ours" and r["cost_model"] == "uniform"
        assert r["policy"] in {"lru (stand-in)", "fifo (stand-in)", "lru (ours)", "fifo (ours)"}
    assert e1s.our_label("lru") == e1s.our_label("lru")  # registering twice is harmless


def test_gap_table_reports_ours_minus_prefixsim_and_na_when_missing() -> None:
    def row(src, pol, k, s):
        return {"trace": "t", "source": src, "policy": pol, "capacity": k,
                "compute_saving": s, "hit_ratio": s}  # fmt: skip

    rows = [row("ours", "lru (stand-in)", 4, 0.5), row("prefixsim", "lru (PrefixSim)", 4, 0.4),
            row("ours", "fifo (stand-in)", 4, 0.3)]  # fmt: skip
    lines = e1s.gap_table(rows, "t", peak=2).splitlines()
    assert lines[2] == "| 4 (2x) | lru | 0.5000 | 0.4000 | +0.1000 | 0.5000 | 0.4000 | +0.1000 |"
    assert lines[3] == "| 4 (2x) | fifo | 0.3000 | n/a | n/a | 0.3000 | n/a | n/a |"


def test_bailian_slice_reads_only_the_first_n_requests(tmp_path, monkeypatch) -> None:
    d = tmp_path / "data" / "bailian"
    d.mkdir(parents=True)
    recs = [{"timestamp": i * 0.01, "output_length": 2, "hash_ids": [7, 8 + i]} for i in range(5)]
    (d / "qwen_traceA_blksz_16.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    monkeypatch.setattr(e1s, "ROOT", tmp_path)
    seq = e1s.load_slice("traceA", 3, tmp_path)
    assert len(seq) == 3
    assert [r.start for r in seq] == [0, 10, 20]
    assert [r.end - r.start for r in seq] == [61, 61, 61]  # 1 + 30 ms x 2 tokens
    assert len({r.blocks[0] for r in seq}) == 1  # the shared root is interned once
    assert list(tmp_path.glob("*.jsonl")) == []  # the temporary copy is removed


@pytest.mark.skipif(not e1s.have_prefixsim(), reason="PrefixSim binary not built")
def test_prefixsim_rows_match_the_emulation_and_ours_on_sequential_lru(tmp_path) -> None:
    rows, skipped = e1s.run_prefixsim("tiny", SEQUENTIAL, [3, 4], tmp_path)
    assert {r["policy"] for r in rows} == {"lru (PrefixSim)", "fifo (PrefixSim)"}
    assert all(set(r) == KEYS and r["source"] == "prefixsim" for r in rows)
    assert skipped == {3: {"lru": 0, "fifo": 0}, 4: {"lru": 0, "fifo": 0}}
    total = sum(len(r.blocks) for r in SEQUENTIAL)
    for r in rows:
        emu = parity.emulate_prefixsim(SEQUENTIAL, r["capacity"], r["policy"].split()[0])
        assert r["hit_ratio"] == pytest.approx(emu.hits / total, abs=1e-6)  # printed to 6 places
    # sequential, no overflow: our LRU and PrefixSim's agree exactly (docs/prefixsim_parity.md)
    ours = {r["capacity"]: r for r in e1s.run_ours("tiny", SEQUENTIAL, [3, 4])
            if r["policy"].startswith("lru")}  # fmt: skip
    for r in rows:
        if r["policy"].startswith("lru"):
            assert ours[r["capacity"]]["hit_ratio"] == pytest.approx(r["hit_ratio"], abs=1e-6)
            assert ours[r["capacity"]]["compute_saving"] == pytest.approx(
                r["compute_saving"], abs=1e-6
            )
