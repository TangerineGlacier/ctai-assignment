"""scripts/baseline_table.py: the plan §6.4 baseline, run small so the test stays fast."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "scripts" / "baseline_table.py"
_spec = importlib.util.spec_from_file_location("baseline_table", _path)
assert _spec is not None and _spec.loader is not None
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)


def test_table_rows_are_ordered_and_consistent() -> None:
    rows = baseline.table(lengths=(5, 8), samples=20, budget=60, seed=0)
    assert [r["length"] for r in rows] == [5, 8]
    for r in rows:
        assert 1 <= r["random_mean"] <= r["random_worst"]
        assert r["local_search"] >= 1
        assert r["samples"] == 20


def test_main_prints_the_table(capsys) -> None:
    assert baseline.main(["--samples", "5", "--budget", "15", "--lengths", "5"]) == 0
    out = capsys.readouterr().out
    assert "plan" in out and "local search" in out
