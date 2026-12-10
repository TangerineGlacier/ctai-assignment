"""scripts/e2_top_sequences.py: the E4 handoff picks the worst rows per policy and reuse mode."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "scripts" / "e2_top_sequences.py"
_spec = importlib.util.spec_from_file_location("e2_top_sequences", _path)
assert _spec is not None and _spec.loader is not None
top = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(top)


def _row(policy: str, ratio: float, reuse: str | None = None, gap: int = 1) -> dict:
    row = {"experiment": "E2", "policy": policy, "ratio": ratio, "gap": gap}
    if reuse is not None:
        row["reuse"] = reuse
    return row


def test_top_rows_keep_one_reuse_mode_worst_first() -> None:
    rows = [
        _row("lru", 1.5, "immediate"),
        _row("lru", 2.0, "delayed"),
        _row("lru", 1.8),  # written before the reuse axis: immediate
        _row("lru", 1.5, "immediate", gap=3),
        _row("fifo", 1.1, "immediate"),
    ]
    got = top.top_rows(rows, {"lru": 2, "fifo": 1})
    assert [(r["policy"], r["ratio"], r["gap"]) for r in got] == [
        ("lru", 1.8, 1), ("lru", 1.5, 3), ("fifo", 1.1, 1),
    ]  # fmt: skip
    delayed = top.top_rows(rows, {"lru": 2, "fifo": 1}, reuse="delayed")
    assert [r["ratio"] for r in delayed] == [2.0]
