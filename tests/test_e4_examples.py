"""scripts/e4_examples.py: the annotated E4 examples in docs/notes/m4_findings.md are up to date."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e4_examples", ROOT / "scripts" / "e4_examples.py")
assert _spec is not None and _spec.loader is not None
examples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(examples)


def test_findings_hold_the_generated_tables() -> None:
    handoff = ROOT / "experiments" / "handoff" / "e2_top50.jsonl"
    out = ROOT / "docs" / "notes" / "m4_findings.md"
    assert examples.main(["--handoff", str(handoff), "--out", str(out), "--check"]) == 0


def test_block_names() -> None:
    assert [examples.name(b, 2) for b in (0, 1, 5)] == ["A1", "A2", "C2"]
    assert examples.names({3, 0}, 2) == "A1, B2" and examples.names(set(), 2) == "–"
