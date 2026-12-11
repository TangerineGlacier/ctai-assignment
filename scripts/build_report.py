"""Merge the report drafts into docs/report/final_report.md (plan M6).

    python scripts/build_report.py

The parts stay the source of truth: edit them, then rebuild. Each part's headings are pushed down
one level so it becomes one chapter, and the "Limitations" chapter of the E1 draft is moved to
the end. Each part keeps its own source notes.
"""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "report" / "final_report.md"


def demote(text: str) -> str:
    """One more '#' on every heading outside code fences."""
    lines, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"#{1,5} ", line):
            line = "#" + line
        lines.append(line)
    return "\n".join(lines).strip() + "\n"


def build() -> str:
    def read(name: str) -> str:
        return (DOCS / name).read_text()

    e1, limits = read("report/e1_and_limitations.md").split("\n## Limitations\n")
    limits, references = limits.split("\n# References\n")
    parts = [
        read("report/model_and_opt.md"),
        read("report/theory.md"),
        e1,
        read("report/v2_traces.md"),
        read("report/adversaries_e2_e3_e7.md"),
        read("m4_findings.md"),
        read("report/stretch_b.md"),
        "# Limitations\n" + limits,
        read("report/reproducibility.md"),
        "# References\n" + references,
    ]
    head = (
        "# Adversarial stress-testing of prefix-cache eviction\n\n"
        "Komandur Sridhar Sreevatsan (1012332), Vyoman Jain (1012539), Tejas Prasad (1012328), "
        "Nishumbh Shah (1012439)\n\n"
        "Computational Thinking for AI, group project\n"
    )
    return head + "\n" + "\n".join(demote(p) for p in parts)


if __name__ == "__main__":
    OUT.write_text(build())
    print(OUT)
