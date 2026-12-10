"""Export docs/report/final_report.md to final_report.pdf, with the figures in place.

    uv run --no-project --with markdown-it-py --with weasyprint \
        python scripts/export_report.py

The two libraries are only needed here, so they are not project dependencies. `pdftoppm`
(poppler-utils) turns the PDF figures into images. Run scripts/build_report.py first.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "experiments" / "figures"
SOURCE = ROOT / "docs" / "report" / "final_report.md"

# Figures the text names only by path, placed at the end of the section with this heading.
PLACE = {
    "Delayed reuse on real traces (version 2)": [
        ("e1_delayed_saving", "E1 under delayed reuse: compute saving against cache size.")],
    "E2: Worst ratios per policy": [
        ("e2_length", "E2: worst ratio found against sequence length."),
        ("e2_capacity", "E2: ratio found against cache size as a share of the universe.")],
    "The plan's full grid": [
        ("e2_full_length", "E2 on the full grid: worst ratio found against sequence length.")],
    "E3: Comparing search methods": [
        ("e3_evaluations_lru", "E3, LRU: ratio found against evaluations."),
        ("e3_evaluations_lfu", "E3, LFU: ratio found against evaluations.")],
    "E7: Does overlap help the adversary?": [
        ("e7_overlap", "E7: with and without overlap."),
        ("e7_reuse", "E7: immediate against delayed reuse.")],
    "Lower-bound family for LRU": [("lower_bound_cycle", "Ratios on the cycle family.")],
    "E4: what the bad sequences have in common": [
        ("e4_features", "E4: features of the worst sequences against random ones."),
        ("e4_amplification", "E4: ratio as the sequences are repeated.")],
    "E5: do the patterns occur in real traces?": [
        ("e5_patterns", "E5: pattern frequency per trace."),
        ("e5_p2_policies", "E5: repeat misses inside P2 matches and control windows.")],
    "E5: what can an attacker do?": [
        ("e5_attacker_requests", "E5: victim cost increase against attacker requests."),
        ("e5_attacker_pinned", "E5: victim cost increase against blocks pinned.")],
    "E6: hardened LFU": [
        ("e6_grid_length", "E6, E2 grid: worst ratio found against sequence length."),
        ("e6_grid_capacity", "E6, E2 grid: ratio found against cache size."),
        ("e6_worst", "E6, six cells: search results and the fixed sequences."),
        ("e6_trace", "E6: compute saving against LRU on the trace slices.")],
    "Experiment": [
        ("holes_ratio", "Stretch B: best ratio per policy on a prefix-closed cache and with holes."),
        ("holes_length", "Stretch B: worst ratio with holes against sequence length.")],
}  # fmt: skip

CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-center { content: counter(page); font-size: 9pt; } }
body { font-family: "DejaVu Serif", serif; font-size: 9.5pt; line-height: 1.4; }
h1 { font-size: 17pt; } h2 { font-size: 13.5pt; border-bottom: 1px solid #999; margin-top: 18pt; }
h3 { font-size: 11pt; } h4 { font-size: 10pt; }
h2, h3, h4 { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 7.8pt; margin: 6pt 0; }
th, td { border: 1px solid #bbb; padding: 2pt 4pt; text-align: left; vertical-align: top; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8pt; overflow-wrap: anywhere; }
pre { white-space: pre-wrap; background: #f4f4f4; padding: 5pt; }
img { display: block; margin: 6pt auto; max-width: 100%; max-height: 210mm; }
figure { margin: 8pt 0; page-break-inside: avoid; text-align: center; }
figcaption { font-size: 8.5pt; font-style: italic; }
"""


def place_figures(text: str) -> str:
    """Add each PLACE figure at the end of its section. A heading that is gone is an error."""
    lines = text.splitlines()
    heads = [(i, len(m[1]), m[2]) for i, ln in enumerate(lines)
             if (m := re.match(r"(#{1,6}) (.*)", ln))]  # fmt: skip
    inserts = {}
    for title, figures in PLACE.items():
        found = [k for k, (_, _, name) in enumerate(heads) if name == title]
        if len(found) != 1:
            raise ValueError(f"expected one heading {title!r}, found {len(found)}")
        k = found[0]
        level = heads[k][1]
        end = next((i for i, lv, _ in heads[k + 1 :] if lv <= level), len(lines))
        # a section and its last subsection can end on the same line: keep both sets of figures
        inserts[end] = inserts.get(end, "") + "".join(
            f"\n![{caption}](../../experiments/figures/{name}.pdf)\n\n*{caption}*\n"
            for name, caption in figures
        )
    out = []
    for i, line in enumerate(lines):
        if i in inserts:
            out.append(inserts[i])
        out.append(line)
    out.append(inserts.get(len(lines), ""))
    return "\n".join(out)


FIGURE = re.compile(
    r"(!\[[^\]]*\]\(\.\./\.\./experiments/figures/(\w+)\.(?:pdf|png)\)\n\n)\*(.+)\*\n"
)
FIGURE_REF = re.compile(r"(?:Figures? )?`(?:experiments/figures/)?(\w+)\.(?:pdf|png)`")


def number_figures(text: str) -> str:
    """Number the placed figures in order, as "Figure N." in their captions, and turn each mention
    of a figure file in the body into "Figure N". The Reproducibility appendix keeps file names.
    A mention of a figure that is not placed is an error."""
    numbers: dict[str, int] = {}

    def caption(m: re.Match[str]) -> str:
        if m[2] in numbers:
            raise ValueError(f"figure {m[2]!r} is placed twice")
        numbers[m[2]] = len(numbers) + 1
        return f"{m[1]}*Figure {numbers[m[2]]}. {m[3]}*\n"

    text = FIGURE.sub(caption, text)
    if text.count("](../../experiments/figures/") != len(numbers):
        raise ValueError("a figure has no italic caption line under it")
    split = re.search(r"^#+ Reproducibility$", text, flags=re.MULTILINE)
    body, appendix = (text[: split.start()], text[split.start() :]) if split else (text, "")

    def ref(m: re.Match[str]) -> str:
        if m[1] not in numbers:
            raise ValueError(f"the text mentions figure {m[1]!r}, which is not placed")
        return f"Figure {numbers[m[1]]}"

    body = FIGURE_REF.sub(ref, body)
    body = re.sub(r"Figure (\d+) and Figure (\d+)", r"Figures \1 and \2", body)
    return body + appendix


def main() -> None:
    from markdown_it import MarkdownIt
    from weasyprint import HTML

    with tempfile.TemporaryDirectory() as tmp:

        def image(match: re.Match[str]) -> str:
            alt, name, ext = match[1], match[2], match[3]
            source = FIGURES / f"{name}.{ext}"
            if not source.exists():
                raise FileNotFoundError(source)
            if ext == "pdf":
                subprocess.run(["pdftoppm", "-png", "-r", "170", "-singlefile", str(source),
                                str(Path(tmp) / name)], check=True)  # fmt: skip
                source = Path(tmp) / f"{name}.png"
            return f"![{alt}]({source.as_uri()})"

        report = SOURCE.read_text().replace("\u220e", "\u25a0")  # a proof mark that prints
        text = re.sub(r"!\[([^\]]*)\]\(\.\./\.\./experiments/figures/(\w+)\.(pdf|png)\)",
                      image, number_figures(place_figures(report)))  # fmt: skip
        md = MarkdownIt("commonmark", {"html": False}).enable("table")
        # markdown-it refuses file: links by default; every one here was made above
        md.validateLink = lambda url: True
        html = f"<meta charset='utf-8'><style>{CSS}</style>{md.render(text)}"
        HTML(string=html, base_url=str(SOURCE.parent)).write_pdf(SOURCE.with_suffix(".pdf"))
    print(SOURCE.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
