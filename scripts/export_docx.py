"""Build docs/report/report.docx and report.pdf: title page, front matter, the report, APA citations.

    uv run --no-project --with python-docx python scripts/export_docx.py

Reads docs/report/final_report.md (run scripts/build_report.py first) and adds
docs/report/front_matter.md (abstract, introduction) and docs/report/conclusion.md (conclusion,
team contributions). Citations are rewritten to APA 7 and the reference list is replaced by
REFERENCES below. Needs pandoc, pdftoppm (poppler) and LibreOffice (soffice).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report"
FIGURES = ROOT / "experiments" / "figures"
sys.path.insert(0, str(ROOT / "scripts"))
from export_report import number_figures, place_figures

TITLE = "Adversarial Stress-Testing of Prefix-Cache Eviction"
AUTHORS = [  # name and student ID, one title-page line each
    "Komandur Sridhar Sreevatsan (1012332)",
    "Vyoman Jain (1012539)",
    "Tejas Prasad (1012328)",
    "Nishumbh Shah (1012439)",
]
AFFILIATION = "Singapore University of Technology and Design"
COURSE = "Computational Thinking for AI"
DATE = "December 11, 2026"

# (old, new): old is matched with any run of whitespace between its words, so hard line wraps
# in the Markdown do not matter. Every pair must match at least once.
CITATIONS = [
    ("(Mooncake [Mooncake] and Bailian traceA [bailian])",
     "(Mooncake, Qin et al., 2025; Bailian traceA, Wang et al., 2025)"),
    ("Chrobak, Woeginger, Makino and Xu prove this strongly NP-complete [CWMX12].",
     "Chrobak et al. (2012) prove this strongly NP-complete."),
    ("By Hoffman and Kruskal [HK56]", "By Hoffman and Kruskal (1956)"),
    ("the matrix is an interval matrix, which is totally unimodular,",
     "the matrix is an interval matrix, which is totally unimodular (Schrijver, 1986, Chapter 19),"),
    (("the construction of [randomization], whose leaf-LRU bound K − L + 1 is m − 1 "
     "[ST85 for classical paging]."),
     ("the construction of Wu et al. (2026), whose leaf-LRU bound K − L + 1 is m − 1, the classical "
     "paging bound (Sleator & Tarjan, 1985).")),
    ("The references cited here are in the list at the end of the report.", ""),
    ("The Mooncake traces [Mooncake] are", "The Mooncake traces (Qin et al., 2025) are"),
    ("Qwen-Bailian release [bailian]", "Qwen-Bailian release (Wang et al., 2025)"),
    ("Madsys release [madsys]", "Madsys release (harvardMadsys, 2026)"),
    ("PrefixSim [prefixsim], the simulator behind the trace study in [fancy].",
     "PrefixSim (cacheMon, n.d.), the simulator behind the trace study of Liu et al. (2026)."),
    ("[Belady 1966; Mattson 1970]", "(Belady, 1966; Mattson et al., 1970)"),
    ("GDSF [Cherkasova 1998]", "GDSF (Cherkasova, 1998)"),
    ("RLT of [randomization] (Algorithm 1)", "RLT of Wu et al. (2026, Algorithm 1)"),
    ("the direction of [randomization]'s guarantee", "the direction of Wu et al.'s (2026) guarantee"),
    ("in line with [randomization]'s logarithmic bound", "in line with Wu et al.'s (2026) logarithmic bound"),
    ("fair abstraction of SGLang, and the holes variant of vLLM,",
     ("fair abstraction of SGLang (Zheng et al., 2024), and the holes variant of vLLM (Kwon et al., "
     "2023),")),
]  # fmt: skip

# APA 7, alphabetical. Each entry is one paragraph; *...* is italic.
REFERENCES = [
    (
        "Belady, L. A. (1966). A study of replacement algorithms for a virtual-storage computer. "
        "*IBM Systems Journal, 5*(2), 78–101. https://doi.org/10.1147/sj.52.0078"
    ),
    (
        "cacheMon. (n.d.). *PrefixSim* (Commit 160d5f8) [Computer software]. GitHub. "
        "https://github.com/cacheMon/PrefixSim"
    ),
    (
        "Cherkasova, L. (1998). *Improving WWW proxies performance with Greedy-Dual-Size-Frequency "
        "caching policy* (Technical Report HPL-98-69 (R.1)). HP Laboratories."
    ),
    (
        "Chrobak, M., Woeginger, G. J., Makino, K., & Xu, H. (2012). Caching is hard—Even in the fault "
        "model. *Algorithmica, 63*, 781–794. https://doi.org/10.1007/s00453-011-9502-9"
    ),
    (
        "harvardMadsys. (2026). *2026_prefixcache: The freeinference and chutes traces* [Data set]. "
        "Hugging Face. https://huggingface.co/datasets/harvardMadsys/2026_prefixcache"
    ),
    (
        "Hoffman, A. J., & Kruskal, J. B. (1956). Integral boundary points of convex polyhedra. In "
        "H. W. Kuhn & A. W. Tucker (Eds.), *Linear inequalities and related systems* (pp. 223–246). "
        "Princeton University Press."
    ),
    (
        "Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & "
        "Stoica, I. (2023). Efficient memory management for large language model serving with "
        "PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles* "
        "(pp. 611–626). Association for Computing Machinery. https://doi.org/10.1145/3600006.3613165"
    ),
    (
        "Liu, Y., Yu, M., & Yang, J. (2026). *When fancy eviction fails: Rethinking cache replacement "
        "for LLM prefix reuse* (arXiv:2609.28870). arXiv. https://doi.org/10.48550/arXiv.2609.28870"
    ),
    (
        "Mattson, R. L., Gecsei, J., Slutz, D. R., & Traiger, I. L. (1970). Evaluation techniques for "
        "storage hierarchies. *IBM Systems Journal, 9*(2), 78–117. https://doi.org/10.1147/sj.92.0078"
    ),
    (
        "Qin, R., Li, Z., He, W., Cui, J., Ren, F., Zhang, M., Wu, Y., Zheng, W., & Xu, X. (2025). "
        "Mooncake: Trading more storage for less computation—A KVCache-centric architecture for "
        "serving LLM chatbot. In *Proceedings of the 23rd USENIX Conference on File and Storage "
        "Technologies (FAST '25)* (pp. 155–170). USENIX Association."
    ),
    "Schrijver, A. (1986). *Theory of linear and integer programming*. Wiley.",
    (
        "Sleator, D. D., & Tarjan, R. E. (1985). Amortized efficiency of list update and paging rules. "
        "*Communications of the ACM, 28*(2), 202–208. https://doi.org/10.1145/2786.2793"
    ),
    (
        "Wang, J., Han, J., Wei, X., Shen, S., Zhang, D., Fang, C., Chen, R., Yu, W., & Chen, H. (2025). "
        "KVCache cache in the wild: Characterizing and optimizing KVCache cache at a large cloud "
        "provider. In *Proceedings of the 2025 USENIX Annual Technical Conference (USENIX ATC '25)* "
        "(pp. 465–482). USENIX Association."
    ),
    (
        "Wu, F., Silwal, S., & Zhang, Q. (2026). Randomization boosts KV caching, learning balances "
        "query load: A joint perspective. In *Proceedings of the International Conference on Learning "
        "Representations (ICLR 2026)*. https://doi.org/10.48550/arXiv.2601.18999"
    ),
    (
        "Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., "
        "Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). SGLang: Efficient execution of structured "
        "language model programs. In *Advances in Neural Information Processing Systems 37 "
        "(NeurIPS 2024)*."
    ),
]

PAGE_BREAK = '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'


def loose(old: str) -> str:
    return r"\s+".join(re.escape(w) for w in old.split())


def apa(text: str) -> str:
    for old, new in CITATIONS:
        text, n = re.subn(loose(old), new.replace("\\", "\\\\"), text)
        if n == 0:
            raise ValueError(f"citation text not found: {old!r}")
    left = re.findall(r"\[(?:randomization|bailian|prefixsim|Mooncake|madsys|HK56|fancy|CWMX12|"
                      r"ST85|Cherkasova|Mattson|Belady)[^\]]*\]", text)  # fmt: skip
    if left:
        raise ValueError(f"unconverted citations: {left}")
    return text


def assemble() -> str:
    report = (REPORT / "final_report.md").read_text()
    body = report[report.index("## Problem, model and algorithms") :]
    refs = body.index("\n## References")
    body = apa(body[:refs]) + "\n"
    body = number_figures(place_figures(body)).replace("∎", "■")  # a proof mark that prints
    # a wrapped line that starts with "30. " is text, not a numbered list item
    body = re.sub(r"^(\s+)(\d+)\. ", r"\1\2\\. ", body, flags=re.MULTILINE)
    # pandoc needs a blank line before a list that follows a paragraph
    body = re.sub(r"^((?![-\s|#*>]|\d+\.)[^\n]+)\n(- )", r"\1\n\n\2", body, flags=re.MULTILINE)

    title = "\n".join([
        "::: {custom-style=\"Title Page Spacer\"}", "&nbsp;", ":::", "",
        f"::: {{custom-style=\"Title\"}}\n{TITLE}\n:::", "",
        *(f"::: {{custom-style=\"Title Page Line\"}}\n{line}\n:::\n"
          for line in [*AUTHORS, AFFILIATION, COURSE, DATE]),
    ])  # fmt: skip
    references = "## References\n\n" + "\n".join(
        f'::: {{custom-style="Reference Entry"}}\n{r}\n:::\n' for r in REFERENCES
    )
    front = (REPORT / "front_matter.md").read_text()
    abstract, intro = front.split("\n## Introduction", 1)
    # APA puts appendices after the references
    body, appendix = body.split("\n## Reproducibility\n", 1)
    parts = [title, PAGE_BREAK, abstract, PAGE_BREAK, "## Introduction" + intro, body,
             (REPORT / "conclusion.md").read_text(), PAGE_BREAK, references, PAGE_BREAK,
             "## Appendix: Reproducibility\n" + appendix]  # fmt: skip
    text = "\n\n".join(parts)
    # APA levels: chapters are level 1, sections 2, subsections 3
    return re.sub(r"^(#{2,4}) ", lambda m: "#" * (len(m[1]) - 1) + " ", text, flags=re.MULTILINE)


def images(text: str, tmp: Path) -> str:
    def image(match: re.Match[str]) -> str:
        name, ext = match[1], match[2]
        source = FIGURES / f"{name}.{ext}"
        if not source.exists():
            raise FileNotFoundError(source)
        if ext == "pdf":
            subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(source),
                            str(tmp / name)], check=True)  # fmt: skip
        else:
            shutil.copy(source, tmp / f"{name}.png")
        # no alt text: the italic line under each figure is its caption. A relative path keeps
        # the temporary directory out of the image description pandoc writes into the .docx.
        return f"![]({name}.png){{width=6in}}"

    return re.sub(r"!\[[^\]]*\]\(\.\./\.\./experiments/figures/(\w+)\.(pdf|png)\)", image, text)


def style(path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document(str(path))
    styles = doc.styles
    black = RGBColor(0, 0, 0)

    def font(st, size, bold=None, italic=None, name="Calibri"):
        st.font.name, st.font.size, st.font.color.rgb = name, Pt(size), black
        rpr = st.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(attr), name)
        for theme in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            fonts.attrib.pop(qn(theme), None)
        if bold is not None:
            st.font.bold = bold
        if italic is not None:
            st.font.italic = italic

    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if name in styles:
            font(styles[name], 11)
            pf = styles[name].paragraph_format
            pf.line_spacing, pf.space_before, pf.space_after = 1.15, Pt(0), Pt(6)
    for name, size, align, italic in [("Heading 1", 14, WD_ALIGN_PARAGRAPH.CENTER, False),
                                      ("Heading 2", 12, WD_ALIGN_PARAGRAPH.LEFT, False),
                                      ("Heading 3", 11, WD_ALIGN_PARAGRAPH.LEFT, True),
                                      ("Heading 4", 11, WD_ALIGN_PARAGRAPH.LEFT, True)]:  # fmt: skip
        if name in styles:
            font(styles[name], size, bold=True, italic=italic)
            pf = styles[name].paragraph_format
            pf.alignment, pf.space_before, pf.space_after = align, Pt(14), Pt(6)
            pf.keep_with_next = True
    for name in ("Source Code", "Verbatim Char"):
        if name in styles:
            font(styles[name], 9.5, name="Consolas")
    if "Title" in styles:
        font(styles["Title"], 16, bold=True)
        styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        styles["Title"].paragraph_format.space_after = Pt(24)
        for border in styles["Title"].element.findall(f".//{qn('w:pBdr')}"):
            border.getparent().remove(border)
    if "Title Page Line" in styles:
        font(styles["Title Page Line"], 12)
        styles["Title Page Line"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        styles["Title Page Line"].paragraph_format.space_after = Pt(6)
    if "Title Page Spacer" in styles:
        styles["Title Page Spacer"].paragraph_format.space_before = Pt(160)
    if "Reference Entry" in styles:
        font(styles["Reference Entry"], 11)
        pf = styles["Reference Entry"].paragraph_format
        pf.left_indent, pf.first_line_indent = Inches(0.5), Inches(-0.5)
        pf.space_after, pf.line_spacing = Pt(8), 1.15

    # captions under figures and tables: smaller italic, kept with the figure above
    for p in doc.paragraphs:
        if p._p.findall(f".//{qn('w:drawing')}"):
            p.paragraph_format.keep_with_next = True
        runs = p.runs
        if (
            runs
            and all(r.italic for r in runs if r.text.strip())
            and p.text.startswith(
                ("Table", "Difference", "Compute", "PrefixSim", "Ratio", "E", "Stretch", "Our")
            )
        ):
            for r in runs:
                r.font.size = Pt(9.5)

    for table in doc.tables:
        tbl = table._tbl
        pr = tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "999999")
            borders.append(el)
        for old in pr.findall(qn("w:tblBorders")):
            pr.remove(old)
        pr.append(borders)
        for row in table.rows:
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True  # table and caption on one page
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.0
                    for r in p.runs:
                        r.font.size = Pt(8.5)
        for cell in table.rows[0].cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.bold = True

    for section in doc.sections:
        section.page_width, section.page_height = Inches(8.27), Inches(11.69)  # A4
        for side in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(section, side, Inches(1))
        # page number, top right (APA)
        header = section.header
        p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = p.add_run()
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        run.font.size = Pt(10)
    doc.save(str(path))


def main() -> None:
    docx = REPORT / "report.docx"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        md = tmp / "report.md"
        md.write_text(images(assemble(), tmp))
        subprocess.run(["pandoc", str(md), "-f", "markdown-implicit_figures-tex_math_dollars",
                        "-t", "docx", "-o", str(docx)], check=True, cwd=tmp)  # fmt: skip
    style(docx)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(REPORT),
                    str(docx)], check=True, capture_output=True)  # fmt: skip
    print(docx)
    print(docx.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
