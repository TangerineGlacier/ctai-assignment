"""Build proposal.docx with the standard library only (no pandoc or python-docx here).
Mirrors docs/proposal/proposal.tex. Usage: python build_docx.py <figure.png> <out.docx>"""

import re
import struct
import sys
import zipfile
from xml.sax.saxutils import escape

FIG, OUT = sys.argv[1], sys.argv[2]
FONT = "Times New Roman"
TEXT_W_TWIPS = 9072  # 16 cm
TEXT_W_EMU = 5760000

# ---------- inline runs: **bold**, *italic*, `code` ----------------------------------------


def runs(text: str, size: int | None = None, base_bold: bool = False) -> str:
    out = []
    for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)", text):
        if not tok:
            continue
        bold, ital, mono = base_bold, False, False
        if tok.startswith("**"):
            tok, bold = tok[2:-2], True
        elif tok.startswith("*"):
            tok, ital = tok[1:-1], True
        elif tok.startswith("`"):
            tok, mono = tok[1:-1], True
        rpr = ""
        if mono:
            rpr += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/>'
        if bold:
            rpr += "<w:b/>"
        if ital:
            rpr += "<w:i/>"
        if size:
            rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
    return "".join(out)


def para(text: str, style: str | None = None, align: str | None = None, size: int | None = None,
         before: int | None = None, after: int | None = None, ind: str = "",
         bold: bool = False) -> str:
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if before is not None or after is not None:
        ppr += f'<w:spacing w:before="{before or 0}" w:after="{after or 0}"/>'
    if ind:
        ppr += ind
    if align:
        ppr += f'<w:jc w:val="{align}"/>'
    return f"<w:p><w:pPr>{ppr}</w:pPr>{runs(text, size, bold)}</w:p>"


def heading(text: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>{runs(text)}</w:p>'


def bullet(text: str) -> str:
    return (f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/>'
            f'<w:numId w:val="1"/></w:numPr><w:spacing w:after="60"/></w:pPr>{runs(text)}</w:p>')


def caption(label: str, text: str) -> str:
    return (f'<w:p><w:pPr><w:pStyle w:val="Caption"/><w:jc w:val="center"/></w:pPr>'
            f"{runs('**' + label + '** ' + text, 20)}</w:p>")


# ---------- the equation, as native Word math ----------------------------------------------


def mrun(t: str, upright: bool = False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    return f"<m:r>{sty}<m:t>{escape(t)}</m:t></m:r>"


def cost_term(sub: str) -> str:
    return (f"<m:sSub><m:e>{mrun('cost', True)}</m:e><m:sub>{mrun(sub, True)}</m:sub></m:sSub>"
            f"{mrun('(')}{mrun('σ')}{mrun(', ')}{mrun('K')}{mrun(')')}")


EQUATION = (
    '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><m:oMathPara><m:oMath>'
    f"{mrun('ρ')}{mrun('(')}{mrun('σ')}{mrun(')')}{mrun(' = ')}"
    f"<m:f><m:num>{cost_term('policy')}</m:num><m:den>{cost_term('OPT')}</m:den></m:f>"
    "</m:oMath></m:oMathPara></w:p>"
)

# ---------- tables (booktabs style: rules at top, under the header and at the bottom) ------


def table(header: list[str], rows: list[list[str]], widths: list[int]) -> str:
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    rule = '<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'

    def cell(text: str, w: int, top: int = 0, bottom: int = 0, bold: bool = False) -> str:
        borders = ""
        if top:
            borders += rule.format(side="top", sz=top)
        if bottom:
            borders += rule.format(side="bottom", sz=bottom)
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{borders}'
                f"</w:tcBorders></w:tcPr>"
                f'<w:p><w:pPr><w:spacing w:before="40" w:after="40"/></w:pPr>'
                f"{runs(text, 19, bold)}</w:p></w:tc>")

    head = "<w:tr>" + "".join(cell(h, w, 12, 6, True) for h, w in zip(header, widths)) + "</w:tr>"
    body = ""
    for i, r in enumerate(rows):
        last = 12 if i == len(rows) - 1 else 0
        body += "<w:tr>" + "".join(cell(c, w, 0, last) for c, w in zip(r, widths)) + "</w:tr>"
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="80" w:type="dxa"/>'
            '<w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>'
            f"<w:tblGrid>{grid}</w:tblGrid>{head}{body}</w:tbl>")


# ---------- the figure --------------------------------------------------------------------


def png_size(path: str) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


pw, ph = png_size(FIG)
cx, cy = TEXT_W_EMU, int(TEXT_W_EMU * ph / pw)
FIGURE = (
    '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120"/></w:pPr><w:r><w:drawing>'
    f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
    '<wp:docPr id="1" name="Figure 1" descr="Every candidate sequence is scored against an '
    'exact optimum"/><a:graphic><a:graphicData '
    'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
    '<pic:nvPicPr><pic:cNvPr id="1" name="fig-architecture.png"/><pic:cNvPicPr/></pic:nvPicPr>'
    '<pic:blipFill><a:blip r:embed="rIdFig1"/><a:stretch><a:fillRect/></a:stretch>'
    f'</pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
    '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData>'
    "</a:graphic></wp:inline></w:drawing></w:r></w:p>"
)

# ---------- content (mirrors proposal.tex) -------------------------------------------------

ABSTRACT = (
    "We will build `prefixadv`, a Python tool that automatically searches for the request "
    "sequences that make a prefix KV-cache eviction policy (LRU, FIFO, LFU, a randomised leaf rule "
    "and a cost-aware rule) perform worst, measured as the ratio of its recompute cost to an "
    "exact offline optimum. The optimum is computed by two independent exact solvers, a "
    "state-space dynamic program and an integer program, cross-checked against brute force; the "
    "adversaries range from random and local search to beam search, Monte Carlo tree search and "
    "exhaustive search. We will then explain what the worst sequences have in common, test "
    "whether those patterns appear in real LLM serving traces (Qwen-Bailian and the PrefixSim "
    "traces), design one hardened policy that removes the worst cases without hurting trace "
    "performance, and give a hardness argument for the offline problem. The model includes "
    "overlapping requests that pin their blocks while in flight, so results apply to concurrent "
    "serving, not just one request at a time. The deliverables are the package, seven "
    "reproducible experiments and the course report, due 11 December 2026."
)

EXPERIMENTS = [
    ["E1 Validate", "Does our simulator behave like published results on real traffic?",
     "Compute saving against cache size per policy, next to PrefixSim's numbers"],
    ["E2 Worst ratios", "How bad can each policy get?",
     "Best ratio found against sequence length and cache size, per policy"],
    ["E3 Search methods", "Which adversary finds bad sequences fastest?",
     "Best ratio against evaluations (10² to 10⁵), per method"],
    ["E4 Anatomy", "What do the bad sequences have in common?",
     "Pattern features per policy; ratio growth under amplification"],
    ["E5 Realism", "Do the patterns occur in real traffic, and how cheaply could an attacker "
     "cause them?", "Pattern frequency per trace; victim cost increase against attacker effort"],
    ["E6 Hardened policy", "Can a small change remove the worst cases at no average cost?",
     "Worst ratio and trace compute saving, before and after"],
    ["E7 Overlap", "Does letting requests overlap make worst cases better or worse?",
     "Best ratio with and without overlap; immediate against delayed reuse"],
]

RISKS = [
    ["Exact OPT only scales to small instances",
     "Amplify the found patterns to longer sequences; replay them at trace scale in PrefixSim"],
    ["Overlap enlarges the search space",
     "Always run one-at-a-time timing alongside; seed overlap search with the best one-at-a-time "
     "sequences"],
    ["Version 2 solvers are harder to get right",
     "No version 2 ratio is reported before DP, ILP and brute force agree"],
    ["The hardness proof does not close",
     "Prove the session-level case; report the block-level case as open, with solver scaling "
     "as evidence"],
    ["Search finds only warm-up effects",
     "Report the absolute gap too, and require ratios to persist under amplification"],
]

REFS = [
    "PrefixSim: simulator, policies and cost models. https://github.com/cacheMon/PrefixSim",
    "Qwen-Bailian anonymised usage traces. "
    "https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon",
    "harvardMadsys/2026_prefixcache: the freeinference and chutes traces. "
    "https://huggingface.co/datasets/harvardMadsys/2026_prefixcache",
    "*When Fancy Eviction Fails*: the trace study behind PrefixSim.",
    "*Randomization Boosts KV Caching, Learning Balances Query Load*: worst-case bounds and "
    "the randomised eviction rule. ICLR 2026.",
    "prefix-cache-evolve: a Python prefix-tree simulator with trace converters.",
]

ABS_IND = '<w:ind w:left="680" w:right="680"/>'
body = [
    para("**Project Proposal**", align="center", size=34, before=0, after=60),
    para("Adversarial Stress-Testing of Prefix-Cache Eviction", align="center", size=26, after=240),
    para("Computational Thinking for AI", align="center", after=360),
    para("**Abstract**", align="center", size=20, after=80),
    para(ABSTRACT, align="both", size=20, ind=ABS_IND, after=240),
    heading("1   Problem"),
    para("LLM servers keep the key/value (KV) cache of prompt prefixes in fixed-size blocks (16 tokens "
         "in the main traces), so a request that shares a prefix with an earlier one skips "
         "recomputing it. The KV cache is a prefix tree: a block can stay only if its parent stays, "
         "and only unpinned leaves can be evicted. When the cache is full, an eviction policy "
         "picks which leaf to drop, and a bad choice forces expensive recomputation later."),
    para("Published work studies these policies on average traffic or with hand-built worst "
         "cases. We ask a different question: given a policy and a cache size *K*, which request "
         "sequences make it pay the most relative to the best possible schedule, and does real "
         "traffic contain them? For a request sequence *σ* we measure the cost ratio"),
    EQUATION,
    para("where OPT is the cheapest eviction schedule for *σ* when the whole sequence is known in "
         "advance. A missed block at depth *d* costs *c*(*d*) = *a* + *b d* to recompute, so no "
         "real model or GPU is needed."),
    heading("2   Approach"),
    para("An adversary proposes timed request sequences, and each one is scored by running the "
         "policy and computing the exact optimum on the same sequence (Figure 1). The "
         "best-scoring sequences go on to analysis."),
    FIGURE,
    caption("Figure 1:", "Every candidate sequence is scored against an exact optimum. The "
            "package has four layers: the model, the simulator with its policies, the optimum "
            "solvers and the adversary search, with analysis on top."),
    para("Everything rests on one shared model: requests overlap in time, blocks in use are "
         "pinned, and only unpinned leaves can be evicted. Version 2 adds delayed reuse, where a "
         "new block becomes reusable only once the request that computed it ends."),
    heading("3   Research questions and experiments"),
    para("Seven experiments answer the research questions (Table 1). Each has one configuration "
         "file, one script and one or two figures regenerated from its results file."),
    table(["ID", "Question", "Main output"], EXPERIMENTS, [1800, 3636, 3636]),
    caption("Table 1:", "Experiments and the question each one answers."),
    para("We will compare the growth seen in E2 with the known bounds: linear in the worst case "
         "for LRU, logarithmic for the randomised rule. A first scratch run already found LRU "
         "ratios of 1.60 to 1.72 at sequence lengths 10 to 40 (three sessions of depth 4, "
         "*K* = 6), against 1.36 to 1.44 for the worst of 200 random sequences."),
    heading("4   Deliverables and scope"),
    para("We will hand in five things:"),
    bullet("the `prefixadv` Python package: cache simulator, eviction policies, exact optimum "
           "solvers and adversary search methods;"),
    bullet("seven experiments whose scripts regenerate every figure from a configuration file;"),
    bullet("one hardened policy that removes the worst cases found, with evidence that it does "
           "not hurt trace performance;"),
    bullet("a written hardness argument for the offline problem, or a clear statement of what "
           "remains open;"),
    bullet("the course report."),
    para("Out of scope are real model inference or GPUs, a reimplementation of PrefixSim (we use "
         "it as an external reference), a scheduler, and routing, tiering or multi-server "
         "behaviour. Two extensions are stretch goals with no date: end times that react to cache "
         "hits and misses, and caches with holes, where any unpinned block may be evicted."),
    heading("5   Novelty and risks"),
    para("The ICLR 2026 paper on randomised KV-cache eviction [5] gives hand-built worst cases; "
         "our contribution is the automated search, the exact optimum and the link to real "
         "traces. prefix-cache-evolve [6] evolves policies, not workloads. Table 2 lists the main "
         "risks."),
    table(["Risk", "Mitigation"], RISKS, [4536, 4536]),
    caption("Table 2:", "Risks and mitigations."),
    heading("References"),
]
HANG = '<w:ind w:left="454" w:hanging="454"/>'
body += [para(f"[{i}]\t{r}", ind=HANG, after=80) for i, r in enumerate(REFS, start=1)]

SECT = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1417" w:right="1417" '
        'w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/>'
        '<w:pgNumType w:start="1"/><w:footerReference w:type="default" r:id="rIdFooter"/>'
        "</w:sectPr>")
# footerReference must come before pgSz in the schema order
SECT = SECT.replace('<w:pgNumType w:start="1"/><w:footerReference w:type="default" '
                    'r:id="rIdFooter"/>', "")
SECT = SECT.replace("<w:sectPr>", '<w:sectPr><w:footerReference w:type="default" '
                    'r:id="rIdFooter"/>')

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

DOCUMENT = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>'
            + "".join(body) + SECT + "</w:body></w:document>")

STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}"
 w:cs="{FONT}"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/><w:jc w:val="both"/>
</w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>
<w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="320" w:after="120"/><w:jc w:val="left"/>
<w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:before="80" w:after="240"/></w:pPr><w:rPr><w:sz w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/>
<w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="720"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/>
<w:pPr><w:jc w:val="center"/></w:pPr></w:style>
</w:styles>"""

NUMBERING = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0">
<w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/>
<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>"""

FOOTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr>
<w:pStyle w:val="Footer"/><w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r>
<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/>
</w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>"""

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml"
 ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml"
 ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/numbering.xml"
 ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/word/footer1.xml"
 ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/docProps/core.xml"
 ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""

DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rIdNumbering" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
<Relationship Id="rIdFig1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig-architecture.png"/>
</Relationships>"""

CORE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:title>Project Proposal: Adversarial Stress-Testing of Prefix-Cache Eviction</dc:title>
</cp:coreProperties>"""

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", CONTENT_TYPES)
    z.writestr("_rels/.rels", ROOT_RELS)
    z.writestr("docProps/core.xml", CORE)
    z.writestr("word/document.xml", DOCUMENT)
    z.writestr("word/styles.xml", STYLES)
    z.writestr("word/numbering.xml", NUMBERING)
    z.writestr("word/footer1.xml", FOOTER)
    z.writestr("word/_rels/document.xml.rels", DOC_RELS)
    z.write(FIG, "word/media/fig-architecture.png")
print("wrote", OUT)
