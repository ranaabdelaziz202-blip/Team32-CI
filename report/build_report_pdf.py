"""Build the Milestone 1 PDF report from the Markdown sections in report/.

Why this exists: pandoc/LaTeX are not available in the environment, but reportlab is a
small pure-Python dependency that works on Colab and on Windows.  The script turns the
committed Markdown sections into a single PDF, renders the CSV tables and embeds every
figure under results/figures/ plus the contribution chart.

Usage (from the repo root):

    pip install reportlab
    python report/build_report_pdf.py

Default output: report/milestone_1_report.pdf

Sections are included in this order when they exist:
    summary, data and splits, autoencoder (Stage 2), latent analysis (Stage 3),
    methods, protocol, generated results, discussion, contribution, AI disclosure.
Any other report/section_*.md file is appended afterwards in alphabetical order, so a
later member's section is never silently dropped.
"""

import argparse
import re
from datetime import date
from pathlib import Path
from typing import List, Optional

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image,
        KeepTogether,
        LongTable,
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        TableStyle,
    )
except ImportError as exc:  # pragma: no cover - environment help
    raise SystemExit(
        "reportlab is required. Install it with `pip install reportlab`, then re-run."
    ) from exc

ORDER = [
    "section_summary.md",
    "section_data_and_splits.md",
    "section_autoencoder.md",
    "section_ae_results.md",
    "section_latent_analysis.md",
    "section_methods_classifiers.md",
    "section_protocol.md",
    "section_results_classifiers.md",
    "section_discussion.md",
    "section_contribution.md",
    "section_ai_disclosure.md",
]
TITLE = "Milestone 1 Report"
SUBTITLE = "Learning ImageNet Representations with Convolutional Autoencoders"
TEAM = "Team T32 — Rana Abdelaziz, Reem Aboulmagd, Sara Shaker, and the Stage 4/5 members"
COURSE = "CSE473 Computational Intelligence — Ain Shams University, Fall 2026"


def build_styles():
    base = getSampleStyleSheet()
    styles = {
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=9.5, leading=13,
                               spaceAfter=5, alignment=0),
        "h1": ParagraphStyle("H1x", parent=base["Heading1"], fontSize=17, leading=21,
                             spaceBefore=12, spaceAfter=8, textColor=colors.HexColor("#1F3864")),
        "h2": ParagraphStyle("H2x", parent=base["Heading2"], fontSize=13, leading=17,
                             spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1F3864")),
        "h3": ParagraphStyle("H3x", parent=base["Heading3"], fontSize=11, leading=14,
                             spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2F5597")),
        "bullet": ParagraphStyle("Bullet", parent=base["BodyText"], fontSize=9.5, leading=13,
                                 leftIndent=12, bulletIndent=2, spaceAfter=3),
        "quote": ParagraphStyle("Quote", parent=base["BodyText"], fontSize=9.5, leading=13,
                                leftIndent=12, textColor=colors.HexColor("#555555"),
                                spaceAfter=5),
        "code": ParagraphStyle("CodeBlock", parent=base["Code"], fontName="Courier",
                               fontSize=7.5, leading=9.5, leftIndent=6, rightIndent=4,
                               backColor=colors.HexColor("#F2F2F2"), spaceAfter=6),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"], fontSize=8,
                                  leading=10, alignment=TA_CENTER, spaceBefore=2,
                                  spaceAfter=10, textColor=colors.HexColor("#444444")),
    }
    return styles


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    """Convert a small, safe subset of Markdown to reportlab markup."""
    text = escape(text)
    placeholders = {}

    def keep_code(match):
        token = f"@@CODE{len(placeholders)}@@"
        placeholders[token] = f'<font face="Courier" size="8.7">{match.group(1)}</font>'
        return token

    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2">\1</link>', text)
    for token, html in placeholders.items():
        text = text.replace(token, html)
    return text


def is_table_separator(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def parse_table(lines: List[str], start: int, styles):
    header = [c.strip() for c in lines[start].strip().strip("|").split("|")]
    rows = []
    i = start + 2
    while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1

    n_cols = len(header)
    font = 7.6 if n_cols <= 8 else (6.6 if n_cols <= 11 else 6.0)
    cell_style = ParagraphStyle(f"cell{font}", parent=styles["body"], fontSize=font,
                                leading=font + 1.6, spaceAfter=0, alignment=0)
    head_style = ParagraphStyle(f"head{font}", parent=cell_style, fontName="Helvetica-Bold",
                                textColor=colors.white)
    widths = []
    for c in range(n_cols):
        samples = [header[c]] + [r[c] for r in rows if c < len(r)]
        longest = max((len(s) for s in samples), default=6)
        widths.append(max(7.0, min(36.0, longest * 0.9)))
    total = sum(widths)
    avail = 170.0
    widths = [w * avail / total for w in widths]

    data = [[Paragraph(inline(header[c]), head_style) for c in range(n_cols)]]
    for row in rows:
        row = (row + [""] * n_cols)[:n_cols]
        data.append([Paragraph(inline(c), cell_style) for c in row])

    table = LongTable(data, colWidths=[w * mm for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F5597")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#AAAAAA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FB")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return table, i


def markdown_to_flowables(text: str, styles) -> list:
    flow = []
    lines = text.splitlines()
    i = 0
    paragraph: List[str] = []

    def flush():
        if paragraph:
            flow.append(Paragraph(inline(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            flush()
            i += 1
            continue

        if stripped.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            i += 1
            flow.append(Preformatted("\n".join(block), styles["code"]))
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            flush()
            level = len(heading.group(1))
            style = {1: styles["h1"], 2: styles["h2"], 3: styles["h3"]}.get(level, styles["h3"])
            flow.append(Paragraph(inline(heading.group(2)), style))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and is_table_separator(lines[i + 1]):
            flush()
            table, i = parse_table(lines, i, styles)
            flow.append(Spacer(1, 3))
            flow.append(table)
            flow.append(Spacer(1, 6))
            continue

        if re.match(r"^[-*]\s+", stripped):
            flush()
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                item = re.sub(r"^[-*]\s+", "", lines[i].strip())
                flow.append(Paragraph(inline(item), styles["bullet"], bulletText="•"))
                i += 1
            flow.append(Spacer(1, 2))
            continue

        if stripped.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(quote)), styles["quote"]))
            continue

        if re.fullmatch(r"[-*_]{3,}", stripped):
            flush()
            flow.append(Spacer(1, 6))
            i += 1
            continue

        paragraph.append(stripped)
        i += 1

    flush()
    return flow


def cover(styles, has_results: bool) -> list:
    status = ("Complete: classifier results and the single TEST pass are included."
              if has_results else
              "Draft compiled before the Stage 4/5 classifier runs; Tables 1.3/1.4 and Fig. 5 are still pending.")
    return [
        Spacer(1, 40 * mm),
        Paragraph(TITLE, ParagraphStyle("CoverTitle", parent=styles["h1"], fontSize=28,
                                        leading=34, alignment=TA_CENTER)),
        Spacer(1, 6 * mm),
        Paragraph(SUBTITLE, ParagraphStyle("CoverSub", parent=styles["h2"], fontSize=15,
                                           leading=20, alignment=TA_CENTER,
                                           textColor=colors.HexColor("#555555"))),
        Spacer(1, 20 * mm),
        Paragraph(TEAM, ParagraphStyle("CoverTeam", parent=styles["body"], fontSize=11,
                                       leading=16, alignment=TA_CENTER)),
        Spacer(1, 4 * mm),
        Paragraph(COURSE, ParagraphStyle("CoverCourse", parent=styles["body"], fontSize=10,
                                         leading=14, alignment=TA_CENTER,
                                         textColor=colors.HexColor("#555555"))),
        Spacer(1, 3 * mm),
        Paragraph(f"github.com/ranaabdelaziz202-blip/Team32-CI &nbsp;|&nbsp; compiled {date.today().isoformat()}",
                  ParagraphStyle("CoverDate", parent=styles["body"], fontSize=9,
                                 alignment=TA_CENTER, textColor=colors.HexColor("#777777"))),
        Spacer(1, 2 * mm),
        Paragraph(status, ParagraphStyle("CoverStatus", parent=styles["body"], fontSize=9,
                                         alignment=TA_CENTER,
                                         textColor=colors.HexColor("#A33A2A"))),
        PageBreak(),
    ]


def collect_sections(report_dir: Path) -> List[Path]:
    present = {p.name: p for p in report_dir.glob("section_*.md")}
    ordered = [present.pop(name) for name in ORDER if name in present]
    ordered += [present[name] for name in sorted(present)]
    return ordered


def figure_appendix(styles, figures_dir: Path, report_dir: Path) -> list:
    paths = sorted(figures_dir.glob("fig*.png")) + sorted(report_dir.glob("fig*.png"))
    if not paths:
        return []
    flow = [PageBreak(), Paragraph("Appendix: Figures", styles["h1"]),
            Paragraph("Every figure is regenerated from committed files by the analysis scripts.",
                      styles["body"]), Spacer(1, 4)]
    for path in paths:
        flow.append(KeepTogether([
            Paragraph(f"<b>{path.name}</b>", styles["caption"]),
            _scaled_image(path),
            Spacer(1, 4),
        ]))
    return flow


def _scaled_image(path: Path):
    try:
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            w, h = im.size
    except Exception:
        w, h = 4, 3
    width = 165 * mm
    height = width * h / max(w, 1)
    if height > 210 * mm:
        height = 210 * mm
        width = height * w / max(h, 1)
    return Image(str(path), width=width, height=height)


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillGray(0.45)
    canvas.drawString(20 * mm, 11 * mm, "CSE473 — Team T32 — Milestone 1")
    canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Milestone 1 PDF report.")
    parser.add_argument("--report-dir", default="report")
    parser.add_argument("--figures-dir", default="results/figures")
    parser.add_argument("--out", default=None,
                        help="default report/milestone_1_report.pdf, or *_draft.pdf while results are missing")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    sections = collect_sections(report_dir)
    if not sections:
        raise SystemExit(f"no section_*.md files in {report_dir}")
    has_results = (report_dir / "section_results_classifiers.md").exists()
    out = Path(args.out) if args.out else Path(
        "report/milestone_1_report.pdf" if has_results else "report/milestone_1_draft.pdf")
    if not has_results:
        print("warning: section_results_classifiers.md is missing; building a DRAFT without "
              "Tables 1.3/1.4 and Fig. 5.")

    styles = build_styles()
    story = cover(styles, has_results)
    if not has_results:
        story.append(Paragraph(
            "<b>Draft notice.</b> The classifier tables and the single TEST evaluation are generated "
            "after the Colab runs by <font face='Courier'>python -m src.analysis.classifier_results "
            "--require-test</font> and <font face='Courier'>python -m src.analysis.report_results</font>. "
            "This PDF must be rebuilt before submission.", styles["quote"]))
        story.append(Spacer(1, 6))
    for path in sections:
        print(f"adding {path.name}")
        story += markdown_to_flowables(path.read_text(encoding="utf-8"), styles)
        story.append(PageBreak() if path.name != sections[-1].name else Spacer(1, 6))
    story += figure_appendix(styles, Path(args.figures_dir), report_dir)

    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title=TITLE, author="Team T32")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(sections)} sections)")


if __name__ == "__main__":
    main()
