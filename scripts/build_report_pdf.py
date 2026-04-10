from __future__ import annotations

import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "umud_report.md"
REPORT_PDF = ROOT / "report" / "umud_report.pdf"


def register_font() -> str:
    candidates = [
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("C:/Windows/Fonts/malgunbd.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_name = font_path.stem
            pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
            return font_name
    return "Helvetica"


def load_lines() -> list[str]:
    text = REPORT_MD.read_text(encoding="utf-8")
    return [line.rstrip() for line in text.splitlines()]


def build_story(lines: list[str]) -> list:
    font_name = register_font()
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        spaceAfter=4,
    )
    heading = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=14,
        leading=18,
        spaceAfter=8,
        spaceBefore=8,
    )
    mono = ParagraphStyle(
        "Mono",
        parent=body,
        fontName="Courier",
        fontSize=8.5,
        leading=11,
        leftIndent=6,
    )

    story = []
    in_code_block = False
    code_buffer: list[str] = []

    def flush_code() -> None:
        nonlocal code_buffer
        if not code_buffer:
            return
        wrapped = "<br/>".join(
            line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            for line in code_buffer
        )
        story.append(Paragraph(wrapped, mono))
        story.append(Spacer(1, 4))
        code_buffer = []

    for raw_line in lines:
        line = raw_line.strip()
        if raw_line.startswith("```"):
            in_code_block = not in_code_block
            if not in_code_block:
                flush_code()
            continue
        if in_code_block:
            code_buffer.append(raw_line)
            continue
        if not line:
            story.append(Spacer(1, 6))
            continue
        if line.startswith("# "):
            story.append(Paragraph(line[2:], heading))
            continue
        if line.startswith("## "):
            story.append(Paragraph(line[3:], heading))
            continue
        if line.startswith("- "):
            story.append(Paragraph(f"- {line[2:]}", body))
            continue
        wrapped = textwrap.fill(line, width=110)
        story.append(Paragraph(wrapped, body))

    flush_code()
    return story


def main() -> None:
    REPORT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(REPORT_PDF),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    doc.build(build_story(load_lines()))
    print(f"Saved PDF report to {REPORT_PDF}")


if __name__ == "__main__":
    main()
