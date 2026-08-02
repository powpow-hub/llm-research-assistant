"""
Конвертация markdown-отчёта.
Это не универсальный markdown-парсер, а конвертер под конкретный формат вывода LLM.
"""

import os
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Явная регистрация системного шрифта с поддержкой кириллицы на Windows
def _register_cyrillic_font() -> str:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont("CyrillicFont", path))
            return "CyrillicFont"
    raise FileNotFoundError(
        "Не найден шрифт с поддержкой кириллицы."
    )


FONT_NAME = _register_cyrillic_font()


# Разбивает markdown-текст на список блоков вида
def _parse_markdown_lines(md_text: str) -> list[dict]:
    blocks = []
    for raw_line in md_text.split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.startswith("### "):
            blocks.append({"type": "h3", "text": line[4:].strip()})
        elif line.startswith("## "):
            blocks.append({"type": "h2", "text": line[3:].strip()})
        elif line.startswith("# "):
            blocks.append({"type": "h1", "text": line[2:].strip()})
        elif re.match(r"^[-*]\s+", line):
            blocks.append({"type": "bullet", "text": re.sub(r"^[-*]\s+", "", line)})
        elif re.match(r"^\d+\.\s+", line):
            blocks.append({"type": "numbered", "text": re.sub(r"^\d+\.\s+", "", line)})
        else:
            blocks.append({"type": "paragraph", "text": line})
    return blocks


# Убирает markdown-разметку внутри строки
def _strip_markdown_inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1 (\2)", text)
    text = re.sub(r"<(https?://[^>]+)>", r"\1", text)
    return text


# Конвертирует markdown-отчёт в .pdf через reportlab
def markdown_to_pdf(md_text: str, output_path: str, title: str = None) -> str:
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    for style_name in ["Normal", "Heading1", "Heading2", "Heading3"]:
        styles[style_name].fontName = FONT_NAME

    body_style = ParagraphStyle(
        "BodyRu", parent=styles["Normal"], fontName=FONT_NAME, fontSize=11, leading=15, alignment=TA_LEFT
    )

    story = []
    bullet_buffer = []

    def flush_bullets():
        nonlocal bullet_buffer
        if bullet_buffer:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_strip_markdown_inline(b), body_style)) for b in bullet_buffer],
                    bulletType="bullet",
                )
            )
            story.append(Spacer(1, 6))
            bullet_buffer = []

    for block in _parse_markdown_lines(md_text):
        text = _strip_markdown_inline(block["text"])
        if block["type"] in ("h1", "h2", "h3"):
            flush_bullets()
            level_style = {"h1": "Heading1", "h2": "Heading2", "h3": "Heading3"}[block["type"]]
            story.append(Paragraph(text, styles[level_style]))
            story.append(Spacer(1, 6))
        elif block["type"] in ("bullet", "numbered"):
            bullet_buffer.append(text)
        else:
            flush_bullets()
            story.append(Paragraph(text, body_style))
            story.append(Spacer(1, 6))

    flush_bullets()
    doc.build(story)
    return output_path


if __name__ == "__main__":
    # быстрый ручной тест
    sample = (
        "# Тестовый отчёт\n\n"
        "## Введение\n"
        "Это проверка конвертера markdown в pdf.\n\n"
        "## Тезисы\n"
        "- Первый тезис\n"
        "- Второй тезис с **важным** словом\n"
    )
    markdown_to_pdf(sample, "test_output.pdf")