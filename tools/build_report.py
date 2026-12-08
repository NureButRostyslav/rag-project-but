"""Збирання звіту з Markdown у DOCX/PDF відповідно до ДСТУ 3008:2015.

Параметри оформлення (розділ 4 методичних вказівок): Times New Roman 14 пт,
міжрядковий інтервал 1,5, абзацний відступ 1,25 см, поля: ліве 30 мм,
праве 15 мм, верхнє та нижнє 20 мм; наскрізна нумерація сторінок у нижньому
правому куті, починаючи з другої; програмний код — моноширинним шрифтом.

Підтримуваний діалект Markdown: front matter (lab, topic), заголовки ##/###/####,
абзаци, марковані (-) та нумеровані (1.) списки, таблиці з підписом
"Таблиця X.Y – ...", зображення ![Рисунок X.Y – ...](file.png), блоки коду ```,
формули $$...$$ {N}, вбудовані **жирний**, *курсив*, `код`, [текст](url).

Використання:
    python tools/build_report.py reports/lab-1/report.md [--no-pdf]
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FONT = "Times New Roman"
MONO = "Courier New"
TEXT_WIDTH_CM = 21.0 - 3.0 - 1.5  # ширина області тексту A4

STRUCTURAL = {"ВИСНОВКИ", "ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ", "ЗМІСТ", "ВСТУП",
              "ПОСИЛАННЯ НА РЕПОЗИТОРІЙ", "ДОДАТКИ",
              "ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ"}


# --------------------------------------------------------------------------- стилі
def _set_fonts(rpr_owner, name: str) -> None:
    rpr = rpr_owner.get_or_add_rPr() if hasattr(rpr_owner, "get_or_add_rPr") else rpr_owner
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def style_font(style, name=FONT, size=14, bold=None, italic=None):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    _set_fonts(style.element.get_or_add_rPr(), name)


def setup_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    style_font(normal)
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.first_line_indent = Cm(1.25)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    # ДСТУ 3008:2015: заголовки розділів — посередині рядка великими літерами;
    # підрозділів — з абзацного відступу; відстань до тексту — один рядок (21 пт при 1,5 інтервалу)
    for level, (before, after) in {1: (0, 21), 2: (21, 21), 3: (21, 21)}.items():
        st = doc.styles[f"Heading {level}"]
        style_font(st, bold=True, italic=False)
        p = st.paragraph_format
        p.first_line_indent = Cm(1.25)
        p.left_indent = Cm(0)
        p.space_before = Pt(before)
        p.space_after = Pt(after)
        p.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        p.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
        if level == 1:
            p.first_line_indent = Cm(0)

    for name, indent in (("toc 1", 0.0), ("toc 2", 0.6), ("toc 3", 1.2)):
        try:
            st = doc.styles[name]
        except KeyError:
            st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal
        style_font(st)
        p = st.paragraph_format
        p.first_line_indent = Cm(0)
        p.left_indent = Cm(indent)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.space_after = Pt(0)

    caption = doc.styles.add_style("ReportCaption", WD_STYLE_TYPE.PARAGRAPH)
    caption.base_style = normal
    caption.paragraph_format.first_line_indent = Cm(0)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    code = doc.styles.add_style("ReportCode", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = normal
    style_font(code, MONO, 10)
    c = code.paragraph_format
    c.first_line_indent = Cm(0)
    c.left_indent = Cm(0.3)
    c.line_spacing_rule = WD_LINE_SPACING.SINGLE
    c.alignment = WD_ALIGN_PARAGRAPH.LEFT

    cell = doc.styles.add_style("ReportCell", WD_STYLE_TYPE.PARAGRAPH)
    cell.base_style = normal
    style_font(cell, FONT, 12)
    cp = cell.paragraph_format
    cp.first_line_indent = Cm(0)
    cp.line_spacing_rule = WD_LINE_SPACING.SINGLE
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT


def setup_page(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin, sec.right_margin = Mm(30), Mm(15)
    sec.top_margin, sec.bottom_margin = Mm(20), Mm(20)
    sec.footer_distance = Mm(10)
    sec.different_first_page_header_footer = True
    footer_p = sec.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer_p.paragraph_format.first_line_indent = Cm(0)
    _add_field(footer_p, "PAGE")


def _add_field(paragraph, instr: str, placeholder: str = "1") -> None:
    def fld(kind):
        r = OxmlElement("w:r")
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), kind)
        r.append(fc)
        return r
    paragraph._p.append(fld("begin"))
    r = OxmlElement("w:r")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r.append(it)
    paragraph._p.append(r)
    paragraph._p.append(fld("separate"))
    run = paragraph.add_run(placeholder)
    paragraph._p.append(fld("end"))
    return run


def _shade(paragraph, fill="F2F2F2") -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


# --------------------------------------------------------------------- вбудована розмітка
INLINE_RE = re.compile(
    r"(\*\*(?P<b>.+?)\*\*)|(?<![\w*])\*(?P<i>[^*\s][^*]*?)\*(?![\w*])|`(?P<c>[^`]+)`|"
    r"\[(?P<lt>[^\]]+)\]\((?P<lu>[^)]+)\)|(?P<br><br\s*/?>)|<sub>(?P<sub>.+?)</sub>|<sup>(?P<sup>.+?)</sup>"
)


def add_inline(paragraph, text: str, size: int | None = None, bold: bool = False) -> None:
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            _run(paragraph, text[pos:m.start()], size=size, bold=bold)
        if m.group("b") is not None:
            add_inline(paragraph, m.group("b"), size=size, bold=True)
        elif m.group("i") is not None:
            _run(paragraph, m.group("i"), size=size, bold=bold, italic=True)
        elif m.group("c") is not None:
            _run(paragraph, m.group("c"), size=(size or 14) - 2, bold=bold, mono=True)
        elif m.group("lt") is not None:
            label, url = m.group("lt"), m.group("lu")
            if url.startswith("http") and label != url:
                _run(paragraph, f"{label} ({url})", size=size, bold=bold)
            else:
                _run(paragraph, label, size=size, bold=bold)
        elif m.group("br") is not None:
            paragraph.add_run().add_break()
        elif m.group("sub") is not None:
            _run(paragraph, m.group("sub"), size=size, bold=bold).font.subscript = True
        elif m.group("sup") is not None:
            _run(paragraph, m.group("sup"), size=size, bold=bold).font.superscript = True
        pos = m.end()
    if pos < len(text):
        _run(paragraph, text[pos:], size=size, bold=bold)


def _run(paragraph, text, size=None, bold=False, italic=False, mono=False):
    r = paragraph.add_run(text)
    r.bold = bold or None
    r.italic = italic or None
    if size:
        r.font.size = Pt(size)
    if mono:
        r.font.name = MONO
        _set_fonts(r._r.get_or_add_rPr(), MONO)
    return r


# ------------------------------------------------------------------------- блоки
def add_title_page(doc: Document, meta: dict, lab: int, topic: str) -> None:
    def centered(text, bold=False, upper=False, space_after=0, size=14):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text.upper() if upper else text)
        r.bold = bold or None
        r.font.size = Pt(size)
        return p

    centered(meta["ministry"], upper=True)
    centered(meta["university"], upper=True, space_after=12)
    centered(meta["department"], space_after=0)
    for _ in range(6):
        centered("")
    centered("ЗВІТ", bold=True, size=16, space_after=6)
    centered(f"з лабораторної роботи № {lab}")
    centered(f"з дисципліни «{meta['discipline']}»")
    centered(f"на тему: «{topic}»")
    for _ in range(6):
        centered("")

    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    left = [f"{meta['student_verb']}:", f"ст. гр. {meta['student_group']}", meta["student_name"]]
    right = ["Перевірив:", meta.get("teacher_position", ""), meta["teacher_name"]]
    right = [x for x in right if x]
    for cell, lines in zip(table.rows[0].cells, (left, right)):
        cell.paragraphs[0].text = ""
        for i, line in enumerate(lines):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.add_run(line)
    table.rows[0].cells[0].width = Cm(9)
    table.rows[0].cells[1].width = Cm(7.5)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    for _ in range(5):
        centered("")
    centered(f"{meta['city']} {meta['year']}")


def add_toc(doc: Document) -> None:
    h = doc.add_paragraph("ЗМІСТ")
    h.paragraph_format.page_break_before = True
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h.paragraph_format.first_line_indent = Cm(0)
    h.paragraph_format.space_after = Pt(18)
    h.runs[0].bold = True
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    _add_field(p, 'TOC \\o "1-2" \\h \\z \\u', "Зміст буде сформовано під час експорту в PDF")


def add_heading(doc: Document, text: str, level: int) -> None:
    h = doc.add_heading(level=level)
    if level == 1:
        h.paragraph_format.page_break_before = True  # кожен розділ — з нової сторінки
    clean = text.strip()
    if level == 1:
        clean = clean.upper()
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.paragraph_format.first_line_indent = Cm(0)
    add_inline(h, clean)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    ncols = len(rows[0])
    plain = [[re.sub(r"[*`]|<br\s*/?>", " ", r[c]) if c < len(r) else "" for c in range(ncols)] for r in rows]
    # мінімальна ширина — найдовше слово стовпця (≈0,2 см на символ 12 пт), решта — за обсягом тексту
    min_w = [max(len(w) for r in plain for w in (r[c].split() or [""])) * 0.21 + 0.4 for c in range(ncols)]
    min_w = [min(max(m, 1.6), 4.0) for m in min_w]
    volume = [sum(len(r[c]) for r in plain) ** 0.7 + 1 for c in range(ncols)]
    spare = max(TEXT_WIDTH_CM - sum(min_w), 0)
    widths = [m + spare * v / sum(volume) for m, v in zip(min_w, volume)]
    k = TEXT_WIDTH_CM / sum(widths)
    widths = [w * k for w in widths]

    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for ci, col in enumerate(table.columns):
        col.width = Cm(widths[ci])
    for ri, row in enumerate(rows):
        for ci in range(ncols):
            cell = table.cell(ri, ci)
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.style = doc.styles["ReportCell"]
            if ri == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, row[ci] if ci < len(row) else "", size=12, bold=(ri == 0))
    # повтор рядка заголовка на кожній сторінці; рядки не розриваються між сторінками,
    # а заголовок тримається разом із першим рядком даних (без «висячого» заголовка)
    for ri, row in enumerate(table.rows):
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        cant.set(qn("w:val"), "true")
        trpr.append(cant)
        if ri == 0:
            hdr = OxmlElement("w:tblHeader")
            hdr.set(qn("w:val"), "true")
            trpr.append(hdr)
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)


def add_image(doc: Document, path: Path, caption: str) -> None:
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    max_w, max_h = TEXT_WIDTH_CM, 21.0
    width = min(max_w, max_h * w / h)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(path), width=Cm(width))
    c = doc.add_paragraph(style="ReportCaption")
    c.paragraph_format.space_after = Pt(12)
    add_inline(c, caption)


def add_formula(doc: Document, tex: str, number: str | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "stix"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=15, family="STIXGeneral")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=False)
    plt.close(fig)
    buf.seek(0)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM - 0.1), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    from PIL import Image
    with Image.open(buf) as im:
        w, h = im.size
    buf.seek(0)
    img_h = min(1.5, h / 300 * 2.54)
    p.add_run().add_picture(buf, height=Cm(img_h))
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    if number:
        r = p.add_run(f"\t({number})")
        # підняти номер до середини висоти формули (w:position — у півпунктах)
        pos = OxmlElement("w:position")
        pos.set(qn("w:val"), str(max(int((img_h / 2 - 0.2) * 28.35 * 2), 0)))
        r._r.get_or_add_rPr().append(pos)


def add_code(doc: Document, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        p = doc.add_paragraph(style="ReportCode")
        _shade(p)
        if i == 0:
            p.paragraph_format.space_before = Pt(6)
        if i == len(lines) - 1:
            p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = i < len(lines) - 1 and len(lines) <= 25
        p.add_run(line.replace("\t", "    ") or " ")


def add_list_item(doc: Document, text: str, marker: str, depth: int) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(1.25 + 0.75 * depth)
    add_inline(p, f"{marker} {text}")


# Літери для позицій переліку (ДСТУ 3008:2015, без ґ, є, з, і, ї, й, о, ч, ь)
LIST_LETTERS = "абвгдежиклмнпрстуфхцшщюя"
_SENTENCE_BREAK = re.compile(r"[.!?]\s+[A-ZА-ЯІЇЄҐ«]")


def _plain(text: str) -> str:
    return re.sub(r"[*`]", "", text)


def normalize_list_item(text: str, last: bool) -> str:
    """Оформлення позиції переліку за ДСТУ: позиція — з малої літери, закінчується крапкою
    з комою, остання — крапкою. Багатослівні позиції з кількох речень не змінюються."""
    if _SENTENCE_BREAK.search(_plain(text)):
        return text
    t = text.rstrip()
    # мала літера на початку (лише кириличне слово, не абревіатура і не код)
    m = re.match(r"^([*«\"(]*)([А-ЯІЇЄҐ])([а-яіїєґ'’])", t)
    if m:
        t = m.group(1) + m.group(2).lower() + t[m.end(2):]
    if t and t[-1] in ":?!":
        return t
    if t and t[-1] in ".;":
        t = t[:-1]
    return t + ("." if last else ";")


def list_marker(kind: str, number: int, depth: int, references: bool) -> str:
    if kind == "bullet":
        return "–"
    if references:
        return f"{number}."
    if depth == 0 and 1 <= number <= len(LIST_LETTERS):
        return f"{LIST_LETTERS[number - 1]})"
    return f"{number})"


# Скорочення для «ПЕРЕЛІКУ СКОРОЧЕНЬ ТА УМОВНИХ ПОЗНАЧЕНЬ» (включаються лише вжиті у звіті)
ABBREVIATIONS = {
    "ПЗ": "програмне забезпечення",
    "ШІ": "штучний інтелект",
    "ANN": "Approximate Nearest Neighbor, наближений пошук найближчих сусідів",
    "API": "Application Programming Interface, програмний інтерфейс застосунку",
    "BM25": "Best Matching 25, ймовірнісна функція ранжування документів",
    "CLI": "Command-Line Interface, інтерфейс командного рядка",
    "CPU": "Central Processing Unit, центральний процесор",
    "DIR": "Directional Expectation, тест очікуваного напряму зміни виходу",
    "DL": "платформа дистанційного навчання",
    "FAISS": "Facebook AI Similarity Search, бібліотека пошуку найближчих векторів",
    "GPU": "Graphics Processing Unit, графічний процесор",
    "HF": "Hugging Face, платформа моделей і наборів даних",
    "HNSW": "Hierarchical Navigable Small World, ієрархічний граф для наближеного пошуку",
    "HTML": "HyperText Markup Language, мова гіпертекстової розмітки",
    "INV": "Invariance, тест інваріантності",
    "IVF": "Inverted File, індекс з інвертованим файлом",
    "JSON": "JavaScript Object Notation, текстовий формат обміну даними",
    "JSONL": "JSON Lines, формат «один JSON-об'єкт на рядок»",
    "LLM": "Large Language Model, велика мовна модель",
    "MFT": "Minimum Functionality Test, тест мінімальної функціональності",
    "MR": "Metamorphic Relation, метаморфне відношення",
    "MRR": "Mean Reciprocal Rank, середній обернений ранг",
    "NFC": "Normalization Form C, канонічна композиційна нормалізація Unicode",
    "NLI": "Natural Language Inference, логічне виведення в природній мові",
    "OWASP": "Open Worldwide Application Security Project",
    "RAG": "Retrieval-Augmented Generation, генерація, доповнена пошуком",
    "RRF": "Reciprocal Rank Fusion, злиття за оберненими рангами",
    "SHA": "Secure Hash Algorithm, алгоритм криптографічного хешування",
    "URL": "Uniform Resource Locator, адреса ресурсу в мережі",
    "UTF-8": "Unicode Transformation Format (8-bit), кодування Unicode",
}


def add_abbreviations(doc: Document, body: str) -> None:
    text = re.sub(r"```.*?```", " ", body, flags=re.S)
    used = [k for k in ABBREVIATIONS if re.search(rf"(?<![\w-]){re.escape(k)}(?![A-Za-zА-Яа-яІЇЄҐіїєґ])", text)]
    if not used:
        return
    cyr = sorted([k for k in used if re.match(r"[А-ЯІЇЄҐ]", k)])
    lat = sorted([k for k in used if k not in cyr], key=str.upper)
    add_heading(doc, "ПЕРЕЛІК СКОРОЧЕНЬ ТА УМОВНИХ ПОЗНАЧЕНЬ", 1)
    for k in cyr + lat:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.left_indent = Cm(3.0)
        pf.first_line_indent = Cm(-3.0)
        pf.tab_stops.add_tab_stop(Cm(3.0))
        p.add_run(f"{k}\t– {ABBREVIATIONS[k]}")


# ----------------------------------------------------------------------- парсинг
def parse_front_matter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        meta = yaml.safe_load(text[3:end])
        return meta, text[end + 4:].lstrip("\n")
    return {}, text


def build_docx(md_path: Path, out_docx: Path) -> None:
    meta = yaml.safe_load((ROOT / "reports" / "meta.yaml").read_text(encoding="utf-8"))
    fm, body = parse_front_matter(md_path.read_text(encoding="utf-8"))
    doc = Document()
    setup_styles(doc)
    setup_page(doc)
    # прибрати початковий порожній абзац шаблону
    for p in list(doc.paragraphs):
        p._p.getparent().remove(p._p)
    add_title_page(doc, meta, fm["lab"], fm["topic"])
    add_toc(doc)
    add_abbreviations(doc, body)

    lines = body.splitlines()
    i = 0
    para: list[str] = []
    current_h1 = ""
    list_re = re.compile(r"^(\s*)(?:([-*])|(\d+)\.) (.+)$")

    def flush():
        nonlocal para
        if para:
            p = doc.add_paragraph()
            add_inline(p, " ".join(s.strip() for s in para))
            para = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            add_code(doc, block)
            i += 1
            continue
        if stripped.startswith("<!-- pagebreak -->"):
            flush()
            doc.add_paragraph().paragraph_format.page_break_before = True
        elif stripped.startswith("# "):
            flush()  # заголовок документа: інформація вже є на титульному аркуші
        elif re.match(r"^#{2,4} ", stripped):
            flush()
            level = len(stripped.split(" ")[0]) - 1
            add_heading(doc, stripped.split(" ", 1)[1], level)
            if level == 1:
                current_h1 = stripped.split(" ", 1)[1].strip().upper()
        elif stripped.startswith("$$"):
            flush()
            m = re.match(r"^\$\$(.+?)\$\$\s*(?:\{(.+?)\})?\s*$", stripped)
            add_formula(doc, m.group(1).strip(), m.group(2))
        elif m := re.match(r"^!\[(.+?)\]\((.+?)\)", stripped):
            flush()
            add_image(doc, (md_path.parent / m.group(2)).resolve(), m.group(1))
        elif stripped.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue
        elif re.match(r"^Таблиця \d+(\.\d+)? [–-] ", stripped):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline(p, stripped)
        elif list_re.match(line) and not re.match(r"^\s*\*[^ ]", line):
            flush()
            items = []
            while i < len(lines) and (m := list_re.match(lines[i])) and not re.match(r"^\s*\*[^ ]", lines[i]):
                kind = "bullet" if m.group(2) else "number"
                depth = len(m.group(1)) // (2 if kind == "bullet" else 3)
                items.append((kind, int(m.group(3) or 0), depth, m.group(4)))
                i += 1
            references = "ДЖЕРЕЛ" in current_h1
            for idx, (kind, num, depth, text) in enumerate(items):
                same_level = [it for it in items[idx + 1:] if it[2] == depth]
                last = not same_level
                if not references:
                    text = normalize_list_item(text, last)
                add_list_item(doc, text, list_marker(kind, num, depth, references), depth)
            continue
        elif m := re.match(r"^>\s?(.*)$", stripped):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(0)
            add_inline(p, m.group(1))
        elif not stripped:
            flush()
        else:
            para.append(line)
        i += 1
    flush()
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_docx)


PS_SCRIPT = r"""
param([string]$Docx, [string]$Pdf)
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($Docx)
  foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
  $doc.Fields.Update() | Out-Null
  # ДСТУ 3008:2015: таблиця, що переходить на наступну сторінку, розділяється, над
  # її продовженням пишеться «Продовження таблиці X.Y» і повторюється рядок заголовка
  $i = 1
  while ($i -le $doc.Tables.Count) {
    $t = $doc.Tables.Item($i)
    $cap = $t.Range.Previous(4, 1)
    $num = $null
    if ($cap -ne $null -and $cap.Text -match '^(?:Таблиця|Продовження таблиці)\s+(\d+(?:\.\d+)?)') { $num = $Matches[1] }
    if ($num -ne $null -and $t.Rows.Count -gt 2) {
      $doc.Repaginate()
      $prev = $t.Rows.Item(2).Range.Characters.Item(1).Information(3)
      for ($r = 3; $r -le $t.Rows.Count; $r++) {
        $pg = $t.Rows.Item($r).Range.Characters.Item(1).Information(3)
        if ($pg -ne $prev) {
          $newT = $t.Split($r)
          $lbl = $newT.Range.Previous(4, 1)
          $lbl.InsertBefore("Продовження таблиці $num")
          $lbl = $newT.Range.Previous(4, 1)
          $lbl.ParagraphFormat.FirstLineIndent = 0
          $lbl.ParagraphFormat.LeftIndent = 0
          $lbl.ParagraphFormat.Alignment = 0
          $lbl.ParagraphFormat.KeepWithNext = -1
          $lbl.ParagraphFormat.SpaceBefore = 0
          $lbl.ParagraphFormat.SpaceAfter = 0
          $lbl.ParagraphFormat.PageBreakBefore = -1
          $lbl.Font.Size = 14
          $lbl.Font.Bold = 0
          $lbl.Font.Name = "Times New Roman"
          $newT.Rows.Add($newT.Rows.Item(1)) | Out-Null
          for ($c = 1; $c -le $t.Columns.Count; $c++) {
            $txt = $t.Cell(1, $c).Range.Text
            $txt = $txt.Substring(0, $txt.Length - 2)
            $cell = $newT.Cell(1, $c).Range
            $cell.Text = $txt
            $cell.Font.Bold = -1
            $cell.ParagraphFormat.Alignment = 1
          }
          $newT.Rows.Item(1).HeadingFormat = -1
          break
        }
        $prev = $pg
      }
    }
    $i++
  }
  # вбудовані стилі змісту (TOC 1–3): вирівнювання ліворуч, без абзацного відступу
  foreach ($sid in -20, -21, -22) {
    $st = $doc.Styles.Item($sid)
    $st.ParagraphFormat.Alignment = 0
    $st.ParagraphFormat.FirstLineIndent = 0
  }
  foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
  $doc.Save()
  $doc.SaveAs2($Pdf, 17)
  $doc.Close(0)
} finally {
  $word.Quit()
}
"""


def docx_to_pdf(docx: Path, pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ps1 = Path(tmp) / "to_pdf.ps1"
        ps1.write_text(PS_SCRIPT, encoding="utf-8-sig")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                        "-Docx", str(docx), "-Pdf", str(pdf)], check=True, timeout=300)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown", type=Path)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    md = args.markdown.resolve()
    docx = md.with_suffix(".docx")
    build_docx(md, docx)
    print(f"DOCX: {docx}")
    if not args.no_pdf:
        pdf = md.with_suffix(".pdf")
        docx_to_pdf(docx, pdf)
        print(f"PDF:  {pdf}")


if __name__ == "__main__":
    sys.exit(main())
