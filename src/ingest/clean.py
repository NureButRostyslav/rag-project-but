"""Пайплайн очищення тексту статей.

Кроки (у порядку застосування):
1. Нормалізація Unicode/UTF-8: NFC, заміна нерозривних та «тонких» пробілів
   звичайними, видалення символів нульової ширини, BOM і керівних символів.
2. Видалення HTML-розмітки: блоки <ref>…</ref> вилучаються разом із вмістом
   (це бібліографічні примітки), автопосилання <http://…> вилучаються, решта
   тегів знімається BeautifulSoup зі збереженням тексту; HTML-сутності декодуються.
3. Видалення залишків вікірозмітки ({{шаблон}}, [[посилання|текст]]).
4. Відсікання службових хвостових розділів (References, Other websites,
   Related pages, Notes тощо) — вони містять списки посилань, а не знання.
5. Видалення хвостових рядків-категорій, що залишилися у тексті знімка
   («Living people», «1964 births», «Constellations»…).
6. Вилучення порожніх дужок, що лишилися від шаблонів вимови, нормалізація
   пробілів і порожніх рядків.

Фільтрація документів, коротших за ``min_chars``, виконується у pipeline.py.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter

from bs4 import BeautifulSoup

TAIL_SECTIONS = {
    "references", "other websites", "related pages", "notes", "sources", "gallery",
    "further reading", "more reading", "footnotes", "bibliography", "external links",
    "see also", "other pages", "citations", "notes and references", "references and notes",
    "related books and media", "selected works", "selected bibliography", "publications",
    "images", "photos", "gallery of images", "pictures",
}
TAIL_LINE_PATTERNS = [
    re.compile(r"^\d{1,4}s? (births|deaths)$"),
    re.compile(r"^(Living people|Basic English 850 words|Stub)$", re.I),
    re.compile(r".* pages$"),
    re.compile(r"^\d{4}s? in (spaceflight|science|space)$", re.I),
    re.compile(r"^[a-z]{2,3}(-[a-z]+)?:\S"),          # міжмовні посилання (de:Mars…)
    re.compile(r"^(PMID|ISBN|doi|DOI|Bibcode|arXiv)[: ]\S+$"),
]
_EMPTY_PARENS = re.compile(r"\(\s*[,;:]?\s*\)")
_SPACES = dict.fromkeys(map(ord, "            　"), " ")
_INVISIBLE = re.compile("[​‌‍‎‏⁠﻿­]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^<>]*)?/?>|<[a-zA-Z]+/[a-zA-Z]+>")
_REF_BLOCK = re.compile(r"<ref[^>/]*>.*?</ref[^>]*>|<ref[^>]*/>", re.S | re.I)
_AUTOLINK = re.compile(r"<https?://[^>\s]+>")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_WIKILINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")


def normalize_unicode(text: str) -> str:
    text = text.encode("utf-8", "replace").decode("utf-8")  # гарантовано валідний UTF-8
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_SPACES)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_html(text: str) -> tuple[str, bool]:
    changed = False
    if "&" in text:
        unescaped = html.unescape(text)
        changed |= unescaped != text
        text = unescaped
    if "<" in text and (_HTML_TAG.search(text) or _REF_BLOCK.search(text) or _AUTOLINK.search(text)):
        text = _REF_BLOCK.sub("", text)
        text = _AUTOLINK.sub("", text)
        text = re.sub(r"<[a-zA-Z]+/[a-zA-Z]+>", "", text)  # зіпсовані теги на кшталт <u/l>
        if _HTML_TAG.search(text):
            text = BeautifulSoup(text, "html.parser").get_text()
        changed = True
    return text, changed


def strip_wiki_markup(text: str) -> str:
    prev = None
    while prev != text:  # вкладені шаблони
        prev, text = text, _TEMPLATE.sub("", text)
    return _WIKILINK.sub(r"\1", text)


def cut_tail_sections(lines: list[str]) -> tuple[list[str], bool]:
    for i, line in enumerate(lines):
        if i > 0 and line.strip().lower().rstrip(":") in TAIL_SECTIONS:
            return lines[:i], True
    return lines, False


def drop_category_lines(lines: list[str], categories: set[str]) -> tuple[list[str], int]:
    removed = 0
    while lines:
        last = lines[-1].strip()
        if not last or last in categories or any(p.match(last) for p in TAIL_LINE_PATTERNS):
            lines = lines[:-1]
            removed += bool(last)
        else:
            break
    return lines, removed


def clean_text(text: str, categories: set[str] | list[str] | None = None,
               stats: Counter | None = None) -> str:
    """Очищує текст статті.

    ``categories`` — множина відомих назв категорій (з підкресленнями або пробілами).
    Порівняння лише з категоріями самої сторінки недостатнє: знімок тексту (2023)
    і дамп категорій (2026) розходяться в часі, тому використовується повний
    перелік категорій вікі.
    """
    stats = stats if stats is not None else Counter()
    norm = normalize_unicode(text)
    stats["unicode_normalized"] += norm != text
    text, html_changed = strip_html(norm)
    stats["html_removed"] += html_changed
    wiki = strip_wiki_markup(text)
    stats["wiki_markup_removed"] += wiki != text
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in wiki.split("\n")]
    lines, cut = cut_tail_sections(lines)
    stats["tail_sections_cut"] += cut
    cat_names = categories if isinstance(categories, set) else {c.replace("_", " ") for c in (categories or [])}
    lines, n_cat = drop_category_lines(lines, cat_names)
    stats["category_lines_removed_docs"] += n_cat > 0
    stats["category_lines_removed"] += n_cat
    out = "\n".join(lines)
    n_parens = len(_EMPTY_PARENS.findall(out))
    stats["empty_parentheses_removed"] += n_parens
    out = _EMPTY_PARENS.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    out = re.sub(r" +([,.;:!?])", r"\1", out)
    return out
