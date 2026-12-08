"""Модульні тести пайплайну прийому даних (очищення та чанкування)."""
from collections import Counter

from src.ingest.chunk import chunk_words, split_words
from src.ingest.clean import clean_text


def test_unicode_and_spaces_normalized():
    out = clean_text("Mars is​ red  planet .\r\nIt is   small.")
    assert out == "Mars is red planet.\nIt is small."


def test_html_ref_blocks_and_tags_removed():
    raw = "A black hole<ref>Smith 2001, p. 5</ref> is <b>dense</b> &amp; dark."
    assert clean_text(raw) == "A black hole is dense & dark."


def test_tail_sections_and_category_lines_cut():
    raw = ("Scott Kelly is an American astronaut who flew on the ISS.\n\nReferences\n\n"
           "1964 births\nLiving people\nAmerican astronauts")
    assert clean_text(raw) == "Scott Kelly is an American astronaut who flew on the ISS."


def test_trailing_categories_without_references_heading():
    stats = Counter()
    raw = "A lunar eclipse happens when the Moon is in Earth's shadow.\n\nEclipses\nMoon\nEarth"
    out = clean_text(raw, {"Eclipses", "Moon", "Earth"}, stats)
    assert out.endswith("shadow.")
    assert stats["category_lines_removed"] == 3


def test_empty_parentheses_removed():
    assert clean_text("Ymir ( ), or Saturn XIX is a moon.") == "Ymir, or Saturn XIX is a moon."


def test_chunks_respect_budget_and_overlap():
    counts = [3] * 200                       # 200 слів по 3 токени = 600 токенів
    spans = chunk_words(counts, chunk_tokens=200, overlap_tokens=30)
    for s, e in spans:
        assert sum(counts[s:e]) <= 200
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        overlap = sum(counts[s2:e1])
        assert 0 < overlap <= 30             # перекриття ≈ 15 %
    assert spans[0][0] == 0 and spans[-1][1] == len(counts)


def test_split_words_reconstructs_text():
    text = "First line.\n\nSecond   line with  spaces."
    assert "".join(split_words(text)) == text
