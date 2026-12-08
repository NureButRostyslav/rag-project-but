"""Чанкування фіксованого розміру з перекриттям.

Розмір чанка вимірюється у токенах токенізатора моделі ембедингів
(all-MiniLM-L6-v2, WordPiece), але межі чанків завжди проходять між словами.
Це гарантує, що чанк (200 токенів + назва статті) повністю вміщується у вікно
моделі в 256 токенів і не обрізається під час кодування.
"""
from __future__ import annotations

import re

from transformers import AutoTokenizer

_WORD_RE = re.compile(r"\S+\s*")


class TokenCounter:
    """Підрахунок кількості токенів для слів з кешуванням."""

    def __init__(self, tokenizer_name: str):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name)
        self._cache: dict[str, int] = {}

    def counts(self, words: list[str]) -> list[int]:
        missing = list({w for w in words if w not in self._cache})
        if missing:
            enc = self.tok(missing, add_special_tokens=False)["input_ids"]
            self._cache.update({w: max(len(ids), 1) for w, ids in zip(missing, enc)})
        return [self._cache[w] for w in words]

    def count_text(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


def split_words(text: str) -> list[str]:
    """Слова разом із пробільними символами після них (для точного відновлення тексту)."""
    return _WORD_RE.findall(text)


def chunk_words(token_counts: list[int], chunk_tokens: int, overlap_tokens: int) -> list[tuple[int, int]]:
    """Повертає межі чанків [(start, end)) в індексах слів.

    Кожен чанк містить максимальну кількість слів із сумою токенів ≤ chunk_tokens;
    наступний чанк починається так, щоб перекриття становило ≈ overlap_tokens.
    """
    n = len(token_counts)
    spans, start = [], 0
    while start < n:
        end, total = start, 0
        while end < n and total + token_counts[end] <= chunk_tokens:
            total += token_counts[end]
            end += 1
        if end == start:              # одне надзвичайно довге «слово»
            end = start + 1
        spans.append((start, end))
        if end >= n:
            break
        back, ov = end, 0
        while back > start + 1 and ov + token_counts[back - 1] <= overlap_tokens:
            back -= 1
            ov += token_counts[back]
        start = back
    return spans


def chunk_document(doc: dict, counter: TokenCounter, chunk_tokens: int, overlap_tokens: int) -> list[dict]:
    words = split_words(doc["text"])
    counts = counter.counts([w.strip() for w in words])
    spans = chunk_words(counts, chunk_tokens, overlap_tokens)
    chunks = []
    for idx, (s, e) in enumerate(spans):
        text = "".join(words[s:e]).strip()
        chunks.append({
            "chunk_id": f"{doc['doc_id']}-{idx}",   # стабільний глобальний ідентифікатор
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "url": doc["url"],
            "chunk_index": idx,                       # порядковий номер у документі
            "n_chunks": len(spans),
            "word_start": s,                          # позиція в документі (індекси слів)
            "word_end": e,
            "n_tokens": sum(counts[s:e]),
            "n_words": e - s,
            "text": text,
        })
    return chunks
