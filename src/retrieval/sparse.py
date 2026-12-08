"""Розріджений пошук BM25 (Завдання 2, Лаб. 4) над тим самим корпусом чанків.

Використано BM25Okapi з пакета rank_bm25 (k1 = 1.5, b = 0.75). Індексується той самий
текст, що й для щільного пошуку («Назва: текст»), тому власні назви з заголовків статей
(Tereshkova, Voyager) потрапляють до індексу. Для корпусу з ~4 тис. чанків індекс
будується в пам'яті менш ніж за секунду, тому окремо не зберігається.
"""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from src.common.config import load_config, resolve
from src.common.io import read_jsonl
from src.common.text import bm25_tokens
from src.embeddings.encoder import chunk_to_text
from src.retrieval.base import Hit


class BM25Retriever:
    def __init__(self, cfg: dict | None = None, metadata: list[dict] | None = None,
                 k1: float = 1.5, b: float = 0.75):
        self.cfg = cfg or load_config()
        self.metadata = metadata or list(read_jsonl(resolve(self.cfg["index"]["dir"]) / "metadata.jsonl"))
        prepend = self.cfg["embeddings"]["prepend_title"]
        corpus = [bm25_tokens(chunk_to_text(m, prepend)) for m in self.metadata]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        tokens = bm25_tokens(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(-scores)[:k]
        return [Hit(self.metadata[i]["chunk_id"], float(scores[i]), r + 1, self.metadata[i])
                for r, i in enumerate(top) if scores[i] > 0]

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[Hit]]:
        return [self.search(q, k) for q in queries]
