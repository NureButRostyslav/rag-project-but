"""Щільний пошук (Завдання 1, Лаб. 4): top-K чанків за векторним індексом з Лабораторної 3."""
from __future__ import annotations

from src.common.config import load_config, resolve
from src.embeddings.encoder import encode
from src.embeddings.index import DenseIndex, set_search_params
from src.retrieval.base import Hit


class DenseRetriever:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.index = DenseIndex.load(resolve(self.cfg["index"]["dir"]))
        set_search_params(self.index.index, ef_search=self.cfg["index"]["hnsw_ef_search"],
                          nprobe=self.cfg["index"]["ivf_nprobe"])
        self.model = self.cfg["embeddings"]["model"]
        self.metadata = self.index.metadata

    def encode(self, queries: list[str]):
        return encode(queries, self.model, normalize=self.cfg["embeddings"]["normalize"])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[Hit]]:
        scores, ids = self.index.search_vectors(self.encode(queries), k)
        return [[Hit(self.metadata[i]["chunk_id"], float(s), r + 1, self.metadata[i])
                 for r, (s, i) in enumerate(zip(srow, irow)) if i >= 0]
                for srow, irow in zip(scores, ids)]
