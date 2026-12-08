"""Гібридний пошук через Reciprocal Rank Fusion (Завдання 3, Лаб. 4).

    RRF(d) = Σ_i 1 / (k + rank_i(d)),  k = 60   (Cormack et al., 2009)

Кожен ретривер повертає `candidates` найкращих чанків; документ, відсутній у видачі
ретривера, не отримує внеску від нього. Нічиї розв'язуються за найкращим окремим рангом.
"""
from __future__ import annotations

from src.common.config import load_config
from src.retrieval.base import Hit
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import BM25Retriever


def rrf_fuse(rankings: dict[str, list[Hit]], k: int = 60, top_k: int = 5) -> list[Hit]:
    """Об'єднує впорядковані списки результатів кількох ретриверів."""
    fused: dict[str, dict] = {}
    for name, hits in rankings.items():
        for h in hits:
            entry = fused.setdefault(h.chunk_id, {"score": 0.0, "meta": h.meta, "components": {}})
            entry["score"] += 1.0 / (k + h.rank)
            entry["components"][name] = {"rank": h.rank, "score": round(float(h.score), 5)}
    order = sorted(fused.items(), key=lambda kv: (-kv[1]["score"],
                                                  min(c["rank"] for c in kv[1]["components"].values())))
    return [Hit(cid, e["score"], r + 1, e["meta"], e["components"]) for r, (cid, e) in enumerate(order[:top_k])]


class HybridRetriever:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.dense = DenseRetriever(self.cfg)
        self.sparse = BM25Retriever(self.cfg, metadata=self.dense.metadata)
        r = self.cfg["retrieval"]
        self.rrf_k, self.candidates = r["rrf_k"], r["candidates"]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        return self.search_batch([query], k, mode)[0]

    def search_batch(self, queries: list[str], k: int = 5, mode: str = "hybrid") -> list[list[Hit]]:
        if mode == "dense":
            return self.dense.search_batch(queries, k)
        if mode == "sparse":
            return self.sparse.search_batch(queries, k)
        dense = self.dense.search_batch(queries, self.candidates)
        sparse = self.sparse.search_batch(queries, self.candidates)
        return [rrf_fuse({"dense": d, "bm25": s}, k=self.rrf_k, top_k=k) for d, s in zip(dense, sparse)]
