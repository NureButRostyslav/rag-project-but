"""Векторний індекс FAISS: побудова, збереження, завантаження та пошук.

Підтримуються три типи індексу (косинусна подібність через скалярний добуток
нормалізованих векторів):
  * flat — точний перебір (IndexFlatIP), еталон для оцінки наближених індексів;
  * hnsw — граф HNSW (IndexHNSWFlat), параметри M, efConstruction, efSearch;
  * ivf  — інвертований файл (IndexIVFFlat), параметри nlist, nprobe.

Збереження виконується через faiss.serialize_index у буфер пам'яті та запис
засобами Python: це не залежить від кодування шляху (шлях проєкту містить
кирилицю, а C++-функції FAISS приймають лише вузькі рядки).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from src.common.io import read_jsonl


def build(vectors: np.ndarray, kind: str = "hnsw", hnsw_m: int = 32, ef_construction: int = 200,
          nlist: int = 64, seed: int = 0) -> faiss.Index:
    d = vectors.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
    elif kind == "ivf":
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = seed
        index.train(vectors)
    else:
        raise ValueError(f"Невідомий тип індексу: {kind}")
    index.add(vectors)
    return index


def set_search_params(index: faiss.Index, ef_search: int | None = None, nprobe: int | None = None) -> None:
    if ef_search is not None and hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search
    if nprobe is not None and hasattr(index, "nprobe"):
        index.nprobe = nprobe


def save(index: faiss.Index, path: Path) -> int:
    buf = faiss.serialize_index(index)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(buf.tobytes())
    return path.stat().st_size


def load(path: Path) -> faiss.Index:
    with open(path, "rb") as fh:
        data = np.frombuffer(fh.read(), dtype="uint8")
    return faiss.deserialize_index(data)


@dataclass
class SearchHit:
    rank: int
    chunk_id: str
    score: float
    meta: dict


class DenseIndex:
    """Індекс разом із метаданими чанків (рядок i метаданих ↔ вектор з id = i)."""

    def __init__(self, index: faiss.Index, metadata: list[dict], info: dict):
        self.index, self.metadata, self.info = index, metadata, info
        self.id_to_pos = {m["chunk_id"]: i for i, m in enumerate(metadata)}

    @classmethod
    def load(cls, index_dir: Path, kind: str | None = None) -> "DenseIndex":
        info = json.loads((index_dir / "index_info.json").read_text(encoding="utf-8"))
        kind = kind or info["default_index"]
        index = load(index_dir / info["indexes"][kind]["file"])
        metadata = list(read_jsonl(index_dir / "metadata.jsonl"))
        assert index.ntotal == len(metadata), "Кількість векторів не збігається з метаданими"
        return cls(index, metadata, info)

    def search_vectors(self, qvecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search(qvecs, k)

    def search(self, qvec: np.ndarray, k: int = 5) -> list[SearchHit]:
        scores, ids = self.index.search(qvec.reshape(1, -1), k)
        return [SearchHit(rank=r + 1, chunk_id=self.metadata[i]["chunk_id"], score=float(s),
                          meta=self.metadata[i])
                for r, (s, i) in enumerate(zip(scores[0], ids[0])) if i >= 0]
