"""Кодування текстів попередньо навченою моделлю sentence-transformers."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache(maxsize=4)
def get_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def chunk_to_text(chunk: dict, prepend_title: bool = True) -> str:
    """Текст чанка для кодування. Назва статті додає контекст фрагментам із середини
    документа, де предмет може згадуватися лише займенником («It is the largest…»)."""
    return f"{chunk['title']}: {chunk['text']}" if prepend_title else chunk["text"]


def encode(texts: list[str], model_name: str, batch_size: int = 64,
           normalize: bool = True, show_progress: bool = False) -> np.ndarray:
    model = get_model(model_name)
    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=normalize,
                        convert_to_numpy=True, show_progress_bar=show_progress)
    return vecs.astype("float32")


def encode_query(query: str, model_name: str, normalize: bool = True) -> np.ndarray:
    return encode([query], model_name, normalize=normalize)
