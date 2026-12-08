"""Кодування корпусу та побудова векторного індексу (Лабораторна 3).

Запуск:  python -m src.embeddings.build_index

Результати у каталозі index/:
    embeddings.npy       матриця векторів чанків (float32, нормалізовані)
    faiss_hnsw.index     основний індекс HNSW (використовується системою)
    faiss_flat.index     точний індекс (еталон для експериментів)
    metadata.jsonl       метадані чанків у порядку ідентифікаторів векторів
    index_info.json      статистика: кількість векторів, розмірність, розмір на диску
"""
from __future__ import annotations

import json
import time

import numpy as np

from src.common.config import load_config, resolve
from src.common.io import read_jsonl, setup_console, write_jsonl
from src.embeddings import index as fx
from src.embeddings.encoder import chunk_to_text, encode, get_model


def main() -> None:
    setup_console()
    cfg = load_config()
    e, ix = cfg["embeddings"], cfg["index"]
    out_dir = resolve(ix["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = list(read_jsonl(resolve(cfg["data"]["processed_dir"]) / "chunks.jsonl"))
    texts = [chunk_to_text(c, e["prepend_title"]) for c in chunks]
    model = get_model(e["model"])
    print(f"Модель: {e['model']} (розмірність {model.get_embedding_dimension()}, "
          f"max_seq_length {model.max_seq_length})")

    lengths = [len(model.tokenizer(t)["input_ids"]) for t in texts]
    truncated = sum(n > model.max_seq_length for n in lengths)
    print(f"Чанків: {len(texts)}; довжина з назвою: середня {np.mean(lengths):.1f}, "
          f"максимум {max(lengths)} токенів; обрізаних: {truncated}")

    t0 = time.time()
    vectors = encode(texts, e["model"], batch_size=e["batch_size"], normalize=e["normalize"],
                     show_progress=True)
    enc_sec = time.time() - t0
    print(f"Кодування: {enc_sec:.1f} с ({len(texts) / enc_sec:.0f} чанків/с)")
    with open(out_dir / "embeddings.npy", "wb") as fh:
        np.save(fh, vectors)

    info = {
        "model": e["model"], "dimension": int(vectors.shape[1]), "num_vectors": int(vectors.shape[0]),
        "normalized": e["normalize"], "prepend_title": e["prepend_title"], "metric": "inner_product (cosine)",
        "max_seq_length": model.max_seq_length, "truncated_chunks": truncated,
        "encoding_seconds": round(enc_sec, 1), "default_index": ix["type"], "indexes": {},
    }
    for kind in ("flat", "hnsw"):
        t0 = time.time()
        index = fx.build(vectors, kind, hnsw_m=ix["hnsw_m"], ef_construction=ix["hnsw_ef_construction"],
                         nlist=ix["ivf_nlist"])
        build_sec = time.time() - t0
        size = fx.save(index, out_dir / f"faiss_{kind}.index")
        params = {"M": ix["hnsw_m"], "efConstruction": ix["hnsw_ef_construction"],
                  "efSearch": ix["hnsw_ef_search"]} if kind == "hnsw" else {}
        info["indexes"][kind] = {"file": f"faiss_{kind}.index", "bytes": size,
                                 "build_seconds": round(build_sec, 2), "params": params}
        print(f"Індекс {kind}: {index.ntotal} векторів, {size / 1e6:.2f} МБ, побудова {build_sec:.2f} с")

    write_jsonl(out_dir / "metadata.jsonl", chunks)
    info["embeddings_bytes"] = (out_dir / "embeddings.npy").stat().st_size
    info["metadata_bytes"] = (out_dir / "metadata.jsonl").stat().st_size
    (out_dir / "index_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
