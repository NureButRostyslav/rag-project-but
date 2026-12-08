"""Щільний пошук з командного рядка: top-k найближчих чанків до запиту (Лабораторна 3).

Запуск:
    python -m src.embeddings.search "Why is Mars red?"
    python -m src.embeddings.search "Why is Mars red?" -k 10 --index flat --json
"""
from __future__ import annotations

import argparse
import json
import textwrap
import time

from src.common.config import load_config, resolve
from src.common.io import setup_console
from src.embeddings.encoder import encode_query, get_model
from src.embeddings.index import DenseIndex, set_search_params


def main() -> None:
    setup_console()
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Щільний пошук у векторному індексі FAISS")
    ap.add_argument("query", help="запит природною мовою (англійською)")
    ap.add_argument("-k", type=int, default=5, help="кількість результатів (типово 5)")
    ap.add_argument("--index", choices=["hnsw", "flat"], default=None, help="тип індексу")
    ap.add_argument("--ef-search", type=int, default=cfg["index"]["hnsw_ef_search"])
    ap.add_argument("--json", action="store_true", help="вивести результат у форматі JSON")
    args = ap.parse_args()

    dense = DenseIndex.load(resolve(cfg["index"]["dir"]), args.index)
    set_search_params(dense.index, ef_search=args.ef_search)
    get_model(cfg["embeddings"]["model"])  # завантаження моделі не входить у час пошуку
    t0 = time.time()
    qvec = encode_query(args.query, cfg["embeddings"]["model"], cfg["embeddings"]["normalize"])
    hits = dense.search(qvec, args.k)
    ms = (time.time() - t0) * 1000

    if args.json:
        print(json.dumps({"query": args.query, "results": [
            {"rank": h.rank, "chunk_id": h.chunk_id, "score": round(h.score, 4),
             "title": h.meta["title"], "text": h.meta["text"]} for h in hits]}, ensure_ascii=False, indent=2))
        return
    print(f"Запит: {args.query}\n")
    for h in hits:
        snippet = textwrap.shorten(h.meta["text"], 150, placeholder=" …")
        print(f"{h.rank}. [{h.chunk_id}] score={h.score:.4f}  {h.meta['title']}\n   {snippet}")
    print(f"\nЧас пошуку (з кодуванням запиту): {ms:.0f} мс")


if __name__ == "__main__":
    main()
