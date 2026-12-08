"""Повний пайплайн прийому даних (Лабораторна 2).

    завантаження → відбір за категоріями → очищення → фільтрація → дедуплікація
    → чанкування → збереження JSONL

Результати:
    data/processed/docs.jsonl      очищені документи
    data/processed/chunks.jsonl    чанки з метаданими
    data/processed/stats.json      статистика етапів (для data card)

Запуск:  python -m src.ingest.pipeline
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics as st
import time
from collections import Counter

import pyarrow.parquet as pq

from src.common.config import load_config, resolve
from src.common.io import setup_console, write_jsonl
from src.ingest import download
from src.ingest.categories import load_or_build_graph, select_articles
from src.ingest.chunk import TokenCounter, chunk_document
from src.ingest.clean import clean_text


def describe(values: list[int]) -> dict:
    if not values:
        return {}
    return {"count": len(values), "sum": int(sum(values)), "mean": round(st.mean(values), 1),
            "median": st.median(values), "min": min(values), "max": max(values)}


def run() -> dict:
    cfg = load_config()
    d, c = cfg["data"], cfg["chunking"]
    raw_dir, out_dir = resolve(d["raw_dir"]), resolve(d["processed_dir"])
    stats: dict = {}
    t0 = time.time()

    # 1. Завантаження (пропускається, якщо файли вже є)
    files = download.raw_files(cfg)
    if not all(path.exists() for _, path in files.values()):
        download.main()

    # 2. Відбір статей за деревом категорій
    graph = load_or_build_graph(raw_dir, d["dump_date"])
    selected, visited_cats = select_articles(graph, d["root_categories"], set(d["exclude_categories"]))
    stats["categories_visited"] = len(visited_cats)
    stats["articles_in_category_tree"] = len(selected)
    print(f"[1] Категорій обійдено: {len(visited_cats)}, статей у дереві: {len(selected)}")

    # 3. Читання текстів зі знімка HF та з'єднання за page_id
    table = pq.read_table(files["articles"][1], columns=["id", "url", "title", "text"]).to_pydict()
    stats["snapshot_articles_total"] = len(table["id"])
    raw_docs, excluded_titles = [], []
    title_filters = [re.compile(p) for p in d.get("exclude_title_patterns", [])]
    for pid, url, title, text in zip(table["id"], table["url"], table["title"], table["text"]):
        pid = int(pid)
        if pid in selected:
            if any(f.search(title) for f in title_filters):
                excluded_titles.append(title)
                continue
            raw_docs.append({"doc_id": pid, "title": title, "url": url, "text": text,
                             "category": selected[pid]["category"]})
    raw_docs.sort(key=lambda r: r["doc_id"])
    stats["excluded_by_title"] = excluded_titles
    stats["raw_docs"] = len(raw_docs)
    stats["raw_chars"] = describe([len(r["text"]) for r in raw_docs])
    stats["raw_words"] = describe([len(r["text"].split()) for r in raw_docs])
    print(f"[2] Статей знайдено у знімку {d['hf_config']}: {len(raw_docs)} "
          f"(виключено за назвою: {len(excluded_titles)})")

    # 4. Очищення, фільтрація коротких документів, дедуплікація
    known_categories = {c.replace("_", " ") for c in graph.members}
    clean_stats: Counter = Counter()
    docs, seen_hashes = [], set()
    dropped_short, dropped_dup = [], []
    for r in raw_docs:
        text = clean_text(r["text"], known_categories, clean_stats)
        if len(text) < d["min_chars"]:
            dropped_short.append(r["title"])
            continue
        h = hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()
        if h in seen_hashes:
            dropped_dup.append(r["title"])
            continue
        seen_hashes.add(h)
        docs.append({"doc_id": r["doc_id"], "title": r["title"], "url": r["url"],
                     "category": r["category"], "n_chars": len(text),
                     "n_words": len(text.split()), "text": text})
        if len(docs) >= d["max_docs"]:
            break
    stats["cleaning_operations"] = dict(clean_stats)
    stats["dropped_short"] = len(dropped_short)
    stats["dropped_short_examples"] = dropped_short[:15]
    stats["dropped_duplicates"] = len(dropped_dup)
    stats["clean_docs"] = len(docs)
    stats["clean_chars"] = describe([x["n_chars"] for x in docs])
    stats["clean_words"] = describe([x["n_words"] for x in docs])
    print(f"[3] Після очищення: {len(docs)} документів "
          f"(коротких відкинуто: {len(dropped_short)}, дублікатів: {len(dropped_dup)})")

    # 5. Чанкування
    counter = TokenCounter(c["tokenizer"])
    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc, counter, c["chunk_tokens"], c["overlap_tokens"]))
    stats["chunking"] = {"tokenizer": c["tokenizer"], "chunk_tokens": c["chunk_tokens"],
                         "overlap_tokens": c["overlap_tokens"]}
    stats["chunks"] = len(chunks)
    stats["chunk_tokens"] = describe([ch["n_tokens"] for ch in chunks])
    stats["chunk_words"] = describe([ch["n_words"] for ch in chunks])
    per_doc = Counter(ch["doc_id"] for ch in chunks)
    stats["chunks_per_doc"] = describe(list(per_doc.values()))
    stats["docs_single_chunk"] = sum(1 for v in per_doc.values() if v == 1)
    print(f"[4] Чанків: {len(chunks)}, середній розмір: {stats['chunk_tokens']['mean']} токенів")

    # 6. Збереження
    write_jsonl(out_dir / "docs.jsonl", docs)
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("docs.jsonl", "chunks.jsonl"):
        size = (out_dir / name).stat().st_size
        print(f"    {name}: {size / 1e6:.2f} МБ")
    return stats


if __name__ == "__main__":
    setup_console()
    run()
