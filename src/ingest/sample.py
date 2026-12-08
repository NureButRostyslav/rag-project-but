"""Вибірка випадкових очищених документів для ручної перевірки (Завдання 2, Лаб. 2).

Запуск:  python -m src.ingest.sample --n 10 --seed 42 --out reports/lab-2/manual-check-sample.txt
"""
from __future__ import annotations

import argparse
import random

from src.common.config import load_config, resolve
from src.common.io import read_jsonl, setup_console


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    docs = list(read_jsonl(resolve(cfg["data"]["processed_dir"]) / "docs.jsonl"))
    rng = random.Random(args.seed)
    sample = rng.sample(docs, args.n)
    parts = []
    for i, d in enumerate(sample, 1):
        parts.append(f"=== [{i}] doc_id={d['doc_id']} | {d['title']} | {d['n_words']} слів | "
                     f"категорія: {d['category']}\n{d['text']}\n")
    report = "\n".join(parts)
    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"Вибірку записано у {out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
