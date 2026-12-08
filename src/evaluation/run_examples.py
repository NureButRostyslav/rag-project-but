"""Демонстраційний прогін end-to-end системи на наборі запитів (Лаб. 4).

Запуск:  python -m src.evaluation.run_examples --out reports/lab-4/examples
Результати: <out>.jsonl (повні структуровані відповіді) та <out>.md (зведення).
"""
from __future__ import annotations

import argparse
import json

from src.common.config import resolve
from src.common.io import setup_console, write_jsonl
from src.pipeline import RAGPipeline

DEFAULT_QUERIES = [
    "Why is the surface of Mars red?",
    "How old is the universe?",
    "What is the difference between a meteor and a meteorite?",
    "Why is Venus hotter than Mercury?",
    "When did Voyager 2 visit Neptune?",
    "Who was the first woman to fly in space?",
    "How do I bake pistachio ice cream?",
]


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/lab-4/examples")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("queries", nargs="*")
    args = ap.parse_args()
    pipe = RAGPipeline()
    results = []
    for q in args.queries or DEFAULT_QUERIES:
        r = pipe.answer(q, mode=args.mode)
        results.append(r)
        print(f"[{r['status']}] {q}\n  -> {r['answer']}\n  sources: "
              f"{[(c['n'], c['title']) for c in r['citations']]}; attempts={len(r['attempts'])}; t={r['timing']}")
    out = resolve(args.out)
    write_jsonl(out.with_suffix(".jsonl"), results)
    md = []
    for r in results:
        md.append(f"### {r['query']}\n")
        md.append("| # | Чанк | Стаття | RRF | ранг dense / BM25 |\n|---|---|---|---|---|")
        for h in r["retrieved"]:
            c = h.get("components", {})
            md.append(f"| {h['rank']} | `{h['chunk_id']}` | {h['title']} | {h['score']:.4f} | "
                      f"{c.get('dense', {}).get('rank', '—')} / {c.get('bm25', {}).get('rank', '—')} |")
        md.append(f"\n**Статус:** {r['status']}; спроб: {len(r['attempts'])}; "
                  f"генерація: {r['timing'].get('generation_s')} с\n")
        md.append(f"**Відповідь:** {r['answer']}\n")
        if r["citations"]:
            md.append("**Джерела:** " + "; ".join(f"[{c['n']}] {c['title']} (`{c['chunk_id']}`)" for c in r["citations"]) + "\n")
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nЗбережено: {out.with_suffix('.jsonl')}, {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
