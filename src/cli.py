"""Єдиний CLI RAG-системи AstroRAG (Завдання 6, Лаб. 4).

Приклади:
    python -m src.cli "Why is Mars red?"
    python -m src.cli "Who was the first woman in space?" --mode dense --show-sources
    python -m src.cli "What is a quasar?" --json-out answer.json
    python -m src.cli "What is a quasar?" --retrieval-only --mode sparse
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from src.common.io import setup_console
from src.generation.llm import LLMUnavailable

STATUS_LABEL = {"answered": "відповідь з цитатами", "refused": "відмова (недостатньо контексту)",
                "uncertain": "невпевненість (контракт не виконано)", "retrieval_only": "лише пошук"}


def print_result(r: dict, show_sources: bool) -> None:
    print(f"Запит: {r['query']}")
    print(f"Режим пошуку: {r['mode']}  |  Статус: {STATUS_LABEL.get(r['status'], r['status'])}")
    if r.get("answer"):
        print("\nВідповідь:")
        print(textwrap.fill(r["answer"], 100))
    if r.get("citations"):
        print("\nДжерела:")
        for c in r["citations"]:
            print(f"  [{c['n']}] {c['title']} (chunk {c['chunk_id']}) – {c['url']}")
    if r.get("contract_errors"):
        print("\nПорушення контракту:", "; ".join(r["contract_errors"]))
    if show_sources or r["status"] in ("uncertain", "retrieval_only"):
        print("\nЗнайдені чанки:")
        for h in r["retrieved"]:
            comp = ""
            if h.get("components"):
                comp = "  (" + ", ".join(f"{k}: #{v['rank']}" for k, v in h["components"].items()) + ")"
            print(f"  {h['rank']}. [{h['chunk_id']}] {h['title']}  score={h['score']}{comp}")
    t = r["timing"]
    print(f"\nЧас: пошук {t['retrieval_s']} с" + (f", генерація {t['generation_s']} с" if "generation_s" in t else "")
          + (f", спроб: {len(r['attempts'])}" if r.get("attempts") else ""))


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser(description="AstroRAG — відповіді з астрономії з посиланнями на джерела")
    ap.add_argument("query", help="запитання англійською мовою")
    ap.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid", help="алгоритм пошуку")
    ap.add_argument("-k", type=int, default=None, help="кількість чанків у контексті (типово 5)")
    ap.add_argument("--retrieval-only", action="store_true", help="лише пошук, без генерації")
    ap.add_argument("--show-sources", action="store_true", help="показати всі знайдені чанки")
    ap.add_argument("--json-out", type=Path, default=None, help="зберегти структурований результат у JSON")
    ap.add_argument("--json", action="store_true", help="вивести результат у консоль у форматі JSON")
    args = ap.parse_args()

    from src.pipeline import RAGPipeline   # імпорт після розбору аргументів (швидкий --help)
    pipe = RAGPipeline()
    try:
        result = pipe.answer(args.query, mode=args.mode, k=args.k, generate=not args.retrieval_only)
    except LLMUnavailable as exc:
        print(f"Помилка: {exc}. Запустіть `ollama serve` та виконайте `ollama pull qwen2.5:3b`.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result(result, args.show_sources)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nРезультат збережено у {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
