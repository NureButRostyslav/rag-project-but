"""Експеримент (Лаб. 4): вплив прикладу формату (one-shot) у системному промпті
на виконання контракту цитування з першої спроби.

Запуск:  python -m src.evaluation.prompt_ablation
Результат: reports/lab-4/prompt-ablation.json
"""
from __future__ import annotations

import json
from collections import Counter

from src.common.config import load_config, resolve
from src.common.io import read_jsonl, setup_console
from src.generation.contract import validate
from src.generation.llm import OllamaGenerator
from src.generation.prompt import OUTPUT_SCHEMA, build_messages
from src.retrieval.hybrid import HybridRetriever


def main() -> None:
    setup_console()
    cfg = load_config()
    retr = HybridRetriever(cfg)
    gen = OllamaGenerator(cfg)
    eval_set = list(read_jsonl(resolve("tests/eval-set.jsonl")))
    queries = [x["query"] for x in eval_set]
    contexts = retr.search_batch(queries, cfg["retrieval"]["top_k"])
    summary = {}
    for few_shot in (False, True):
        name = "one-shot" if few_shot else "zero-shot"
        passed, refusals, errors, seconds = 0, 0, Counter(), 0.0
        for q, hits in zip(queries, contexts):
            resp = gen.chat(build_messages(q, [h.meta for h in hits], few_shot=few_shot), OUTPUT_SCHEMA)
            check = validate(resp.content, len(hits))
            passed += check.ok
            refusals += check.ok and check.refusal
            errors.update(check.errors)
            seconds += resp.seconds
        summary[name] = {"queries": len(queries), "first_attempt_ok": passed,
                         "first_attempt_ok_rate": round(passed / len(queries), 3),
                         "refusals": refusals, "errors": dict(errors),
                         "mean_seconds": round(seconds / len(queries), 2)}
        print(name, summary[name])
    out = resolve("reports/lab-4/prompt-ablation.json")
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
