"""Оцінювальний скрипт end-to-end системи на золотому наборі (Завдання 2, Лаб. 5).

Запуск:  python -m src.evaluation.evaluate [--gold tests/gold-set.jsonl] [--out-dir reports/lab-5]

Метрики:
  * Recall@5 ретривера (запити з відповіддю у корпусі); строгий Recall@5 за основним чанком;
    покриття аспектів (facets) для складних запитів;
  * частка відповідей з валідними цитатами — фінальний вихід виконує контракт з Лаб. 4
    (статус answered/refused, а не uncertain); окремо — з першої спроби;
  * частка коректних відмов на негативних запитах; частка хибних відмов на позитивних;
  * точність відповідей за ключовими словами очікуваної відповіді;
  * обґрунтованість цитат відносно розмітки: частка процитованих чанків, що належать
    до множини релевантних (наближена оцінка точності цитування);
  * час відповіді.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import time
from collections import Counter

from src.common.config import resolve
from src.common.io import read_jsonl, setup_console, write_jsonl
from src.pipeline import RAGPipeline


def keyword_match(answer: str, groups: list[list[str]]) -> bool:
    a = (answer or "").lower()
    return bool(groups) and all(any(k.lower() in a for k in g) for g in groups)


_SKIP = {"The", "It", "A", "An", "This", "They", "He", "She", "In", "On", "After", "Both", "However", "I"}


def lexical_support(answer: str, cited_texts: list[str]) -> tuple[float | None, list[str]]:
    """Діагностика обґрунтованості: частка «ключових» токенів відповіді (числа та слова
    з великої літери не на початку речення), що зустрічаються у процитованих чанках."""
    text = " ".join(cited_texts).lower()
    body = re.sub(r"\[\d+(?:[,;\s]+\d+)*\]", " ", answer or "")
    keys = []
    for sent in re.split(r"(?<=[.!?])\s+", body):
        words = re.findall(r"[A-Za-z][A-Za-z'-]*|\d[\d.,]*\d|\d", sent)
        for i, w in enumerate(words):
            if w[0].isdigit() or (w[0].isupper() and i > 0 and w not in _SKIP):
                keys.append(w.strip(".,"))
    if not keys:
        return None, []
    missing = [k for k in keys if k.lower() not in text]
    return round(1 - len(missing) / len(keys), 3), missing


def evaluate_item(pipe: RAGPipeline, item: dict) -> dict:
    t0 = time.time()
    r = pipe.answer(item["query"])
    elapsed = time.time() - t0
    retrieved = [h["chunk_id"] for h in r["retrieved"]]
    rel = set(item["relevant_chunk_ids"])
    cited = [c["chunk_id"] for c in r["citations"]]
    row = {
        "id": item["id"], "type": item["type"], "query": item["query"], "status": r["status"],
        "answer": r["answer"], "cited": cited, "retrieved": retrieved,
        "attempts": len(r["attempts"]), "first_attempt_ok": bool(r["attempts"]) and r["attempts"][0]["ok"],
        "contract_ok": r["status"] in ("answered", "refused"), "seconds": round(elapsed, 2),
        "generation_s": r["timing"].get("generation_s"),
    }
    if item["type"] == "negative":
        row["correct_refusal"] = r["status"] == "refused"
        return row
    row["hit@5"] = any(c in rel for c in retrieved[:5])
    row["strict_hit@5"] = item["primary_chunk_id"] in retrieved[:5]
    row["false_refusal"] = r["status"] == "refused"
    row["keywords_ok"] = keyword_match(r["answer"], item["answer_keywords"]) if r["status"] == "answered" else False
    row["cited_relevant"] = [c in rel for c in cited]
    if r["status"] == "answered":
        texts = [pipe.retriever.dense.metadata[pipe.retriever.dense.index.id_to_pos[c]]["text"] for c in cited]
        row["lexical_support"], row["unsupported_tokens"] = lexical_support(r["answer"], texts)
    if item.get("facets"):
        covered = [any(c in set(f) for c in retrieved[:5]) for f in item["facets"]]
        row["facet_coverage@5"] = sum(covered) / len(covered)
    return row


def summarize(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["type"] != "negative"]
    neg = [r for r in rows if r["type"] == "negative"]
    cpx = [r for r in rows if r["type"] == "complex"]
    answered = [r for r in pos if r["status"] == "answered"]
    cited_flags = [f for r in answered for f in r["cited_relevant"]]
    rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    return {
        "queries": len(rows), "by_type": dict(Counter(r["type"] for r in rows)),
        "status": dict(Counter(r["status"] for r in rows)),
        "retrieval": {
            "recall@5": rate([r["hit@5"] for r in pos]),
            "strict_recall@5": rate([r["strict_hit@5"] for r in pos]),
            "recall@5_simple": rate([r["hit@5"] for r in pos if r["type"] == "simple"]),
            "recall@5_complex": rate([r["hit@5"] for r in cpx]),
            "complex_facet_coverage@5": rate([r["facet_coverage@5"] for r in cpx]),
            "complex_full_coverage@5": rate([r["facet_coverage@5"] == 1.0 for r in cpx]),
        },
        "generation": {
            "valid_citation_rate_all": rate([r["contract_ok"] for r in rows]),
            "valid_citation_rate_answerable": rate([r["contract_ok"] for r in pos]),
            "first_attempt_contract_rate": rate([r["first_attempt_ok"] for r in rows]),
            "retry_rate": rate([r["attempts"] > 1 for r in rows]),
            "uncertain_rate": rate([r["status"] == "uncertain" for r in rows]),
            "correct_refusal_rate_negative": rate([r["correct_refusal"] for r in neg]),
            "false_refusal_rate_answerable": rate([r["false_refusal"] for r in pos]),
            "answer_keyword_accuracy_answerable": rate([r["keywords_ok"] for r in pos]),
            "answer_keyword_accuracy_simple": rate([r["keywords_ok"] for r in pos if r["type"] == "simple"]),
            "answer_keyword_accuracy_complex": rate([r["keywords_ok"] for r in cpx]),
            "cited_chunk_in_gold_rate": rate(cited_flags),
            "answers_with_gold_citation": rate([any(r["cited_relevant"]) for r in answered]),
            "answers_lexical_support_below_1": [r["id"] for r in answered
                                                if r.get("lexical_support") is not None and r["lexical_support"] < 1],
        },
        "latency_s": {"mean": round(st.mean(r["seconds"] for r in rows), 2),
                      "median": round(st.median(r["seconds"] for r in rows), 2),
                      "max": round(max(r["seconds"] for r in rows), 2)},
    }


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="tests/gold-set.jsonl")
    ap.add_argument("--out-dir", default="reports/lab-5")
    ap.add_argument("--tag", default="eval", help="префікс файлів результатів")
    args = ap.parse_args()
    gold = list(read_jsonl(resolve(args.gold)))
    pipe = RAGPipeline()
    rows = []
    for item in gold:
        row = evaluate_item(pipe, item)
        rows.append(row)
        flag = {True: "ok", False: "FAIL", None: "-"}
        extra = (f"refusal={flag[row['correct_refusal']]}" if item["type"] == "negative" else
                 f"hit@5={flag[row['hit@5']]} kw={flag[row['keywords_ok']]}")
        print(f"[{row['id']}] {row['status']:9s} {extra:22s} attempts={row['attempts']} {row['seconds']:5.1f}s | {row['answer'][:90]}")
    summary = summarize(rows)
    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{args.tag}-results.jsonl", rows)
    (out / f"{args.tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
