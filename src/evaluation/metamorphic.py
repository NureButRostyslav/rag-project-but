"""Метаморфні тести (Завдання 4, Лаб. 5).

Метаморфне відношення: перефразування запиту (вхід q → q') не змінює його змісту,
отже, вихід системи має зберігатися. Перевіряються три відношення:

  MR1. Інваріантність Recall@5: релевантний чанк потрапляє (або не потрапляє) у top-5
       однаково для вихідного запиту та його перефразувань.
  MR2. Перетин множин процитованих джерел у відповідях на вихідний і перефразований запит
       (коефіцієнт Жаккара на рівні чанків і на рівні статей).
  MR3. Перетин множин знайдених чанків top-5 (стабільність контексту).
Додатково фіксується збереження коректності відповіді за ключовими словами.

Запуск:  python -m src.evaluation.metamorphic   (результати: reports/lab-5/metamorphic-results.json)
"""
from __future__ import annotations

import json
import statistics as st

from src.common.config import resolve
from src.common.io import read_jsonl, setup_console
from src.evaluation.evaluate import keyword_match

THRESHOLDS = {"mr1_hit_agreement": 0.80, "mr2_cited_article_jaccard": 0.50, "mr3_top5_jaccard": 0.40}


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def run(pipe, groups: list[dict], gold: dict) -> dict:
    pairs = []
    for g in groups:
        item = gold[g["id"]]
        rel = set(item["relevant_chunk_ids"])
        base = pipe.answer(g["original"])
        for para in g["paraphrases"]:
            r = pipe.answer(para)
            b_ret, p_ret = [h["chunk_id"] for h in base["retrieved"]], [h["chunk_id"] for h in r["retrieved"]]
            b_hit, p_hit = any(c in rel for c in b_ret[:5]), any(c in rel for c in p_ret[:5])
            b_cit, p_cit = [c["chunk_id"] for c in base["citations"]], [c["chunk_id"] for c in r["citations"]]
            b_art, p_art = [c["title"] for c in base["citations"]], [c["title"] for c in r["citations"]]
            pairs.append({
                "id": g["id"], "original": g["original"], "paraphrase": para,
                "hit_original": b_hit, "hit_paraphrase": p_hit, "hit_agree": b_hit == p_hit,
                "top5_jaccard": round(jaccard(b_ret[:5], p_ret[:5]), 3),
                "cited_chunk_jaccard": round(jaccard(b_cit, p_cit), 3),
                "cited_article_jaccard": round(jaccard(b_art, p_art), 3),
                "status_original": base["status"], "status_paraphrase": r["status"],
                "kw_original": keyword_match(base["answer"], item["answer_keywords"]),
                "kw_paraphrase": keyword_match(r["answer"], item["answer_keywords"]),
                "answer_original": base["answer"], "answer_paraphrase": r["answer"],
            })
    both_answered = [p for p in pairs if p["status_original"] == "answered" and p["status_paraphrase"] == "answered"]
    summary = {
        "groups": len(groups), "pairs": len(pairs),
        "recall@5_original": round(st.mean(p["hit_original"] for p in pairs), 3),
        "recall@5_paraphrase": round(st.mean(p["hit_paraphrase"] for p in pairs), 3),
        "mr1_hit_agreement": round(st.mean(p["hit_agree"] for p in pairs), 3),
        "mr3_top5_jaccard": round(st.mean(p["top5_jaccard"] for p in pairs), 3),
        "mr2_cited_chunk_jaccard": round(st.mean(p["cited_chunk_jaccard"] for p in both_answered), 3) if both_answered else None,
        "mr2_cited_article_jaccard": round(st.mean(p["cited_article_jaccard"] for p in both_answered), 3) if both_answered else None,
        "pairs_both_answered": len(both_answered),
        "status_agreement": round(st.mean(p["status_original"] == p["status_paraphrase"] for p in pairs), 3),
        "answer_correctness_agreement": round(st.mean(p["kw_original"] == p["kw_paraphrase"] for p in pairs), 3),
        "answer_correct_original": round(st.mean(p["kw_original"] for p in pairs), 3),
        "answer_correct_paraphrase": round(st.mean(p["kw_paraphrase"] for p in pairs), 3),
        "thresholds": THRESHOLDS,
    }
    summary["passed"] = {k: (summary[k] is not None and summary[k] >= v) for k, v in THRESHOLDS.items()}
    return {"summary": summary, "pairs": pairs}


def main() -> None:
    setup_console()
    from src.pipeline import RAGPipeline
    pipe = RAGPipeline()
    groups = list(read_jsonl(resolve("tests/paraphrases.jsonl")))
    gold = {g["id"]: g for g in read_jsonl(resolve("tests/gold-set.jsonl"))}
    res = run(pipe, groups, gold)
    for p in res["pairs"]:
        print(f"{p['id']} hit {int(p['hit_original'])}->{int(p['hit_paraphrase'])}  top5J={p['top5_jaccard']:.2f} "
              f"citJ={p['cited_article_jaccard']:.2f} kw {int(p['kw_original'])}->{int(p['kw_paraphrase'])} | {p['paraphrase']}")
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    out = resolve("reports/lab-5/metamorphic-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
