"""Порівняння ретриверів (Лаб. 4): щільний, BM25, гібридний RRF.

Запуск:  python -m src.retrieval.compare
Результати: reports/lab-4/retrieval-comparison.json та retrieval-examples.md
"""
from __future__ import annotations

import json

from src.common.config import load_config, resolve
from src.common.io import read_jsonl, setup_console
from src.evaluation.metrics import first_relevant_rank, mrr, recall_at_k
from src.retrieval.hybrid import HybridRetriever, rrf_fuse

EXAMPLES = [
    "Who was the first woman to fly in space?",
    "What is Olympus Mons?",
    "Why does Venus have such a high temperature?",
    "What did the Hubble telescope discover?",
    "When did Voyager 2 visit Neptune?",
]


def metrics(results, eval_set):
    rel = [set(x["relevant_chunk_ids"]) for x in eval_set]
    prim = [{x["primary_chunk_id"]} for x in eval_set]
    ids = [[h.chunk_id for h in r] for r in results]
    return {"recall@1": recall_at_k(ids, rel, 1), "recall@5": recall_at_k(ids, rel, 5),
            "recall@10": recall_at_k(ids, rel, 10), "mrr": round(mrr(ids, rel), 4),
            "strict_recall@5": recall_at_k(ids, prim, 5), "strict_recall@10": recall_at_k(ids, prim, 10),
            "ranks": [first_relevant_rank(i, r) for i, r in zip(ids, rel)]}


def main() -> None:
    setup_console()
    cfg = load_config()
    out_dir = resolve("reports/lab-4")
    out_dir.mkdir(parents=True, exist_ok=True)
    retr = HybridRetriever(cfg)
    eval_set = list(read_jsonl(resolve("tests/eval-set.jsonl")))
    queries = [x["query"] for x in eval_set]
    cand = cfg["retrieval"]["candidates"]
    dense = retr.dense.search_batch(queries, cand)
    sparse = retr.sparse.search_batch(queries, cand)

    table = {"dense": metrics([d[:10] for d in dense], eval_set),
             "bm25": metrics([s[:10] for s in sparse], eval_set)}
    for k in (1, 10, 30, 60, 100):
        fused = [rrf_fuse({"dense": d, "bm25": s}, k=k, top_k=10) for d, s in zip(dense, sparse)]
        table[f"rrf_k{k}"] = metrics(fused, eval_set)

    print(f"{'Метод':12s} R@1   R@5   R@10  MRR    sR@5  sR@10")
    for name, m in table.items():
        print(f"{name:12s} {m['recall@1']:.2f}  {m['recall@5']:.2f}  {m['recall@10']:.2f}  {m['mrr']:.3f}  "
              f"{m['strict_recall@5']:.2f}  {m['strict_recall@10']:.2f}")
    print("\nРанг першого релевантного (dense / bm25 / rrf_k60):")
    for x, a, b, c in zip(eval_set, table["dense"]["ranks"], table["bm25"]["ranks"], table["rrf_k60"]["ranks"]):
        flag = "  <--" if len({a, b, c}) > 1 else ""
        print(f"  {x['id']}  {str(a):>4} {str(b):>4} {str(c):>4}  {x['query']}{flag}")
    (out_dir / "retrieval-comparison.json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = []
    for q in EXAMPLES:
        d, s = retr.dense.search(q, 5), retr.sparse.search(q, 5)
        h = retr.search(q, 5)
        lines.append(f"### {q}\n\n| # | Щільний (score) | BM25 (score) | Гібрид RRF (score) |\n|---|---|---|---|")
        for i in range(5):
            cell = lambda hits, fmt: (f"{hits[i].meta['title']} `{hits[i].chunk_id}` ({fmt.format(hits[i].score)})"
                                      if i < len(hits) else "—")
            lines.append(f"| {i + 1} | {cell(d, '{:.3f}')} | {cell(s, '{:.2f}')} | {cell(h, '{:.4f}')} |")
        lines.append("")
    (out_dir / "retrieval-examples.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
