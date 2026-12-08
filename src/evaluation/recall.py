"""Вимірювання Recall@k щільного пошуку та підбір параметрів індексу (Лабораторна 3).

Запуск:
    python -m src.evaluation.recall                 # основна конфігурація + експерименти
    python -m src.evaluation.recall --no-ablation   # без перекодування корпусу без назв

Експерименти:
  1. Тип індексу та параметри пошуку: Flat (точний), HNSW (M = 16/32, efSearch),
     IVF (nlist = 64, nprobe). Для кожного — Recall@1/3/5/10, MRR на оцінювальному
     наборі, «ANN-recall@10» відносно точного пошуку на 500 випадкових запитах-чанках
     та середній час пошуку.
  2. Абляція: кодування чанків без префікса з назвою статті.
Результати: reports/lab-3/recall-results.json, recall-per-query.md, графік recall-vs-params.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.common.config import load_config, resolve
from src.common.io import read_jsonl, setup_console
from src.embeddings import index as fx
from src.embeddings.encoder import chunk_to_text, encode
from src.evaluation.metrics import first_relevant_rank, mrr, recall_at_k

KS = (1, 3, 5, 10)


def evaluate(index, qvecs, eval_set, chunk_ids, k_max=10):
    t0 = time.perf_counter()
    _, ids = index.search(qvecs, k_max)
    ms = (time.perf_counter() - t0) * 1000 / len(qvecs)
    results = [[chunk_ids[i] for i in row if i >= 0] for row in ids]
    relevants = [set(x["relevant_chunk_ids"]) for x in eval_set]
    out = {f"recall@{k}": round(recall_at_k(results, relevants, k), 4) for k in KS}
    out["mrr"] = round(mrr(results, relevants), 4)
    # Строга версія: релевантним вважається лише основний чанк профільної статті
    primaries = [{x.get("primary_chunk_id", x["relevant_chunk_ids"][0])} for x in eval_set]
    for k in (5, 10):
        out[f"strict_recall@{k}"] = round(recall_at_k(results, primaries, k), 4)
    out["ms_per_query"] = round(ms, 3)
    return out, results


def ann_recall(index, exact_ids, probe_vecs, k=10):
    _, ids = index.search(probe_vecs, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, exact_ids)]))


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default="tests/eval-set.jsonl")
    ap.add_argument("--out-dir", default="reports/lab-3")
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    e, ix = cfg["embeddings"], cfg["index"]
    index_dir = resolve(ix["dir"])
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_set = list(read_jsonl(resolve(args.eval_set)))
    metadata = list(read_jsonl(index_dir / "metadata.jsonl"))
    chunk_ids = [m["chunk_id"] for m in metadata]
    with open(index_dir / "embeddings.npy", "rb") as fh:
        vectors = np.load(fh)
    qvecs = encode([x["query"] for x in eval_set], e["model"], normalize=e["normalize"])

    rng = np.random.default_rng(0)
    probes = vectors[rng.choice(len(vectors), 500, replace=False)]
    flat = fx.build(vectors, "flat")
    _, exact_ids = flat.search(probes, 10)

    rows = []

    def record(name, kind, params, index):
        metrics, results = evaluate(index, qvecs, eval_set, chunk_ids)
        metrics["ann_recall@10"] = round(ann_recall(index, exact_ids, probes), 4)
        rows.append({"config": name, "kind": kind, "params": params, **metrics})
        return results

    exact_results = record("Flat (точний)", "flat", {}, flat)
    for m in (16, 32):
        hnsw = fx.build(vectors, "hnsw", hnsw_m=m, ef_construction=ix["hnsw_ef_construction"])
        for ef in (4, 8, 16, 32, 64, 128, 256):
            fx.set_search_params(hnsw, ef_search=ef)
            record(f"HNSW M={m}, efSearch={ef}", "hnsw", {"M": m, "efSearch": ef}, hnsw)
    ivf = fx.build(vectors, "ivf", nlist=ix["ivf_nlist"])
    for nprobe in (1, 2, 4, 8, 16, 32, 64):
        fx.set_search_params(ivf, nprobe=nprobe)
        record(f"IVF nlist={ix['ivf_nlist']}, nprobe={nprobe}", "ivf", {"nlist": ix["ivf_nlist"], "nprobe": nprobe}, ivf)

    # Основна конфігурація системи (config.yaml)
    main_index = fx.load(index_dir / f"faiss_{ix['type']}.index")
    fx.set_search_params(main_index, ef_search=ix["hnsw_ef_search"], nprobe=ix["ivf_nprobe"])
    main_metrics, main_results = evaluate(main_index, qvecs, eval_set, chunk_ids)
    main_metrics["ann_recall@10"] = round(ann_recall(main_index, exact_ids, probes), 4)

    ablation = None
    if not args.no_ablation:
        cache = index_dir / "experiments" / "embeddings_no_title.npy"
        if cache.exists():
            with open(cache, "rb") as fh:
                v2 = np.load(fh)
        else:
            print("Абляція: кодування чанків без назви статті…")
            v2 = encode([chunk_to_text(m, False) for m in metadata], e["model"],
                        batch_size=e["batch_size"], normalize=e["normalize"])
            cache.parent.mkdir(parents=True, exist_ok=True)
            with open(cache, "wb") as fh:
                np.save(fh, v2)
        ablation_metrics, _ = evaluate(fx.build(v2, "flat"), qvecs, eval_set, chunk_ids)
        ablation = {"config": "Flat, чанки без назви статті", **ablation_metrics}

    per_query = []
    for x, res in zip(eval_set, main_results):
        rank = first_relevant_rank(res, set(x["relevant_chunk_ids"]))
        per_query.append({"id": x["id"], "query": x["query"], "first_relevant_rank": rank,
                          "top1": res[0], "top1_title": metadata[chunk_ids.index(res[0])]["title"]})

    summary = {"eval_set_size": len(eval_set), "num_vectors": len(vectors), "main_config": {
        "kind": ix["type"], "M": ix["hnsw_m"], "efSearch": ix["hnsw_ef_search"], **main_metrics},
        "experiments": rows, "ablation_no_title": ablation, "per_query": per_query}
    (out_dir / "recall-results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Таблиця по запитах (Markdown)
    lines = ["| ID | Запит | Ранг першого релевантного | Top-1 |", "|---|---|---|---|"]
    for p in per_query:
        r = p["first_relevant_rank"] if p["first_relevant_rank"] else "> 10"
        lines.append(f"| {p['id']} | {p['query']} | {r} | {p['top1_title']} (`{p['top1']}`) |")
    (out_dir / "recall-per-query.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot(rows, out_dir / "recall-vs-params.png")

    print(f"Основна конфігурація ({ix['type']}, M={ix['hnsw_m']}, efSearch={ix['hnsw_ef_search']}): "
          + ", ".join(f"{k}={v}" for k, v in main_metrics.items()))
    print(f"\n{'Конфігурація':34s} R@1    R@3    R@5    R@10   MRR    sR@5   sR@10  ANN@10  мс/запит")
    for r in rows:
        print(f"{r['config']:34s} {r['recall@1']:.3f}  {r['recall@3']:.3f}  {r['recall@5']:.3f}  "
              f"{r['recall@10']:.3f}  {r['mrr']:.3f}  {r['strict_recall@5']:.3f}  {r['strict_recall@10']:.3f}  "
              f"{r['ann_recall@10']:.3f}   {r['ms_per_query']:.3f}")
    if ablation:
        print(f"\nАбляція (без назви): " + ", ".join(f"{k}={v}" for k, v in ablation.items() if k != "config"))
    print("\nПо запитах:")
    for p in per_query:
        print(f"  {p['id']} rank={p['first_relevant_rank']}  top1={p['top1_title']}  | {p['query']}")


def plot(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, style in ((16, "o--"), (32, "s-")):
        sub = [r for r in rows if r["kind"] == "hnsw" and r["params"]["M"] == m]
        axes[0].plot([r["params"]["efSearch"] for r in sub], [r["ann_recall@10"] for r in sub], style, label=f"HNSW M={m}: ANN-recall@10")
    sub = [r for r in rows if r["kind"] == "hnsw" and r["params"]["M"] == 32]
    axes[0].plot([r["params"]["efSearch"] for r in sub], [r["recall@5"] for r in sub], "^-", label="HNSW M=32: Recall@5 (eval)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("efSearch")
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=8)
    sub = [r for r in rows if r["kind"] == "ivf"]
    axes[1].plot([r["params"]["nprobe"] for r in sub], [r["ann_recall@10"] for r in sub], "o-", label="IVF: ANN-recall@10")
    axes[1].plot([r["params"]["nprobe"] for r in sub], [r["recall@5"] for r in sub], "^-", label="IVF: Recall@5 (eval)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("nprobe (nlist = 64)")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(alpha=.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
