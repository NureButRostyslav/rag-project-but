"""Статистика корпусу для data card: частотні слова та розподіли довжин.

Запуск:  python -m src.ingest.stats --fig-dir reports/lab-2
Результати: data/processed/corpus_stats.json та PNG-графіки у --fig-dir.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.common.config import load_config, resolve  # noqa: E402
from src.common.io import read_jsonl, setup_console  # noqa: E402

# Компактний список англійських стоп-слів (на основі списку NLTK)
STOPWORDS = set("""
a about above after again against all also am an and any are aren as at be because been before
being below between both but by can cannot could couldn did didn do does doesn doing don down
during each few for from further had hadn has hasn have haven having he her here hers herself him
himself his how i if in into is isn it its itself just let ll me more most mustn my myself no nor
not now of off on once only or other ought our ours ourselves out over own re same shan she should
shouldn so some such than that the their theirs them themselves then there these they this those
through to too under until up very was wasn we were weren what when where which while who whom why
will with won would wouldn you your yours yourself yourselves s t d m o ve y one two three many
much may might must used use called known like well became become first new later made make
""".split())
_TOKEN = re.compile(r"[a-z][a-z'-]+")


def tokens(text: str) -> list[str]:
    return [t.strip("'-") for t in _TOKEN.findall(text.lower())]


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", default="reports/lab-2")
    args = ap.parse_args()
    cfg = load_config()
    proc = resolve(cfg["data"]["processed_dir"])
    docs = list(read_jsonl(proc / "docs.jsonl"))
    chunks = list(read_jsonl(proc / "chunks.jsonl"))
    stats = json.loads((proc / "stats.json").read_text(encoding="utf-8"))

    all_tokens = Counter()
    content = Counter()
    for d in docs:
        toks = tokens(d["text"])
        all_tokens.update(toks)
        content.update(t for t in toks if t not in STOPWORDS and len(t) > 2)
    top_all = all_tokens.most_common(20)
    top_content = content.most_common(20)
    cats = Counter(d["category"] for d in docs).most_common(15)
    out = {
        "vocabulary_size": len(all_tokens),
        "total_tokens_regex": sum(all_tokens.values()),
        "top20_all_words": top_all,
        "top20_content_words": top_content,
        "top15_source_categories": cats,
    }
    (proc / "corpus_stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_dir = resolve(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. Розподіл довжини документів (слова), логарифмічна шкала
    fig, ax = plt.subplots(figsize=(7, 3.6))
    import numpy as np
    lens = np.array([d["n_words"] for d in docs])
    bins = np.logspace(np.log10(max(lens.min(), 1)), np.log10(lens.max()), 40)
    ax.hist(lens, bins=bins, color="#4C72B0", edgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("Довжина документа, слів (логарифмічна шкала)")
    ax.set_ylabel("Кількість документів")
    ax.axvline(np.median(lens), color="#C44E52", ls="--", label=f"медіана = {int(np.median(lens))}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "doc-length-hist.png", dpi=200)
    plt.close(fig)

    # 2. Розподіл розміру чанків (токени моделі)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ct = np.array([c["n_tokens"] for c in chunks])
    ax.hist(ct, bins=40, color="#55A868", edgecolor="white")
    ax.set_xlabel("Розмір чанка, токенів all-MiniLM-L6-v2")
    ax.set_ylabel("Кількість чанків")
    ax.axvline(ct.mean(), color="#C44E52", ls="--", label=f"середнє = {ct.mean():.1f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "chunk-size-hist.png", dpi=200)
    plt.close(fig)

    # 3. Топ-20 змістовних слів
    fig, ax = plt.subplots(figsize=(7, 5))
    words, counts = zip(*top_content[::-1])
    ax.barh(words, counts, color="#8172B2")
    ax.set_xlabel("Частота")
    fig.tight_layout()
    fig.savefig(fig_dir / "top20-words.png", dpi=200)
    plt.close(fig)

    print(json.dumps({"docs": len(docs), "chunks": len(chunks), **{k: out[k] for k in
                      ("vocabulary_size", "total_tokens_regex", "top20_all_words", "top20_content_words",
                       "top15_source_categories")}}, ensure_ascii=False, indent=1))
    print("stats.json keys:", list(stats))


if __name__ == "__main__":
    main()
