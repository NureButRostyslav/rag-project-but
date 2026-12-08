"""Графіки для звіту Лаб. 5: підсумкові метрики проти цільових значень та статуси за типами запитів.

Запуск:  python -m src.evaluation.plots
"""
from __future__ import annotations

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.common.config import resolve  # noqa: E402
from src.common.io import read_jsonl, setup_console  # noqa: E402


def main() -> None:
    setup_console()
    out = resolve("reports/lab-5")
    summary = json.loads((out / "eval-summary.json").read_text(encoding="utf-8"))
    rows = list(read_jsonl(out / "eval-results.jsonl"))
    mr = json.loads((out / "metamorphic-results.json").read_text(encoding="utf-8"))["summary"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    metrics = [
        ("Recall@5\n(ретривер)", summary["retrieval"]["recall@5"], 0.80),
        ("Валідні\nцитати", summary["generation"]["valid_citation_rate_all"], 0.90),
        ("Коректні\nвідмови", summary["generation"]["correct_refusal_rate_negative"], 0.80),
        ("Точність відповіді\n(ключові слова)", summary["generation"]["answer_keyword_accuracy_answerable"], None),
        ("Цитата з\nрозмітки", summary["generation"]["answers_with_gold_citation"], None),
        ("MR1: узгодж.\nRecall@5", mr["mr1_hit_agreement"], 0.80),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    xs = range(len(metrics))
    bars = ax.bar(xs, [m[1] for m in metrics], color="#4C72B0", width=0.6)
    for x, (_, v, t) in zip(xs, metrics):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center")
        if t is not None:
            ax.hlines(t, x - 0.35, x + 0.35, colors="#C44E52", linestyles="--")
    ax.plot([], [], "--", color="#C44E52", label="цільове значення (Лаб. 1 / поріг тесту)")
    ax.set_xticks(list(xs), [m[0] for m in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Частка")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "metrics-vs-targets.png", dpi=200)
    plt.close(fig)

    types = ["simple", "complex", "negative"]
    labels = {"simple": "прості (28)", "complex": "складні (6)", "negative": "негативні (5)"}
    statuses = ["answered", "refused", "uncertain", "blocked"]
    colors = {"answered": "#55A868", "refused": "#8172B2", "uncertain": "#CCB974", "blocked": "#C44E52"}
    counts = {t: Counter(r["status"] for r in rows if r["type"] == t) for t in types}
    fig, ax = plt.subplots(figsize=(7, 3))
    left = [0] * len(types)
    for s in statuses:
        vals = [counts[t].get(s, 0) for t in types]
        if not any(vals):
            continue
        ax.barh([labels[t] for t in types], vals, left=left, color=colors[s], label=s)
        for i, v in enumerate(vals):
            if v:
                ax.text(left[i] + v / 2, i, str(v), va="center", ha="center", color="white", fontweight="bold")
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlabel("Кількість запитів")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    fig.savefig(out / "status-by-type.png", dpi=200)
    plt.close(fig)
    print("Графіки збережено у", out)


if __name__ == "__main__":
    main()
