"""Метрики якості пошуку."""
from __future__ import annotations

from typing import Sequence


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> bool:
    """Чи міститься хоча б один релевантний чанк серед перших k результатів."""
    return any(cid in relevant for cid in retrieved[:k])


def recall_at_k(results: list[Sequence[str]], relevants: list[set[str]], k: int) -> float:
    """Recall@k у визначенні методичних вказівок: частка запитів, для яких
    релевантний чанк знаходиться серед перших k результатів."""
    if not results:
        return 0.0
    return sum(hit_at_k(r, rel, k) for r, rel in zip(results, relevants)) / len(results)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def mrr(results: list[Sequence[str]], relevants: list[set[str]]) -> float:
    return sum(reciprocal_rank(r, rel) for r, rel in zip(results, relevants)) / max(len(results), 1)


def first_relevant_rank(retrieved: Sequence[str], relevant: set[str]) -> int | None:
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return i
    return None
