"""Відбір статей предметної області за деревом категорій Simple English Wikipedia.

Граф категорій будується з SQL-дампів (page, linktarget, categorylinks).
Обхід у ширину від кореневих категорій з обмеженням глибини та виключенням
нерелевантних піддерев визначає множину статей корпусу.
"""
from __future__ import annotations

import collections
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from src.ingest.sqldump import iter_rows

NS_ARTICLE, NS_CATEGORY = 0, 14


@dataclass
class CategoryGraph:
    pages: dict[int, tuple[int, str]]                  # page_id -> (namespace, title)
    members: dict[str, list[tuple[int, str]]]          # категорія -> [(page_id, тип)]
    page_categories: dict[int, list[str]] = field(default_factory=dict)  # page_id -> категорії


def build_graph(page_dump: Path, linktarget_dump: Path, categorylinks_dump: Path) -> CategoryGraph:
    pages = {}
    for r in iter_rows(page_dump, "page"):
        page_id, ns, title, is_redirect = r[0], r[1], r[2], r[3]
        if ns in (NS_ARTICLE, NS_CATEGORY) and not is_redirect:
            pages[page_id] = (ns, title.decode("utf-8", "replace"))
    targets = {r[0]: r[2].decode("utf-8", "replace")
               for r in iter_rows(linktarget_dump, "linktarget") if r[1] == NS_CATEGORY}
    members: dict[str, list] = collections.defaultdict(list)
    page_categories: dict[int, list] = collections.defaultdict(list)
    for r in iter_rows(categorylinks_dump, "categorylinks"):
        cl_from, cl_type, target = r[0], r[4].decode(), r[6]
        cat = targets.get(target)
        if cat is None or cl_from not in pages:
            continue
        members[cat].append((cl_from, cl_type))
        page_categories[cl_from].append(cat)
    return CategoryGraph(pages, dict(members), dict(page_categories))


def load_or_build_graph(raw_dir: Path, dump_date: str) -> CategoryGraph:
    """Розбір дампів займає ~2 хв, тому граф кешується у data/raw/."""
    cache = raw_dir / f"category_graph_{dump_date}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    dump = lambda t: raw_dir / f"simplewiki-{dump_date}-{t}.sql.gz"  # noqa: E731
    graph = build_graph(dump("page"), dump("linktarget"), dump("categorylinks"))
    with open(cache, "wb") as fh:
        pickle.dump(graph, fh)
    return graph


def select_articles(graph: CategoryGraph, roots: list[dict], exclude: set[str]) -> tuple[dict[int, dict], dict[str, int]]:
    """BFS по дереву категорій. Повертає ({page_id: {title, category, depth}}, {категорія: глибина}).

    ``category`` — категорія, через яку статтю знайдено вперше (найменша глибина).
    """
    seen: dict[str, int] = {}
    articles: dict[int, dict] = {}
    queue = collections.deque((r["name"], 0, r["depth"]) for r in roots)
    while queue:
        cat, depth, max_depth = queue.popleft()
        if cat in seen or cat in exclude:
            continue
        seen[cat] = depth
        for page_id, kind in graph.members.get(cat, []):
            ns, title = graph.pages[page_id]
            if kind == "page" and ns == NS_ARTICLE:
                articles.setdefault(page_id, {"title": title, "category": cat, "depth": depth})
            elif kind == "subcat" and ns == NS_CATEGORY and depth < max_depth:
                queue.append((title, depth + 1, max_depth))
    return articles, seen
