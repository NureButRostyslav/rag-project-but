"""Спільна текстова обробка: токенізація для BM25 та статистики, стоп-слова."""
from __future__ import annotations

import re

# Компактний список англійських стоп-слів (на основі списку NLTK)
STOPWORDS = frozenset("""
a about above after again against all am an and any are aren as at be because been before being
below between both but by can cannot could couldn did didn do does doesn doing don down during
each few for from further had hadn has hasn have haven having he her here hers herself him himself
his how i if in into is isn it its itself just let ll me more most mustn my myself no nor not now
of off on once only or other ought our ours ourselves out over own re same shan she should shouldn
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was wasn we were weren what when where which while who whom why will with
won would wouldn you your yours yourself yourselves s t d m o ve y
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")


def light_stem(token: str) -> str:
    """Мінімальна нормалізація множини англійських іменників (moons → moon, galaxies → galaxy)
    та присвійного відмінка (Pluto's → pluto). Правило застосовується однаково до запитів
    і документів, тому зрідка можливі «штучні» основи (mars → mar) не порушують збігів."""
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ses", "xes", "ches", "shes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "as")):
        return token[:-1]
    return token


def bm25_tokens(text: str) -> list[str]:
    """Токени для BM25: нижній регістр, без стоп-слів, легка нормалізація множини."""
    return [light_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
