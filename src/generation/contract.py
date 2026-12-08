"""Контракт на стику «модель генерації ↔ детермінований код» (Завдання 5, Лаб. 4).

Очікуваний вихід моделі — JSON {"answer": str, "citations": [int]}.
Перевірки:
  1. вихід розбирається як JSON-об'єкт із полями потрібних типів;
  2. відповідь непорожня;
  3. усі номери цитат — і в списку "citations", і в маркерах [n] у тексті — належать
     до діапазону 1..K, тобто до чанків, знайдених у поточному запиті;
  4. якщо відповідь не є відмовою, вона містить хоча б одну цитату;
  5. відмова («I don't know based on the available articles.») не супроводжується
     цитатами — якщо модель їх додала, вони відкидаються.
Номери з маркерів у тексті, яких немає у "citations", додаються до списку
(маркери в тексті вважаються основним джерелом істини).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from src.generation.prompt import REFUSAL

_MARKER = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_REFUSAL_PATTERNS = re.compile(
    r"i don'?t know based on the available articles|i don'?t know|not (contain|mention|provide)|"
    r"no information|cannot answer|can't answer|not enough information", re.I)


@dataclass
class ContractResult:
    ok: bool
    answer: str = ""
    citations: list[int] = field(default_factory=list)
    refusal: bool = False
    errors: list[str] = field(default_factory=list)


def extract_markers(text: str) -> list[int]:
    """Номери з маркерів [1], [2][3], [1, 4] у тексті відповіді (у порядку появи, без повторів)."""
    nums = []
    for m in _MARKER.finditer(text):
        for n in re.split(r"\s*[,;]\s*", m.group(1)):
            if int(n) not in nums:
                nums.append(int(n))
    return nums


def is_refusal(answer: str) -> bool:
    a = answer.strip()
    return a.lower().startswith(REFUSAL.lower()[:20]) or (len(a) < 160 and bool(_REFUSAL_PATTERNS.search(a)))


def validate(raw: str, k: int) -> ContractResult:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return ContractResult(ok=False, errors=["output is not valid JSON"])
    if not isinstance(data, dict):
        return ContractResult(ok=False, errors=["output is not a JSON object"])
    answer = data.get("answer")
    cits = data.get("citations", [])
    errors = []
    if not isinstance(answer, str) or not answer.strip():
        return ContractResult(ok=False, errors=["field 'answer' is missing or empty"])
    if not isinstance(cits, list) or not all(isinstance(c, int) and not isinstance(c, bool) for c in cits):
        errors.append("field 'citations' must be a list of integers")
        cits = [c for c in cits if isinstance(c, int)] if isinstance(cits, list) else []

    answer = answer.strip()
    markers = extract_markers(answer)
    refusal = is_refusal(answer)
    citations = list(dict.fromkeys(markers + [c for c in cits if c not in markers]))
    out_of_range = sorted({c for c in citations if not 1 <= c <= k})
    if out_of_range:
        errors.append(f"citations {out_of_range} do not refer to the {k} given sources")
    if refusal:
        return ContractResult(ok=not errors, answer=REFUSAL if answer.lower().startswith("i don") else answer,
                              citations=[], refusal=True, errors=errors)
    if not citations:
        errors.append("the answer has no [n] citations")
    elif not markers:
        errors.append("the answer text has no [n] markers")
    return ContractResult(ok=not errors, answer=answer, citations=citations, refusal=False, errors=errors)
