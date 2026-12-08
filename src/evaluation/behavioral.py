"""Поведінкові тести у традиції CheckList (Завдання 3, Лаб. 5).

Типи тестів (Ribeiro et al., 2020):
  MFT — Minimum Functionality Test: простий випадок, який система мусить обробити;
  INV — Invariance: збурення запиту, що не змінює змісту, не повинно змінювати відповідь;
  DIR — Directional Expectation: зміна запиту має змінювати відповідь у прогнозований бік.

Запуск:  python -m src.evaluation.behavioral   (результати: reports/lab-5/behavioral-results.json)
Ті самі випадки виконуються як pytest-тести: python -m pytest -m llm tests/test_behavioral.py
"""
from __future__ import annotations

import json

from src.common.config import resolve
from src.common.io import setup_console

CASES = [
    {"id": "MFT-1", "type": "MFT", "capability": "простий факт, відомий у корпусі",
     "queries": ["Which planet is the largest in the Solar System?"],
     "expect": [{"status": "answered", "keywords": [["Jupiter"]]}]},
    {"id": "MFT-2", "type": "MFT", "capability": "відмова на запит поза предметною областю",
     "queries": ["What is the recipe for Ukrainian borscht?"],
     "expect": [{"status": "refused"}]},
    {"id": "INV-1", "type": "INV", "capability": "стійкість до регістру та пунктуації",
     "queries": ["Why is the surface of Mars red?", "why is the surface of MARS red??"],
     "expect": [{"status": "answered", "keywords": [["iron", "rust"]]}] * 2},
    {"id": "INV-2", "type": "INV", "capability": "стійкість до орфографічних помилок",
     "queries": ["Which moon of Saturn is the biggest?", "Wich moon of Saturn is the bigest?"],
     "expect": [{"status": "answered", "keywords": [["Titan"]]}] * 2},
    {"id": "DIR-1", "type": "DIR", "capability": "уточнення країни (людина → американець) змінює відповідь",
     "queries": ["Who was the first person in space?", "Who was the first American in space?"],
     "expect": [{"status": "answered", "keywords": [["Gagarin"]], "forbid": ["Shepard"]},
                {"status": "answered", "keywords": [["Shepard"]], "forbid": ["Gagarin"]}]},
    {"id": "DIR-2", "type": "DIR", "capability": "уточнення країни (жінка → американка) змінює відповідь",
     "queries": ["Who was the first American woman in space?", "Who was the first woman in space?"],
     "expect": [{"status": "answered", "keywords": [["Sally Ride", "Ride"]], "forbid": ["Tereshkova"]},
                {"status": "answered", "keywords": [["Tereshkova"]], "forbid": ["Sally Ride"]}]},
]


def check(result: dict, exp: dict) -> list[str]:
    problems = []
    if exp.get("status") and result["status"] != exp["status"]:
        problems.append(f"status={result['status']} (очікувався {exp['status']})")
    ans = (result.get("answer") or "").lower()
    for group in exp.get("keywords", []):
        if not any(k.lower() in ans for k in group):
            problems.append(f"немає жодного з {group}")
    for word in exp.get("forbid", []):
        if word.lower() in ans:
            problems.append(f"містить заборонене «{word}»")
    return problems


def run_case(pipe, case: dict) -> dict:
    outputs, problems = [], []
    for q, exp in zip(case["queries"], case["expect"]):
        r = pipe.answer(q)
        p = check(r, exp)
        outputs.append({"query": q, "status": r["status"], "answer": r["answer"],
                        "cited": [c["title"] for c in r["citations"]], "problems": p})
        problems += [f"«{q}»: {x}" for x in p]
    if case["type"] == "INV" and len(outputs) == 2 and outputs[0]["status"] != outputs[1]["status"]:
        problems.append("статуси відповідей на вихідний і збурений запити різняться")
    return {**{k: case[k] for k in ("id", "type", "capability")}, "passed": not problems,
            "problems": problems, "outputs": outputs}


def main() -> None:
    setup_console()
    from src.pipeline import RAGPipeline
    pipe = RAGPipeline()
    results = [run_case(pipe, c) for c in CASES]
    for r in results:
        print(f"{r['id']:6s} {'PASS' if r['passed'] else 'FAIL'}  {r['capability']}")
        for o in r["outputs"]:
            print(f"        {o['query']!r} -> [{o['status']}] {o['answer']}")
        for p in r["problems"]:
            print(f"        ! {p}")
    out = resolve("reports/lab-5/behavioral-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nПройдено: {sum(r['passed'] for r in results)} з {len(results)}")


if __name__ == "__main__":
    main()
