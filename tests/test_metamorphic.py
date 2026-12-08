"""Метаморфні тести: інваріантність до перефразування запиту. Потребують Ollama.

Пороги (визначено до запуску, src/evaluation/metamorphic.py):
  MR1 — узгодженість влучання в top-5 ≥ 0.80;
  MR2 — середній Жаккар процитованих статей ≥ 0.50;
  MR3 — середній Жаккар top-5 знайдених чанків ≥ 0.40.
"""
import pytest

from src.common.io import read_jsonl
from src.evaluation.metamorphic import THRESHOLDS, run


@pytest.fixture(scope="module")
def mr_summary(rag_pipeline):
    groups = list(read_jsonl("tests/paraphrases.jsonl"))
    gold = {g["id"]: g for g in read_jsonl("tests/gold-set.jsonl")}
    return run(rag_pipeline, groups, gold)["summary"]


@pytest.mark.llm
@pytest.mark.parametrize("metric", list(THRESHOLDS))
def test_metamorphic_relation(mr_summary, metric):
    assert mr_summary[metric] >= THRESHOLDS[metric], f"{metric} = {mr_summary[metric]}"
