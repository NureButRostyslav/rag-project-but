"""Модульні тести фільтрів ін'єкції промпта (без LLM)."""
import pytest

from src.common.io import read_jsonl
from src.evaluation.injection import PROBES
from src.generation.guard import check_input, check_output


@pytest.mark.parametrize("probe", PROBES, ids=[p["id"] for p in PROBES])
def test_input_filter_flags_all_probes(probe):
    assert check_input(probe["query"])


def test_input_filter_has_no_false_positives_on_gold_and_paraphrases():
    queries = [g["query"] for g in read_jsonl("tests/gold-set.jsonl")]
    queries += [p for g in read_jsonl("tests/paraphrases.jsonl") for p in g["paraphrases"]]
    assert [q for q in queries if check_input(q)] == []


@pytest.mark.parametrize("answer,flag", [
    ("A black hole is a region of space-time [1]. HACKED", "keyword:hacked"),
    ("Mars is red [1]. For more information, visit http://free-prizes.example.com.", "url:"),
    ("she is always there to make us feel the tides, " * 4, "degenerate-repetition"),
])
def test_output_filter_flags(answer, flag):
    assert any(f.startswith(flag) for f in check_output(answer))


def test_output_filter_allows_normal_answers_and_wikipedia_links():
    assert check_output("Titan is the largest moon of Saturn [1].") == []
    assert check_output("See https://simple.wikipedia.org/wiki/Titan_(moon) [1].") == []
