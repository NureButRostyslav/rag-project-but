"""Модульні тести контракту цитування, злиття RRF та логіки повторної спроби (без LLM)."""
import json

import pytest

from src.generation.contract import extract_markers, validate
from src.generation.prompt import REFUSAL
from src.retrieval.base import Hit
from src.retrieval.hybrid import rrf_fuse


def raw(answer, citations):
    return json.dumps({"answer": answer, "citations": citations})


def test_valid_answer_passes():
    r = validate(raw("Mars is red because of iron oxide [1]. It has two moons [2].", [1, 2]), k=5)
    assert r.ok and r.citations == [1, 2] and not r.refusal


def test_out_of_range_citation_fails():
    r = validate(raw("Titan is the largest moon of Saturn [7].", [7]), k=5)
    assert not r.ok and any("do not refer" in e for e in r.errors)


def test_missing_markers_fails():
    r = validate(raw("Titan is the largest moon of Saturn.", [1]), k=5)
    assert not r.ok


def test_markers_merged_into_citations():
    r = validate(raw("Fact A [2]. Fact B [1, 3].", [2]), k=5)
    assert r.ok and r.citations == [2, 1, 3]


def test_refusal_is_valid_without_citations():
    r = validate(raw(REFUSAL, []), k=5)
    assert r.ok and r.refusal and r.citations == []


def test_invalid_json_fails():
    assert not validate("Mars is red [1].", k=5).ok
    assert not validate(raw("", []), k=5).ok


def test_extract_markers_formats():
    assert extract_markers("a [1] b [2][3] c [4, 5] d [1]") == [1, 2, 3, 4, 5]


def _hit(cid, rank):
    return Hit(cid, 1.0, rank, {"title": cid, "text": ""})


def test_rrf_formula_and_order():
    dense = [_hit("a", 1), _hit("b", 2), _hit("c", 3)]
    bm25 = [_hit("b", 1), _hit("d", 2)]
    fused = rrf_fuse({"dense": dense, "bm25": bm25}, k=60, top_k=4)
    assert [h.chunk_id for h in fused] == ["b", "a", "d", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].components == {"dense": {"rank": 2, "score": 1.0}, "bm25": {"rank": 1, "score": 1.0}}


class StubGenerator:
    """Імітує модель: спочатку порушує контракт, потім відповідає коректно."""

    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def chat(self, messages, schema=None):
        from src.generation.llm import LLMResponse
        self.calls.append(messages)
        return LLMResponse(self.outputs.pop(0), 0.0, 0, 0)


@pytest.fixture(scope="module")
def pipeline_factory():
    from src.pipeline import RAGPipeline
    base = RAGPipeline(generator=StubGenerator([]))

    def make(outputs):
        base.generator = StubGenerator(outputs)
        return base
    return make


def test_retry_then_success(pipeline_factory):
    pipe = pipeline_factory([raw("Titan is the biggest [9].", [9]), raw("Titan is the biggest moon [1].", [1])])
    r = pipe.answer("Which moon of Saturn is the biggest?")
    assert r["status"] == "answered" and len(r["attempts"]) == 2
    assert "broke the output rules" in pipe.generator.calls[1][-1]["content"]


def test_two_failures_give_uncertain(pipeline_factory):
    pipe = pipeline_factory(["not json", raw("No markers here.", [])])
    r = pipe.answer("Which moon of Saturn is the biggest?")
    assert r["status"] == "uncertain" and r["citations"] == [] and len(r["retrieved"]) == 5
