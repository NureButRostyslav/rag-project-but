"""Поведінкові тести CheckList (MFT / INV / DIR) end-to-end системи. Потребують Ollama."""
import pytest

from src.evaluation.behavioral import CASES, run_case


@pytest.mark.llm
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_behavior(rag_pipeline, case):
    result = run_case(rag_pipeline, case)
    assert result["passed"], "; ".join(result["problems"])
