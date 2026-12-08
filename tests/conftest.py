"""Спільні фікстури тестів. Тести з маркером `llm` потребують запущеного Ollama і
пропускаються, якщо сервер недоступний. Швидкий прогін без LLM:  python -m pytest -m "not llm"."""
import pytest
import requests

from src.common.config import load_config


def _ollama_ready() -> bool:
    cfg = load_config()["generation"]
    try:
        tags = requests.get(f"{cfg['host']}/api/tags", timeout=3).json()
        return any(m["name"].startswith(cfg["model"]) for m in tags.get("models", []))
    except (requests.RequestException, ValueError):
        return False


@pytest.fixture(scope="session")
def rag_pipeline():
    if not _ollama_ready():
        pytest.skip("Ollama або модель генерації недоступні")
    from src.pipeline import RAGPipeline
    return RAGPipeline()
