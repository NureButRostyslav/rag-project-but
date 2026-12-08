"""Виклик локальної моделі генерації через Ollama (бібліотека ollama для Python)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import ollama

from src.common.config import load_config


class LLMUnavailable(RuntimeError):
    """Сервер Ollama недоступний або модель не завантажена."""


class LLMTimeout(RuntimeError):
    """Генерація не завершилася за відведений час (виявлено під час тестування, Лаб. 5)."""


@dataclass
class LLMResponse:
    content: str
    seconds: float
    prompt_tokens: int
    output_tokens: int


class OllamaGenerator:
    def __init__(self, cfg: dict | None = None):
        g = (cfg or load_config())["generation"]
        self.model = g["model"]
        self.options = {"temperature": g["temperature"], "num_ctx": g["num_ctx"], "seed": g.get("seed", 42),
                        # обмеження довжини виходу: без нього модель може «зациклитися» (проба P3, Лаб. 5)
                        "num_predict": g.get("max_tokens", 400)}
        self.client = ollama.Client(host=g["host"], timeout=g.get("timeout", 180))

    def chat(self, messages: list[dict], schema: dict | None = None) -> LLMResponse:
        t0 = time.time()
        try:
            r = self.client.chat(model=self.model, messages=messages, format=schema, options=self.options)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"генерація перевищила {self.client._client.timeout.read} с") from exc
        except (ConnectionError, ollama.ResponseError, OSError, httpx.ConnectError) as exc:
            raise LLMUnavailable(f"Ollama ({self.model}) недоступна: {exc}") from exc
        return LLMResponse(content=r.message.content, seconds=time.time() - t0,
                           prompt_tokens=r.prompt_eval_count or 0, output_tokens=r.eval_count or 0)
