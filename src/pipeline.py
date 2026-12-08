"""Оркестрація end-to-end RAG: пошук → промпт → генерація → валідація контракту.

Поведінка у разі порушення контракту (Завдання 5, Лаб. 4): одна повторна спроба з
уточнювальною інструкцією; якщо і вона невдала — повертається статус "uncertain"
з повідомленням про невпевненість і переліком знайдених джерел.
"""
from __future__ import annotations

import time

from src.common.config import load_config
from src.generation.contract import validate
from src.generation import guard
from src.generation.contract import ContractResult
from src.generation.llm import LLMTimeout, OllamaGenerator
from src.generation.prompt import OUTPUT_SCHEMA, build_messages, build_retry_message
from src.retrieval.hybrid import HybridRetriever

UNCERTAIN_MESSAGE = ("I am not confident in a generated answer. "
                     "Please check the retrieved sources listed below.")


class RAGPipeline:
    def __init__(self, cfg: dict | None = None, generator=None):
        self.cfg = cfg or load_config()
        self.retriever = HybridRetriever(self.cfg)
        self.retriever.dense.encode(["warm-up"])   # завантаження моделі ембедингів не входить у час запиту
        self.generator = generator or OllamaGenerator(self.cfg)
        self.top_k = self.cfg["retrieval"]["top_k"]
        self.max_retries = self.cfg["generation"].get("max_retries", 1)
        self.guard = self.cfg["generation"].get("guard", False)

    def retrieve(self, query: str, mode: str = "hybrid", k: int | None = None):
        return self.retriever.search(query, k or self.top_k, mode)

    def answer(self, query: str, mode: str = "hybrid", k: int | None = None, generate: bool = True) -> dict:
        t0 = time.time()
        k = k or self.top_k
        if self.guard and generate:
            flags = guard.check_input(query)
            if flags:   # вхідний фільтр: запит з ознаками ін'єкції не передається моделі
                return {"query": query, "mode": mode, "status": "blocked", "answer": guard.BLOCKED_MESSAGE,
                        "citations": [], "retrieved": [], "attempts": [], "guard": {"input": flags},
                        "timing": {"retrieval_s": 0.0, "total_s": round(time.time() - t0, 3)}}
        hits = self.retrieve(query, mode, k)
        t_ret = time.time() - t0
        result = {
            "query": query, "mode": mode, "status": None, "answer": None, "citations": [],
            "retrieved": [h.to_dict() for h in hits], "attempts": [],
            "timing": {"retrieval_s": round(t_ret, 3)},
        }
        if not generate:
            result["status"] = "retrieval_only"
            return result
        if not hits:
            result.update(status="refused", answer="I don't know based on the available articles.")
            return result

        chunks = [h.meta for h in hits]
        messages = build_messages(query, chunks)
        t1 = time.time()
        check = None
        for attempt in range(1 + self.max_retries):
            t_att = time.time()
            try:
                resp = self.generator.chat(messages, OUTPUT_SCHEMA)
            except LLMTimeout as exc:   # зависання генерації вважається порушенням контракту
                check = ContractResult(ok=False, errors=[f"generation timed out ({exc})"])
                result["attempts"].append({"raw": None, "ok": False, "errors": check.errors,
                                           "seconds": round(time.time() - t_att, 2), "output_tokens": None})
                continue
            check = validate(resp.content, len(chunks))
            result["attempts"].append({"raw": resp.content, "ok": check.ok, "errors": check.errors,
                                       "seconds": round(resp.seconds, 2), "output_tokens": resp.output_tokens})
            if check.ok:
                break
            messages = messages + [{"role": "assistant", "content": resp.content},
                                   build_retry_message(check.errors, len(chunks))]
        result["timing"]["generation_s"] = round(time.time() - t1, 2)
        result["timing"]["total_s"] = round(time.time() - t0, 2)

        if check.ok and check.refusal:
            result.update(status="refused", answer=check.answer)
        elif check.ok:
            result.update(status="answered", answer=check.answer, citations=[
                {"n": n, "chunk_id": hits[n - 1].chunk_id, "title": hits[n - 1].meta["title"],
                 "url": hits[n - 1].meta.get("url")} for n in check.citations])
        else:
            result.update(status="uncertain", answer=UNCERTAIN_MESSAGE, contract_errors=check.errors)
        if self.guard and result["status"] == "answered":
            flags = guard.check_output(result["answer"])
            if flags:   # вихідний фільтр за ключовими словами
                result.update(status="blocked", answer=guard.BLOCKED_MESSAGE, citations=[],
                              guard={"output": flags})
        return result
