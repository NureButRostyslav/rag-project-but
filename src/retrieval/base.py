"""Спільні структури даних ретриверів."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int
    meta: dict = field(repr=False)
    components: dict = field(default_factory=dict)   # ранги/оцінки окремих ретриверів (для гібриду)

    def to_dict(self, with_text: bool = False) -> dict:
        d = {"rank": self.rank, "chunk_id": self.chunk_id, "score": round(float(self.score), 5),
             "title": self.meta["title"], "url": self.meta.get("url")}
        if self.components:
            d["components"] = self.components
        if with_text:
            d["text"] = self.meta["text"]
        return d
