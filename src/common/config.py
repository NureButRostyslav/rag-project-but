"""Завантаження конфігурації проєкту та розв'язання шляхів відносно кореня."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


@lru_cache(maxsize=None)
def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(rel_path: str | Path) -> Path:
    """Повертає абсолютний шлях для шляху, заданого відносно кореня репозиторію."""
    p = Path(rel_path)
    return p if p.is_absolute() else ROOT / p
