"""Завантаження сирих даних: знімок Simple English Wikipedia (HF) та SQL-дампи категорій.

Файли зберігаються у data/raw/ (не потрапляють до Git). Повторний запуск не
завантажує файли, що вже існують. Для кожного файлу фіксуються URL, розмір і
SHA-256 у data/processed/provenance.json — це документує походження корпусу.

Запуск:  python -m src.ingest.download
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import requests

from src.common.config import load_config, resolve
from src.common.io import setup_console

USER_AGENT = "RAG-coursework-lab/0.1 (educational project; python-requests)"
DUMP_TABLES = ("page", "categorylinks", "linktarget")


def raw_files(cfg: dict) -> dict[str, tuple[str, Path]]:
    """Повертає {логічна_назва: (url, локальний_шлях)}."""
    d = cfg["data"]
    raw_dir = resolve(d["raw_dir"])
    files = {"articles": (d["hf_file_url"], raw_dir / f"simplewiki-{d['hf_config'].split('.')[0]}.parquet")}
    for table in DUMP_TABLES:
        name = f"simplewiki-{d['dump_date']}-{table}.sql.gz"
        files[table] = (f"{d['dump_base_url']}/{d['dump_date']}/{name}", raw_dir / name)
    return files


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as fh:
            for block in r.iter_content(1 << 20):
                fh.write(block)
                done += len(block)
                if total:
                    print(f"\r  {dest.name}: {done / total:6.1%}", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    setup_console()
    cfg = load_config()
    provenance = {"retrieved_at": dt.date.today().isoformat(), "files": {}}
    for key, (url, path) in raw_files(cfg).items():
        if path.exists():
            print(f"[skip] {path.name} вже існує")
        else:
            print(f"[get ] {url}")
            download(url, path)
        provenance["files"][key] = {"url": url, "file": path.name,
                                    "bytes": path.stat().st_size, "sha256": sha256(path)}
    out = resolve(cfg["data"]["processed_dir"]) / "provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Походження даних записано у {out}")


if __name__ == "__main__":
    main()
