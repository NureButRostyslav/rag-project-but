"""Мінімальний потоковий парсер SQL-дампів MediaWiki (*.sql.gz).

Дампи містять інструкції ``INSERT INTO `table` VALUES (...),(...);``.
Парсер читає файл потоково й повертає кортежі значень без завантаження
всього дампу в пам'ять. Рядкові значення повертаються як ``bytes``,
оскільки в дампах MediaWiki вони мають двійкове кодування (varbinary).
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Iterator

# Один кортеж значень: числа, NULL або рядки в одинарних лапках з екрануванням.
_VALUE = rb"(?:'(?:[^'\\]|\\.)*'|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?|NULL)"
_TUPLE_RE = re.compile(rb"\((" + _VALUE + rb"(?:," + _VALUE + rb")*)\)")
_FIELD_RE = re.compile(_VALUE)

_ESCAPES = {
    b"\\'": b"'", b'\\"': b'"', b"\\\\": b"\\", b"\\n": b"\n",
    b"\\r": b"\r", b"\\t": b"\t", b"\\0": b"\x00", b"\\Z": b"\x1a",
}
_ESC_RE = re.compile(rb"\\.")


def _decode_field(raw: bytes):
    if raw == b"NULL":
        return None
    if raw.startswith(b"'"):
        body = raw[1:-1]
        return _ESC_RE.sub(lambda m: _ESCAPES.get(m.group(0), m.group(0)[1:]), body)
    if b"." in raw or b"e" in raw:
        return float(raw)
    return int(raw)


def iter_rows(path: str | Path, table: str) -> Iterator[tuple]:
    """Потоково повертає рядки таблиці ``table`` з дампу ``path``."""
    prefix = f"INSERT INTO `{table}` VALUES".encode()
    in_insert = False
    with gzip.open(path, "rb") as fh:
        for line in fh:
            if line.startswith(prefix):
                in_insert = True
                line = line[len(prefix):]
            elif not in_insert:
                continue
            for m in _TUPLE_RE.finditer(line):
                yield tuple(_decode_field(f) for f in _FIELD_RE.findall(m.group(1)))
            if line.rstrip().endswith(b";"):
                in_insert = False
