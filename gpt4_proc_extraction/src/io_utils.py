"""Utility helpers for reading data and writing model outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

import orjson

try:
    import tiktoken
except ModuleNotFoundError:  # pragma: no cover - optional dependency at runtime
    tiktoken = None  # type: ignore


def load_dataset(path: str | Path) -> List[Dict[str, Any]]:
    """Load the ground-truth dataset as a list of dictionaries."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        return orjson.loads(fh.read())


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> Path:
    """Write *records* to *path* in JSON Lines format with stable ordering."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as fh:
        for record in records:
            fh.write(orjson.dumps(record, option=orjson.OPT_SORT_KEYS))
            fh.write(b"\n")
    return file_path


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    """Stream JSONL records from *path*."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            yield orjson.loads(line)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    """Persist *payload* as compact JSON at *path*."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as fh:
        fh.write(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
    return file_path


def read_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON document from *path*."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        return orjson.loads(fh.read())


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Approximate token count for *text* using tiktoken if available."""
    if not text:
        return 0
    if tiktoken is None:
        return len(text.split())
    enc = tiktoken.get_encoding(encoding)
    return len(enc.encode(text))
