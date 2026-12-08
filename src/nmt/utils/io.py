"""Crash-safe atomic JSON/JSONL/text I/O and SHA-256 integrity hashing helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def ensure_dir(path: Path | str) -> Path:
    """Create directory (and parents) if missing and return Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> Path:
    """Write text atomically using a temporary file in the same directory + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: Path | str, payload: Any, indent: int = 2) -> Path:
    """Serialize payload to JSON and atomically replace target path."""
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False, default=str) + "\n"
    return atomic_write_text(path, serialized)


def read_json(path: Path | str) -> Any:
    """Read and parse a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def append_jsonl(path: Path | str, record: dict[str, Any]) -> Path:
    """Append a single JSON object line to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return target


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read all non-empty lines from a JSONL file."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_dir(directory: Path | str, exclude_names: set[str] | None = None) -> str:
    """Compute a deterministic SHA-256 digest over all files in a directory tree."""
    root = Path(directory)
    excluded = exclude_names or set()
    hasher = hashlib.sha256()
    for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
        if file_path.name in excluded:
            continue
        rel = file_path.relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(sha256_file(file_path).encode("utf-8"))
    return hasher.hexdigest()
