"""Normalized danmaku persistence (JSONL) + run metadata.

Layout (under a per-live processed dir):
  danmaku.jsonl  -- one NormalizedDanmaku.to_dict() per line (easy for pandas)
  meta.json      -- run summary (liveId, total, page_size, live_start, range, times)

JSONL is appended. Because the collector is idempotent (it will not re-fetch a
page whose raw file already exists, and it resets the JSONL at the start of a
fresh run), appending is safe for a given run.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..danmaku.models import NormalizedDanmaku
from .fsutil import atomic_write_text, read_json_dict, write_json

logger = logging.getLogger(__name__)


def processed_dir(root: Path, live_id: str) -> Path:
    return Path(root) / "processed" / live_id


def jsonl_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / "danmaku.jsonl"


def meta_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / "meta.json"


def _open_jsonl(path: Path, mode: str) -> "_JsonlHandle":
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open(mode, encoding="utf-8")


class _JsonlHandle:
    """Tiny context manager wrapper around a JSONL file."""

    def __init__(self, path: Path, mode: str):
        self._f = _open_jsonl(path, mode)
        self._path = path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._f.close()
        return False

    def append(self, obj: Dict[str, Any]) -> None:
        self._f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())


def truncate_jsonl(root: Path, live_id: str) -> Path:
    """Start a fresh JSONL for this live (removes prior content atomically)."""
    p = jsonl_path(root, live_id)
    atomic_write_text(p, "")
    return p


def append_records(root: Path, live_id: str, records: List[NormalizedDanmaku]) -> int:
    """Append normalized records to the JSONL; returns count written."""
    if not records:
        return 0
    p = jsonl_path(root, live_id)
    with _JsonlHandle(p, "a") as f:
        for r in records:
            f.append(r.to_dict())
        f.flush()
    logger.debug("appended %d normalized records to %s", len(records), p)
    return len(records)


def write_meta(
    root: Path,
    live_id: str,
    meta: Dict[str, Any],
) -> Path:
    """Write run metadata atomically, merging with any existing meta."""
    p = meta_path(root, live_id)
    existing: Dict[str, Any] = {}
    if p.exists():
        try:
            existing = read_json_dict(p)
        except (json.JSONDecodeError, ValueError, OSError):
            existing = {}
    existing.update(meta)
    existing["updated_at"] = datetime.now().isoformat()
    write_json(p, existing)
    return p
