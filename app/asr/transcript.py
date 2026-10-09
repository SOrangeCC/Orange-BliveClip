"""Persistence for the ASR stage (M3A).

Everything lives under the same per-live processed dir M1/M2 already use
(``<root>/processed/<live_id>/``) so a live's artifacts stay together:

* ``asr_ranges.json``   -- the ASR ranges artifact (the candidate->range output,
                            persisted as an intermediate artifact).
* ``asr_raw/<id>.json`` -- one file per range holding the backend's *native* raw
                            output, verbatim. Kept SEPARATE from the normalized
                            transcripts so raw model output is never lost or
                            mutated by downstream consumers.
* ``transcripts.jsonl`` -- the normalized transcript: one line per segment with
                            at least ``start``/``end``/``text`` (absolute
                            seconds). This is the canonical artifact that later
                            milestones reuse (LLM analysis, precise clip
                            boundaries, SRT/ASS/WebVTT subtitles).
* ``asr_status.json``   -- per-range state (pending/done/error) that powers
                            resume: completed ranges are skipped, failed ones
                            retried, and a valid raw output is reused.

Writes go through :mod:`app.storage.fsutil` (atomic replace) and JSONL appends
flush + fsync, so an interruption never leaves a half-written artifact that a
later run would misinterpret.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Set

from ..storage import fsutil
from ..storage.normalized_store import processed_dir
from .ranges import ASRRange

logger = logging.getLogger(__name__)

RANGES_FILE = "asr_ranges.json"
RAW_DIR = "asr_raw"
TRANSCRIPTS_FILE = "transcripts.jsonl"
STATUS_FILE = "asr_status.json"


# --- paths ------------------------------------------------------------------
def ranges_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / RANGES_FILE


def raw_dir(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / RAW_DIR


def raw_path(root: Path, live_id: str, range_id: str) -> Path:
    return raw_dir(root, live_id) / f"{range_id}.json"


def transcripts_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / TRANSCRIPTS_FILE


def status_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / STATUS_FILE


# --- ranges artifact --------------------------------------------------------
def write_ranges(
    root: Path,
    live_id: str,
    ranges: List[ASRRange],
    meta: Dict[str, Any],
) -> Path:
    """Persist the ASR ranges artifact (an intermediate, reproducible output)."""
    payload = {
        "live_id": live_id,
        "range_count": len(ranges),
        "parameters": meta.get("parameters", {}),
        "ranges": [r.to_dict() for r in ranges],
    }
    p = ranges_path(root, live_id)
    fsutil.write_json(p, payload)
    return p


def read_ranges(root: Path, live_id: str) -> List[ASRRange]:
    p = ranges_path(root, live_id)
    if not p.exists():
        return []
    obj = fsutil.read_json_dict(p)
    return [
        ASRRange(id=r["id"], start=float(r["start"]), end=float(r["end"]))
        for r in obj.get("ranges", [])
    ]


# --- raw ASR output ---------------------------------------------------------
def write_raw(root: Path, live_id: str, range_id: str, raw: dict) -> Path:
    """Persist a range's native backend output verbatim (atomic)."""
    p = raw_path(root, live_id, range_id)
    fsutil.write_json(p, raw)
    return p


def read_raw(root: Path, live_id: str, range_id: str) -> dict:
    p = raw_path(root, live_id, range_id)
    return fsutil.read_json_dict(p)


# --- normalized transcripts (append-only JSONL) ----------------------------
class _JsonlHandle:
    """Tiny append + fsync wrapper for a JSONL file (mirrors M1's store)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a", encoding="utf-8")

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


def append_transcript(root: Path, live_id: str, segment: Dict[str, Any]) -> None:
    """Append one normalized segment to the transcript JSONL (durable)."""
    p = transcripts_path(root, live_id)
    with _JsonlHandle(p) as f:
        f.append(segment)
        f.flush()


def transcript_range_ids(root: Path, live_id: str) -> Set[str]:
    """Return the set of range_ids already present in the transcript file.

    Used as a safety check on resume so a range that was transcribed but not
    yet marked done (crash in between) is not appended a second time.
    """
    p = transcripts_path(root, live_id)
    ids: Set[str] = set()
    if not p.exists():
        return ids
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = rec.get("range_id")
            if rid:
                ids.add(rid)
    return ids


def read_transcripts(root: Path, live_id: str) -> List[Dict[str, Any]]:
    p = transcripts_path(root, live_id)
    out: List[Dict[str, Any]] = []
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


# --- per-range status (resume state) --------------------------------------
def read_status(root: Path, live_id: str) -> Dict[str, Dict[str, Any]]:
    p = status_path(root, live_id)
    if not p.exists():
        return {}
    try:
        return fsutil.read_json_dict(p).get("ranges", {})
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def write_status(root: Path, live_id: str, status: Dict[str, Dict[str, Any]]) -> Path:
    """Persist per-range state atomically (called after every range)."""
    p = status_path(root, live_id)
    fsutil.write_json(p, {"live_id": live_id, "ranges": status})
    return p
