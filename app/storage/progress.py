"""Checkpoint / resume state.

Layout: ``<root>/processed/<liveId>/progress.json``

Shape::

    {"live_id": "...",
     "total": 53969,
     "page_size": 2000,
     "last_completed_offset": 4000,   # highest page offset fully persisted to raw
     "last_written_seq": 5999,        # highest global record seq present in the JSONL
     "completed_offsets": [0, 2000, 4000],
     "done": false,
     "updated_at": "..."}

Two independent checkpoints make the run crash-safe:
  * ``last_completed_offset`` -- drives *where to resume fetching* and *raw
    dedup*. A page at this offset is already on disk, so it is never re-downloaded.
  * ``last_written_seq`` -- drives *JSONL idempotency*. The API's ``offset`` is the
    0-based global index of a page's first record, so a record's global seq is
    ``offset + position``. We only append records whose seq is greater than
    ``last_written_seq``, which makes the JSONL at-most-once even if a crash lands
    between "raw saved" and "progress checkpointed".
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .fsutil import read_json_dict, write_json

logger = logging.getLogger(__name__)


def progress_path(root: Path, live_id: str) -> Path:
    return Path(root) / "processed" / live_id / "progress.json"


def _empty_state(live_id: str) -> Dict[str, object]:
    return {
        "live_id": live_id,
        "total": None,
        "page_size": None,
        "last_completed_offset": -1,
        "last_written_seq": -1,
        "completed_offsets": [],
        "done": False,
    }


def load_progress(root: Path, live_id: str) -> Dict[str, object]:
    """Return the progress dict, or a fresh empty one if none exists."""
    p = progress_path(root, live_id)
    if p.exists():
        try:
            data = read_json_dict(p)
            base = _empty_state(live_id)
            base.update(data)
            return base
        except (ValueError, OSError):
            logger.warning("corrupt progress file at %s; ignoring", p)
    return _empty_state(live_id)


def save_progress(root: Path, live_id: str, state: Dict[str, object]) -> Path:
    state = dict(state)
    state["live_id"] = live_id
    state["updated_at"] = datetime.now().isoformat()
    return write_json(progress_path(root, live_id), state)


def mark_page_complete(
    root: Path, live_id: str, offset: int, total: int, page_size: int, last_written_seq: int
) -> Dict[str, object]:
    """Record that the page at ``offset`` is fully persisted (raw + JSONL)."""
    state = load_progress(root, live_id)
    completed: List[int] = [int(x) for x in state.get("completed_offsets", [])]  # type: ignore[misc]
    if offset not in completed:
        completed.append(offset)
        completed.sort()
    state["completed_offsets"] = completed
    state["last_completed_offset"] = max(int(state.get("last_completed_offset", -1)), offset)  # type: ignore[arg-type]
    state["last_written_seq"] = max(int(state.get("last_written_seq", -1)), last_written_seq)  # type: ignore[arg-type]
    state["total"] = total
    state["page_size"] = page_size
    state["done"] = False
    save_progress(root, live_id, state)
    logger.debug(
        "progress updated: last_completed_offset=%s last_written_seq=%s",
        offset, last_written_seq,
    )
    return state


def reset_progress(root: Path, live_id: str) -> Dict[str, object]:
    """Write a fresh, empty checkpoint for ``live_id`` (used by a fresh run)."""
    return save_progress(root, live_id, _empty_state(live_id))


def mark_done(root: Path, live_id: str) -> Dict[str, object]:
    state = load_progress(root, live_id)
    state["done"] = True
    save_progress(root, live_id, state)
    return state


def next_offset(state: Dict[str, object], page_size: int) -> int:
    """Offset of the next page to fetch, derived from progress."""
    last = int(state.get("last_completed_offset", -1))  # type: ignore[arg-type]
    if last < 0:
        return 0
    return last + page_size
