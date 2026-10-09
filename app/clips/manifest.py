"""M5 clip manifest: path helpers and read/write.

Manifest schema (documented in docs/M5.md):
  {
    "live_id": str,
    "clip_count": int,
    "meta": { source_video, source_duration, duration_source, pre_roll, post_roll,
              min_duration, max_clips, mode, highlights_path, ... },
    "clips": [ { candidate_id, rank, score, requested_start, requested_end,
                 clip_start, clip_end, duration, actual_duration, status, mode,
                 output, error,
                 ...M4 passthrough fields... }, ... ]
  }
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..storage import fsutil

FILENAME = "clips.json"


def clips_manifest_path(root: Path, live_id: str) -> Path:
    """Path to the M5 clip manifest file."""
    return Path(root) / "processed" / live_id / FILENAME


def write_manifest(path: Path, payload: Dict[str, Any]) -> None:
    fsutil.write_json(path, payload)


def read_manifest(path: Path) -> Dict[str, Any]:
    return fsutil.read_json_dict(path)
