"""Fixed time-window aggregation of danmaku events (M2).

Aggregates the *counted* events of a livestream into fixed windows and produces
``{start, end, count}`` windows. All times are **relative to livestream start**
(seconds), never wall-clock.

Counting policy
---------------
Not every raw record is a meaningful "user danmaku". The policy decides which
records contribute to a window's count:

* ``TEXT_DANMAKU`` (default): only ``payload_kind == 1`` records (``payload.rawText``)
  -- real user chat text. This is the primary signal for highlight detection.
* ``ALL_RECORDS``: count every record (emoji, announcements, system events).

How other event types are handled
---------------------------------
* ``payload_kind == 2`` (room emoji) and ``payload_kind == 9`` (announcement /
  system text) are EXCLUDED from the default text-danmaku signal. They remain in
  the raw JSONL and can be counted by choosing the ``ALL_RECORDS`` policy.
  Announcements in particular are usually not user reactions, so they do not
  indicate a highlight.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..storage import fsutil

# payload_kind values considered "real user text danmaku" (the primary signal).
TEXT_DANMAKU = frozenset({1})
# ``None`` as a policy means "count every record regardless of payload_kind".
ALL_RECORDS = None


def is_counted(payload_kind, policy) -> bool:
    """True if a record with this ``payload_kind`` is counted under ``policy``."""
    if policy is None:
        return True
    return payload_kind in policy


@dataclass
class Window:
    start: float
    end: float
    count: int

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "count": self.count}


def timeline_path(root: Path, live_id: str, window_seconds: float) -> Path:
    label = f"{window_seconds:g}"
    return Path(root) / "processed" / live_id / f"timeline_{label}s.jsonl"


def build_timeline(
    counted_rel_times: List[float],
    window_seconds: float,
    stream_end: Optional[float] = None,
) -> List[Window]:
    """Bucket ``counted_rel_times`` (relative seconds) into fixed windows.

    Args:
        counted_rel_times: relative times (s since start) of the events selected
            by the counting policy.
        window_seconds: window width (> 0).
        stream_end: optional stream duration (s). When given, the final window's
            ``end`` is clamped to it.

    Empty input yields no windows. Zero-count windows between the first and last
    event are preserved (they matter for the median baseline).
    """
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be > 0, got {window_seconds}")
    if not counted_rel_times:
        return []

    max_t = max(counted_rel_times)
    n = max(1, int(math.ceil(max_t / window_seconds)))
    counts = [0] * n
    for t in counted_rel_times:
        idx = int(math.floor(t / window_seconds))
        idx = 0 if idx < 0 else (n - 1 if idx >= n else idx)
        counts[idx] += 1

    windows: List[Window] = []
    for i in range(n):
        start = i * window_seconds
        end = start + window_seconds
        if stream_end is not None:
            end = min(end, stream_end)
        end = max(end, start)
        windows.append(Window(start, end, counts[i]))
    return windows


def write_timeline(root: Path, live_id: str, window_seconds: float, windows: List[Window]) -> Path:
    """Persist windows as JSONL (one window per line)."""
    p = timeline_path(root, live_id, window_seconds)
    text = "".join(json.dumps(w.to_dict(), ensure_ascii=False) + "\n" for w in windows)
    fsutil.atomic_write_text(p, text)
    return p
