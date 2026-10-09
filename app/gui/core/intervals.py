"""Timebases: source-relative and clip-relative are never allowed to mix.

Everything the pipeline records is stream/source-relative seconds (timebase policy:
``stream_relative_seconds``, ``offset_seconds = null``, alignment ``unverified_partial``).
A clip has its own clock that starts at zero. The conversion needs one subtraction --
which is precisely why it lives in one place instead of inside a widget.
"""

from __future__ import annotations

from typing import Tuple


def source_to_clip(source_time: float, clip_start: float) -> float:
    """Seconds into the clip for a source-relative timestamp.

    Raises ``ValueError`` when the time lies before the clip: a negative cue is a bug
    in the caller's window, not something to clamp away.
    """
    source_time = float(source_time)
    clip_start = float(clip_start)
    if source_time < clip_start:
        raise ValueError(f"source time {source_time} is before the clip start "
                         f"{clip_start}; it is not inside this clip")
    return round(source_time - clip_start, 3)


def clip_to_source(clip_time: float, clip_start: float) -> float:
    """Source-relative time for a position inside a clip."""
    return round(float(clip_start) + float(clip_time), 3)


def source_range_to_clip(start: float, end: float,
                         clip_start: float) -> Tuple[float, float]:
    clip_end = float(end) - float(clip_start)
    return source_to_clip(start, clip_start), round(max(clip_end, 0.0), 3)
