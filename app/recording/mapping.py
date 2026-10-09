"""Canonical mapping API: bridging danmaku timestamps to video positions.

This module answers four questions that every downstream consumer asks about a recorded session:

1. **What danmaku exists at a given session second?**
   ``danmaku_at_session_time()`` -- filters stored rows by their ``session_time`` field.

2. **Which segment file holds a session second?**
   ``session_time_to_segment()`` -- uses the timeline's half-open windows ``[start, end)``.

3. **What session second does "N seconds into segment M" correspond to?**
   ``segment_time_to_session()`` -- the inverse of the above, with boundary checks.

4. **Where in the video files does a danmaku message belong?**
   ``danmaku_to_video_position()`` -- maps a row's ``session_time`` to ``(segment_index, local_seconds)``.

All four go through :class:`~app.recording.session.SessionTimeline`, which is the single source
of truth for where a session's media sits on its own clock. Nothing here invents an offset to
broadcast time or stream uptime: if the timeline says ``None``, the answer is ``None``, and
callers must show that rather than defaulting to zero.

Boundary policy follows the same half-open rule everywhere: a message at the exact second one
segment ends and the next begins belongs to the file that starts there. Two slices cannot both
claim the same danmaku, and neither can drop it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..danmaku.live import SessionDanmakuStore
from .session import SegmentWindow, SessionTimeline


def danmaku_at_session_time(
    store: SessionDanmakuStore,
    session_time: float,
    *,
    tolerance: float = 0.0,
) -> List[Dict[str, Any]]:
    """Return all danmaku rows whose ``session_time`` equals *session_time*.

    Parameters
    ----------
    store:
        The session's danmaku store (reads ``danmaku/session.jsonl``).
    session_time:
        A session second from the timeline, e.g. 4873.0.
    tolerance:
        How far off a row's timestamp may be before it is excluded. Default 0.0 means
        exact match only; set to :data:`~app.recording.session.SESSION_TOLERANCE_SECONDS`
        to accept the couple-of-seconds slop inherent in an API that timestamps on its own
        server.

    Returns
    -------
    list[dict]
        Rows whose ``session_time`` falls within ``[session_time - tolerance,
        session_time + tolerance]``. Empty list if no rows match or the store has none.
    """
    rows, _ = store.read_rows()
    if not rows:
        return []
    low = session_time - tolerance
    high = session_time + tolerance
    return [
        row for row in rows
        if row.get("session_time") is not None
        and low <= float(row["session_time"]) <= high
    ]


def session_time_to_segment(
    timeline: SessionTimeline,
    session_time: Optional[float],
) -> Optional[SegmentWindow]:
    """Which closed segment file holds *session_time*, or None.

    None means one of three honest things:

    * no time was given (``session_time is None``),
    * the time is past what has been recorded,
    * it falls in a gap between two recorder runs.

    Callers must show that rather than clamping to the nearest segment.
    """
    return timeline.segment_at(session_time)


def segment_time_to_session(
    timeline: SessionTimeline,
    segment_index: int,
    local_seconds: Optional[float],
) -> Optional[float]:
    """Convert "N seconds into segment M" back to a session second.

    Parameters
    ----------
    timeline:
        The session view built from ``recording.json``.
    segment_index:
        Which segment (0-based).
    local_seconds:
        Seconds into that segment's file. Because FFmpeg was run with
        ``-reset_timestamps 1``, every file's clock restarts at 0, so this is the number
        a player reports when seeking inside that file.

    Returns
    -------
    float or None
        The session second corresponding to that position, or None if the segment does not
        exist in the timeline or the local time is outside its window.
    """
    if local_seconds is None:
        return None
    window = timeline.window(segment_index)
    if window is None:
        return None
    # Half-open interval: local_seconds == window.length is the first second of the *next*
    # segment, not this one, so it is excluded.
    if local_seconds < 0 or local_seconds >= window.length:
        return None
    return round(window.start + local_seconds, 3)


def danmaku_to_video_position(
    row: Dict[str, Any],
    timeline: SessionTimeline,
) -> Optional[Tuple[int, float]]:
    """Map a danmaku row to ``(segment_index, seconds_into_that_file)``.

    This is the only way to turn a session second into something FFmpeg can seek to, and it
    goes through the segment's own start because every file's clock was reset. A tuple, not
    a single number: an offset without its file is meaningless.

    Parameters
    ----------
    row:
        A danmaku row as returned by :meth:`SessionDanmakuStore.read_rows()` -- must have a
        ``session_time`` key.
    timeline:
        The session view.

    Returns
    -------
    (int, float) or None
        Segment index and local seconds, or None if the row has no session time or falls
        outside all closed segments.
    """
    session_time = row.get("session_time")
    if session_time is None:
        return None
    return timeline.session_time_to_video_position(float(session_time))


def video_position_to_danmaku_time(
    timeline: SessionTimeline,
    segment_index: int,
    local_seconds: float,
) -> Optional[float]:
    """The inverse of :func:`danmaku_to_video_position`: when on the session timeline a
    video position corresponds.

    Useful for building a clickable timeline: a person clicks at 62.5 s into segment 1, and
    this answers "what session second is that, so which danmaku should I highlight?"
    """
    return segment_time_to_session(timeline, segment_index, local_seconds)


def segment_contains_session_time(
    timeline: SessionTimeline,
    segment_index: int,
    session_time: float,
) -> bool:
    """Does segment *segment_index* contain *session_time*?

    Half-open check: ``start <= session_time < end``, matching
    :meth:`SegmentWindow.contains`. Boundary messages belong to the segment that starts
    there.
    """
    window = timeline.window(segment_index)
    return window is not None and window.contains(session_time)


def uncovered_gaps(timeline: SessionTimeline) -> List[Tuple[float, float]]:
    """Gaps between closed segments, in session seconds.

    Normally empty. A non-empty entry means the recorder stopped and restarted and left an
    interval no file covers. The timeline is continuous by construction, so a gap here can
    only come from a row whose length was never measured, and showing it beats hiding it.
    """
    return timeline.uncovered()
