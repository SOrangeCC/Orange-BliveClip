"""M6 time-base probe: describe the stream/media relationship, never correct it.

The pipeline's canonical time base is **stream-relative seconds** (0 = livestream
start). M1/M2/M3A/M3B/M4 all produce and consume timestamps in that base; M5 is the
only stage that converts into media-file time, by clamping clip plans to the measured
file duration.

Whether a given recording starts at stream time 0 is a property of the *file*, and it
cannot be inferred from the artifacts available today: a partial recording has no
``creation_time`` anchor, and ASR range timestamps were derived from the stream, not
from the media. So this module reports an alignment label and leaves
``offset_seconds`` at ``None``. Nothing here shifts a timestamp -- that is the point.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..analysis.runner import candidates_path
from ..storage import fsutil

#: The time base every pre-M5 artifact is written in.
CANONICAL = "stream_relative_seconds"

#: Alignment can never be silently corrected in M6 v1 (no ``--time-offset``).
POLICY = "no_silent_offset"

#: A file is treated as covering the whole stream when it is within this many seconds
#: of the declared stream duration. Smaller files are partial recordings.
COVERAGE_TOLERANCE_S = 0.5

ALIGNED = "aligned"
UNVERIFIED_PARTIAL = "unverified_partial"
UNKNOWN = "unknown"


def stream_duration(root: Path, live_id: str) -> Optional[float]:
    """M2's declared whole-stream duration, or ``None`` without ``candidates.json``."""
    p = candidates_path(Path(root), live_id)
    if not p.exists():
        return None
    try:
        value = fsutil.read_json_dict(p).get("stream_duration")
    except (ValueError, OSError):
        return None
    return None if value is None else float(value)


def file_duration(video: Path) -> Optional[float]:
    """Measured duration of the media file (ffprobe), or ``None``."""
    if video is None:
        return None
    p = Path(video)
    if not p.exists():
        return None
    from ..clips.extract import ffprobe_duration  # ffmpeg-dependent; import lazily

    return ffprobe_duration(p)


def classify_alignment(stream_end: Optional[float], file_end: Optional[float]) -> str:
    """Label how much of the stream the file is *known* to cover."""
    if stream_end is None or file_end is None:
        return UNKNOWN
    if file_end + COVERAGE_TOLERANCE_S >= stream_end:
        return ALIGNED
    return UNVERIFIED_PARTIAL


def coverage_ratio(stream_end: Optional[float], file_end: Optional[float]) -> Optional[float]:
    if not stream_end or not file_end:
        return None
    return round(file_end / stream_end, 4)


def probe(
    root: Path,
    live_id: str,
    video: Optional[Path] = None,
    duration_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Measure the time base and return the ``pipeline.json`` ``time_base`` block.

    ``offset_seconds`` is always ``None`` in M6 v1: no available evidence establishes a
    stream-time to file-time offset, and guessing one would corrupt every downstream
    clip boundary while looking like it worked.
    """
    stream_end = stream_duration(root, live_id)

    file_end: Optional[float] = None
    duration_source = "unavailable"
    if duration_override is not None:
        file_end, duration_source = float(duration_override), "override"
    elif video is not None and Path(video).exists():
        file_end = file_duration(video)
        if file_end is not None:
            duration_source = "ffprobe"

    alignment = classify_alignment(stream_end, file_end)
    return {
        "canonical": CANONICAL,
        "stream_duration": stream_end,
        "file_duration": file_end,
        "duration_source": duration_source,
        "coverage_ratio": coverage_ratio(stream_end, file_end),
        "offset_seconds": None,
        "alignment": alignment,
        "alignment_evidence": _evidence(alignment, stream_end, file_end),
        "policy": POLICY,
    }


def _evidence(alignment: str, stream_end: Optional[float], file_end: Optional[float]) -> str:
    if alignment == UNKNOWN:
        return "stream or file duration unavailable; alignment not evaluated"
    if alignment == ALIGNED:
        return (
            f"file duration {file_end:.3f}s covers the declared stream duration "
            f"{stream_end:.3f}s; M1 pagination starts at offset 0, so file time and "
            "stream time share a 0-based start"
        )
    return (
        f"file duration {file_end:.3f}s is shorter than the declared stream duration "
        f"{stream_end:.3f}s (coverage {coverage_ratio(stream_end, file_end)}). The file "
        "has no creation_time anchor and ASR range times come from the stream, so the "
        "file's start position within the stream is not established by any artifact "
        "available here. No offset was applied."
    )
