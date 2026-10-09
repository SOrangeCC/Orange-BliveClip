"""Convert M2 candidates into ASR transcription ranges (M3A).

Pipeline fragment:  candidates -> expand context -> clamp to stream ->
sort -> merge overlapping / obviously-adjacent ranges.

Design notes
------------
* This module is *decoupled from M2*: it consumes plain ``(start, end)``
  intervals (it does not import the M2 ``Candidate`` type or re-derive
  candidates). The M2 candidate logic is frozen and untouched.
* Context: each candidate is widened by ``context_before`` (default 60 s) and
  ``context_after`` (default 60 s) so the surrounding audio is captured around
  the danmaku burst.
* Clamping: ranges are clamped to ``[0, stream_end]`` so they never reference
  audio that does not exist (before the first event / after the last).
* Merging: overlapping ranges, or ranges separated by <= ``merge_gap`` seconds,
  collapse into one. This is what guarantees we never transcribe the same audio
  twice (no duplicate audio processing).
* Determinism: the output depends only on the input intervals and the numeric
  parameters (sorted, stable). No wall-clock, no randomness, no model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

Interval = Union[Tuple[float, float], Sequence[float], object]

DEFAULT_CONTEXT_BEFORE = 60.0
DEFAULT_CONTEXT_AFTER = 60.0
DEFAULT_MERGE_GAP = 0.0


@dataclass(frozen=True)
class ASRRange:
    """One contiguous span of audio to transcribe.

    Times are relative seconds (same time base as the M2 candidates). ``id`` is
    a stable, deterministic label assigned after sorting+merging, so the same
    input always yields the same ids (used as the key for resume).
    """

    id: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.end - self.start, 3),
        }


def _start_end(item: Interval) -> Optional[Tuple[float, float]]:
    """Extract ``(start, end)`` from a tuple/list, dict, or object with those attrs.

    Returns ``None`` for degenerate inputs (missing or non-positive span).
    """
    try:
        if isinstance(item, dict):
            start, end = item["start"], item["end"]
        elif hasattr(item, "start") and hasattr(item, "end"):
            start, end = item.start, item.end
        else:
            start, end = item[0], item[1]
        start, end = float(start), float(end)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if end < start:
        start, end = end, start
    if end <= start:
        return None  # zero/negative span -> nothing to transcribe
    return start, end


def _clamp(start: float, end: float, stream_end: Optional[float]) -> Optional[Tuple[float, float]]:
    """Clamp to [0, stream_end]; return None if the span collapses to zero."""
    start = max(0.0, start)
    if stream_end is not None:
        end = min(end, float(stream_end))
        start = min(start, end)
    if end <= start:
        return None
    return start, end


def build_ranges(
    candidates: Sequence[Interval],
    stream_end: Optional[float] = None,
    context_before: float = DEFAULT_CONTEXT_BEFORE,
    context_after: float = DEFAULT_CONTEXT_AFTER,
    merge_gap: float = DEFAULT_MERGE_GAP,
) -> List[ASRRange]:
    """Turn candidate intervals into merged, clamped, deterministic ASR ranges.

    Args:
        candidates: any sequence of ``[start, end]`` intervals (tuples/lists,
            dicts with ``start``/``end``, or objects exposing those attributes).
            Order does not matter -- the result is sorted chronologically.
        stream_end: total stream duration (s); used to clamp the upper bound.
            ``None`` means "only clamp the lower bound".
        context_before / context_after: seconds of audio added around each
            candidate (default 60 s each).
        merge_gap: two ranges whose gap is <= this are merged (default 0.0,
            i.e. only true overlap/contiguity merges).
    """
    if context_before < 0 or context_after < 0:
        raise ValueError("context_before / context_after must be >= 0")
    if merge_gap < 0:
        raise ValueError("merge_gap must be >= 0")

    expanded: List[Tuple[float, float]] = []
    for item in candidates:
        se = _start_end(item)
        if se is None:
            continue
        s, e = se
        s -= float(context_before)
        e += float(context_after)
        clamped = _clamp(s, e, stream_end)
        if clamped is not None:
            expanded.append(clamped)

    # Sort for a stable, deterministic merge (by start, then end, then identity).
    expanded.sort(key=lambda se: (se[0], se[1]))

    merged: List[Tuple[float, float]] = []
    for s, e in expanded:
        if merged and s <= merged[-1][1] + merge_gap:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    return [
        ASRRange(id=f"r{i:04d}", start=s, end=e)
        for i, (s, e) in enumerate(merged)
    ]
