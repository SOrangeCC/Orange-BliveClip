"""M5 clip planning: padding, clamping, validation, dedup, deterministic naming.

Reads M4 candidates and produces a concrete extraction plan for each one.
Invalid candidates are captured with a status/error string, not raised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class ClipPlan:
    rank: int
    requested_start: float
    requested_end: float
    clip_start: float
    clip_end: float
    duration: float
    candidate: Dict[str, Any] = field(repr=False)
    status: str = "planned"  # planned | done | error | duplicate | skipped
    error: Optional[str] = None
    mode: str = "copy"
    output: Optional[str] = None
    actual_duration: Optional[float] = None


def _round_key(start: float, end: float, decimals: int = 3) -> Tuple[float, float]:
    """Stable rounded pair for duplicate detection."""
    return (round(start, decimals), round(end, decimals))


def plan_clips(
    candidates: List[Dict[str, Any]],
    source_duration: Optional[float],
    *,
    pre_roll: float = 2.0,
    post_roll: float = 2.0,
    max_clips: int = 10,
    min_duration: float = 1.0,
) -> List[ClipPlan]:
    """Build a ClipPlan for each M4 candidate, validating and deduping.

    Candidates are processed in ascending rank order (best first).
    Invalid / duplicate / beyond-max-clips entries are recorded, not raised.
    """
    plans: List[ClipPlan] = []
    seen: Set[Tuple[float, float]] = set()
    done_count = 0

    for c in candidates:
        rank = int(c.get("rank", 0))
        start = float(c.get("start", 0.0))
        end = float(c.get("end", start))
        score = float(c.get("score", 0.0))

        # Padding
        padded_start = start - pre_roll
        padded_end = end + post_roll

        # Clamping
        clip_start = max(0.0, padded_start)
        clip_end = padded_end
        if source_duration is not None:
            clip_end = min(source_duration, padded_end)

        # Validation. starts_after_end is checked before empty_window because
        # clamping can shrink clip_end below clip_start for a candidate that
        # simply lies entirely past the source end; report the root cause.
        error_tag: Optional[str] = None
        if clip_start < 0:
            error_tag = "negative_start"
        elif source_duration is not None and clip_start >= source_duration:
            error_tag = "starts_after_end"
        elif clip_end <= clip_start:
            error_tag = "empty_window"
        elif (clip_end - clip_start) < min_duration:
            error_tag = "too_short"

        if error_tag:
            plans.append(
                ClipPlan(
                    rank=rank,
                    requested_start=start,
                    requested_end=end,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    duration=round(clip_end - clip_start, 3),
                    candidate=c,
                    status="error",
                    error=error_tag,
                )
            )
            continue

        # Duplicate detection (after clamping)
        key = _round_key(clip_start, clip_end)
        if key in seen:
            plans.append(
                ClipPlan(
                    rank=rank,
                    requested_start=start,
                    requested_end=end,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    duration=round(clip_end - clip_start, 3),
                    candidate=c,
                    status="duplicate",
                    error="duplicate_window",
                )
            )
            continue

        # Max clips gate
        if done_count >= max_clips:
            plans.append(
                ClipPlan(
                    rank=rank,
                    requested_start=start,
                    requested_end=end,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    duration=round(clip_end - clip_start, 3),
                    candidate=c,
                    status="skipped",
                )
            )
            continue

        seen.add(key)
        done_count += 1
        plans.append(
            ClipPlan(
                rank=rank,
                requested_start=start,
                requested_end=end,
                clip_start=clip_start,
                clip_end=clip_end,
                duration=round(clip_end - clip_start, 3),
                candidate=c,
                status="planned",
            )
        )

    return plans


def clip_filename(rank: int, start: float, end: float, ext: str = ".mp4") -> str:
    """Deterministic clip filename from rank and integer-second timestamps."""
    return f"r{rank:02d}_s{int(start):06d}_e{int(end):06d}{ext}"
