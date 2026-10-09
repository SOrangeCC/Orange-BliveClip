"""Convert burst windows into candidate highlight intervals (M2).

Pipeline fragment:  burst windows -> merge adjacent/nearby bursts -> pad ->
cap duration -> score.

Why merge: a single interesting moment usually produces several consecutive
high-density windows. Merging windows whose time gap is within ``merge_gap``
collapses them into one candidate instead of many tiny clips.

Padding: the interesting event often starts *before* the danmaku spikes, so we
extend a candidate backwards by ``padding_before`` and forwards by
``padding_after``. Padding is clamped so it never goes below 0 or past the
stream end (when the stream duration is known).

Duration caps:
* candidates shorter than ``min_duration`` are dropped (not a sustained moment);
* candidates longer than ``max_duration`` are centered on their peak and trimmed
  to ``max_duration`` (deterministic, keeps the strongest part).

Scoring (danmaku-based only -- NOT semantic importance):
    score = 0.7 * burst_score(peak_ratio)
          + 0.3 * log1p(peak_count) / log1p(max peak_count across candidates)
    clamped to [0, 1]
i.e. mostly "how many times above the stream's own baseline at its peak",
plus a small term for absolute peak volume relative to the strongest candidate
in this run. Fully deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from .burst import burst_ratio, burst_score

_WEIGHT_EXTREMITY = 0.7
_WEIGHT_VOLUME = 0.3


@dataclass
class CandidateParams:
    min_score: float = 0.5          # normalized burst-score threshold for a window to be a burst
    min_duration: float = 10.0      # drop candidates shorter than this (after padding)
    max_duration: float = 300.0     # cap candidate length (centered on peak)
    merge_gap: float = 5.0          # max time gap (s) between bursts to still merge
    padding_before: float = 10.0    # extend candidate backwards by this (s)
    padding_after: float = 10.0     # extend candidate forwards by this (s)


@dataclass
class Candidate:
    start: float
    end: float
    duration: float
    peak_count: int
    peak_ratio: float
    total_count: int
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "peak_count": self.peak_count,
            "peak_ratio": round(self.peak_ratio, 4),
            "total_count": self.total_count,
            "score": round(self.score, 4),
        }


def clamp_to_stream(start: float, end: float, stream_end: Optional[float]) -> tuple:
    """Clamp an interval to [0, stream_end] (stream_end None -> only lower bound)."""
    start = max(0.0, start)
    if stream_end is not None:
        end = min(end, stream_end)
        start = min(start, end)
    return start, end


def _group_burst_indices(burst_flags: List[bool], merge_gap: float, window_starts: List[float], window_ends: List[float]) -> List[List[int]]:
    """Group burst window indices; consecutive bursts with a gap <= merge_gap merge."""
    groups: List[List[int]] = []
    current: List[int] = []
    for i, flag in enumerate(burst_flags):
        if not flag:
            continue
        if current and (window_starts[i] - window_ends[current[-1]]) > merge_gap:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def _volume_term(peak_count: int, max_peak: int) -> float:
    if max_peak <= 0:
        return 0.0
    return math.log1p(peak_count) / math.log1p(max_peak)


def score_candidate(peak_ratio: float, peak_count: int, max_peak: int) -> float:
    """Deterministic candidate score in [0, 1] (see module docstring)."""
    s = _WEIGHT_EXTREMITY * burst_score(peak_ratio) + _WEIGHT_VOLUME * _volume_term(peak_count, max_peak)
    return max(0.0, min(1.0, s))


def merge_bursts(
    windows: List,
    burst_flags: List[bool],
    params: CandidateParams,
    baseline: float,
    stream_end: Optional[float] = None,
) -> List[Candidate]:
    """Merge burst windows into scored candidate intervals.

    ``windows`` and ``burst_flags`` are parallel lists; a window is a burst where
    its flag is True. Returns candidates in chronological order.
    """
    if not windows:
        return []
    starts = [w.start for w in windows]
    ends = [w.end for w in windows]
    groups = _group_burst_indices(burst_flags, params.merge_gap, starts, ends)

    raw: List[Candidate] = []
    for g in groups:
        lo, hi = g[0], g[-1]
        raw_start = windows[lo].start
        raw_end = windows[hi].end

        peak_idx = max(range(lo, hi + 1), key=lambda j: windows[j].count)
        peak_count = windows[peak_idx].count
        peak_ratio = burst_ratio(peak_count, baseline)
        total_count = sum(windows[j].count for j in range(lo, hi + 1))

        # Pad, clamped to the stream bounds.
        p_start = max(0.0, raw_start - params.padding_before)
        p_end = raw_end + params.padding_after
        if stream_end is not None:
            p_end = min(p_end, stream_end)
            p_start = min(p_start, p_end)

        # Cap the maximum duration by centering on the peak.
        duration = p_end - p_start
        if duration > params.max_duration:
            peak_center = (windows[peak_idx].start + windows[peak_idx].end) / 2.0
            half = params.max_duration / 2.0
            new_start = min(max(peak_center - half, p_start), p_end - params.max_duration)
            p_start = new_start
            p_end = new_start + params.max_duration
            duration = p_end - p_start

        # Drop candidates that are still too short.
        if duration < params.min_duration:
            continue

        raw.append(
            Candidate(
                start=p_start,
                end=p_end,
                duration=duration,
                peak_count=peak_count,
                peak_ratio=peak_ratio,
                total_count=total_count,
            )
        )

    # Score using the strongest peak in the run as the volume reference.
    max_peak = max((c.peak_count for c in raw), default=0)
    for c in raw:
        c.score = score_candidate(c.peak_ratio, c.peak_count, max_peak)
    return raw
