"""Danmaku density for one window, read from the M2 timeline artifact.

M2 already aggregates danmaku into fixed ``{start, end, count}`` windows and stores
the burst baseline it used. The Review page needs exactly that as a picture of
audience response, so this is a thin read-and-slice adapter: it computes no score,
re-ranks nothing, and changes no M2 number. The only arithmetic here is the
count-per-second label a bar chart needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...analysis.timeline import timeline_path
from ...highlights.review import read_jsonl
from ...storage import fsutil

#: Window widths M2 writes, most useful for a candidate-sized view first.
PREFERRED_WINDOWS: Tuple[float, ...] = (5.0, 1.0, 10.0)


@dataclass(frozen=True)
class DanmakuProfile:
    """Audience-response shape over one interval, in stream-relative seconds."""

    start: float
    end: float
    bin_seconds: float
    counts: List[int]
    peak: int
    total: int
    baseline: Optional[float]
    source_path: str

    @property
    def mean_count(self) -> float:
        return round(self.total / len(self.counts), 2) if self.counts else 0.0

    @property
    def peak_density(self) -> float:
        """Danmaku per second at the busiest bin -- a label, not a score."""
        return round(self.peak / self.bin_seconds, 2) if self.bin_seconds else 0.0

    def levels(self) -> List[float]:
        """Bar heights in 0..1 against this interval's own peak."""
        if not self.counts or self.peak <= 0:
            return [0.0] * len(self.counts)
        return [count / self.peak for count in self.counts]


@dataclass(frozen=True)
class TimelineSeries:
    """One M2 timeline file plus the baseline recorded with the candidates."""

    window_seconds: float
    bins: List[Tuple[float, float, int]]
    baseline: Optional[float]
    source_path: str

    def profile(self, start: float, end: float,
                pad_seconds: Optional[float] = None) -> DanmakuProfile:
        """Slice the series to one candidate window, optionally padded on both sides."""
        low = start - pad_seconds if pad_seconds is not None else start
        high = end + pad_seconds if pad_seconds is not None else end
        counts = [count for bin_start, bin_end, count in self.bins
                  if bin_end > low and bin_start < high]
        return DanmakuProfile(
            start=round(low, 3),
            end=round(high, 3),
            bin_seconds=self.window_seconds,
            counts=counts,
            peak=max(counts) if counts else 0,
            total=sum(counts),
            baseline=self.baseline,
            source_path=self.source_path,
        )


def _candidate_baseline(artifact_root: Path, live_id: str) -> Tuple[Optional[float],
                                                                    Optional[float]]:
    """M2's own (baseline, window_size) from candidates.json, when that file is there."""
    path = Path(artifact_root) / "processed" / live_id / "candidates.json"
    if not path.exists():
        return None, None
    try:
        doc = fsutil.read_json_dict(path)
    except (ValueError, OSError):
        return None, None
    window = doc.get("window_size")
    baseline = doc.get("baseline")
    return (None if baseline is None else float(baseline),
            None if window is None else float(window))


def load_timeline(artifact_root: Path, live_id: str,
                  window_seconds: Optional[float] = None) -> Optional[TimelineSeries]:
    """Read the timeline M2 wrote, preferring the width the candidates were built with."""
    if window_seconds is None:
        recorded, preferred = _candidate_baseline(Path(artifact_root), live_id)
        window_seconds = preferred if preferred in PREFERRED_WINDOWS else PREFERRED_WINDOWS[0]
        baseline = recorded
    else:
        baseline = _candidate_baseline(Path(artifact_root), live_id)[0]

    root = Path(artifact_root)
    for width in (window_seconds,) + tuple(w for w in PREFERRED_WINDOWS
                                           if w != window_seconds):
        path = timeline_path(root, live_id, width)
        if not path.exists():
            continue
        try:
            rows: List[Dict[str, Any]] = read_jsonl(path)
        except (OSError, ValueError):
            continue
        bins = [(float(r["start"]), float(r["end"]), int(r["count"]))
                for r in rows if {"start", "end", "count"} <= set(r)]
        if not bins:
            continue
        return TimelineSeries(window_seconds=float(width), bins=bins, baseline=baseline,
                              source_path=str(path))
    return None
