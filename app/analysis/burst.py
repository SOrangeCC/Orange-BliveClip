"""Deterministic danmaku burst detection (M2).

A "burst" is a window whose danmaku count is far above the livestream's own
normal rate. We deliberately do NOT use an arbitrary fixed threshold like
``count > 50`` because normal rates vary wildly across streams (a quiet stream
and a 10k-viewer stream are incomparable).

Instead the baseline is derived from the stream itself:

    baseline = median(window_counts)

and each window's burstiness is expressed as a ratio to that baseline:

    burst_ratio = count / max(baseline, EPS)

A *normalized burst score* maps the ratio to a stable [0, 1) range so it is
comparable across streams:

    burst_score = (ratio - 1) / (ratio + 1)      (score of 0 at ratio == 1)

This is monotonic in the ratio, bounded, avoids division by zero (EPS guards the
ratio denominator), and is fully deterministic. It is a *danmaku-density*
signal, not a measure of semantic importance.

``is_burst`` marks a window as a burst when its score >= ``min_score``. The
default ``min_score`` corresponds to a ratio of ``min_ratio`` (default 3x the
baseline).
"""

from __future__ import annotations

import statistics
from typing import List

# Guards the ratio denominator so a zero baseline never divides by zero.
EPS = 1e-6


def baseline_stats(window_counts: List[int]) -> float:
    """Median window count. Empty input -> 0.0 (a zero-baseline stream)."""
    if not window_counts:
        return 0.0
    return float(statistics.median(window_counts))


def burst_ratio(count: int, baseline: float) -> float:
    """count / max(baseline, EPS). Never raises on a zero baseline."""
    return count / max(baseline, EPS)


def burst_score(ratio: float) -> float:
    """Map a burst ratio to [0, 1): (ratio - 1) / (ratio + 1), floored at 0."""
    if ratio <= 1.0:
        return 0.0
    return (ratio - 1.0) / (ratio + 1.0)


def score_to_ratio(score: float) -> float:
    """Inverse of :func:`burst_score` (used to express a min-score as a ratio)."""
    if score <= 0.0:
        return 1.0
    if score >= 1.0:
        return float("inf")
    return (1.0 + score) / (1.0 - score)


def is_burst(count: int, baseline: float, min_score: float) -> bool:
    """True if this window's normalized burst score meets ``min_score``.

    A window is only ever a burst if it is *above* its baseline (ratio > 1).
    ``burst_score`` floors below-baseline windows at 0.0, so without this guard
    a below-baseline window would still satisfy ``score >= min_score`` when
    ``min_score`` is 0.0. Below/ at baseline is never a burst, even at
    ``min_score == 0`` (which then means "anything strictly above baseline").
    """
    ratio = burst_ratio(count, baseline)
    return ratio > 1.0 and burst_score(ratio) >= min_score
