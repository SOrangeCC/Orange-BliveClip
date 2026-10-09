"""Burst-detection unit tests (M2)."""

from __future__ import annotations

import helpers  # noqa: F401
from helpers import run_standalone
from app.analysis.burst import (
    EPS,
    baseline_stats,
    burst_ratio,
    burst_score,
    is_burst,
    score_to_ratio,
)


def test_baseline_is_median():
    assert baseline_stats([10, 10, 10, 40, 10]) == 10.0
    # even count -> average of the middle two
    assert baseline_stats([10, 20]) == 15.0


def test_baseline_empty_is_zero():
    assert baseline_stats([]) == 0.0


def test_ratio_never_divides_by_zero():
    # zero baseline must not raise and must give a large (finite) ratio
    r = burst_ratio(5, 0.0)
    assert r == 5.0 / EPS
    assert r > 0


def test_ratio_basic():
    assert burst_ratio(20, 5.0) == 4.0
    assert burst_ratio(5, 5.0) == 1.0


def test_score_bounds_and_shape():
    # ratio <= 1 -> 0 (no burst below baseline)
    assert burst_score(1.0) == 0.0
    assert burst_score(0.5) == 0.0
    # ratio -> 1 : score -> 0 ; ratio -> inf : score -> 1 (never reaches 1)
    assert 0.0 < burst_score(4.0) < 1.0
    assert burst_score(999) < 1.0
    # monotonic increasing
    assert burst_score(2.0) < burst_score(3.0) < burst_score(10.0)


def test_score_invert_roundtrip():
    for ratio in (1.5, 3.0, 10.0, 100.0):
        s = burst_score(ratio)
        assert abs(score_to_ratio(s) - ratio) < 1e-9


def test_is_burst_threshold():
    # baseline 10. ratio 4 -> score (4-1)/(4+1)=0.6
    assert is_burst(40, 10.0, min_score=0.5) is True
    assert is_burst(40, 10.0, min_score=0.7) is False
    # below baseline -> never a burst
    assert is_burst(5, 10.0, min_score=0.0) is False


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
