"""Candidate-interval unit tests: merging, gaps, padding, caps, boundaries, scores."""

from __future__ import annotations

from helpers import run_standalone
from app.analysis.burst import is_burst
from app.analysis.candidates import (
    CandidateParams,
    clamp_to_stream,
    merge_bursts,
    score_candidate,
)
from app.analysis.timeline import Window


def W(start, end, count):
    return Window(start=start, end=end, count=count)


def P(**kw):
    base = dict(min_score=0.5, min_duration=10.0, max_duration=300.0,
                merge_gap=5.0, padding_before=10.0, padding_after=10.0)
    base.update(kw)
    return CandidateParams(**base)


def flags_for(counts, baseline):
    return [is_burst(c, baseline, min_score=0.5) for c in counts]


def test_adjacent_burst_windows_merge_into_one():
    # 5s windows; counts [10,100,100,100,10], baseline 10 -> bursts at 1,2,3
    wins = [W(i * 5, i * 5 + 5, c) for i, c in enumerate([10, 100, 100, 100, 10])]
    flags = flags_for([10, 100, 100, 100, 10], baseline=10.0)
    assert flags == [False, True, True, True, False]

    cands = merge_bursts(wins, flags, P(padding_before=10, padding_after=10), baseline=10.0)
    assert len(cands) == 1
    c = cands[0]
    # bursts span [5,20]; padded [0,30] (before clamped at 0)
    assert c.start == 0.0
    assert c.end == 30.0
    assert c.duration == 30.0
    assert c.peak_count == 100
    assert abs(c.peak_ratio - 10.0) < 1e-9
    assert c.total_count == 300


def test_merge_gap_merges_close_bursts():
    # bursts at windows 0 and 2, one normal window between -> time gap = 5s
    wins = [W(i * 5, i * 5 + 5, c) for i, c in enumerate([100, 1, 100])]
    flags = [True, False, True]
    # gap 5 <= merge_gap 5 -> one candidate (boundary gap is inclusive).
    # min_duration=0 disables the default 10s drop so these 5s bursts survive.
    cands = merge_bursts(wins, flags, P(merge_gap=5.0, padding_before=0, padding_after=0, min_duration=0.0), baseline=10.0)
    assert len(cands) == 1
    assert cands[0].start == 0.0 and cands[0].end == 15.0
    assert cands[0].total_count == 201
    # gap 5 > merge_gap 4 -> two candidates
    cands2 = merge_bursts(wins, flags, P(merge_gap=4.0, padding_before=0, padding_after=0, min_duration=0.0), baseline=10.0)
    assert len(cands2) == 2


def test_far_apart_bursts_stay_separate():
    # bursts at windows 0 and 4 -> time gap 15s, larger than any sensible merge_gap
    # min_duration=0 disables the default 10s drop so the 5s bursts survive
    wins = [W(i * 5, i * 5 + 5, c) for i, c in enumerate([100, 0, 0, 0, 100])]
    flags = [True, False, False, False, True]
    cands = merge_bursts(wins, flags, P(padding_before=0, padding_after=0, min_duration=0.0), baseline=10.0)
    assert len(cands) == 2
    assert cands[0].start == 0.0 and cands[0].end == 5.0
    assert cands[1].start == 20.0 and cands[1].end == 25.0


def test_padding_never_negative():
    # burst at the very first window [0,5]; padding before 10 must clamp to 0
    wins = [W(0, 5, 100)]
    cands = merge_bursts(wins, [True], P(padding_before=10, padding_after=10), baseline=10.0)
    assert len(cands) == 1
    assert cands[0].start == 0.0
    assert cands[0].end == 15.0


def test_padding_respected_interior():
    # burst at window [20,25]; padding 10/10 -> [10,35]
    wins = [W(20, 25, 100)]
    cands = merge_bursts(wins, [True], P(padding_before=10, padding_after=10), baseline=10.0)
    assert cands[0].start == 10.0
    assert cands[0].end == 35.0
    assert cands[0].duration == 25.0


def test_stream_end_clamps_candidate():
    # burst at [95,100], padding after 10, stream ends at 105
    wins = [W(95, 100, 100)]
    cands = merge_bursts(wins, [True], P(padding_before=10, padding_after=10),
                         baseline=10.0, stream_end=105.0)
    assert cands[0].end == 105.0
    assert cands[0].start == 85.0


def test_min_duration_drops_short_candidates():
    # single 5s burst, no padding -> duration 5 < min 10 -> dropped
    wins = [W(0, 5, 100)]
    cands = merge_bursts(wins, [True], P(padding_before=0, padding_after=0, min_duration=10.0), baseline=10.0)
    assert cands == []
    # with padding -> duration 25 >= 10 -> kept
    cands2 = merge_bursts(wins, [True], P(padding_before=10, padding_after=10, min_duration=10.0), baseline=10.0)
    assert len(cands2) == 1


def test_max_duration_centered_on_peak():
    # 10 consecutive burst windows [0,50], peak at window idx 5 (25-30)
    counts = [10, 20, 30, 40, 50, 999, 50, 40, 30, 20]
    wins = [W(i * 5, i * 5 + 5, c) for i, c in enumerate(counts)]
    flags = [True] * 10
    cands = merge_bursts(wins, flags, P(padding_before=0, padding_after=0, max_duration=30.0),
                         baseline=1.0)
    assert len(cands) == 1
    c = cands[0]
    assert c.duration == 30.0
    # centered on peak window (25-30): [12.5, 42.5]
    assert c.start == 12.5 and c.end == 42.5
    assert c.peak_count == 999


def test_no_bursts_no_candidates():
    wins = [W(i * 5, i * 5 + 5, 10) for i in range(5)]
    assert merge_bursts(wins, [False] * 5, P(), baseline=10.0) == []


def test_zero_burst_flags_and_empty_windows():
    assert merge_bursts([], [], P(), baseline=10.0) == []


def test_clamp_to_stream():
    assert clamp_to_stream(-5.0, 3.0, None) == (0.0, 3.0)
    assert clamp_to_stream(-5.0, 130.0, 100.0) == (0.0, 100.0)
    assert clamp_to_stream(20.0, 130.0, 100.0) == (20.0, 100.0)
    # clamping must never invert the interval
    assert clamp_to_stream(110.0, 130.0, 100.0) == (100.0, 100.0)


def test_scores_deterministic_and_bounded():
    wins = [W(i * 5, i * 5 + 5, c) for i, c in enumerate([10, 100, 10, 10, 300, 10, 200])]
    flags = [is_burst(c, 10.0, 0.5) for c in [10, 100, 10, 10, 300, 10, 200]]
    # merge_gap 4 keeps the 5s gap between the 300- and 200-windows separate (3 candidates)
    p = P(padding_before=5, padding_after=5, merge_gap=4.0)
    c1 = merge_bursts(wins, flags, p, baseline=10.0)
    c2 = merge_bursts(wins, flags, p, baseline=10.0)  # identical input again
    assert [x.score for x in c1] == [x.score for x in c2]
    assert all(0.0 <= c.score <= 1.0 for c in c1)
    # strongest peak gets the highest score
    assert len(c1) == 3
    best = max(c1, key=lambda c: c.score)
    assert best.peak_count == 300


def test_score_formula_documented_values():
    # peak_ratio 10 -> burst_score (10-1)/(10+1) = 9/11
    # volume term with peak == max_peak -> log1p(x)/log1p(x) = 1
    s = score_candidate(peak_ratio=10.0, peak_count=100, max_peak=100)
    expected = 0.7 * (9.0 / 11.0) + 0.3 * 1.0
    assert abs(s - expected) < 1e-9
    # zero baseline ratio is huge -> score near (but below) 1
    s2 = score_candidate(peak_ratio=1e12, peak_count=1, max_peak=1)
    assert 0.9 < s2 <= 1.0


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
