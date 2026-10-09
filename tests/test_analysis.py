"""Runner (end-to-end pipeline) tests: empty, single, low/high volume, zero baseline."""

from __future__ import annotations

import json

from helpers import run_standalone
from app.analysis import CandidateParams, run_analysis

LIVE = "test-live-m2"
BASE_MS = 1_786_273_788_000  # arbitrary absolute base (ms); only deltas matter


def _write_jsonl(tmp_path, records):
    root = tmp_path / "data"
    live_dir = root / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    p = live_dir / "danmaku.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return root


def _rec(rel_s, payload_kind=1, ts_offset_ms=0):
    """A normalized record whose absolute timestamp is BASE_MS + rel_s (in ms)."""
    return {
        "live_id": LIVE,
        "seq": 0,
        "timestamp": BASE_MS + int(rel_s * 1000) + ts_offset_ms,
        "relative_time": -999,  # deliberately garbage; the pipeline must ignore it
        "payload_kind": payload_kind,
        "text": "x",
    }


def _read_candidates(root):
    p = root / "processed" / LIVE / "candidates.json"
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_empty_danmaku_input(tmp_path):
    root = _write_jsonl(tmp_path, [])
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.record_count == 0
    assert res.text_danmaku_count == 0
    assert res.stream_duration == 0.0
    assert res.baseline == 0.0
    assert res.candidates == []
    payload = _read_candidates(root)
    assert payload["candidate_count"] == 0
    assert payload["candidates"] == []
    assert payload["live_id"] == LIVE
    # timeline files still written (empty)
    for ws in (1, 5, 10):
        assert (root / "processed" / LIVE / f"timeline_{ws}s.jsonl").exists()


def test_single_event(tmp_path):
    root = _write_jsonl(tmp_path, [_rec(0.0)])
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.record_count == 1
    assert res.text_danmaku_count == 1
    assert res.stream_duration == 0.0
    # a lone event cannot be a burst above its own baseline
    assert res.candidates == []
    payload = _read_candidates(root)
    assert payload["baseline"] == 1.0


def test_text_policy_ignores_non_text(tmp_path):
    # 5 text events in window 0, 100 emoji (kind 2) in window 1 -> emoji excluded
    recs = [_rec(float(i)) for i in range(5)]
    recs += [_rec(5.0 + i * 0.1, payload_kind=2) for i in range(100)]
    root = _write_jsonl(tmp_path, recs)
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.record_count == 105
    assert res.text_danmaku_count == 5  # only kind 1 counted
    # all text in window 0 -> baseline 2.5, no burst (window 1 count is 0)
    assert res.candidates == []


def test_low_volume_stream_burst(tmp_path):
    # quiet stream: ~1 text danmaku per 5s; one window has 30
    recs = []
    for w in range(10):
        t = w * 5.0
        n = 30 if w == 5 else 1
        for i in range(n):
            recs.append(_rec(t + i * 0.1))
    root = _write_jsonl(tmp_path, recs)
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.baseline == 1.0
    assert res.burst_window_count == 1
    assert len(res.candidates) == 1
    c = res.candidates[0]
    # burst window [25,30]; padding 10/10 -> [15,40]
    assert c.start == 15.0 and c.end == 40.0
    assert c.peak_count == 30
    assert abs(c.peak_ratio - 30.0) < 1e-9
    payload = _read_candidates(root)
    assert payload["parameters"]["padding_before"] == 10.0
    assert payload["score_formula"]
    assert payload["candidate_count"] == 1


def test_high_volume_stream_uses_its_own_baseline(tmp_path):
    # very loud stream: 200 per window normally (baseline 200); a 600 burst (3x)
    # clears the default min_score (0.5 == ratio 3) and is detected against the
    # stream's OWN baseline, not an absolute popularity threshold.
    recs = []
    for w in range(8):
        t = w * 5.0
        n = 600 if w == 4 else 200
        for i in range(n):
            recs.append(_rec(t + i * 0.001, ts_offset_ms=i))
    root = _write_jsonl(tmp_path, recs)
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.baseline == 200.0
    assert res.burst_window_count == 1
    assert len(res.candidates) == 1
    assert res.candidates[0].peak_ratio == 3.0


def test_zero_baseline_sparse_stream(tmp_path):
    # The pipeline derives relative time as (ts - min_ts)/1000, so these 5 events
    # (raw rel 10.0-10.4) collapse to rel 0.0-0.4 and fall in ONE 5s window.
    # Window 0 always starts at the earliest event, so a leading empty window
    # (and thus a zero median baseline with events present) cannot occur here.
    # Baseline = median([5]) = 5; ratio = 5/5 = 1.0 -> not above baseline -> no burst.
    recs = [_rec(10.0 + i * 0.1) for i in range(5)]
    root = _write_jsonl(tmp_path, recs)
    res = run_analysis(root, LIVE, window_size=5.0)
    assert res.baseline == 5.0
    assert res.burst_window_count == 0
    assert res.candidates == []
    # A true zero baseline only happens for an empty stream; the EPS guard in
    # burst.py keeps the ratio finite (no division-by-zero) when baseline == 0.
    from app.analysis.burst import burst_ratio
    assert burst_ratio(5, 0.0) == 5.0 / 1e-6


def test_candidates_json_reproducible_metadata(tmp_path):
    recs = [_rec(float(i) * 0.5) for i in range(20)]  # 2 per 5s window
    root = _write_jsonl(tmp_path, recs)
    run_analysis(root, LIVE, window_size=5.0,
                 params=CandidateParams(min_score=0.5, merge_gap=3.0, padding_before=4.0))
    payload = _read_candidates(root)
    for key in (
        "live_id", "window_size", "counting_policy", "record_count",
        "text_danmaku_count", "stream_duration", "baseline",
        "burst_window_count", "candidate_count", "parameters", "score_formula",
        "candidates",
    ):
        assert key in payload
    assert payload["window_size"] == 5.0
    assert payload["parameters"]["merge_gap"] == 3.0
    assert payload["parameters"]["padding_before"] == 4.0


def test_timeline_files_written(tmp_path):
    recs = [_rec(float(i)) for i in range(12)]
    root = _write_jsonl(tmp_path, recs)
    run_analysis(root, LIVE, window_size=5.0, window_sizes=[1.0, 5.0, 10.0])
    # impl writes timeline_{window:g}s.jsonl -> timeline_1s.jsonl etc.
    for label in ("1", "5", "10"):
        p = root / "processed" / LIVE / f"timeline_{label}s.jsonl"
        assert p.exists()
    # 5s timeline: events at 0..11s -> windows [0,5):5, [5,10):5, [10,15):2
    lines = (root / "processed" / LIVE / "timeline_5s.jsonl").read_text(encoding="utf-8").strip().splitlines()
    windows = [json.loads(l) for l in lines]
    assert [w["count"] for w in windows] == [5, 5, 2]
    assert all(set(w) == {"start", "end", "count"} for w in windows)


def test_missing_jsonl_raises(tmp_path):
    (tmp_path / "data" / "processed" / LIVE).mkdir(parents=True)
    try:
        run_analysis(tmp_path / "data", LIVE, window_size=5.0)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
