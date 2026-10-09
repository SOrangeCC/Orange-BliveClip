"""M3A ASR infrastructure tests: range generation, merge, stream bounds,
determinism, transcript schema, and resume behavior. No model, no audio.

These are split into two tiers:
  * pure ``build_ranges`` tests (no filesystem)
  * full-pipeline ``run_asr`` tests using the dependency-free FakeASRBackend,
    which write real artifacts to a temp dir and exercise resume/reuse.
"""

from __future__ import annotations

import json

from helpers import run_standalone
from app.asr import (
    ASRRange,
    FakeASRBackend,
    build_ranges,
    run_asr,
)
from app.asr import transcript as t

LIVE = "asr-test"


# ---------------------------------------------------------------------------
# build_ranges: generation
# ---------------------------------------------------------------------------
def test_context_expands_around_candidate():
    # one candidate [100,110]; default 60/60 -> [40,170]
    ranges = build_ranges([(100.0, 110.0)])
    assert len(ranges) == 1
    r = ranges[0]
    assert r.start == 40.0 and r.end == 170.0
    assert abs(r.duration - 130.0) < 1e-9
    assert r.id == "r0000"


def test_context_zero_gives_candidate_itself():
    ranges = build_ranges([(100.0, 110.0)], context_before=0, context_after=0)
    assert ranges[0].start == 100.0 and ranges[0].end == 110.0


def test_asymmetric_context():
    # 10s before, 30s after [100,110] -> [90,140]
    ranges = build_ranges([(100.0, 110.0)], context_before=10, context_after=30)
    assert ranges[0].start == 90.0 and ranges[0].end == 140.0


# ---------------------------------------------------------------------------
# build_ranges: stream boundary clamping
# ---------------------------------------------------------------------------
def test_clamped_at_stream_start():
    # candidate [5,15], context 60 -> [ -55,75 ] -> lower clamped to 0 -> [0,75]
    ranges = build_ranges([(5.0, 15.0)])
    assert ranges[0].start == 0.0 and ranges[0].end == 75.0


def test_clamped_at_stream_end():
    # stream ends at 50; candidate [40,45], context 60/60 -> [ -20,105 ] -> [0,50]
    ranges = build_ranges([(40.0, 45.0)], stream_end=50.0)
    assert ranges[0].start == 0.0 and ranges[0].end == 50.0


def test_range_fully_outside_stream_dropped():
    # stream ends at 10; candidate [50,60] with no context -> clamps to empty -> dropped
    ranges = build_ranges([(50.0, 60.0)], context_before=0, context_after=0, stream_end=10.0)
    assert ranges == []


# ---------------------------------------------------------------------------
# build_ranges: overlap / adjacency merging (no duplicate audio)
# ---------------------------------------------------------------------------
def test_overlapping_ranges_merge():
    # two candidates whose expanded ranges overlap -> one range
    # c1 [0,10] -> [-60,70] ; c2 [50,60] -> [-10,120] ; overlap -> [0,120] (start clamped)
    ranges = build_ranges([(0.0, 10.0), (50.0, 60.0)], stream_end=200.0)
    assert len(ranges) == 1
    assert ranges[0].start == 0.0 and ranges[0].end == 120.0


def test_adjacent_contiguous_ranges_merge_with_gap():
    # c1 [0,5]->[-60,65]; c2 [60,70]->[0,130]; gap = 0-65 <0 -> actually overlap
    # Use merge_gap to merge a *gap*: c1 [0,5] ctx0 -> [0,5]; c2 [20,25] ctx0 -> [20,25];
    # gap 15 <= merge_gap 15 -> merge -> [0,25]
    ranges = build_ranges([(0.0, 5.0), (20.0, 25.0)],
                          context_before=0, context_after=0, merge_gap=15.0)
    assert len(ranges) == 1
    assert ranges[0].start == 0.0 and ranges[0].end == 25.0


def test_large_gap_keeps_ranges_separate():
    # same as above but gap 15 > merge_gap 10 -> two ranges
    ranges = build_ranges([(0.0, 5.0), (20.0, 25.0)],
                          context_before=0, context_after=0, merge_gap=10.0)
    assert len(ranges) == 2
    assert ranges[0].start == 0.0 and ranges[0].end == 5.0
    assert ranges[1].start == 20.0 and ranges[1].end == 25.0


def test_default_merge_gap_zero_only_merges_overlap():
    # gap of exactly 0 (contiguous) with default merge_gap 0 -> merges (s <= prev_end + 0)
    ranges = build_ranges([(0.0, 10.0), (10.0, 20.0)],
                          context_before=0, context_after=0)
    assert len(ranges) == 1
    assert ranges[0].start == 0.0 and ranges[0].end == 20.0


def test_accepts_dicts_and_candidate_like_objects():
    class C:
        def __init__(self, s, e):
            self.start, self.end = s, e
    ranges = build_ranges([{"start": 100, "end": 110}, C(100.0, 110.0), (100.0, 110.0)],
                          context_before=0, context_after=0)
    # all three identical -> merge to one
    assert len(ranges) == 1
    assert ranges[0].start == 100.0 and ranges[0].end == 110.0


def test_zero_span_interval_dropped():
    # a zero-span interval has no audio to transcribe -> dropped
    ranges = build_ranges([(5.0, 5.0), (0.0, 10.0)],
                          context_before=0, context_after=0)
    assert len(ranges) == 1
    assert ranges[0].start == 0.0 and ranges[0].end == 10.0


def test_reversed_interval_normalized():
    # a reversed interval is interpreted as [min, max] rather than silently lost
    ranges = build_ranges([(20.0, 10.0)], context_before=0, context_after=0)
    assert len(ranges) == 1
    assert ranges[0].start == 10.0 and ranges[0].end == 20.0


def test_negative_context_rejected():
    import pytest
    with pytest.raises(ValueError):
        build_ranges([(0.0, 5.0)], context_before=-1.0)
    with pytest.raises(ValueError):
        build_ranges([(0.0, 5.0)], merge_gap=-1.0)


# ---------------------------------------------------------------------------
# build_ranges: determinism
# ---------------------------------------------------------------------------
def test_deterministic_regardless_of_input_order():
    a = build_ranges([(300.0, 310.0), (10.0, 20.0), (150.0, 160.0)])
    b = build_ranges([(10.0, 20.0), (150.0, 160.0), (300.0, 310.0)])
    c = build_ranges([(150.0, 160.0), (300.0, 310.0), (10.0, 20.0)])
    assert [r.to_dict() for r in a] == [r.to_dict() for r in b] == [r.to_dict() for r in c]
    # ids stable across runs
    assert [r.id for r in a] == [r.id for r in b]


def test_to_dict_roundtrip_types():
    r = build_ranges([(10.0, 20.0)], context_before=0, context_after=0)[0]
    d = r.to_dict()
    assert set(d) == {"id", "start", "end", "duration"}
    assert isinstance(d["id"], str)
    assert isinstance(d["start"], float)


# ---------------------------------------------------------------------------
# run_asr: transcript schema + persistence (FakeASRBackend, no model)
# ---------------------------------------------------------------------------
def _write_candidates(root, candidates, stream_duration=200.0):
    live_dir = root / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "live_id": LIVE,
        "candidate_count": len(candidates),
        "stream_duration": stream_duration,
        "candidates": [
            {"start": s, "end": e, "duration": e - s,
             "peak_count": 1, "peak_ratio": 3.0, "total_count": 1, "score": 0.6}
            for s, e in candidates
        ],
    }
    (live_dir / "candidates.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_asr_writes_ranges_and_transcript(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    res = run_asr(root, LIVE, FakeASRBackend())
    assert res.ok
    assert res.range_count == 1
    assert res.transcribed == 1
    # ranges artifact exists and matches build_ranges output
    ranges = t.read_ranges(root, LIVE)
    assert len(ranges) == 1
    assert ranges[0].start == 40.0 and ranges[0].end == 170.0
    # transcript: one segment per range, absolute times offset by range start
    segs = t.read_transcripts(root, LIVE)
    assert len(segs) == 1
    s = segs[0]
    # required schema fields
    assert {"start", "end", "text", "range_id", "index"} <= set(s)
    # fake segment spans the whole range [0,dur] relative -> absolute [40,170]
    assert abs(s["start"] - 40.0) < 1e-6
    assert abs(s["end"] - 170.0) < 1e-6
    assert s["text"]
    assert s["range_id"] == "r0000"
    assert s["index"] == 0
    # raw ASR output stored separately, verbatim
    raw = t.read_raw(root, LIVE, "r0000")
    assert raw["backend"] == "fake"
    assert "segments" in raw  # native output kept separate from transcripts.jsonl
    # status marks it done
    st = t.read_status(root, LIVE)
    assert st["r0000"]["status"] == "done"


def test_run_asr_deterministic_artifacts(tmp_path):
    root = tmp_path
    _write_candidates(root, [(10.0, 20.0), (500.0, 510.0)], stream_duration=1000.0)
    r1 = run_asr(root, LIVE, FakeASRBackend())
    a = t.read_transcripts(root, LIVE)
    b_ranges = t.read_ranges(root, LIVE)
    # recompute ranges independently -> identical
    from app.asr import build_ranges as br
    expect = br([(10.0, 20.0), (500.0, 510.0)], 1000.0, 60.0, 60.0, 0.0)
    assert [x.to_dict() for x in b_ranges] == [x.to_dict() for x in expect]
    assert r1.range_count == 2
    assert r1.transcript_segments == 2
    assert a[0]["start"] < a[1]["start"]  # chronological


# ---------------------------------------------------------------------------
# run_asr: resume / reuse / retry / interruption-safety
# ---------------------------------------------------------------------------
def test_resume_skips_done_ranges(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    first = run_asr(root, LIVE, FakeASRBackend())
    assert first.transcribed == 1
    # second pass: model must NOT run again (no duplicate audio processing)
    second = run_asr(root, LIVE, FakeASRBackend())
    assert second.skipped_done == 1
    assert second.transcribed == 0
    # transcript still has exactly one segment (no duplication)
    assert len(t.read_transcripts(root, LIVE)) == 1


def test_reuse_valid_raw_without_rerunning_model(tmp_path):
    """Crash between writing raw and marking done -> reuse raw, no model call."""
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    # Simulate: raw written, transcript + status NOT (crash right after write_raw)
    b = FakeASRBackend()
    rng = build_ranges([(100.0, 110.0)], 1000.0, 60.0, 60.0, 0.0)[0]
    t.write_raw(root, LIVE, rng.id, b.transcribe(_audio(rng)))
    # Now resume: raw exists, not done -> re-normalize from raw, model not run
    res = run_asr(root, LIVE, FakeASRBackend())
    assert res.reused_raw == 1
    assert res.transcribed == 0
    assert res.ok
    assert len(t.read_transcripts(root, LIVE)) == 1


def test_failed_range_is_recorded_and_retried(tmp_path):
    """A range that errors is recorded, left retryable, and retried on next pass."""
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)

    class Flaky(FakeASRBackend):
        name = "flaky"
        def __init__(self):
            self.calls = 0
        def transcribe(self, audio):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return super().transcribe(audio)

    flaky = Flaky()
    first = run_asr(root, LIVE, flaky)
    assert first.failed == 1
    assert not first.ok
    assert first.errors and "r0000" in first.errors[0]
    # status says error, no transcript yet
    assert t.read_status(root, LIVE)["r0000"]["status"] == "error"
    assert t.read_transcripts(root, LIVE) == []

    # Next pass with a healthy backend retries the failed range
    second = run_asr(root, LIVE, FakeASRBackend())
    assert second.failed == 0
    assert second.transcribed == 1
    assert len(t.read_transcripts(root, LIVE)) == 1


def test_interrupt_safety_status_consistent_after_partial(tmp_path):
    """If we process a subset and stop, status reflects exactly what's done."""
    root = tmp_path
    _write_candidates(root, [(10.0, 20.0), (500.0, 510.0)], stream_duration=1000.0)
    # Manually process only the first range to simulate an interruption.
    b = FakeASRBackend()
    ranges = build_ranges([(10.0, 20.0), (500.0, 510.0)], 1000.0, 60.0, 60.0, 0.0)
    r0 = ranges[0]
    raw = b.transcribe(_audio(r0))
    t.write_raw(root, LIVE, r0.id, raw)
    for i, seg in enumerate(b.normalize(raw)):
        t.append_transcript(root, LIVE, {
            "range_id": r0.id, "index": i,
            "start": round(r0.start + seg["start"], 3),
            "end": round(r0.start + seg["end"], 3),
            "text": seg["text"],
        })
    t.write_status(root, LIVE, {r0.id: {"status": "done"}})
    # Resume: only the untouched range is transcribed
    res = run_asr(root, LIVE, FakeASRBackend())
    assert res.skipped_done == 1
    assert res.transcribed == 1
    assert len(t.read_transcripts(root, LIVE)) == 2


def test_missing_candidates_raises(tmp_path):
    import pytest
    (tmp_path / "processed" / LIVE).mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        run_asr(tmp_path, LIVE, FakeASRBackend())


def test_empty_candidates_no_ranges(tmp_path):
    root = tmp_path
    _write_candidates(root, [], stream_duration=100.0)
    res = run_asr(root, LIVE, FakeASRBackend())
    assert res.range_count == 0
    assert res.transcribed == 0
    assert t.read_ranges(root, LIVE) == []
    assert t.read_transcripts(root, LIVE) == []


def _audio(rng):
    from app.asr.backend import AudioRef
    return AudioRef(source="x", start=rng.start, end=rng.end)


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
