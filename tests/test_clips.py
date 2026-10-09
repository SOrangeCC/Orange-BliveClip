"""M5 clip generation tests: candidate validation, clamping, padding, invalid
/ duplicate / overlapping candidates, missing inputs, manifest generation,
deterministic naming, FFmpeg invocation/error handling, and real clip
extraction on a small generated fixture.

Pure unit tests run without ffmpeg (via the extraction seam in
``app.clips.plan`` + pipeline's error capture); ffmpeg-dependent integration
tests are guarded and skipped gracefully when ffmpeg is absent.

The real source MP4 is never touched: every ffmpeg test generates a tiny
lavfi fixture inside ``tmp_path``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from helpers import run_standalone
from app.clips.extract import build_clip_ffmpeg_args, extract_clip, ffprobe_duration
from app.clips.manifest import clips_manifest_path
from app.clips.plan import ClipPlan, clip_filename, plan_clips
from app.clips.pipeline import run_clips
from app.cli.main import build_parser

LIVE = "clips-test"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cand(start: float, end: float, rank: int = 1, score: float = 0.9, **extra) -> dict:
    c = {
        "start": start,
        "end": end,
        "duration": end - start,
        "score": score,
        "rank": rank,
        "transcript_text": "hello world",
        "word_count": 2,
        "unique_word_count": 2,
        "score_breakdown": {"danmaku": 0.9, "transcript": 0.0, "concentration": 0.0, "total": score},
    }
    c.update(extra)
    return c


def _write_highlights(root: Path, candidates: list, stream_duration: float = 600.0) -> Path:
    live_dir = root / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "live_id": LIVE,
        "candidate_count": len(candidates),
        "meta": {},
        "candidates": candidates,
    }
    p = live_dir / "highlights.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    # Also write candidates.json so pipeline uses stream_duration instead of ffprobe.
    cpath = live_dir / "candidates.json"
    cpath.write_text(json.dumps({"stream_duration": stream_duration}), encoding="utf-8")
    return p


def _write_video(root: Path, name: str = "source.mp4", content: bytes = b"FAKEVIDEO") -> Path:
    v = root / name
    v.write_bytes(content)
    return v


def _stub_extract_ok(video, start, end, out_path, **kwargs) -> None:
    """Deterministic stub extraction: writes a tiny non-empty mp4-ish file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"FAKECLIP")


def _stub_extract_fail(video, start, end, out_path, **kwargs) -> None:
    raise RuntimeError("ffmpeg exit 1: simulated failure")


class _CountingExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, video, start, end, out_path, **kwargs):
        self.calls.append((start, end, str(out_path)))
        _stub_extract_ok(video, start, end, out_path)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _generate_video_with_audio(out_path: Path, duration: float = 10.0,
                               sample_rate: int = 16000) -> None:
    """Create a tiny video+audio fixture via ffmpeg's lavfi sources."""
    import subprocess
    args = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
        "-f", "lavfi", "-i", f"color=c=black:s=64x64:d={duration}:r=1",
        "-shortest",
        "-acodec", "aac", "-ar", str(sample_rate), "-ac", "1",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg fixture generation failed: {proc.stderr.decode('utf-8', 'replace')[:300]}"
        )


# ---------------------------------------------------------------------------
# 1-4. candidate validation / clamping / padding / invalid candidates
# ---------------------------------------------------------------------------
def test_valid_candidate_pads_and_plans():
    plans = plan_clips([_cand(10.0, 20.0, rank=1)], 600.0)
    assert len(plans) == 1
    p = plans[0]
    assert p.status == "planned"
    # pre_roll 2.0 / post_roll 2.0 by default
    assert p.clip_start == 8.0
    assert p.clip_end == 22.0
    assert p.duration == 14.0


def test_clamping_to_source_bounds():
    # Start before 0 and end beyond duration -> both clamped.
    plans = plan_clips([_cand(1.0, 599.0, rank=1)], 600.0, pre_roll=5.0, post_roll=5.0)
    p = plans[0]
    assert p.status == "planned"
    assert p.clip_start == 0.0
    assert p.clip_end == 600.0


def test_negative_start_rejected_when_no_room():
    # pre_roll pushes below 0 but clamping rescues it (start=0 after clamp).
    plans = plan_clips([_cand(1.0, 5.0, rank=1)], 600.0, pre_roll=2.0)
    assert plans[0].status == "planned"
    assert plans[0].clip_start == 0.0


def test_invalid_candidate_entirely_past_end():
    plans = plan_clips([_cand(700.0, 720.0, rank=1)], 600.0, pre_roll=0.0, post_roll=0.0)
    p = plans[0]
    assert p.status == "error"
    assert p.error == "starts_after_end"


def test_invalid_candidate_reversed_window():
    plans = plan_clips([_cand(50.0, 40.0, rank=1)], 600.0, pre_roll=0.0, post_roll=0.0)
    p = plans[0]
    assert p.status == "error"
    assert p.error == "empty_window"


def test_invalid_candidate_too_short():
    plans = plan_clips([_cand(50.0, 50.5, rank=1)], 600.0, pre_roll=0.0, post_roll=0.0,
                       min_duration=1.0)
    p = plans[0]
    assert p.status == "error"
    assert p.error == "too_short"


def test_unknown_duration_skips_upper_clamp():
    # No duration known -> cannot clamp upper bound; still valid.
    plans = plan_clips([_cand(10.0, 20.0, rank=1)], None)
    assert plans[0].status == "planned"
    assert plans[0].clip_end == 22.0


# ---------------------------------------------------------------------------
# 5. duplicate candidates
# ---------------------------------------------------------------------------
def test_duplicate_candidates_first_kept():
    # Identical raw windows with identical pads -> identical padded windows.
    cands = [
        _cand(10.0, 20.0, rank=1),
        _cand(10.0, 20.0, rank=2),
    ]
    plans = plan_clips(cands, 600.0)
    assert plans[0].status == "planned"
    assert plans[1].status == "duplicate"
    assert plans[1].error == "duplicate_window"
    # Rounding tolerance: a sub-millisecond offset still counts as a duplicate.
    cands2 = [
        _cand(10.0, 20.0, rank=1),
        _cand(10.0000001, 20.0, rank=2),
    ]
    plans2 = plan_clips(cands2, 600.0)
    assert plans2[1].status == "duplicate"


def test_duplicate_detection_after_clamping():
    # Different raw starts clamp to the same 0 lower bound; same end.
    cands = [
        _cand(0.5, 3.0, rank=1),
        _cand(0.9, 3.0, rank=2),
    ]
    plans = plan_clips(cands, 100.0, pre_roll=1.0, post_roll=1.0)
    assert plans[0].status == "planned"
    assert plans[0].clip_start == 0.0
    assert plans[0].clip_end == 4.0
    assert plans[1].status == "duplicate"


# ---------------------------------------------------------------------------
# 6. overlapping candidates (allowed)
# ---------------------------------------------------------------------------
def test_overlapping_candidates_both_planned():
    cands = [
        _cand(10.0, 20.0, rank=1),
        _cand(15.0, 25.0, rank=2),  # overlaps but not identical
    ]
    plans = plan_clips(cands, 600.0)
    assert plans[0].status == "planned"
    assert plans[1].status == "planned"


# ---------------------------------------------------------------------------
# max_clips gating
# ---------------------------------------------------------------------------
def test_max_clips_gate():
    cands = [_cand(10.0 * i, 10.0 * i + 5.0, rank=i + 1) for i in range(5)]
    plans = plan_clips(cands, 600.0, max_clips=2)
    assert [p.status for p in plans] == ["planned", "planned", "skipped", "skipped", "skipped"]


def test_max_clips_does_not_consume_duplicates():
    # A duplicate does not consume a max_clips slot.
    cands = [
        _cand(10.0, 20.0, rank=1),
        _cand(10.0, 20.0, rank=2),  # duplicate of rank 1
        _cand(50.0, 60.0, rank=3),
    ]
    plans = plan_clips(cands, 600.0, max_clips=2)
    assert plans[0].status == "planned"
    assert plans[1].status == "duplicate"
    assert plans[2].status == "planned"


# ---------------------------------------------------------------------------
# deterministic naming
# ---------------------------------------------------------------------------
def test_clip_filename_deterministic():
    assert clip_filename(1, 123.0, 145.0) == "r01_s000123_e000145.mp4"
    assert clip_filename(12, 8.0, 22.0) == "r12_s000008_e000022.mp4"
    # Same inputs -> same name.
    assert clip_filename(3, 10.0, 20.0) == clip_filename(3, 10.0, 20.0)
    # Truncation of fractional seconds.
    assert clip_filename(1, 123.9, 145.9) == "r01_s000123_e000145.mp4"


# ---------------------------------------------------------------------------
# 7. missing input files
# ---------------------------------------------------------------------------
def test_missing_highlights(tmp_path: Path):
    video = _write_video(tmp_path)
    try:
        run_clips(tmp_path, LIVE, video)
    except FileNotFoundError as e:
        assert "highlights.json" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError for missing highlights.json")


def test_missing_source_video(tmp_path: Path):
    _write_highlights(tmp_path, [_cand(10.0, 20.0, rank=1)])
    try:
        run_clips(tmp_path, LIVE, tmp_path / "nope.mp4")
    except FileNotFoundError as e:
        assert "source video" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError for missing source video")


# ---------------------------------------------------------------------------
# 8. manifest generation (pipeline with stub extractor via error capture)
# ---------------------------------------------------------------------------
def test_pipeline_manifest_schema(tmp_path: Path, monkeypatch=None):
    """Full pipeline with a monkeypatched extractor -> manifest schema check."""
    import app.clips.pipeline as pl

    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [
        _cand(10.0, 20.0, rank=1, score=0.95),
        _cand(100.0, 110.0, rank=2, score=0.85),
    ])
    counting = _CountingExtractor()
    orig = pl.extract_clip
    pl.extract_clip = counting
    try:
        res = pl.run_clips(tmp_path, LIVE, video)
    finally:
        pl.extract_clip = orig

    assert res["done"] == 2
    assert res["failed"] == 0

    mpath = clips_manifest_path(tmp_path, LIVE)
    assert mpath.exists()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["live_id"] == LIVE
    assert manifest["clip_count"] == 2
    meta = manifest["meta"]
    for key in ("source_video", "source_duration", "duration_source", "pre_roll",
                "post_roll", "min_duration", "max_clips", "mode", "highlights_path"):
        assert key in meta, f"meta missing {key}"
    assert meta["duration_source"] == "candidates.json"
    assert meta["mode"] == "copy"

    for entry in manifest["clips"]:
        for key in ("candidate_id", "rank", "score", "requested_start", "requested_end",
                    "clip_start", "clip_end", "duration", "actual_duration", "status",
                    "mode", "output", "error"):
            assert key in entry, f"clip entry missing {key}"
        assert entry["status"] == "done"
        # M4 passthrough fields present, not recomputed
        assert entry["transcript_text"] == "hello world"
        assert "score_breakdown" in entry
    r1 = manifest["clips"][0]
    assert r1["candidate_id"] == "r01"
    assert r1["clip_start"] == 8.0
    assert r1["clip_end"] == 22.0
    assert r1["output"].endswith(".mp4")
    assert Path(r1["output"]).name == "r01_s000008_e000022.mp4"


def test_pipeline_failure_recorded_not_fatal(tmp_path: Path):
    """A failing extraction is captured in the manifest; run continues."""
    import app.clips.pipeline as pl

    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [
        _cand(10.0, 20.0, rank=1),
        _cand(100.0, 110.0, rank=2),
    ])
    calls = {"n": 0}

    def flaky(video, start, end, out_path, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("ffmpeg exit 1: simulated failure")
        _stub_extract_ok(video, start, end, out_path)

    orig = pl.extract_clip
    pl.extract_clip = flaky
    try:
        res = pl.run_clips(tmp_path, LIVE, video)
    finally:
        pl.extract_clip = orig

    assert res["done"] == 1
    assert res["failed"] == 1
    manifest = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
    statuses = [c["status"] for c in manifest["clips"]]
    assert statuses == ["error", "done"]
    assert "simulated failure" in manifest["clips"][0]["error"]
    # No partial .tmp.part left behind on failure.
    clips_dir = tmp_path / "processed" / LIVE / "clips"
    assert not any(p.name.endswith(".tmp.part") for p in clips_dir.iterdir())


def test_summary_status_counts_close_to_clip_count(tmp_path: Path):
    """Every candidate is accounted for exactly once in the run summary.

    done + error + duplicate + skipped == clip_count, and `failed` (extraction
    failures only) is a subset of `error` (which also holds validation rejections).
    """
    import app.clips.pipeline as pl

    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [
        _cand(10.0, 20.0, rank=1),      # -> done
        _cand(700.0, 720.0, rank=2),    # validation rejection (past 600s source)
        _cand(10.0, 20.0, rank=3),      # duplicate of rank 1
        _cand(100.0, 110.0, rank=4),    # extraction failure
    ])

    def extractor(video, start, end, out_path, **kwargs):
        if abs(start - 98.0) < 1e-9:  # rank 4's padded window 98-112
            raise RuntimeError("ffmpeg exit 1: simulated failure")
        _stub_extract_ok(video, start, end, out_path)

    orig = pl.extract_clip
    pl.extract_clip = extractor
    try:
        res = pl.run_clips(tmp_path, LIVE, video)
    finally:
        pl.extract_clip = orig

    assert res["clip_count"] == 4
    assert res["done"] == 1
    assert res["error"] == 2      # 1 validation + 1 extraction failure
    assert res["failed"] == 1     # subset of error
    assert res["duplicate"] == 1
    assert res["skipped"] == 0
    assert res["done"] + res["error"] + res["duplicate"] + res["skipped"] == res["clip_count"]
    assert res["failed"] <= res["error"]


def test_pipeline_empty_candidates(tmp_path: Path):
    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [])
    res = run_clips(tmp_path, LIVE, video)
    assert res["clip_count"] == 0
    manifest = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
    assert manifest["clips"] == []


def test_pipeline_resume_skips_existing(tmp_path: Path):
    """Existing non-empty output + not force -> skipped as done (resume)."""
    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [_cand(10.0, 20.0, rank=1)])
    clips_dir = tmp_path / "processed" / LIVE / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    (clips_dir / "r01_s000008_e000022.mp4").write_bytes(b"FAKECLIP")

    counting = _CountingExtractor()
    import app.clips.pipeline as pl
    orig = pl.extract_clip
    pl.extract_clip = counting
    try:
        res = pl.run_clips(tmp_path, LIVE, video)
    finally:
        pl.extract_clip = orig
    assert res["done"] == 1
    assert len(counting.calls) == 0  # extractor never called


def test_pipeline_force_reextracts(tmp_path: Path):
    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [_cand(10.0, 20.0, rank=1)])
    clips_dir = tmp_path / "processed" / LIVE / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    (clips_dir / "r01_s000008_e000022.mp4").write_bytes(b"OLD")

    counting = _CountingExtractor()
    import app.clips.pipeline as pl
    orig = pl.extract_clip
    pl.extract_clip = counting
    try:
        res = pl.run_clips(tmp_path, LIVE, video, force=True)
    finally:
        pl.extract_clip = orig
    assert res["done"] == 1
    assert len(counting.calls) == 1


def test_pipeline_source_video_untouched(tmp_path: Path):
    """The source video bytes are identical before and after a run."""
    video = _write_video(tmp_path, content=b"ORIGINALBYTES12345")
    before = video.read_bytes()
    _write_highlights(tmp_path, [_cand(10.0, 20.0, rank=1)])
    import app.clips.pipeline as pl
    orig = pl.extract_clip
    pl.extract_clip = _stub_extract_ok
    try:
        pl.run_clips(tmp_path, LIVE, video)
    finally:
        pl.extract_clip = orig
    assert video.read_bytes() == before


# ---------------------------------------------------------------------------
# 9. deterministic output naming across reruns
# ---------------------------------------------------------------------------
def test_deterministic_output_naming_across_reruns(tmp_path: Path):
    video = _write_video(tmp_path)
    _write_highlights(tmp_path, [_cand(10.0, 20.0, rank=1)])
    import app.clips.pipeline as pl
    orig = pl.extract_clip
    pl.extract_clip = _stub_extract_ok
    try:
        pl.run_clips(tmp_path, LIVE, video)
        m1 = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
        pl.run_clips(tmp_path, LIVE, video, force=True)
        m2 = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
    finally:
        pl.extract_clip = orig
    assert [c["output"] for c in m1["clips"]] == [c["output"] for c in m2["clips"]]
    assert Path(m1["clips"][0]["output"]).name == "r01_s000008_e000022.mp4"


# ---------------------------------------------------------------------------
# 10. FFmpeg invocation / error handling
# ---------------------------------------------------------------------------
def test_build_args_copy_mode_shape():
    args = build_clip_ffmpeg_args(Path("in.mp4"), 8.0, 22.0, Path("out.mp4"))
    # -ss before -i
    assert args.index("-ss") < args.index("-i")
    # -t with duration, not -to
    assert args[args.index("-t") + 1] == "14.0"
    assert "-to" not in args
    # stream copy
    assert "-c" in args and args[args.index("-c") + 1] == "copy"
    # output last
    assert args[-1] == "out.mp4"
    assert args[0] == "ffmpeg"
    assert "-nostdin" in args


def test_build_args_reencode_mode():
    args = build_clip_ffmpeg_args(Path("in.mp4"), 0.0, 5.0, Path("out.mp4"), mode="reencode")
    assert "libx264" in args
    assert "aac" in args
    assert "-c:v" in args and "-c:a" in args


def test_build_args_rejects_bad_window():
    try:
        build_clip_ffmpeg_args(Path("in.mp4"), 5.0, 5.0, Path("out.mp4"))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for zero-duration window")


def test_extract_clip_rejects_negative_start(tmp_path: Path):
    try:
        extract_clip(Path("in.mp4"), -1.0, 5.0, tmp_path / "o.mp4")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative start")


def test_extract_clip_cleans_temp_on_failure(tmp_path: Path):
    """Non-zero ffmpeg exit -> RuntimeError, no .tmp.part left behind."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"not a real video")
    out = tmp_path / "out.mp4"
    try:
        extract_clip(src, 0.0, 2.0, out)
    except RuntimeError as e:
        assert "ffmpeg exit" in str(e)
    else:
        raise AssertionError("expected RuntimeError from ffmpeg failure")
    assert not out.exists()
    assert not (tmp_path / "out.mp4.tmp.part").exists()


# ---------------------------------------------------------------------------
# ffprobe duration
# ---------------------------------------------------------------------------
def test_ffprobe_duration_of_fixture(tmp_path: Path):
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "in.mp4"
    _generate_video_with_audio(src, duration=6.0)
    d = ffprobe_duration(src)
    assert d is not None
    assert 5.5 <= d <= 6.5


def test_ffprobe_duration_garbage_file(tmp_path: Path):
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"garbage")
    assert ffprobe_duration(src) is None


# ---------------------------------------------------------------------------
# duration provenance: the file being cut is authoritative
# ---------------------------------------------------------------------------
def test_probe_duration_wins_over_declared_stream_duration(tmp_path: Path):
    """M2's stream_duration can be longer than a partial recording.

    Clamping must use the probed duration of the file actually being cut;
    otherwise a past-EOF candidate passes validation and ffmpeg silently
    produces a near-empty clip that gets reported as done.
    """
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "source.mp4"
    _generate_video_with_audio(src, duration=10.0)
    _write_highlights(tmp_path, [
        _cand(500.0, 510.0, rank=1),  # past EOF of the 10s file
        _cand(2.0, 5.0, rank=2),      # inside the file
    ], stream_duration=600.0)

    res = run_clips(tmp_path, LIVE, src, pre_roll=0.0, post_roll=0.0)

    manifest = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
    assert manifest["meta"]["duration_source"] == "ffprobe"
    assert manifest["meta"]["source_duration"] == pytest.approx(10.0, abs=0.5)
    assert [c["status"] for c in manifest["clips"]] == ["error", "done"]
    assert manifest["clips"][0]["error"] == "starts_after_end"
    assert res["done"] == 1
    clip = tmp_path / "processed" / LIVE / "clips" / "r02_s000002_e000005.mp4"
    assert clip.exists()
    done = manifest["clips"][1]
    # Measured length is reported and, being keyframe-aligned, contains the window.
    assert done["actual_duration"] is not None
    assert 3.0 <= done["actual_duration"] <= 10.0


# ---------------------------------------------------------------------------
# 11. successful clip extraction on a small generated fixture
# ---------------------------------------------------------------------------
def test_real_clip_extraction(tmp_path: Path):
    """Real ffmpeg: cut [2, 5] from a 10s fixture -> valid mp4 with audio."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "source.mp4"
    _generate_video_with_audio(src, duration=10.0)
    out = tmp_path / "clip.mp4"
    extract_clip(src, 2.0, 5.0, out, mode="copy")
    assert out.exists()
    assert out.stat().st_size > 0
    d = ffprobe_duration(out)
    assert d is not None
    # Stream copy is keyframe-aligned: the output always CONTAINS the requested
    # window (so d >= 3.0), and may extend back to the preceding keyframe, bounded
    # by the full fixture length (10.0). Frame-accurate boundaries are the
    # re-encode path's job (see test_real_clip_extraction_reencode_accurate).
    assert 3.0 <= d <= 10.0, f"copy clip must contain the window, got {d:.3f}s"
    # Audio preserved: ffprobe reports an audio stream.
    import subprocess
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.returncode == 0
    assert b"audio" in proc.stdout.lower()


def test_real_clip_extraction_reencode_accurate(tmp_path: Path):
    """Real ffmpeg re-encode: boundaries are frame-accurate (~3.0s)."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "source.mp4"
    _generate_video_with_audio(src, duration=10.0)
    out = tmp_path / "clip.mp4"
    extract_clip(src, 2.0, 5.0, out, mode="reencode")
    assert out.exists()
    d = ffprobe_duration(out)
    assert d is not None
    assert 2.8 <= d <= 3.2, f"expected ~3s, got {d:.3f}s"


def test_real_pipeline_end_to_end(tmp_path: Path):
    """Real ffmpeg: full run_clips pipeline on a generated fixture."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "source.mp4"
    _generate_video_with_audio(src, duration=30.0)
    _write_highlights(tmp_path, [
        _cand(5.0, 10.0, rank=1, score=0.95),
        _cand(20.0, 25.0, rank=2, score=0.85),
    ], stream_duration=30.0)

    res = run_clips(tmp_path, LIVE, src, pre_roll=1.0, post_roll=1.0)
    assert res["done"] == 2
    assert res["failed"] == 0

    clips_dir = tmp_path / "processed" / LIVE / "clips"
    files = sorted(p.name for p in clips_dir.iterdir() if p.suffix == ".mp4")
    assert files == ["r01_s000004_e000011.mp4", "r02_s000019_e000026.mp4"]
    for f in files:
        assert (clips_dir / f).stat().st_size > 0

    manifest = json.loads(clips_manifest_path(tmp_path, LIVE).read_text(encoding="utf-8"))
    assert all(c["status"] == "done" for c in manifest["clips"])
    # Measured lengths are recorded; keyframe alignment can overshoot the plan.
    assert all(c["actual_duration"] is not None for c in manifest["clips"])
    assert all(c["actual_duration"] >= c["duration"] - 0.2 for c in manifest["clips"])
    # Source untouched.
    assert src.exists()


def test_real_pipeline_rerun_idempotent(tmp_path: Path):
    """Real ffmpeg: second run skips existing clips (resume semantics)."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    src = tmp_path / "source.mp4"
    _generate_video_with_audio(src, duration=30.0)
    _write_highlights(tmp_path, [_cand(5.0, 10.0, rank=1)], stream_duration=30.0)

    first = run_clips(tmp_path, LIVE, src)
    assert first["done"] == 1
    second = run_clips(tmp_path, LIVE, src)
    assert second["done"] == 1
    assert second["planned"] == 0


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------
def test_cli_cut_clips_defaults():
    parser = build_parser()
    args = parser.parse_args(["cut-clips", "--live-id", "x", "--video", "v.mp4"])
    assert args.live_id == "x"
    assert args.video == "v.mp4"
    assert args.pre_roll == 2.0
    assert args.post_roll == 2.0
    assert args.max_clips == 10
    assert args.min_duration == 1.0
    assert args.duration is None
    assert args.accurate is False
    assert args.force is False


def test_cli_cut_clips_overrides():
    parser = build_parser()
    args = parser.parse_args([
        "cut-clips", "--live-id", "x", "--video", "v.mp4",
        "--pre-roll", "5", "--post-roll", "3", "--max-clips", "3",
        "--min-duration", "2", "--duration", "3600", "--accurate", "--force",
    ])
    assert args.pre_roll == 5.0
    assert args.post_roll == 3.0
    assert args.max_clips == 3
    assert args.min_duration == 2.0
    assert args.duration == 3600.0
    assert args.accurate is True
    assert args.force is True


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
