"""M6 orchestration tests.

Nothing here touches the network, a GPU, or the 626 MB source recording:

* stage executors are swapped through ``app.pipeline.stages.EXECUTORS`` -- the same
  seam M5 uses for ``extract_clip``;
* media is a placeholder file plus an explicit ``duration`` override, so ffprobe is
  never asked to read it;
* the adapter tests that are not stubbed drive the *real* M3A fake-backend and the real
  M4 pipeline against seeded artifacts, with only the ffmpeg-facing entry points
  (``run_clips``) replaced.

Every test asserts observable behavior: stage statuses, ``pipeline.json`` content,
files on disk, executor calls, exit codes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from helpers import run_standalone

import app.pipeline.stages as stages
from app.analysis.runner import candidates_path
from app.asr import ASRRange, audio as audio_mod, transcript
from app.clips.manifest import clips_manifest_path
from app.clips.plan import clip_filename
from app.highlights.pipeline import highlights_path
from app.pipeline import InvalidRequest, read_state, resolve_range, run_pipeline
from app.pipeline import timebase
from app.pipeline.status import STAGE_STATUSES, pipeline_status_path
from app.storage import fsutil, progress

LIVE = "m6-live"
RANGE_ID = "r0000"
BASE_MS = 1_786_273_788_000
SPANS: Tuple[Tuple[float, float], ...] = ((10.0, 30.0),)


# ---------------------------------------------------------------- seeding

def live_dir(root: Path) -> Path:
    return root / "processed" / LIVE


def _candidate(start: float, end: float, rank: int = 0) -> Dict[str, Any]:
    return {
        "start": start, "end": end, "duration": end - start,
        "peak_count": 12, "peak_ratio": 3.2, "total_count": 16,
        "score": 0.6 - rank * 0.01,
    }


def seed_danmaku(root: Path, *, done: bool = True) -> None:
    d = live_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "danmaku.jsonl").open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({
                "live_id": LIVE, "seq": i, "timestamp": BASE_MS + i * 1000,
                "relative_time": float(i), "payload_kind": 1, "text": "hi",
            }) + "\n")
    fsutil.write_json(progress.progress_path(root, LIVE),
                      {"live_id": LIVE, "done": done, "last_written_seq": 19,
                       "total": 20, "page_size": 2000})


def seed_candidates(root: Path, spans=SPANS, stream_duration: float = 100.0) -> None:
    fsutil.write_json(candidates_path(root, LIVE), {
        "live_id": LIVE,
        "stream_duration": stream_duration,
        "candidate_count": len(spans),
        "parameters": {"window_size": 5.0, "min_score": 0.5},
        "candidates": [_candidate(s, e, n) for n, (s, e) in enumerate(spans)],
    })


def seed_ranges(root: Path, specs=(("r0000", 5.0, 35.0),)) -> None:
    transcript.write_ranges(
        root, LIVE,
        [ASRRange(id=i, start=s, end=e) for i, s, e in specs],
        meta={"parameters": {"context_before": 60.0, "context_after": 60.0,
                             "merge_gap": 0.0}},
    )


def seed_audio(root: Path, ids: List[str], *, done: bool = True) -> None:
    d = audio_mod.audio_dir(root, LIVE)
    d.mkdir(parents=True, exist_ok=True)
    status = {}
    for rid in ids:
        path = audio_mod.audio_path(root, LIVE, rid)
        status[rid] = {"status": "done" if done else "error", "path": str(path)}
        if done:
            path.write_bytes(b"RIFF fake wav")
    audio_mod.write_audio_status(root, LIVE, status)


def seed_transcripts(root: Path, ids: List[str], backend: str = "fake") -> None:
    p = transcript.transcripts_path(root, LIVE)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rid in ids:
            f.write(json.dumps({
                "range_id": rid, "start": 5.0, "end": 35.0,
                "text": f"[fake 5.0-35.0] hello",
            }) + "\n")
    transcript.write_status(root, LIVE,
                            {rid: {"status": "done", "backend": backend} for rid in ids})


def seed_highlights(root: Path, spans=SPANS) -> None:
    candidates = []
    for n, (s, e) in enumerate(spans):
        row = _candidate(s, e, n)
        row.update({"rank": n, "transcript_text": "hello hello", "word_count": 2,
                    "unique_word_count": 1, "score_breakdown": {"danmaku": 0.4}})
        candidates.append(row)
    fsutil.write_json(highlights_path(root, LIVE), {
        "live_id": LIVE, "candidate_count": len(candidates),
        "meta": {"llm_adapter": "null"}, "candidates": candidates,
    })


def seed_clips(root: Path, spans=SPANS, status: str = "done") -> None:
    d = live_dir(root) / "clips"
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for n, (s, e) in enumerate(spans):
        out = d / clip_filename(n, s, e)
        if status == "done":
            out.write_bytes(b"fake mp4 bytes")
        entries.append({
            "candidate_id": f"r{n:02d}", "rank": n, "status": status,
            "clip_start": s, "clip_end": e,
            "output": str(out) if status == "done" else None,
        })
    fsutil.write_json(clips_manifest_path(root, LIVE), {
        "live_id": LIVE, "clip_count": len(entries), "meta": {}, "clips": entries,
    })


def seed_everything(root: Path, *, backend: str = "fake", spans=SPANS,
                    stream_duration: float = 100.0, with_clips: bool = True) -> None:
    ids = [f"r{i:04d}" for i in range(len(spans))]
    seed_danmaku(root)
    seed_candidates(root, spans, stream_duration)
    seed_ranges(root, [(rid, s, e) for rid, (s, e) in zip(ids, spans)])
    seed_audio(root, ids)
    seed_transcripts(root, ids, backend=backend)
    seed_highlights(root, spans)
    if with_clips:
        seed_clips(root, spans)


# ---------------------------------------------------------------- stubs

_MATERIALIZE = {
    "danmaku": lambda ctx: seed_danmaku(ctx.root),
    "progress": lambda ctx: fsutil.write_json(
        ctx.path("progress"), {"live_id": ctx.live_id, "done": True}),
    "candidates": lambda ctx: seed_candidates(ctx.root),
    "asr_ranges": lambda ctx: seed_ranges(ctx.root),
    "audio_status": lambda ctx: seed_audio(ctx.root, _range_ids(ctx)),
    "transcripts": lambda ctx: seed_transcripts(ctx.root, _range_ids(ctx),
                                                backend=stages.BACKEND_STATUS_NAME.get(
                                                    ctx.asr_backend, "fake")),
    "asr_status": lambda ctx: None,
    "highlights": lambda ctx: seed_highlights(ctx.root),
    "clips_manifest": lambda ctx: seed_clips(ctx.root),
    "clips_dir": lambda ctx: ctx.path("clips_dir").mkdir(parents=True, exist_ok=True),
}


def _range_ids(ctx: stages.StageContext) -> List[str]:
    ids = [r.id for r in transcript.read_ranges(ctx.root, ctx.live_id)]
    return ids or [RANGE_ID]


class Recorder:
    """Records which stubbed executors ran, with the context they saw."""

    def __init__(self) -> None:
        self.calls: List[str] = []
        self.contexts: Dict[str, stages.StageContext] = {}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Recorder calls={self.calls!r}>"


def _make_stub(name: str, rec: Recorder):
    def run(ctx: stages.StageContext) -> stages.StageOutcome:
        rec.calls.append(name)
        rec.contexts[name] = ctx
        for key in stages.SPEC_BY_NAME[name].produces:
            _MATERIALIZE[key](ctx)
        return stages.StageOutcome("ok", reason="stub", summary={"stubbed": name})
    return run


@pytest.fixture
def stub(monkeypatch) -> Recorder:
    """Replace every stage executor with a recorder that materializes its outputs."""
    rec = Recorder()
    for name in stages.STAGE_NAMES:
        monkeypatch.setitem(stages.EXECUTORS, name, _make_stub(name, rec))
    return rec


def explode(monkeypatch, name: str, exc: BaseException) -> None:
    def boom(ctx: stages.StageContext):
        raise exc
    monkeypatch.setitem(stages.EXECUTORS, name, boom)


def failing(monkeypatch, name: str, reason: str = "adapter reported failure") -> None:
    """Install an executor that *reports* failure the way a frozen adapter does.

    SPEC §15 keeps these two apart: a stage whose adapter returns a failed outcome is a
    stage failure (exit 3), while an exception escaping a stage is ``unexpected`` (exit 1).
    """
    monkeypatch.setitem(
        stages.EXECUTORS, name,
        lambda ctx: stages.StageOutcome("failed", reason=reason, error_class="stage_failed"),
    )


@pytest.fixture
def fake_ffmpeg(monkeypatch) -> None:
    """Pretend ffmpeg is on PATH for planning-only tests (nothing gets extracted)."""
    monkeypatch.setattr("app.clips.extract.ffmpeg_available", lambda *a, **k: True)


@pytest.fixture
def media(tmp_path) -> Path:
    p = tmp_path / "media.mp4"
    p.write_bytes(b"placeholder, never read")
    return p


def statuses(result: Dict[str, Any]) -> Dict[str, str]:
    return {row["stage"]: row["status"] for row in result["stages"]}


def record(result_path, name: str) -> Dict[str, Any]:
    doc = read_state(Path(result_path))
    return next(r for r in doc["stages"] if r["name"] == name)


# ============================================================ 1. basic execution

def test_minimal_complete_pipeline_succeeds(tmp_path, stub, fake_ffmpeg, media):
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="reference")
    assert stub.calls == list(stages.STAGE_NAMES)
    assert result["status"] == "ok"
    assert result["exit_code"] == 0
    assert result["counts"]["ok"] == 7
    assert (live_dir(tmp_path) / "pipeline.json").exists()


def test_stages_execute_in_registry_order(tmp_path, stub, fake_ffmpeg, media):
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="reference")
    assert stub.calls == ["fetch", "analyze-danmaku", "asr-ranges", "asr-audio",
                          "asr-transcribe", "analyze-highlights", "cut-clips"]


def test_fake_backend_disables_audio_but_not_transcription(tmp_path, stub,
                                                            fake_ffmpeg, media):
    """The dependency-free 'fake' backend needs no WAVs, so asr-audio is turned off."""
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    assert statuses(result)["asr-audio"] == "disabled"
    assert "asr-audio" not in stub.calls
    assert stub.calls == ["fetch", "analyze-danmaku", "asr-ranges", "asr-transcribe",
                          "analyze-highlights", "cut-clips"]


def test_stage_range_runs_only_the_contiguous_slice(tmp_path, stub, fake_ffmpeg, media):
    seed_everything(tmp_path)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="fake",
                          from_stage="analyze-highlights", to_stage="cut-clips")
    assert statuses(result)["fetch"] == "disabled"
    assert statuses(result)["asr-ranges"] == "disabled"
    assert statuses(result)["analyze-highlights"] == "skipped"
    assert statuses(result)["cut-clips"] == "skipped"
    assert all(r["reason"] == "outside --from-stage/--to-stage range"
               for r in result["stages"] if r["status"] == "disabled")
    assert not set(stub.calls) & set(stages.STAGE_NAMES[:5])


def test_resolve_range_rejects_unknown_stage_and_empty_window():
    assert resolve_range("asr-audio", "cut-clips") == ("asr-audio", "asr-transcribe",
                                                       "analyze-highlights", "cut-clips")
    with pytest.raises(InvalidRequest):
        resolve_range("nope")
    with pytest.raises(InvalidRequest):
        resolve_range("cut-clips", "fetch")


# ================================================================== 2. reuse

def test_existing_artifacts_are_reused(tmp_path, stub, fake_ffmpeg, media):
    seed_everything(tmp_path)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    assert stub.calls == []
    assert statuses(result) == {
        "fetch": "skipped", "analyze-danmaku": "skipped", "asr-ranges": "skipped",
        "asr-audio": "disabled", "asr-transcribe": "skipped",
        "analyze-highlights": "skipped", "cut-clips": "skipped",
    }
    assert result["exit_code"] == 0


def test_dry_run_reports_the_same_decisions_as_the_real_run(tmp_path, stub,
                                                            fake_ffmpeg, media):
    seed_everything(tmp_path)
    common = dict(video=media, duration=60.0, asr_backend="fake")
    dry = run_pipeline(tmp_path, LIVE, dry_run=True, **common)
    real = run_pipeline(tmp_path, LIVE, **common)
    to_status = {"skip": "skipped", "disable": "disabled", "block": "blocked"}
    rows = {row["stage"]: row for row in dry["plan"]}
    for row in real["stages"]:
        action = rows[row["stage"]]["action"]
        if action == "run":
            assert row["status"] in STAGE_STATUSES
        else:
            assert row["status"] == to_status[action], row
    assert stub.calls == []


def test_dry_run_writes_nothing(tmp_path, fake_ffmpeg, media):
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, dry_run=True)
    assert result["status"] == "dry_run"
    assert result["exit_code"] == 0
    assert not (live_dir(tmp_path) / "pipeline.json").exists()
    assert not (tmp_path / "processed").exists()
    assert not (tmp_path / "raw").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["media.mp4"]


def test_dry_run_surfaces_the_plan_warnings(tmp_path, fake_ffmpeg, media):
    seed_everything(tmp_path, backend="fake")
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="none", dry_run=True)
    rows = {row["stage"]: row for row in result["plan"]}
    assert any("will still be consumed by analyze-highlights" in w
               for w in rows["asr-transcribe"]["warnings"])
    assert any("will still be consumed by analyze-highlights" in w
               for w in result["warnings"])
    assert not (live_dir(tmp_path) / "pipeline.json").exists()


# ============================================================ 3. idempotency
def test_second_run_is_idempotent(tmp_path, stub, fake_ffmpeg, media):
    common = dict(video=media, duration=60.0, asr_backend="reference")
    first = run_pipeline(tmp_path, LIVE, **common)
    files_after_first = sorted(p.relative_to(tmp_path).as_posix()
                               for p in tmp_path.rglob("*") if p.is_file())
    stub.calls.clear()
    second = run_pipeline(tmp_path, LIVE, **common)
    files_after_second = sorted(p.relative_to(tmp_path).as_posix()
                                for p in tmp_path.rglob("*") if p.is_file())

    assert first["counts"]["ok"] == 7
    assert second["counts"]["ok"] == 0
    assert second["counts"]["skipped"] == 7
    assert stub.calls == []
    assert files_after_first == files_after_second
    assert second["exit_code"] == first["exit_code"] == 0


def test_rerun_creates_no_duplicate_clip_files(tmp_path, fake_ffmpeg, media):
    seed_everything(tmp_path)
    clips_dir = live_dir(tmp_path) / "clips"
    before = sorted(p.name for p in clips_dir.iterdir())
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    assert sorted(p.name for p in clips_dir.iterdir()) == before


def test_output_paths_are_deterministic(tmp_path, stub, fake_ffmpeg, media):
    common = dict(video=media, duration=60.0, asr_backend="fake")
    first = run_pipeline(tmp_path, LIVE, **common)
    second = run_pipeline(tmp_path, LIVE, **common)
    assert first["state_path"] == second["state_path"]
    assert first["artifacts"] == second["artifacts"]
    assert set(first["artifacts"]) >= {"candidates", "highlights", "clips_manifest"}
    assert Path(first["artifacts"]["highlights"]).parent == live_dir(tmp_path)


# ================================================================= 4. resume

def test_stage_failure_leaves_resumable_state(tmp_path, stub, monkeypatch,
                                              fake_ffmpeg, media):
    failing(monkeypatch, "analyze-highlights", "model exploded")
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="reference")

    assert statuses(result)["analyze-highlights"] == "failed"
    assert statuses(result)["cut-clips"] == "disabled"
    assert record(result["state_path"], "cut-clips")["reason"].startswith(
        "not attempted: stage 'analyze-highlights' is failed")
    assert result["status"] == "failed"
    assert result["exit_code"] == 3
    # everything that already succeeded is still on disk
    assert (live_dir(tmp_path) / "transcripts.jsonl").exists()
    assert stub.calls == ["fetch", "analyze-danmaku", "asr-ranges", "asr-audio",
                          "asr-transcribe"]


def test_rerun_resumes_from_the_already_successful_stages(tmp_path, stub, monkeypatch,
                                                          fake_ffmpeg, media):
    common = dict(video=media, duration=60.0, asr_backend="reference")
    failing(monkeypatch, "analyze-highlights", "model exploded")
    first = run_pipeline(tmp_path, LIVE, **common)
    assert first["exit_code"] == 3

    # only the failing stage's executor is repaired; every earlier artifact stays on disk
    monkeypatch.setitem(stages.EXECUTORS, "analyze-highlights",
                        _make_stub("analyze-highlights", stub))
    stub.calls.clear()
    second = run_pipeline(tmp_path, LIVE, **common)

    assert stub.calls == ["analyze-highlights", "cut-clips"]
    assert statuses(second)["fetch"] == "skipped"
    assert statuses(second)["asr-audio"] == "skipped"
    assert statuses(second)["asr-transcribe"] == "skipped"
    assert second["status"] == "ok"
    assert second["exit_code"] == 0


def test_raised_exception_is_unexpected_not_a_stage_failure(tmp_path, stub, monkeypatch,
                                                            fake_ffmpeg, media):
    """SPEC row 15: an exception no taxonomy name covers is 'unexpected' -> exit 1."""
    explode(monkeypatch, "analyze-highlights", RuntimeError("model exploded"))
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="reference")
    rec = record(result["state_path"], "analyze-highlights")
    assert rec["status"] == "failed"
    assert rec["error_class"] == "unexpected"
    assert "RuntimeError" in rec["reason"]
    assert result["exit_code"] == 1
    # the run document is still complete and truthful
    assert len(read_state(Path(result["state_path"]))["stages"]) == 7


def test_pipeline_state_is_written_after_every_stage(tmp_path, stub, monkeypatch,
                                                     fake_ffmpeg, media):
    seen: Dict[str, Any] = {}

    def peek(ctx: stages.StageContext) -> stages.StageOutcome:
        doc = read_state(pipeline_status_path(ctx.root, ctx.live_id))
        seen["stages"] = [(r["name"], r["status"]) for r in doc["stages"]]
        seen["run_status"] = doc["status"]
        for key in stages.SPEC_BY_NAME["analyze-highlights"].produces:
            _MATERIALIZE[key](ctx)
        return stages.StageOutcome("ok", reason="peek", summary={})

    monkeypatch.setitem(stages.EXECUTORS, "analyze-highlights", peek)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")

    assert [name for name, _ in seen["stages"]] == [
        "fetch", "analyze-danmaku", "asr-ranges", "asr-audio", "asr-transcribe"]
    assert seen["run_status"] == "running"
    assert statuses(result)["analyze-highlights"] == "ok"


def test_keyboard_interrupt_is_recorded_as_interrupted(tmp_path, stub, monkeypatch,
                                                       fake_ffmpeg, media):
    explode(monkeypatch, "cut-clips", KeyboardInterrupt())
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    assert statuses(result)["cut-clips"] == "failed"
    assert record(result["state_path"], "cut-clips")["error_class"] == "interrupted"
    assert result["status"] == "interrupted"
    assert result["exit_code"] == 130


def test_network_failure_is_classified_not_unexpected(tmp_path, stub, monkeypatch,
                                                      fake_ffmpeg, media):
    from app.api.http import HttpError
    explode(monkeypatch, "fetch", HttpError("danmaku api down"))
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="fake", from_stage="fetch", to_stage="fetch")
    rec = record(result["state_path"], "fetch")
    assert rec["error_class"] == "network"
    assert result["exit_code"] == 3
    assert result["status"] == "failed"


# ================================================================== 5. force

def test_force_reruns_selected_stages(tmp_path, stub, fake_ffmpeg, media):
    seed_everything(tmp_path)
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    assert stub.calls == []
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake",
                 from_stage="analyze-highlights", to_stage="cut-clips", force=True)
    assert stub.calls == ["analyze-highlights", "cut-clips"]
    assert stub.contexts["cut-clips"].force is True


def test_force_forwards_to_the_stage_that_owns_resume(tmp_path, stub, fake_ffmpeg, media):
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="reference")
    assert stub.contexts["asr-transcribe"].force is False
    stub.contexts.clear()
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="reference",
                 force=True)
    assert stub.contexts["asr-transcribe"].force is True
    assert stub.contexts["asr-audio"].force is True


def test_force_does_not_delete_unrelated_artifacts(tmp_path, stub, fake_ffmpeg, media):
    common = dict(video=media, duration=60.0, asr_backend="fake")
    run_pipeline(tmp_path, LIVE, **common)
    danmaku = live_dir(tmp_path) / "danmaku.jsonl"
    before = danmaku.read_bytes()
    run_pipeline(tmp_path, LIVE, force=True, **common)
    assert danmaku.read_bytes() == before
    assert danmaku.exists()


def test_fetch_never_truncates_unless_refetch_requested(tmp_path, monkeypatch,
                                                        fake_ffmpeg):
    """M1's destructive resume=False path stays behind --refetch only."""
    calls: List[bool] = []

    class FakeCollector:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, resume=False, **kwargs):
            calls.append(resume)

            class Stats:
                pages_fetched = 0
                pages_reused = 0
                records_written = 0
                total = 0
                done = True

                def to_dict(self):
                    return {"pages_fetched": 0}
            return Stats()

    monkeypatch.setattr("app.danmaku.collector.Collector", FakeCollector)
    seed_danmaku(tmp_path, done=False)
    kept = (live_dir(tmp_path) / "danmaku.jsonl").read_bytes()

    run_pipeline(tmp_path, LIVE, asr_backend="none", from_stage="fetch", to_stage="fetch")
    run_pipeline(tmp_path, LIVE, asr_backend="none", from_stage="fetch", to_stage="fetch",
                 refetch=True)
    assert calls == [True, False]
    assert (live_dir(tmp_path) / "danmaku.jsonl").read_bytes() == kept
    assert record(pipeline_status_path(tmp_path, LIVE), "fetch")["reason"].startswith(
        "--refetch")


def test_force_alone_does_not_recollection(tmp_path, stub, fake_ffmpeg):
    seed_danmaku(tmp_path, done=True)
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="fetch", to_stage="fetch", force=True)
    assert statuses(result)["fetch"] == "skipped"
    assert record(result["state_path"], "fetch")["warnings"] == [
        "--force does not re-collect danmaku: use --refetch (it rewrites danmaku.jsonl)"]
    assert stub.calls == []


# ====================================================== 6. dependency failures

def test_missing_upstream_artifact_blocks_with_the_producer_name(tmp_path, stub):
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="cut-clips", to_stage="cut-clips")
    rec = record(result["state_path"], "cut-clips")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "upstream_artifact_missing"
    assert "analyze-highlights" in rec["reason"]
    assert result["exit_code"] == 2
    assert stub.calls == []


def test_missing_live_data_is_its_own_class(tmp_path, stub):
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="analyze-danmaku", to_stage="analyze-danmaku")
    rec = record(result["state_path"], "analyze-danmaku")
    assert rec["error_class"] == "missing_live_data"
    assert result["exit_code"] == 2


def test_media_stage_requires_video_argument(tmp_path, stub):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_highlights(tmp_path)
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="cut-clips", to_stage="cut-clips")
    rec = record(result["state_path"], "cut-clips")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "video_required"
    assert result["exit_code"] == 2
    assert stub.calls == []


def test_nonexistent_video_blocks(tmp_path, stub, media):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_highlights(tmp_path)
    result = run_pipeline(tmp_path, LIVE, video=media.parent / "gone.mp4",
                          duration=60.0, asr_backend="none",
                          from_stage="cut-clips", to_stage="cut-clips")
    rec = record(result["state_path"], "cut-clips")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "video_not_found"
    assert result["exit_code"] == 2
    assert stub.calls == []


def test_missing_ffmpeg_blocks_before_any_cutting(tmp_path, stub, monkeypatch, media):
    seed_everything(tmp_path)
    monkeypatch.setattr("app.clips.extract.ffmpeg_available", lambda *a, **k: False)
    result = run_pipeline(tmp_path, LIVE, video=media, asr_backend="fake",
                          from_stage="cut-clips", to_stage="cut-clips")
    assert record(result["state_path"], "cut-clips")["error_class"] == "ffmpeg_missing"
    assert result["exit_code"] == 2


def test_no_valid_clips_is_a_stage_failure_not_success(tmp_path, monkeypatch,
                                                       fake_ffmpeg, media):
    seed_everything(tmp_path, with_clips=False)
    summary = {"clip_count": 0, "planned": 0, "done": 0, "failed": 0,
               "error": 0, "duplicate": 0, "skipped": 0, "manifest_path": "x"}
    monkeypatch.setattr("app.clips.pipeline.run_clips", lambda **kw: summary)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake",
                          from_stage="cut-clips", to_stage="cut-clips")
    rec = record(result["state_path"], "cut-clips")
    assert rec["status"] == "failed"
    assert rec["error_class"] == "no_valid_clips"
    assert result["exit_code"] == 3


def test_partial_clip_extraction_is_degraded(tmp_path, monkeypatch, fake_ffmpeg, media):
    seed_everything(tmp_path, with_clips=False)
    summary = {"clip_count": 3, "planned": 3, "done": 2, "failed": 1,
               "error": 1, "duplicate": 0, "skipped": 0, "manifest_path": "x"}
    monkeypatch.setattr("app.clips.pipeline.run_clips", lambda **kw: summary)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake",
                          from_stage="cut-clips", to_stage="cut-clips")
    rec = record(result["state_path"], "cut-clips")
    assert rec["status"] == "degraded"
    assert rec["error_class"] == "clip_extraction_partial"
    assert result["exit_code"] == 0
    assert result["status"] == "partial"


# ============================================================ 7. state shape

def test_state_is_internally_consistent(tmp_path, stub, monkeypatch, fake_ffmpeg, media):
    failing(monkeypatch, "asr-transcribe", "every range failed")
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0,
                          asr_backend="reference")
    doc = read_state(Path(result["state_path"]))

    assert [r["name"] for r in doc["stages"]] == list(stages.STAGE_NAMES)
    assert all(r["status"] in STAGE_STATUSES for r in doc["stages"])
    from app.pipeline.status import compute_counts
    assert doc["counts"] == compute_counts(doc["stages"])
    assert doc["counts"]["stages"] == 7
    assert doc["pipeline_version"] == 1
    assert doc["started_at"] and doc["finished_at"]
    assert doc["request"]["asr_backend"] == "reference"
    assert doc["request"]["force"] is False and doc["request"]["refetch"] is False
    assert doc["exit_code"] == 3


def test_state_records_input_and_output_fingerprints(tmp_path, stub, fake_ffmpeg, media):
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    rec = record(result["state_path"], "cut-clips")
    assert rec["inputs"]["highlights"]["exists"] is True
    assert rec["inputs"]["highlights"]["path"].endswith("highlights.json")
    assert rec["outputs"]["clips_manifest"]["files"] > 0
    assert rec["outputs"]["clips_dir"]["exists"] is True
    assert rec["summary"]["stubbed"] == "cut-clips"


def test_state_does_not_duplicate_business_data(tmp_path, stub, fake_ffmpeg, media):
    result = run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    doc = read_state(Path(result["state_path"]))
    text = json.dumps(doc)
    assert '"transcript_text"' not in text
    assert '"score_breakdown"' not in text
    assert "candidates" in doc["artifacts"]


def test_corrupt_state_reads_as_empty():
    assert read_state(Path("definitely/not/here.json")) == {}


# ============================================================ 8. stale inputs

def test_stale_upstream_is_reported_but_not_recomputed(tmp_path, stub, fake_ffmpeg):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_highlights(tmp_path)
    highlights = highlights_path(tmp_path, LIVE)
    os.utime(highlights, (1_700_000_000, 1_700_000_000))
    os.utime(candidates_path(tmp_path, LIVE), (1_700_000_600, 1_700_000_600))

    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="analyze-highlights", to_stage="analyze-highlights")
    rec = record(result["state_path"], "analyze-highlights")

    assert rec["status"] == "skipped"
    assert rec["stale_inputs"] is True
    assert any("candidates.json is newer than highlights.json" == w.split(";")[0]
               for w in rec["warnings"])
    assert "--force to recompute" in rec["warnings"][0]
    assert stub.calls == []
    assert result["exit_code"] == 0


def test_stale_stage_recomputes_only_when_forced(tmp_path, stub, fake_ffmpeg):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_highlights(tmp_path)
    os.utime(highlights_path(tmp_path, LIVE), (1_700_000_000, 1_700_000_000))
    run_pipeline(tmp_path, LIVE, asr_backend="none",
                 from_stage="analyze-highlights", to_stage="analyze-highlights",
                 force=True)
    assert stub.calls == ["analyze-highlights"]


# ============================================================== 9. time base

def test_alignment_unknown_when_evidence_missing(tmp_path):
    tb = timebase.probe(tmp_path, LIVE)
    assert tb["alignment"] == timebase.UNKNOWN
    assert tb["offset_seconds"] is None
    assert tb["canonical"] == timebase.CANONICAL
    assert tb["duration_source"] == "unavailable"


def test_partial_coverage_keeps_offset_null(tmp_path):
    seed_candidates(tmp_path, stream_duration=19646.561)
    tb = timebase.probe(tmp_path, LIVE, video=None, duration_override=7216.754688)
    assert tb["alignment"] == timebase.UNVERIFIED_PARTIAL
    assert tb["coverage_ratio"] == 0.3673
    assert tb["offset_seconds"] is None
    assert tb["policy"] == "no_silent_offset"
    assert "No offset was applied" in tb["alignment_evidence"]


def test_full_coverage_is_labelled_aligned(tmp_path):
    seed_candidates(tmp_path, stream_duration=100.0)
    tb = timebase.probe(tmp_path, LIVE, duration_override=100.2)
    assert tb["alignment"] == timebase.ALIGNED


def test_run_never_invents_an_offset(tmp_path, stub, fake_ffmpeg, media):
    seed_candidates(tmp_path, stream_duration=19646.561)
    result = run_pipeline(tmp_path, LIVE, video=media, duration=7216.754688,
                          asr_backend="none")
    doc = read_state(Path(result["state_path"]))
    assert doc["time_base"]["offset_seconds"] is None
    assert doc["time_base"]["alignment"] == "unverified_partial"
    assert doc["assurance"]["timeline_alignment_validated"] is False
    assert any("correspondence NOT proven" in w for w in doc["warnings"])


# ==================================================== 10. ASR backend / device

def test_none_backend_disables_the_asr_stages(tmp_path, stub):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    result = run_pipeline(tmp_path, LIVE, asr_backend="none")
    assert statuses(result) == {
        "fetch": "skipped", "analyze-danmaku": "skipped",
        "asr-ranges": "disabled", "asr-audio": "disabled",
        "asr-transcribe": "disabled", "analyze-highlights": "ok",
        "cut-clips": "blocked",
    }
    assert stub.calls == ["analyze-highlights"]
    assert record(result["state_path"], "asr-ranges")["reason"] == "asr_backend=none"
    assert result["asr"]["enabled"] is False
    assert result["exit_code"] == 2      # cut-clips still needs --video


def test_missing_transcripts_degrade_m4_without_failing(tmp_path):
    """The real M4 adapter runs: no transcripts is a degraded ranking, never a failure."""
    seed_everything(tmp_path)
    transcript.transcripts_path(tmp_path, LIVE).unlink()
    transcript.write_status(tmp_path, LIVE, {})
    highlights_path(tmp_path, LIVE).unlink()
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="analyze-highlights", to_stage="analyze-highlights")
    rec = record(result["state_path"], "analyze-highlights")
    assert rec["status"] == "degraded"
    assert rec["error_class"] == "no_transcripts"
    assert rec["summary"]["transcript_provenance"] == "absent"
    assert result["exit_code"] == 0


def test_saved_placeholder_transcripts_are_labelled(tmp_path):
    seed_everything(tmp_path, backend="fake")
    highlights_path(tmp_path, LIVE).unlink()
    result = run_pipeline(tmp_path, LIVE, asr_backend="none",
                          from_stage="analyze-highlights", to_stage="analyze-highlights")
    rec = record(result["state_path"], "analyze-highlights")
    assert rec["status"] == "degraded"
    assert rec["error_class"] == "placeholder_transcripts"
    assert rec["summary"]["transcript_provenance"] == "placeholder"
    assert any("plumbing evidence" in w for w in rec["warnings"])
    assert any("not ASR or highlight quality evidence" in w for w in result["warnings"])
    assert result["exit_code"] == 0


def test_fake_backend_plan_says_placeholder(tmp_path):
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    ctx = stages.StageContext(root=tmp_path, live_id=LIVE, selected=stages.STAGE_NAMES,
                              asr_backend="fake")
    plan = stages.plan_stage(ctx, stages.SPEC_BY_NAME["asr-transcribe"])
    assert plan.action == "run"
    assert "placeholder" in plan.reason


def test_real_fake_backend_chain_writes_placeholder_transcripts(tmp_path):
    """The M3A adapter for real: fake-backend output is placeholder text, degraded."""
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    result = run_pipeline(tmp_path, LIVE, from_stage="asr-ranges",
                          to_stage="asr-transcribe", asr_backend="fake")
    assert statuses(result)["asr-ranges"] == "ok"
    assert statuses(result)["asr-transcribe"] == "degraded"
    assert record(result["state_path"], "asr-transcribe")["error_class"] == \
        "placeholder_transcripts"
    ranges_doc = fsutil.read_json_dict(transcript.ranges_path(tmp_path, LIVE))
    assert list(ranges_doc) == ["live_id", "range_count", "parameters", "ranges"]
    assert ranges_doc["parameters"]["backend"] == "fake"
    text = transcript.transcripts_path(tmp_path, LIVE).read_text(encoding="utf-8")
    assert "[fake " in text
    assert result["asr"]["transcript_provenance"] == "placeholder"
    assert result["exit_code"] == 0


def test_requested_backend_mismatch_is_reported_not_rerun(tmp_path, stub, fake_ffmpeg):
    seed_everything(tmp_path, backend="fake")
    ctx = stages.StageContext(root=tmp_path, live_id=LIVE, selected=stages.STAGE_NAMES,
                              asr_backend="reference", video=None)
    plan = stages.plan_stage(ctx, stages.SPEC_BY_NAME["asr-transcribe"])
    assert plan.action == "skip"
    assert "produced by" in plan.reason


def test_qwen_cuda_unavailable_blocks_with_gpu_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "cuda_available",
                        lambda: (False, "cuda_not_available"))
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="cuda",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    rec = record(result["state_path"], "asr-transcribe")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "gpu_unavailable"
    assert rec["device_requested"] == "cuda"
    assert rec["device_used"] is None
    assert result["exit_code"] == 4


def test_qwen_without_torch_is_backend_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "cuda_available", lambda: (False, "torch_unavailable"))
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="cuda",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    rec = record(result["state_path"], "asr-transcribe")
    assert rec["error_class"] == "asr_backend_unavailable"
    assert result["exit_code"] == 3


def _qwen_result(**kw):
    from app.asr import ASRRunResult
    defaults = dict(live_id=LIVE, range_count=1, transcribed=1, transcript_segments=1)
    defaults.update(kw)
    return ASRRunResult(**defaults)


def _fake_qwen(root, live_id, **kwargs):
    """Stand-in for the frozen qwen connector: writes transcripts, reports success."""
    seed_transcripts(Path(root), [RANGE_ID], backend="qwen3-asr")
    return _qwen_result()


def test_explicit_cpu_asr_is_degraded_and_never_calls_it_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr("app.asr.qwen_backend.run_asr_from_qwen", _fake_qwen)
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="cpu",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    rec = record(result["state_path"], "asr-transcribe")
    assert rec["status"] == "degraded"
    assert rec["error_class"] == "cpu_asr"
    assert rec["device_requested"] == "cpu" and rec["device_used"] == "cpu"
    assert any("NOT CUDA validation" in w for w in rec["warnings"])
    assert result["assurance"]["cuda_validated"] is False
    assert result["exit_code"] == 0


def test_qwen_on_cuda_is_the_only_path_to_cuda_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "cuda_available", lambda: (True, "cuda_available"))
    monkeypatch.setattr("app.asr.qwen_backend.run_asr_from_qwen", _fake_qwen)
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="cuda",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    assert record(result["state_path"], "asr-transcribe")["status"] == "ok"
    assert result["assurance"]["cuda_validated"] is True
    assert not any("CUDA NOT validated" in w for w in result["warnings"])


def test_qwen_names_the_device_even_when_unspecified(tmp_path, monkeypatch):
    """M6 never leaves the device to the frozen backend's silent CPU preference."""
    seen: Dict[str, Any] = {}

    def spy(root, live_id, **kwargs):
        seen.update(kwargs)
        return _qwen_result()

    monkeypatch.setattr(stages, "cuda_available", lambda: (True, "cuda_available"))
    monkeypatch.setattr("app.asr.qwen_backend.run_asr_from_qwen", spy)
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    assert seen["device"] == "cuda"
    assert record(result["state_path"], "asr-transcribe")["device_requested"] == "cuda"


def test_qwen_failure_is_a_stage_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("app.asr.qwen_backend.run_asr_from_qwen",
                        lambda root, live_id, **kw: _qwen_result(failed=1,
                                                                 errors=["boom"]))
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    seed_audio(tmp_path, [RANGE_ID])
    result = run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="cpu",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    assert record(result["state_path"], "asr-transcribe")["error_class"] == \
        "asr_transcribe_failed"
    assert result["exit_code"] == 3


def test_unknown_backend_or_device_is_a_usage_error(tmp_path):
    with pytest.raises(InvalidRequest):
        run_pipeline(tmp_path, LIVE, asr_backend="siri")
    with pytest.raises(InvalidRequest):
        run_pipeline(tmp_path, LIVE, asr_backend="qwen3-asr", asr_device="tpu")


def test_device_flag_on_a_non_model_backend_blocks_the_stage(tmp_path):
    """No stage can honour it, so it is reported as a blocked request rather than run."""
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    result = run_pipeline(tmp_path, LIVE, asr_backend="fake", asr_device="cuda",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    rec = record(result["state_path"], "asr-transcribe")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "invalid_request"
    assert "qwen3-asr" in rec["reason"]
    assert result["exit_code"] == 2


def test_audio_backend_without_media_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "cuda_available", lambda: (True, "cuda_available"))
    seed_danmaku(tmp_path)
    seed_candidates(tmp_path)
    seed_ranges(tmp_path)
    result = run_pipeline(tmp_path, LIVE, asr_backend="reference",
                          from_stage="asr-transcribe", to_stage="asr-transcribe")
    rec = record(result["state_path"], "asr-transcribe")
    assert rec["status"] == "blocked"
    assert rec["error_class"] == "upstream_artifact_missing"
    assert "asr-audio" in rec["reason"]


# ================================================ 11. real M5 adapter wiring

def test_cut_clips_adapter_calls_m5_with_the_pipeline_options(tmp_path, monkeypatch,
                                                             fake_ffmpeg, media):
    seen: Dict[str, Any] = {}

    def fake_run_clips(**kw):
        seen.update(kw)
        return {"live_id": LIVE, "clip_count": 1, "planned": 1, "done": 1,
                "failed": 0, "error": 0, "duplicate": 0, "skipped": 0,
                "manifest_path": str(clips_manifest_path(tmp_path, LIVE))}

    monkeypatch.setattr("app.clips.pipeline.run_clips", fake_run_clips)
    seed_everything(tmp_path)
    ctx = stages.StageContext(root=tmp_path, live_id=LIVE, selected=stages.STAGE_NAMES,
                              video=media,
                              options={"pre_roll": 3.0, "post_roll": 4.0, "max_clips": 7,
                                       "min_clip_duration": 2.0, "accurate": True})
    outcome = stages.exec_cut_clips(ctx)
    assert outcome.status == "ok"
    assert seen["pre_roll"] == 3.0 and seen["post_roll"] == 4.0
    assert seen["max_clips"] == 7 and seen["min_duration"] == 2.0
    assert seen["accurate"] is True and seen["video"] == media
    assert seen["force"] is False


def test_analyze_highlights_adapter_uses_null_llm_by_default(tmp_path, monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_run_highlights(**kw):
        seen.update(kw)
        return {"live_id": LIVE, "candidate_count": 0, "transcript_segments_found": 0,
                "llm_used": "null", "highlights_path": str(highlights_path(tmp_path, LIVE))}

    monkeypatch.setattr("app.highlights.pipeline.run_highlights", fake_run_highlights)
    ctx = stages.StageContext(root=tmp_path, live_id=LIVE, selected=stages.STAGE_NAMES)
    outcome = stages.exec_analyze_highlights(ctx)
    assert seen["llm_adapter"] is None
    assert outcome.status == "degraded"      # no transcripts on disk
    assert outcome.error_class == "no_transcripts"


# ================================================== 12. registry / helpers

def test_registry_covers_every_stage_exactly_once():
    assert stages.STAGE_NAMES == (
        "fetch", "analyze-danmaku", "asr-ranges", "asr-audio", "asr-transcribe",
        "analyze-highlights", "cut-clips")
    assert set(stages.PRODUCER) >= {"candidates", "highlights", "clips_manifest"}
    assert stages.SPEC_BY_NAME["cut-clips"].requires == ("highlights",)
    assert stages.SPEC_BY_NAME["asr-audio"].needs_video is True
    assert set(stages.EXECUTORS) == set(stages.STAGE_NAMES)


def test_stage_statuses_are_a_closed_set():
    with pytest.raises(ValueError):
        from app.pipeline.status import stage_record
        stage_record("fetch", "succeeded")


def test_artifact_paths_reuse_the_frozen_helpers(tmp_path, stub, fake_ffmpeg, media):
    run_pipeline(tmp_path, LIVE, video=media, duration=60.0, asr_backend="fake")
    doc = read_state(pipeline_status_path(tmp_path, LIVE))
    assert doc["artifacts"]["candidates"] == str(candidates_path(tmp_path, LIVE))
    assert doc["artifacts"]["highlights"] == str(highlights_path(tmp_path, LIVE))
    assert doc["artifacts"]["clips_manifest"] == str(clips_manifest_path(tmp_path, LIVE))


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
