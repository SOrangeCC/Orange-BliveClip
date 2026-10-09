"""Tests for the analysis queue over recorded segments (``app.recording.analysis``).

Two kinds of test live here. Most of them inject a fake analyzer, which proves the queue's
own promises -- what gets picked up, what state gets written, what a crash leaves behind --
without any pipeline at all. One test deliberately lets the real :class:`PipelineAnalyzer`
run: it must fail honestly (missing danmaku) rather than reach for the network, and that
only holds because of the stage range it asks for.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from app.gui.core.jobs import JobCancelled, JobContext, JobEvent, JobRunner
from app.recording.analysis import (DEFAULT_FROM_STAGE, DEFAULT_TO_STAGE, AnalysisJob,
                                    PipelineAnalyzer, segment_key)
from app.recording.manifest import (MANIFEST_NAME, load_manifest, new_manifest)

ROOM = "90000001"
LIVE = "1a2b3c4d"


def _ctx():
    events: List[JobEvent] = []
    flag = threading.Event()
    return JobContext(name="analysis-test", _emit=events.append, _cancel=flag), events, flag


def _session(tmp_path: Path, *, live_id: Optional[str] = LIVE,
             rows: Optional[Dict[int, Dict[str, Any]]] = None):
    """A recording session folder with manifest rows and the files they point at."""
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM, live_id=live_id, segment_seconds=1200.0)
    seg_dir = folder / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for index, changes in sorted((rows or {}).items()):
        path = seg_dir / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * int(changes.pop("size", 4096)))
        manifest.upsert_segment(path, index=index, duration_seconds=1200.0, **changes)
    manifest.save()
    return manifest


class FakeAnalyzer:
    """A stand-in for the pipeline: records its calls and answers from ``verdicts``."""

    def __init__(self, *, ok: bool = True, fail: Optional[Callable[[str], bool]] = None,
                 raises: Optional[BaseException] = None,
                 on_call: Optional[Callable[[str], None]] = None) -> None:
        self.ok = ok
        self.fail = fail
        self.raises = raises
        self.on_call = on_call
        self.calls: List[List[Any]] = []

    def __call__(self, live_id: str, video: Path) -> Dict[str, Any]:
        self.calls.append([live_id, Path(video)])
        if self.on_call is not None:
            self.on_call(live_id)
        if self.raises is not None:
            raise self.raises
        ok = self.ok if self.fail is None else not self.fail(live_id)
        return {"ok": ok, "status": "ok" if ok else "partial",
                "exit_code": 0 if ok else 3,
                "detail": "" if ok else "analyze-danmaku blocked: no danmaku data",
                "artifacts": {"highlights": f"/tmp/{live_id}/highlights.json"} if ok else {}}


def statuses(manifest_path: Path) -> Dict[int, str]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {int(row["index"]): row["analysis_status"] for row in raw["segments"]}


def notes(manifest_path: Path) -> Dict[int, str]:
    """The verdict text: the analysis-owned column, not the recorder's ``notes``."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {int(row["index"]): row["analysis_notes"] for row in raw["segments"]}


def recorder_notes(manifest_path: Path) -> Dict[int, str]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {int(row["index"]): row["notes"] for row in raw["segments"]}


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------
def test_segment_key_prefers_the_live_id(tmp_path):
    manifest = _session(tmp_path)
    assert segment_key(manifest, 7) == f"{LIVE}-seg000007"


def test_segment_key_falls_back_to_the_room_when_no_live_id(tmp_path):
    manifest = _session(tmp_path, live_id=None)
    assert segment_key(manifest, 0) == f"{ROOM}-seg000000"


# ---------------------------------------------------------------------------
# the queue
# ---------------------------------------------------------------------------
def test_job_processes_every_complete_unanalyzed_segment(tmp_path):
    manifest = _session(tmp_path, rows={
        0: {"status": "complete"}, 1: {"status": "complete"}, 2: {"status": "complete"}})
    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert summary["processed"] == 3 and summary["analyzed"] == 3 and summary["failed"] == 0
    assert [call[0] for call in analyzer.calls] == [f"{LIVE}-seg000000", f"{LIVE}-seg000001",
                                                    f"{LIVE}-seg000002"]
    assert statuses(manifest.path) == {0: "analyzed", 1: "analyzed", 2: "analyzed"}


def test_job_skips_open_analyzed_and_failed_rows(tmp_path):
    manifest = _session(tmp_path, rows={
        0: {"status": "complete", "analysis_status": "analyzed"},
        1: {"status": "recording"},
        2: {"status": "incomplete"},
        3: {"status": "complete", "analysis_status": "failed"},
        4: {"status": "complete"}})
    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert [call[0] for call in analyzer.calls] == [f"{LIVE}-seg000004"]
    assert summary["remaining"] == []
    assert statuses(manifest.path) == {0: "analyzed", 1: "unanalyzed", 2: "unanalyzed",
                                       3: "failed", 4: "analyzed"}


def test_second_run_finds_nothing_to_do(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "complete"}})
    root = tmp_path / "data"
    first = FakeAnalyzer()
    AnalysisJob(manifest.path, root=root, analyzer=first).run(_ctx()[0])
    second = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=root, analyzer=second).run(_ctx()[0])

    assert len(first.calls) == 2
    assert second.calls == [] and summary["processed"] == 0


def test_limit_caps_the_queue(tmp_path):
    manifest = _session(tmp_path, rows={i: {"status": "complete"} for i in range(4)})
    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer,
                          limit=2).run(_ctx()[0])

    assert summary["processed"] == 2 and summary["remaining"] == [2, 3]
    assert len(analyzer.calls) == 2


def test_non_positive_limit_is_a_usage_error(tmp_path):
    manifest = _session(tmp_path)
    with pytest.raises(ValueError):
        AnalysisJob(manifest.path, root=tmp_path, limit=0)


# ---------------------------------------------------------------------------
# verdicts and failure states
# ---------------------------------------------------------------------------
def test_failure_records_why_and_the_queue_keeps_going(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "complete"}})
    analyzer = FakeAnalyzer(fail=lambda key: key.endswith("000000"))
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert summary["failed"] == 1 and summary["analyzed"] == 1
    assert statuses(manifest.path) == {0: "failed", 1: "analyzed"}
    assert "no danmaku data" in notes(manifest.path)[0]
    assert f"{LIVE}-seg000000" in notes(manifest.path)[0]


def test_an_analyzer_that_raises_is_a_failed_segment_not_a_failed_job(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    analyzer = FakeAnalyzer(raises=RuntimeError("pipeline exploded"))
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert summary["processed"] == 1 and summary["failed"] == 1
    assert statuses(manifest.path) == {0: "failed"}
    assert "RuntimeError: pipeline exploded" in notes(manifest.path)[0]


def test_missing_segment_file_is_reported_without_calling_the_pipeline(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "complete"}})
    manifest.resolve(manifest.get(0)).unlink()
    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert [call[0] for call in analyzer.calls] == [f"{LIVE}-seg000001"]
    assert statuses(manifest.path) == {0: "failed", 1: "analyzed"}
    assert "segment file is missing" in summary["runs"][0]["detail"]


def test_analyzing_state_is_visible_on_disk_while_the_pipeline_runs(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    seen = {}

    def peek(key):
        seen["during"] = statuses(manifest.path)[0]

    AnalysisJob(manifest.path, root=tmp_path / "data",
                analyzer=FakeAnalyzer(on_call=peek)).run(_ctx()[0])
    assert seen["during"] == "analyzing"


# ---------------------------------------------------------------------------
# interruption
# ---------------------------------------------------------------------------
def test_interrupted_row_is_put_back_not_marked_failed(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "complete"}})
    analyzer = FakeAnalyzer(raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(_ctx()[0])

    assert statuses(manifest.path) == {0: "unanalyzed", 1: "unanalyzed"}
    assert "interrupted" in notes(manifest.path)[0]


def test_a_cooperative_cancellation_is_not_recorded_as_a_verdict(tmp_path):
    """An analyzer that honours the cancel flag has answered nothing, so the row stays open.

    Before this, a :class:`JobCancelled` escaping the analyzer was swallowed by the
    "an analyzer that raised" branch and written as ``failed`` -- a stop that looked like a
    judgement, and a row the queue would never try again.
    """
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    ctx, _events, flag = _ctx()

    def cancel_mid_run(live_id: str, video: Path) -> Dict[str, Any]:
        flag.set()
        ctx.check_cancelled()                  # what a long stage does between work units
        return {"ok": True, "status": "ok", "exit_code": 0, "detail": "", "artifacts": {}}

    with pytest.raises(JobCancelled):
        AnalysisJob(manifest.path, root=tmp_path / "data",
                    analyzer=cancel_mid_run).run(ctx)

    assert statuses(manifest.path) == {0: "unanalyzed"}
    assert "interrupted before the pipeline answered" in notes(manifest.path)[0]


def test_rows_left_analyzing_by_a_dead_run_are_requeued(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete",
                                            "analysis_status": "analyzing"},
                                        1: {"status": "complete"}})
    analyzer = FakeAnalyzer()
    ctx, events, _flag = _ctx()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(ctx)

    assert summary["requeued"] == 1 and summary["processed"] == 2
    assert statuses(manifest.path) == {0: "analyzed", 1: "analyzed"}
    # The requeue is announced, and the row's final note is its verdict, not the recovery.
    assert any("put back in the queue" in e.message
               for e in events if e.kind == "log")


def test_cancellation_before_work_leaves_the_manifest_alone(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    ctx, _events, flag = _ctx()
    flag.set()
    analyzer = FakeAnalyzer()
    with pytest.raises(JobCancelled):
        AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(ctx)

    assert analyzer.calls == []
    assert statuses(manifest.path) == {0: "unanalyzed"}


def test_cancellation_between_segments_stops_the_queue(tmp_path):
    manifest = _session(tmp_path, rows={i: {"status": "complete"} for i in range(3)})
    _ctx_obj, _events, flag = _ctx()
    job = AnalysisJob(manifest.path, root=tmp_path / "data",
                      analyzer=FakeAnalyzer(on_call=lambda key: flag.set()))
    with pytest.raises(JobCancelled):
        job.run(_ctx_obj)

    assert statuses(manifest.path) == {0: "analyzed", 1: "unanalyzed", 2: "unanalyzed"}


# ---------------------------------------------------------------------------
# progress / runner wiring
# ---------------------------------------------------------------------------
def test_progress_events_are_monotonic_and_in_range(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "complete"}})
    ctx, events, _flag = _ctx()
    AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=FakeAnalyzer()).run(ctx)

    fractions = [e.progress for e in events if e.kind == "progress"]
    assert fractions == sorted(fractions)
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert fractions[-1] == 1.0


def test_runs_on_the_shared_job_runner(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    events: List[JobEvent] = []
    runner = JobRunner(on_event=events.append)
    handle = runner.start(AnalysisJob(manifest.path, root=tmp_path / "data",
                                      analyzer=FakeAnalyzer(), name="analysis-test"))
    assert handle.wait(timeout=30)
    kinds = [e.kind for e in events]

    assert kinds[0] == "started" and kinds[-1] == "finished"
    assert events[-1].result["analyzed"] == 1
    assert statuses(manifest.path) == {0: "analyzed"}


# ---------------------------------------------------------------------------
# the default analyzer: shape of the request, and honesty when data is absent
# ---------------------------------------------------------------------------
class CapturingPipeline:
    def __init__(self, summary: Dict[str, Any]) -> None:
        self.summary = summary
        self.calls: List[List[Any]] = []

    def __call__(self, root: Path, live_id: str, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append([root, live_id, kwargs])
        return self.summary


def test_pipeline_analyzer_asks_for_the_danmaku_range_only(tmp_path):
    pipeline = CapturingPipeline({"status": "ok", "exit_code": 0, "stages": [],
                                  "artifacts": {"highlights": "/h.json"}})
    analyzer = PipelineAnalyzer(tmp_path / "data", pipeline=pipeline)
    verdict = analyzer("90000001-seg000003", tmp_path / "segments" / "segment_000003.mkv")

    root, live_id, kwargs = pipeline.calls[0]
    assert (root, live_id) == (tmp_path / "data", "90000001-seg000003")
    assert kwargs == {
        "video": tmp_path / "segments" / "segment_000003.mkv",
        "from_stage": DEFAULT_FROM_STAGE, "to_stage": DEFAULT_TO_STAGE,
        "asr_backend": "none", "window_size": 5.0, "min_burst_score": 0.5,
    }
    assert kwargs["to_stage"] == "analyze-highlights", "cut-clips must stay out of the range"
    assert verdict == {"ok": True, "status": "ok", "exit_code": 0, "detail": "ok",
                       "artifacts": {"highlights": "/h.json"}}


def test_pipeline_analyzer_reports_the_stages_that_stopped_the_run(tmp_path):
    pipeline = CapturingPipeline({
        "status": "blocked", "exit_code": 2,
        "stages": [
            {"name": "fetch", "status": "disabled", "reason": "not selected"},
            {"name": "analyze-danmaku", "status": "blocked",
             "reason": "no danmaku data for live x and stage 'fetch' is not selected"},
        ],
        "artifacts": {}})
    verdict = PipelineAnalyzer(tmp_path, pipeline=pipeline)("x", tmp_path / "s.mkv")

    assert verdict["ok"] is False and verdict["exit_code"] == 2
    assert verdict["detail"] == ("analyze-danmaku blocked: no danmaku data for live x "
                                 "and stage 'fetch' is not selected")


def test_default_analyzer_fails_honestly_without_touching_the_network(tmp_path):
    """Real ``run_pipeline``, real stage registry: a segment with no danmaku must block.

    This is the property that makes the default safe to hand to a background job: the
    range excludes ``fetch``, so an unanalyzed recording cannot cause a live request.
    """
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    root = tmp_path / "data"
    summary = AnalysisJob(manifest.path, root=root).run(_ctx()[0])

    assert summary["analyzed"] == 0 and summary["failed"] == 1
    assert statuses(manifest.path) == {0: "failed"}
    assert "no danmaku data" in notes(manifest.path)[0]
    # fetch was never run, so nothing was collected and no mirror was asked for anything.
    assert not (root / "processed" / f"{LIVE}-seg000000" / "danmaku.jsonl").exists()


# ---------------------------------------------------------------------------
# handoff from the recorder
# ---------------------------------------------------------------------------
def test_analysis_queue_comes_from_the_recorder_manifest(tmp_path):
    """A manifest written by the recording side feeds this queue unchanged."""
    from test_recording import FakeBackend, _job  # shared recording fixtures

    folder = tmp_path / "rec"
    _job(folder, FakeBackend(folder / "segments", steps={2: 0, 3: 1}, exit_after=4)).run(
        _ctx()[0])
    manifest_path = folder / MANIFEST_NAME
    assert statuses(manifest_path) == {0: "unanalyzed", 1: "unanalyzed"}

    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest_path, root=tmp_path / "data", analyzer=analyzer).run(
        _ctx()[0])
    assert summary["processed"] == 2 and summary["analyzed"] == 2
    # This session never learned a live id, so its segments are namespaced by room.
    assert [call[0] for call in analyzer.calls] == [f"{ROOM}-seg000000", f"{ROOM}-seg000001"]
    assert [Path(call[1]).name for call in analyzer.calls] == ["segment_000000.mkv",
                                                              "segment_000001.mkv"]


# ---------------------------------------------------------------------------
# sharing the file with the recorder
# ---------------------------------------------------------------------------
def test_a_pass_does_not_publish_the_recorder_state_it_read_at_startup(tmp_path):
    """The other direction of the 2026-10-04 bug: an analysis save must not roll the
    recorder's own writes back.
    A pass reads the manifest once, then runs for as long as the pipeline likes. If it wrote
    its copy back whole, every segment the recorder closed or opened in that window would
    vanish from the file -- exactly the lost update the recorder side already tests for.
    """
    manifest = _session(tmp_path, rows={0: {"status": "complete"}, 1: {"status": "recording"}})
    seg_dir = manifest.folder / "segments"

    def record_more(key: str) -> None:
        """Stand in for a recorder polling while this pass runs, writing straight to disk."""
        live = load_manifest(manifest.path)
        live.mark_status(1, "complete", notes="closed by the segment muxer",
                         duration_seconds=60.0)
        third = seg_dir / "segment_000002.mkv"
        third.write_bytes(b"x" * 2048)
        live.upsert_segment(third, index=2, status="recording")
        live.status = "stopped"
        live.stopped_at = "2026-10-04T09:00:00+00:00"
        live.stop_reason = "the recorder finished"
        live.save()

    AnalysisJob(manifest.path, root=tmp_path / "data",
                analyzer=FakeAnalyzer(on_call=record_more)).run(_ctx()[0])

    after = load_manifest(manifest.path)
    assert after.get(0).analysis_status == "analyzed"          # this side's own work
    assert "seg000000" in after.get(0).analysis_notes
    assert after.get(1).status == "complete"                   # recorder's close survived
    assert after.get(1).duration_seconds == 60.0
    assert after.get(1).notes == "closed by the segment muxer"
    assert [s.index for s in after.segments] == [0, 1, 2]      # and so did the row it added
    assert after.get(2).status == "recording"
    assert (after.status, after.stop_reason) == ("stopped", "the recorder finished")


def test_an_analysis_save_and_a_recorder_save_keep_both_writes(tmp_path):
    """Two copies, one file: each save has to carry the other side's fields along with its own.

    This is the scenario the V0.3 brief calls first-class: A changes segment state, B changes
    analysis state, they happen close together, and the final document must show both.
    """
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM, live_id=LIVE)
    seg_dir = folder / "segments"
    seg_dir.mkdir(parents=True)
    first = seg_dir / "segment_000000.mkv"
    first.write_bytes(b"x" * 4096)
    manifest.upsert_segment(first, index=0)
    manifest.save()

    recorder = load_manifest(folder)          # the copy RecordingJob holds
    analyzer = load_manifest(folder)          # the copy AnalysisJob holds

    recorder.mark_status(0, "complete", notes="closed by a graceful stop",
                         duration_seconds=120.0)
    analyzer.mark_analysis(0, "analyzed", analysis_notes=f"{LIVE}-seg000000: done")
    recorder.save()                           # a stale whole-document write...
    analyzer.adopt_recording_state()
    analyzer.save()                           # ...has to be merged, not replaced

    after = load_manifest(folder)
    assert after.get(0).status == "complete"
    assert after.get(0).duration_seconds == 120.0
    assert after.get(0).notes == "closed by a graceful stop"
    assert after.get(0).analysis_status == "analyzed"
    assert after.get(0).analysis_notes == f"{LIVE}-seg000000: done"


def test_a_restart_keeps_verdicts_and_retries_only_the_interrupted_row(tmp_path):
    """The brief's restart case: 0 analyzed stays, 1 analyzing is retried, 2 is left alone."""
    manifest = _session(tmp_path, rows={
        0: {"status": "complete", "analysis_status": "analyzed"},
        1: {"status": "complete", "analysis_status": "analyzing"},
        2: {"status": "incomplete"},
    })
    analyzer = FakeAnalyzer()

    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(
        _ctx()[0])

    assert [call[0] for call in analyzer.calls] == [f"{LIVE}-seg000001"]
    assert summary["requeued"] == 1 and summary["processed"] == 1
    assert statuses(manifest.path) == {0: "analyzed", 1: "analyzed", 2: "unanalyzed"}
    after = load_manifest(manifest.path)
    assert after.get(2).status == "incomplete"          # an unfinished row stays unfinished
    assert recorder_notes(manifest.path)[2] == ""


def test_a_failed_row_is_retried_only_when_it_is_reopened_on_purpose(tmp_path):
    """Failure stays failure until someone decides otherwise -- the queue never forgets.

    ``failed`` is a recorded judgement, so a pass must not silently re-run it. Retrying is an
    explicit write of ``unanalyzed``, which is then an ordinary queue entry.
    """
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    root = tmp_path / "data"
    AnalysisJob(manifest.path, root=root, analyzer=FakeAnalyzer(ok=False)).run(_ctx()[0])

    quiet = FakeAnalyzer()
    second = AnalysisJob(manifest.path, root=root, analyzer=quiet).run(_ctx()[0])
    assert quiet.calls == [] and second["processed"] == 0
    assert statuses(manifest.path) == {0: "failed"}

    reopened = load_manifest(manifest.path)
    reopened.mark_analysis(0, "unanalyzed", analysis_notes="requeued by hand")
    reopened.save()
    retry = FakeAnalyzer()
    third = AnalysisJob(manifest.path, root=root, analyzer=retry).run(_ctx()[0])

    assert [call[0] for call in retry.calls] == [f"{LIVE}-seg000000"]
    assert third["analyzed"] == 1 and statuses(manifest.path) == {0: "analyzed"}


def test_the_queue_is_index_order_whatever_order_the_rows_were_written(tmp_path):
    """Determinism: a drain does not depend on how the recorder happened to append."""
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM, live_id=LIVE)
    seg_dir = folder / "segments"
    seg_dir.mkdir(parents=True)
    for index in (2, 0, 1):
        path = seg_dir / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * 4096)
        manifest.upsert_segment(path, index=index, status="complete")
    manifest.stop("done")
    manifest.save()

    analyzer = FakeAnalyzer()
    summary = AnalysisJob(manifest.path, root=tmp_path / "data", analyzer=analyzer).run(
        _ctx()[0])

    assert [call[0] for call in analyzer.calls] == [f"{LIVE}-seg000000", f"{LIVE}-seg000001",
                                                   f"{LIVE}-seg000002"]
    assert summary["processed"] == 3 and summary["remaining"] == []
    assert statuses(manifest.path) == {0: "analyzed", 1: "analyzed", 2: "analyzed"}
