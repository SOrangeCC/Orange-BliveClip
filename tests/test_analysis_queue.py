"""Tests for the V0.3 orchestration layer (``app.recording.queue``).

The queue owns exactly one thing: the loop that keeps a live session's closed segments fed to
:class:`~app.recording.analysis.AnalysisJob`, without ever holding the recorder. So these
tests drive the loop by hand (an injected ``sleeper`` instead of a wall clock) except the two
that need a real thread -- the stop-in-flight case and the case that proves a stalled
analysis cannot stall a recording.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.gui.core.jobs import JobCancelled, JobEvent, JobRunner
from app.recording.job import RecordingJob
from app.recording.manifest import load_manifest
from app.recording.queue import (DEFAULT_POLL_SECONDS, QueueError, QueueStatus, AnalysisQueue)

from test_analysis_job import FakeAnalyzer, _ctx, _session, notes, statuses
from test_recording import FakeBackend, _resolver


def _queue(folder: Path, *, analyzer: FakeAnalyzer, tmp_path: Path, **kwargs) -> AnalysisQueue:
    kwargs.setdefault("poll_seconds", 0.01)
    kwargs.setdefault("sleeper", lambda seconds: None)
    return AnalysisQueue(folder, root=tmp_path / "data", analyzer=analyzer, **kwargs)


# ---------------------------------------------------------------------------
# one pass
# ---------------------------------------------------------------------------
def test_a_pass_analyzes_everything_closed_and_touches_nothing_else(tmp_path):
    manifest = _session(tmp_path, rows={
        0: {"status": "complete"},
        1: {"status": "complete", "analysis_status": "analyzed"},
        2: {"status": "recording"},
    })
    analyzer = FakeAnalyzer()
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path)
    ctx, events, _flag = _ctx()

    result = queue.pass_once(ctx)

    assert [call[0] for call in analyzer.calls] == [f"{manifest.live_id}-seg000000"]
    assert result["processed"] == 1 and result["analyzed"] == 1
    assert statuses(queue.manifest_path) == {0: "analyzed", 1: "analyzed", 2: "unanalyzed"}
    assert result["session_status"] == "recording"      # the recorder is still live
    assert result["drained"] is False                   # so the loop must not exit
    assert [event.kind for event in events][0] == "log"


def test_a_pass_waits_honestly_when_there_is_no_manifest_yet(tmp_path):
    queue = AnalysisQueue(tmp_path / "not-opened-yet", root=tmp_path,
                          analyzer=FakeAnalyzer(), sleeper=lambda s: None)
    ctx, events, _flag = _ctx()

    result = queue.pass_once(ctx)

    assert result["pending"] == [] and result["drained"] is False
    assert any("no manifest" in event.message for event in events)
    status = queue.status()
    # A hand-run pass reports what it saw without inventing a lifecycle state for a queue
    # that was never started.
    assert status.state == "idle" and status.manifest is None and not status.pending


def test_a_recording_session_is_never_declared_drained(tmp_path):
    """The loop must keep watching while the recorder is still writing, however empty it is."""
    manifest = _session(tmp_path)               # status "recording", no rows
    queue = _queue(manifest.folder, analyzer=FakeAnalyzer(), tmp_path=tmp_path)
    ctx, _events, _flag = _ctx()

    assert queue.pass_once(ctx)["drained"] is False


def test_a_queue_waiting_for_its_run_ignores_a_previous_finished_manifest(tmp_path):
    """The resume race: a queue started for a recording that has not written its manifest yet
    must not read the *previous* run's ``stopped`` file as this session's ending, or every
    segment the new recorder is about to close would be abandoned unanalyzed."""
    manifest = _session(tmp_path, rows={0: {"status": "complete", "analysis_status": "analyzed"}})
    manifest.status = "stopped"
    manifest.save()
    analyzer = FakeAnalyzer()
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path,
                   expect_recording=True)
    ctx, _events, _flag = _ctx()

    assert queue.pass_once(ctx)["drained"] is False, "that stopped file is not this session"

    live = load_manifest(queue.manifest_path)
    live.status = "recording"
    second = live.folder / "segments" / "segment_000001.mkv"
    second.write_bytes(b"x" * 4096)
    live.upsert_segment(second, index=1, duration_seconds=1200.0, status="complete")
    live.save()
    assert queue.pass_once(ctx)["drained"] is False
    assert analyzer.calls and queue._saw_recording is True

    finished = load_manifest(queue.manifest_path)
    finished.status = "stopped"
    finished.save()
    assert queue.pass_once(ctx)["drained"] is True


def test_a_queue_over_an_already_finished_session_still_drains_at_once(tmp_path):
    """``expect_recording`` is opt-in: catching up on a session that ended is the default."""
    manifest = _session(tmp_path, rows={0: {"status": "complete", "analysis_status": "analyzed"}})
    manifest.status = "stopped"
    manifest.save()
    queue = _queue(manifest.folder, analyzer=FakeAnalyzer(), tmp_path=tmp_path)
    ctx, _events, _flag = _ctx()

    assert queue.expect_recording is False
    assert queue.pass_once(ctx)["drained"] is True


def test_a_recording_that_comes_and_goes_between_passes_ends_its_queue(tmp_path):
    """The other half of ``expect_recording``: a queue may never see the session live.

    Found by the V0.4 GUI test on 2026-10-04 -- a recorder that started, closed one segment
    and stopped inside one queue interval left a queue watching that folder forever, because
    nothing ever told it the recording was over. The controller's
    :meth:`AnalysisQueue.recording_finished` is that message, and it is authoritative: it
    means no more segments will appear, not that the work is done.
    """
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    manifest.status = "stopped"
    manifest.save()
    analyzer = FakeAnalyzer()
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path,
                   expect_recording=True)
    ctx, _events, _flag = _ctx()

    assert queue.pass_once(ctx)["drained"] is False        # still the guard, not a leak
    queue.recording_finished()
    result = queue.pass_once(ctx)

    assert analyzer.calls, "the signal is not a stop: the closed segment is still analyzed"
    assert statuses(queue.manifest_path) == {0: "analyzed"}
    assert queue._saw_recording is False
    assert result["drained"] is True


def test_a_finished_recording_ends_a_queue_that_never_found_a_manifest(tmp_path):
    """An empty folder can be waited on only while a recording might still write it."""
    queue = AnalysisQueue(tmp_path / "gone", root=tmp_path, analyzer=FakeAnalyzer(),
                          sleeper=lambda s: None, expect_recording=True)
    ctx, _events, _flag = _ctx()

    assert queue.pass_once(ctx)["drained"] is False
    queue.recording_finished()
    assert queue.pass_once(ctx)["drained"] is True


def test_an_analyzing_row_left_by_a_dead_run_is_requeued_and_retried(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete", "analysis_status": "analyzing"}})
    analyzer = FakeAnalyzer()
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path)
    ctx, events, _flag = _ctx()

    result = queue.pass_once(ctx)

    assert result["requeued"] == 1 and result["processed"] == 1
    assert statuses(queue.manifest_path)[0] == "analyzed"
    assert any("put back in the queue" in event.message for event in events)


def test_a_failed_segment_stays_failed_and_is_not_retried(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    analyzer = FakeAnalyzer(ok=False)
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path)
    ctx, _events, _flag = _ctx()

    queue.pass_once(ctx)
    first_calls = len(analyzer.calls)
    result = queue.pass_once(ctx)

    assert first_calls == 1 and len(analyzer.calls) == 1   # no repeat work
    assert statuses(queue.manifest_path)[0] == "failed"
    assert result["processed"] == 0
    assert "no danmaku data" in notes(queue.manifest_path)[0]


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------
def test_the_loop_returns_by_itself_once_the_session_is_done(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    manifest.stop("test finished")
    manifest.save()
    waits: List[float] = []
    analyzer = FakeAnalyzer()
    queue = _queue(manifest.folder, analyzer=analyzer, tmp_path=tmp_path,
                   sleeper=waits.append)

    summary = queue.run(_ctx()[0])

    assert summary["state"] == "drained" and waits == []      # never even waited
    assert summary["processed"] == 1 and summary["pending"] == []
    assert queue.status().state == "drained"


def test_the_loop_keeps_watching_while_the_recording_is_running(tmp_path):
    manifest = _session(tmp_path)
    waits: List[float] = []
    ctx, _events, flag = _ctx()

    def sleeper(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            flag.set()                       # the caller asks the watcher to stop

    queue = _queue(manifest.folder, analyzer=FakeAnalyzer(), tmp_path=tmp_path,
                   poll_seconds=7.5, sleeper=sleeper)

    with pytest.raises(JobCancelled):
        queue.run(ctx)

    assert waits == [7.5] * 3
    assert queue.status().state == "stopped"


def test_stop_when_drained_false_keeps_the_queue_alive_for_the_next_session(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    manifest.stop("done")
    manifest.save()
    waits: List[float] = []
    ctx, _events, flag = _ctx()
    queue = _queue(manifest.folder, analyzer=FakeAnalyzer(), tmp_path=tmp_path,
                   stop_when_drained=False,
                   sleeper=lambda s: (waits.append(s), flag.set()))

    with pytest.raises(JobCancelled):
        queue.run(ctx)

    assert waits == [0.01]                   # it waited instead of returning drained


# ---------------------------------------------------------------------------
# control surface
# ---------------------------------------------------------------------------
def test_the_queue_needs_a_root_or_an_analyzer(tmp_path):
    with pytest.raises(QueueError, match="needs root="):
        AnalysisQueue(tmp_path)


def test_nonsense_configuration_is_refused_before_any_thread_starts(tmp_path):
    for kwargs in ({"poll_seconds": 0}, {"limit": 0}):
        with pytest.raises(QueueError):
            AnalysisQueue(tmp_path, root=tmp_path, **kwargs)


def test_status_reads_pending_rows_straight_from_the_manifest(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"},
                                         1: {"status": "complete", "analysis_status": "analyzed"},
                                         2: {"status": "recording"}})
    queue = AnalysisQueue(manifest.folder, root=tmp_path)

    status = queue.status()

    assert isinstance(status, QueueStatus)
    assert status.state == "idle" and status.running is False
    assert status.pending == [0] and status.session_status == "recording"
    assert status.manifest == queue.manifest_path
    assert status.to_dict()["pending"] == [0]


def test_start_twice_is_refused_and_stop_without_start_is_refused(tmp_path):
    manifest = _session(tmp_path)
    queue = AnalysisQueue(manifest.folder, analyzer=FakeAnalyzer(), root=tmp_path,
                          sleeper=lambda s: None)
    queue._counters.state = "watching"
    queue._handle = queue._runner.start(queue)
    try:
        with pytest.raises(QueueError, match="already watching"):
            queue.start()
    finally:
        queue.stop(timeout=5.0)

    other = AnalysisQueue(tmp_path / "second", analyzer=FakeAnalyzer(), root=tmp_path)
    with pytest.raises(QueueError, match="was never started"):
        other.stop()


def test_a_stopped_pass_returns_to_the_queue_instead_of_looking_failed(tmp_path):
    """Requirement: an interrupted analysis is retryable, and never reads as a verdict."""
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    entered = threading.Event()
    leave = threading.Event()

    def cooperative(live_id: str, video: Path) -> Dict[str, Any]:
        entered.set()
        assert leave.wait(timeout=10.0), "the test never released the analyzer"
        raise JobCancelled(live_id)          # what a stage does when it notices the stop

    queue = AnalysisQueue(manifest.folder, root=tmp_path, analyzer=cooperative,
                          poll_seconds=0.01, on_event=lambda event: None)
    queue.start()
    assert entered.wait(timeout=10.0)
    assert statuses(queue.manifest_path)[0] == "analyzing"

    leave.set()
    status = queue.stop(timeout=10.0)

    assert status.state == "stopped"
    assert statuses(queue.manifest_path)[0] == "unanalyzed"
    assert "interrupted before the pipeline answered" in notes(queue.manifest_path)[0]
    assert status.pending == [0]                   # and it is back in the queue, retryable


# ---------------------------------------------------------------------------
# independence from the recorder -- the point of the whole layer
# ---------------------------------------------------------------------------
def test_a_stalled_analysis_does_not_hold_up_the_recorder(tmp_path):
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    entered = threading.Event()
    release = threading.Event()
    seen: List[str] = []

    def blocking(live_id: str, video: Path) -> Dict[str, Any]:
        entered.set()
        assert release.wait(timeout=10.0), "the test never released the analyzer"
        seen.append(live_id)
        return {"ok": True, "status": "ok", "exit_code": 0, "detail": "", "artifacts": {}}

    queue = AnalysisQueue(manifest.folder, root=tmp_path, analyzer=blocking,
                          runner=JobRunner(), poll_seconds=0.01)
    queue.start()
    assert entered.wait(timeout=5.0)              # segment 0 is being "analyzed"

    # While that pass is stuck, the recorder runs a whole session on the same runner.
    backend = FakeBackend(manifest.folder / "segments", steps={1: 1, 2: 2}, exit_after=3)
    recorder = RecordingJob("90000001", manifest.folder, _resolver(), backend,
                            poll_interval=0.01, sleeper=lambda s: None,
                            duration_probe=lambda p: 60.0)
    summary = recorder.run(_ctx()[0])

    mid = statuses(queue.manifest_path)
    assert mid[0] == "analyzing"                            # analysis still stuck...
    assert summary["segments"] == 3                          # ...recording moved on
    assert load_manifest(queue.manifest_path).get(2).status == "complete"

    release.set()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and statuses(queue.manifest_path)[0] != "analyzed":
        time.sleep(0.02)
    queue.stop(timeout=10.0)

    assert statuses(queue.manifest_path)[0] == "analyzed"
    assert seen and seen[0] == f"{manifest.live_id}-seg000000"
    assert queue.status().processed >= 1


def test_the_queue_drains_everything_a_finished_session_left_behind(tmp_path):
    """Requirement 13: recording ends, and the queue empties itself over its segments.

    A real :class:`RecordingJob` writes the session, then one queue run drains it. Every
    closed segment is analyzed exactly once, in index order, and the recorder's rows and
    durations are still there afterwards -- the drain must not rewrite history.
    """
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0, 2: 1, 3: 2}, exit_after=4)
    recorder = RecordingJob("90000001", folder, _resolver(), backend,
                            poll_interval=0.01, sleeper=lambda s: None,
                            duration_probe=lambda p: 120.0)
    summary = recorder.run(_ctx()[0])
    assert summary["session_status"] == "stopped"
    assert summary["to_analyze"] == [0, 1, 2]

    analyzer = FakeAnalyzer()
    queue = AnalysisQueue(folder, root=tmp_path / "data", analyzer=analyzer,
                          poll_seconds=0.01, sleeper=lambda s: None)
    drained = queue.run(_ctx()[0])

    assert drained["state"] == "drained" and drained["pending"] == []
    assert drained["processed"] == 3 and drained["analyzed"] == 3 and drained["failed"] == 0
    assert len(analyzer.calls) == 3                       # once each, never a fourth time
    assert statuses(queue.manifest_path) == {0: "analyzed", 1: "analyzed", 2: "analyzed"}

    after = load_manifest(queue.manifest_path)
    assert [s.status for s in after.segments] == ["complete"] * 3
    assert [s.duration_seconds for s in after.segments] == [120.0, 120.0, 120.0]
    assert after.status == "stopped"
    # This session resolved without a live id, so its keys are namespaced by room.
    assert [call[0] for call in analyzer.calls] == [f"90000001-seg{i:06d}" for i in range(3)]


def test_the_nested_analysis_reports_as_its_own_job(tmp_path):
    """Events reach the same listener under two names, so a log view can tell them apart."""
    manifest = _session(tmp_path, rows={0: {"status": "complete"}})
    manifest.stop("done")                      # drained after one pass, so the loop returns
    manifest.save()
    events: List[JobEvent] = []
    queue = AnalysisQueue(manifest.folder, root=tmp_path, analyzer=FakeAnalyzer(),
                          poll_seconds=0.01, on_event=events.append)
    handle = queue._runner.start(queue)
    assert handle.wait(timeout=5.0)

    jobs = {event.job for event in events}
    assert jobs == {queue.name, f"analysis-{manifest.folder.name}"}
    assert [e.kind for e in events if e.job == queue.name][-1] == "finished"


def test_the_default_poll_is_a_sane_wait_not_a_spin(tmp_path):
    assert DEFAULT_POLL_SECONDS == 15.0
    assert AnalysisQueue(tmp_path / "x", root=tmp_path).poll_seconds == DEFAULT_POLL_SECONDS
