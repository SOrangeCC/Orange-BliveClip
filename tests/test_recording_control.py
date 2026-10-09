"""Tests for the record control layer (``app.recording.control``).

Nothing here launches FFmpeg or touches a network. The controller is handed the fake
recording backend from ``test_recording`` and a static resolver, which is enough to prove
the two things this layer is for: it never becomes a second owner of the subprocess, and
what it reports as status is what the manifest on disk actually says.

Since V0.4 this layer also owns the analysis queue's lifecycle. Those tests use the real
:class:`~app.recording.queue.AnalysisQueue` with an injected analyzer, so the lifecycle --
one queue per session, drain after stop, never a retry of a finished verdict -- is proven
on the real classes while no pipeline stage runs.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from test_danmaku_collection import FakeLiveSource
from test_recording import FakeBackend, _resolver

from app.danmaku.live import SessionDanmakuStore
from app.danmaku.models import NormalizedDanmaku
from app.gui.core.jobs import JobContext, JobEvent, JobRunner
from app.recording.analysis import NO_EVIDENCE_NOTE, segment_key
from app.recording.backends import StreamSource
from app.recording.collection import gate_for
from app.recording.control import (CONTROLLER_STATES, QUEUE_LIVE_STATES, RecordControlError,
                                   RecordStatus, RecordController, session_folder_name,
                                   status_line)
from app.recording.manifest import MANIFEST_NAME, RecordingManifest, load_manifest
from app.recording.queue import AnalysisQueue, QueueStatus
from app.recording.source import ResolveError, StaticStreamResolver, StreamResolver
from app.storage.normalized_store import jsonl_path

ROOM = "90000001"


def _controller(tmp_path: Path, backend: FakeBackend, **kwargs) -> RecordController:
    kwargs.setdefault("recordings_root", tmp_path / "recordings")
    kwargs.setdefault("poll_interval", 0.01)
    kwargs.setdefault("stop_timeout", 1.0)
    kwargs.setdefault("duration_probe", lambda path: 1200.0)
    kwargs.setdefault("clock", lambda: datetime(2026, 10, 4, 12, 30, 0))
    return RecordController(_resolver(), backend, **kwargs)


# ---------------------------------------------------------------------------
# status before anything happens
# ---------------------------------------------------------------------------
def test_an_idle_controller_reports_an_empty_snapshot(tmp_path):
    status = _controller(tmp_path, FakeBackend(tmp_path)).status()

    assert status.state == "idle" and status.active is False
    assert status.room_id is None and status.segments == 0
    assert status.to_dict()["counts"] == {}
    assert status_line(status) == "recorder: idle"


def test_stop_without_a_recording_is_a_refused_request(tmp_path):
    controller = _controller(tmp_path, FakeBackend(tmp_path))
    with pytest.raises(RecordControlError, match="nothing is recording"):
        controller.stop()


def test_the_status_vocabulary_is_closed():
    assert CONTROLLER_STATES == ("idle", "recording", "stopping", "stopped", "failed")
    with pytest.raises(RecordControlError):
        RecordStatus(state="recording-forever")


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------
def test_start_returns_immediately_and_names_a_deterministic_folder(tmp_path):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _controller(tmp_path, backend)
    assert controller.status().state == "idle"

    status = controller.start(ROOM)
    try:
        assert status.state == "recording"
        assert status.room_id == ROOM
        assert status.folder == tmp_path / "recordings" / f"{ROOM}-20261004-123000"
        assert controller.active_room() == ROOM
    finally:
        controller.stop()


def test_a_second_start_is_refused_while_one_is_running(tmp_path):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _controller(tmp_path, backend)
    controller.start(ROOM)
    try:
        with pytest.raises(RecordControlError, match="already recording room"):
            controller.start("99999")
        assert controller.active_room() == ROOM
    finally:
        controller.stop()


def test_start_needs_a_room_and_a_place_to_write(tmp_path):
    with pytest.raises(RecordControlError, match="no room id"):
        RecordController(_resolver(), FakeBackend(tmp_path)).start("   ")
    with pytest.raises(RecordControlError, match="no recordings folder"):
        RecordController(_resolver(), FakeBackend(tmp_path)).start(ROOM)


def test_an_invalid_segment_never_reaches_the_recorder(tmp_path):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _controller(tmp_path, backend)
    with pytest.raises(RecordControlError):
        controller.start(ROOM, segment="20 bananas")
    assert controller.status().state == "idle"
    assert backend.started == 0


def test_the_segment_arrives_at_the_backend_as_normalized_seconds(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={2: 0, 3: 1}, exit_after=4)
    controller = _controller(tmp_path, backend)
    summary = controller.start(ROOM, folder=folder, segment="10m", wait=True)

    assert summary.state == "stopped"
    assert summary.segment_seconds == 600.0
    assert backend.argv[backend.argv.index("-segment_time") + 1] == "600"
    assert load_manifest(folder / MANIFEST_NAME).segment_seconds == 600.0


def test_controller_level_segment_applies_when_the_call_gives_none(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    controller = _controller(tmp_path, backend, segment=30)
    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.segment_seconds == 1800.0
    assert backend.argv[backend.argv.index("-segment_time") + 1] == "1800"


# ---------------------------------------------------------------------------
# what status reports while and after recording
# ---------------------------------------------------------------------------
def test_status_reads_the_manifest_rather_than_a_cache(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={2: 0, 3: 1}, exit_after=4)
    controller = _controller(tmp_path, backend)
    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.state == "stopped"
    assert status.session_status == "stopped"
    assert status.segments == 2
    assert status.counts["complete"] == 2
    assert status.recorded_seconds == 2400.0
    assert status.to_analyze == [0, 1]
    assert status.manifest == folder / MANIFEST_NAME
    assert "2 complete segment(s)" in status_line(status)
    assert status.result["room_id"] == ROOM


class _OfflineResolver(StreamResolver):
    """A resolver that refuses, the way a room that is not broadcasting does."""

    name = "offline"

    def resolve(self, room_id: str) -> StreamSource:
        raise ResolveError(f"room {room_id} is not broadcasting (replay/offline)")


def test_a_room_that_cannot_be_resolved_fails_the_job_not_the_session(tmp_path):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = RecordController(_OfflineResolver(), backend,
                                  recordings_root=tmp_path / "rec",
                                  poll_interval=0.01,
                                  duration_probe=lambda path: 1200.0)
    status = controller.start(ROOM, wait=True)

    assert status.state == "failed"
    assert "not broadcasting" in (status.error or "")
    # Nothing was recorded, so no manifest was written and no segment row exists.
    assert not (status.folder / MANIFEST_NAME).exists()
    assert backend.started == 0


def test_a_stop_leaves_a_readable_manifest_and_a_stopped_status(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0, 2: 1})
    controller = _controller(tmp_path, backend)
    controller.start(ROOM, folder=folder)
    while backend.polls < 4:
        threading.Event().wait(0.01)
    status = controller.stop()

    assert status.state == "stopped"
    assert controller.active_room() is None
    assert backend.stop_calls == 1
    manifest = load_manifest(folder / MANIFEST_NAME)
    assert manifest.status == "stopped"
    assert status.segments == len(manifest.segments)
    # The job never hands back a row the recorder still owns: it is closed or incomplete.
    assert status.counts["recording"] == 0


def test_events_are_forwarded_to_the_caller_listener(tmp_path):
    events: List[JobEvent] = []
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    controller = _controller(tmp_path, backend, on_event=events.append)
    controller.start(ROOM, folder=folder, wait=True)

    kinds = [e.kind for e in events]
    assert kinds[0] == "started" and kinds[-1] == "finished"
    assert all(e.job == f"recording-{ROOM}" for e in events)


def test_resuming_a_session_folder_goes_through_the_same_control(tmp_path):
    folder = tmp_path / "session"
    first = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    _controller(tmp_path, first).start(ROOM, folder=folder, wait=True)
    before = load_manifest(folder / MANIFEST_NAME).counts()

    second = FakeBackend(folder / "segments", steps={1: 2}, exit_after=2)
    status = _controller(tmp_path, second).start(ROOM, folder=folder, wait=True)

    assert second.start_number == before["complete"] + before["recording"] + \
        before["incomplete"] + before["missing"]
    assert status.segments == before["complete"] + 1


def test_a_session_folder_name_sorts_by_room_then_time():
    assert session_folder_name("42", datetime(2026, 1, 2, 3, 4, 5)) == "42-20260102-030405"


# ---------------------------------------------------------------------------
# the job runner seam
# ---------------------------------------------------------------------------
def test_the_controller_uses_a_runner_it_was_given(tmp_path):
    from app.gui.core.jobs import JobRunner

    seen: List[JobEvent] = []
    runner = JobRunner(on_event=seen.append)
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    controller = RecordController(_resolver(), backend, runner=runner,
                                  poll_interval=0.01, stop_timeout=1.0,
                                  duration_probe=lambda path: 1200.0)
    controller.start(ROOM, folder=folder, wait=True)

    assert controller.runner is runner
    assert seen and seen[0].kind == "started"
    # A caller-supplied runner owns the event stream; the controller still tracks its state.
    assert controller.status().state in ("stopped", "recording")


# ---------------------------------------------------------------------------
# V0.4: the controller also owns the analysis queue's lifecycle
# ---------------------------------------------------------------------------
def _wait_until(predicate, timeout: float = 30.0, every: float = 0.02) -> bool:
    """Poll a condition instead of sleeping a guessed amount: these are threads, not timers."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(every)
    return predicate()


class CountingAnalyzer:
    """A stand-in for the pipeline: it answers with a verdict and remembers being asked.

    ``probe`` is called before and after each verdict so a test can watch the recorder keep
    running while this side is busy -- the property the two-job split exists for.
    """

    def __init__(self, *, fail: tuple = (), delay: float = 0.0,
                 probe=None) -> None:
        self.calls: List[int] = []
        self.poll_deltas: List[int] = []
        self.fail = {int(i) for i in fail}
        self.delay = float(delay)
        self.probe = probe

    def __call__(self, live_id: str, video: Path) -> dict:
        before = self.probe() if self.probe is not None else None
        index = int(str(live_id).rsplit("seg", 1)[1])
        self.calls.append(index)
        if self.delay:
            time.sleep(self.delay)
        if self.probe is not None:
            self.poll_deltas.append(self.probe() - (before or 0))
        if index in self.fail:
            return {"ok": False, "status": "blocked", "exit_code": 2,
                    "detail": "analyze-danmaku blocked: no danmaku data"}
        return {"ok": True, "status": "done", "exit_code": 0, "detail": "2 burst(s)",
                "artifacts": {"highlights": "highlights.json"}}


def _queue_maker(root: Path, analyzer: CountingAnalyzer, runner: JobRunner,
                 created: List[AnalysisQueue], *, poll_seconds: float = 0.02):
    """Build the real queue class, on the real shared runner, with a fake analyzer.

    The controller is handed this only so no pipeline stage runs in a control test; the
    queue itself is the production one, and ``created`` proves how many were made.
    """
    def build(folder: Path) -> AnalysisQueue:
        queue = AnalysisQueue(folder, root=root, analyzer=analyzer, runner=runner,
                              poll_seconds=poll_seconds, expect_recording=True)
        created.append(queue)
        return queue
    return build


def _queued_controller(tmp_path: Path, backend: FakeBackend, analyzer: CountingAnalyzer,
                       created: List[AnalysisQueue], runner: JobRunner,
                       **kwargs) -> RecordController:
    root = kwargs.pop("analysis_root", tmp_path / "data")
    kwargs.setdefault("queue_poll_seconds", 0.02)
    return _controller(tmp_path, backend, runner=runner, analysis_root=root,
                       queue_factory=_queue_maker(root, analyzer, runner, created), **kwargs)


def test_starting_a_recording_also_starts_one_analysis_queue_for_that_session(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    runner, created, analyzer = JobRunner(), [], CountingAnalyzer()
    controller = _queued_controller(tmp_path, backend, analyzer, created, runner)

    status = controller.start(ROOM, folder=folder)
    try:
        assert len(created) == 1, "one session gets exactly one queue, no matter what else runs"
        assert created[0].folder == folder, "the queue watches this session, not another folder"
        assert created[0].root == tmp_path / "data"
        assert status.queue_state in QUEUE_LIVE_STATES
        assert status.queue_job_name == created[0].name
        assert created[0].name in runner.active, "the queue shares the recorder's runner"
        assert "analysis queue" in status_line(status)
    finally:
        controller.stop()


def test_a_controller_without_an_artifacts_folder_only_records(tmp_path):
    """The V0.3 behaviour is still available: no artifacts root means no queue, no guesses."""
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    created: List[AnalysisQueue] = []
    controller = _controller(tmp_path, backend, analysis_root=None,
                             queue_factory=_queue_maker(tmp_path, CountingAnalyzer(),
                                                        JobRunner(), created))

    status = controller.start(ROOM, folder=folder, wait=True)

    assert created == []
    assert status.queue_state == "idle" and status.queue_job_name == ""
    assert status.queue_processed == 0
    assert status.to_analyze == [0], "the segments stay queued for a queue someone else starts"


def test_a_closed_segment_is_analyzed_while_the_recorder_keeps_running(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0, 2: 1})
    created: List[AnalysisQueue] = []
    analyzer = CountingAnalyzer(delay=0.3, probe=lambda: backend.polls)
    runner = JobRunner()
    controller = _queued_controller(tmp_path, backend, analyzer, created, runner)

    controller.start(ROOM, folder=folder)
    try:
        # The delta is recorded when the analyzer returns, so waiting for it waits for one
        # full analysis -- and proves the segment the recorder closed became queue work.
        assert _wait_until(lambda: bool(analyzer.poll_deltas)), \
            "a closed segment never became queue work"
        assert analyzer.calls == [0]
        assert controller.status().state == "recording"
        assert controller.status().queue_state in QUEUE_LIVE_STATES
        # The recorder kept polling while the analyzer was busy: 0.3 s at 0.01 s intervals
        # is ~30 polls, so a recorder waiting for analysis would show a delta near zero.
        assert analyzer.poll_deltas[0] > 5, \
            f"only {analyzer.poll_deltas[0]} polls during one analysis"
    finally:
        controller.stop()


def test_stopping_the_recording_leaves_the_queue_to_drain_the_closed_segments(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0, 2: 1})
    created: List[AnalysisQueue] = []
    analyzer = CountingAnalyzer()
    runner = JobRunner()
    controller = _queued_controller(tmp_path, backend, analyzer, created, runner)

    controller.start(ROOM, folder=folder)
    assert _wait_until(lambda: backend.polls >= 4)
    status = controller.stop()

    assert status.state == "stopped"
    assert status.queue_state in QUEUE_LIVE_STATES + ("drained",), \
        "stop ends the recording, not the analysis already under way"
    assert _wait_until(lambda: controller.status().queue_state == "drained"), \
        controller.status().to_dict()
    final = controller.status()
    assert final.queue_state == "drained"
    assert final.to_analyze == []
    assert final.analysis_counts["analyzed"] == 2
    assert final.queue_processed == 2
    assert sorted(analyzer.calls) == [0, 1]
    # "drained" is set a moment before the loop returns, so wait for the thread to land.
    assert _wait_until(lambda: not runner.active), \
        "a drained queue ends by itself instead of watching forever"
    assert created[0].status().passes > len(analyzer.calls), \
        "the loop kept watching; each segment was still asked for once"


def test_an_analyzed_session_keeps_its_verdicts_when_a_new_queue_reads_it(tmp_path):
    """A fresh queue over a finished session is a no-op: analyzed is analyzed."""
    folder = tmp_path / "session"
    manifest = _drain_one_segment_session(tmp_path, folder)
    before = {s.index: s.analysis_status for s in manifest.segments}

    second = CountingAnalyzer()
    queue = AnalysisQueue(folder, root=tmp_path / "data", analyzer=second,
                          poll_seconds=0.02)
    result = queue.pass_once(JobContext(name="one-pass", _emit=lambda e: None))

    assert second.calls == []
    assert result["drained"] is True
    assert result["processed"] == 0
    after = load_manifest(folder / MANIFEST_NAME)
    assert {s.index: s.analysis_status for s in after.segments} == before


def test_a_failed_segment_stays_failed_and_is_not_retried_by_the_next_queue(tmp_path):
    folder = tmp_path / "session"
    manifest = _drain_one_segment_session(tmp_path, folder, fail=(0,))

    assert manifest.segments[0].analysis_status == "failed"
    assert "no danmaku data" in manifest.segments[0].analysis_notes

    second = CountingAnalyzer()
    queue = AnalysisQueue(folder, root=tmp_path / "data", analyzer=second, poll_seconds=0.02)
    result = queue.pass_once(JobContext(name="one-pass", _emit=lambda e: None))
    assert second.calls == [], "the queue does not turn an answered failure into a retry"
    assert result["drained"] is True


def _drain_one_segment_session(tmp_path: Path, folder: Path,
                               **analyzer_kwargs) -> RecordingManifest:
    """Record one fake segment with the queue running, and wait for that queue to drain."""
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=3)
    created: List[AnalysisQueue] = []
    analyzer = CountingAnalyzer(**analyzer_kwargs)
    runner = JobRunner()
    controller = _queued_controller(tmp_path, backend, analyzer, created, runner)
    controller.start(ROOM, folder=folder)
    assert _wait_until(lambda: controller.status().state == "stopped")
    assert _wait_until(lambda: controller.status().queue_state == "drained"), \
        controller.status().to_dict()
    assert analyzer.calls == [0]
    return load_manifest(folder / MANIFEST_NAME)


def test_a_recording_that_never_wrote_a_manifest_leaves_no_queue_running(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    created: List[AnalysisQueue] = []
    runner = JobRunner()
    controller = RecordController(_OfflineResolver(), backend,
                                  recordings_root=tmp_path / "recordings",
                                  runner=runner, poll_interval=0.01, stop_timeout=1.0,
                                  duration_probe=lambda path: 1200.0,
                                  analysis_root=tmp_path / "data", queue_poll_seconds=0.02,
                                  queue_factory=_queue_maker(tmp_path / "data",
                                                             CountingAnalyzer(),
                                                             runner, created))
    status = controller.start(ROOM, wait=True)

    assert status.state == "failed" and "not broadcasting" in (status.error or "")
    assert len(created) == 1
    assert _wait_until(lambda: not runner.active)
    assert created[0].status().state == "stopped", \
        "a queue with nothing to read must not outlive the session that failed to start"


def test_a_queue_that_cannot_start_does_not_lose_the_recording(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)

    def broken(folder_to_watch: Path) -> AnalysisQueue:
        raise RuntimeError("no writable artifacts folder")

    controller = _controller(tmp_path, backend, analysis_root=tmp_path / "data",
                             queue_factory=broken)
    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.state == "stopped"
    assert status.queue_state == "idle"
    assert "the analysis queue did not start" in (status.queue_error or "")
    assert status.segments == 1 and status.to_analyze == [0], \
        "the media is the expensive part; a queue that failed to start stays recoverable"


def test_the_default_queue_is_told_to_wait_for_the_run_it_belonged_to(tmp_path):
    """A guard against drift: the resume race is only closed if the controller's own queue
    builder asks for it. A ``stopped`` manifest in a folder this controller just started
    recording into is the previous run's state, not this session's ending."""
    folder = tmp_path / "session"
    controller = _controller(tmp_path, FakeBackend(tmp_path), analysis_root=tmp_path / "data")
    queue = controller._default_queue(folder)

    assert queue.expect_recording is True
    assert queue.root == tmp_path / "data"
    assert queue.folder == folder
    assert queue.runner is controller.runner, "the queue shares the recorder's runner"


class SpyQueue:
    """The queue contract the controller relies on, with the calls written down instead."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.name = f"analysis-queue-{folder.name}"
        self.starts = 0
        self.finished = 0
        self.stops = 0
        self.state = "watching"

    def start(self) -> None:
        self.starts += 1

    def recording_finished(self) -> None:
        self.finished += 1

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> None:
        self.stops += 1
        self.state = "stopped"

    def status(self) -> QueueStatus:
        return QueueStatus(state=self.state, folder=self.folder)


def test_the_controller_tells_its_queue_when_its_recording_is_over(tmp_path):
    """A recorder can start and end inside one queue interval; the queue still has to end.

    ``expect_recording`` is what keeps a resume from draining against the previous run's
    manifest, so the ending has to come from the one component that actually knows: the
    recorder's own job event. Without that signal the queue watches a finished session
    forever, which is the thing the brief rules out.
    """
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=3)
    seen: List[SpyQueue] = []

    def factory(where: Path) -> SpyQueue:
        spy = SpyQueue(where)
        seen.append(spy)
        return spy

    controller = _controller(tmp_path, backend, analysis_root=tmp_path / "data",
                             queue_factory=factory)
    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.state == "stopped"
    assert seen[0].starts == 1
    assert seen[0].finished == 1, "the queue is told its recording ended"
    assert seen[0].stops == 0, "an ending is not a cancellation: closed segments still drain"
    assert load_manifest(folder / MANIFEST_NAME).status == "stopped"


def test_resuming_a_session_analyzes_only_the_new_segment(tmp_path):
    folder = tmp_path / "session"
    _drain_one_segment_session(tmp_path, folder)

    backend = FakeBackend(folder / "segments", steps={1: 1}, exit_after=2)
    created: List[AnalysisQueue] = []
    second = CountingAnalyzer()
    runner = JobRunner()
    controller = _queued_controller(tmp_path, backend, second, created, runner)
    status = controller.start(ROOM, folder=folder, wait=True)

    assert _wait_until(lambda: controller.status().queue_state == "drained"), \
        controller.status().to_dict()
    assert second.calls == [1], "a resume re-records, it does not re-analyze"
    manifest = load_manifest(folder / MANIFEST_NAME)
    assert [s.analysis_status for s in manifest.segments] == ["analyzed", "analyzed"]
    assert status.state == "stopped"


# ---------------------------------------------------------------------------
# V0.5: the danmaku collector is a third job on its own thread
# ---------------------------------------------------------------------------

class FakeCollector:
    """The collector contract the controller relies on, with calls written down."""

    def __init__(self, folder: Path, *, fail_start: bool = False) -> None:
        self.folder = folder
        self.name = f"danmaku-collector-{folder.name}"
        self.starts = 0
        self.finished = 0
        self.stops = 0
        self.fail_start = fail_start
        self._state = "idle"

    def start(self) -> Dict[str, Any]:
        if self.fail_start:
            raise RuntimeError("the danmaku source refused to open")
        self.starts += 1
        self._state = "collecting"
        return {"state": self._state, "name": self.name}

    def recording_finished(self) -> None:
        self.finished += 1
        self._state = "finished"

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> Dict[str, Any]:
        self.stops += 1
        self._state = "cancelled"
        return {"state": self._state}

    def status(self) -> Dict[str, Any]:
        return {
            "state": self._state,
            "records": 42,
            "unmapped": 3,
            "sliced_indices": [0],
            "error": None,
        }


def _collector_controller(tmp_path: Path, backend: FakeBackend,
                          created: List[FakeCollector], **kwargs) -> RecordController:
    root = kwargs.pop("analysis_root", tmp_path / "data")
    fail_start = bool(kwargs.pop("_fail_start", False))
    kwargs.setdefault("poll_interval", 0.01)
    kwargs.setdefault("stop_timeout", 1.0)
    kwargs.setdefault("duration_probe", lambda path: 1200.0)
    kwargs.setdefault("clock", lambda: datetime(2026, 10, 4, 12, 30, 0))

    def factory(folder: Path) -> FakeCollector:
        c = FakeCollector(folder, fail_start=fail_start)
        created.append(c)
        return c

    return _controller(tmp_path, backend, analysis_root=root, collect_danmaku=True,
                       collector_factory=factory, **kwargs)


def test_starting_a_recording_also_starts_one_danmaku_collector(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    runner = JobRunner()
    created: List[FakeCollector] = []
    controller = _collector_controller(tmp_path, backend, created, runner=runner)

    status = controller.start(ROOM, folder=folder)
    try:
        assert len(created) == 1
        assert created[0].folder == folder
        assert created[0].starts == 1
        assert status.danmaku_state == "collecting"
        assert status.danmaku_records == 42
        assert status.danmaku_unmapped == 3
        assert status.danmaku_sliced == [0]
    finally:
        controller.stop()


def test_the_collector_is_started_before_the_queue(tmp_path):
    """The queue's evidence gate reads from disk, so the collector must write first."""
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    runner = JobRunner()
    order: List[str] = []

    class TracingCollector(FakeCollector):
        def start(self):
            order.append("collector")
            return super().start()

    def tracing_queue_maker(folder_to_watch: Path) -> AnalysisQueue:
        order.append("queue")
        return AnalysisQueue(folder_to_watch, root=tmp_path / "data", runner=runner,
                             poll_seconds=0.02, expect_recording=True)

    controller = _controller(tmp_path, backend, runner=runner, analysis_root=tmp_path / "data",
                             collect_danmaku=True,
                             collector_factory=lambda f: TracingCollector(f),
                             queue_factory=tracing_queue_maker)

    controller.start(ROOM, folder=folder)
    try:
        assert order == ["collector", "queue"]
    finally:
        controller.stop()


def test_a_collector_that_fails_to_start_does_not_lose_the_recording(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    created: List[FakeCollector] = []
    controller = _collector_controller(tmp_path, backend, created, _fail_start=True)

    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.state == "stopped"
    assert status.danmaku_state == "idle"
    assert "the danmaku collector did not start" in (status.danmaku_error or "")
    assert status.segments == 1 and status.to_analyze == [0], \
        "the media is the expensive part; a collector that failed to start stays recoverable"


def test_the_default_collector_builds_a_collection_job_with_the_right_root(tmp_path):
    folder = tmp_path / "session"
    controller = _controller(tmp_path, FakeBackend(tmp_path), analysis_root=tmp_path / "data",
                             collect_danmaku=True)
    collector = controller._default_collector(folder)

    assert collector.folder == folder
    assert collector.root == tmp_path / "data"
    assert collector.runner is controller.runner


def test_stopping_the_recording_tells_the_collector_it_is_over(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    created: List[FakeCollector] = []
    runner = JobRunner()
    controller = _collector_controller(tmp_path, backend, created, runner=runner)

    controller.start(ROOM, folder=folder)
    controller.stop(wait=True)

    assert created[0].finished == 1
    assert created[0].stops == 0, "an ending is not a cancellation: the tail is still worth having"


def test_a_recording_that_never_wrote_a_manifest_leaves_no_collector_running(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    # A resolver that refuses means the recorder fails before writing a manifest, and the
    # controller never reaches the point of starting a collector for this session.
    created: List[FakeCollector] = []
    controller = RecordController(_OfflineResolver(), backend, recordings_root=tmp_path / "rec",
                                  analysis_root=tmp_path / "data", collect_danmaku=True,
                                  collector_factory=lambda f: FakeCollector(f),
                                  poll_interval=0.01, stop_timeout=1.0,
                                  duration_probe=lambda p: 1200.0,
                                  clock=lambda: datetime(2026, 10, 4, 12, 30, 0))

    status = controller.start(ROOM, folder=folder, wait=True)

    assert status.state == "failed"
    assert created == [], "a resolve failure stops the session before any collector is built"


def test_the_default_danmaku_factory_builds_a_source_not_another_factory(tmp_path):
    """A live session hit this: the controller stored ``default_source_factory`` itself, so
    the collector's first ``source.name`` read was ``AttributeError: 'function' object has no
    attribute 'name'`` and the danmaku card showed the session failed before a single poll."""
    from types import SimpleNamespace

    controller = _controller(tmp_path, FakeBackend(tmp_path), analysis_root=tmp_path / "data",
                             collect_danmaku=True)
    source = controller._danmaku_source_factory(SimpleNamespace(room_id="12345"))

    assert source.name == "bilibili-ws"
    assert hasattr(source, "fetch_after"), "the collector needs a source, not a factory"


def test_a_room_id_less_manifest_is_refused_by_the_production_factory(tmp_path):
    """The factory raises the collector's own error rather than addressing an invented room."""
    from types import SimpleNamespace

    from app.danmaku.live import DanmakuSourceError

    controller = _controller(tmp_path, FakeBackend(tmp_path), analysis_root=tmp_path / "data",
                             collect_danmaku=True)
    with pytest.raises(DanmakuSourceError, match="no recorded room id"):
        controller._danmaku_source_factory(SimpleNamespace(room_id=""))


#: FakeBackend's handle opens every run at this instant, which makes it the session timeline's
#: origin in a control test: danmaku sent ``at`` session seconds in was sent at RUN_EPOCH + at.
RUN_EPOCH = datetime(2026, 10, 4, tzinfo=timezone.utc).timestamp()


def _live_danmaku(seq: int, at: float) -> NormalizedDanmaku:
    """One message sent ``at`` session seconds after the recorder opened the stream."""
    moment = int((RUN_EPOCH + at) * 1000)
    return NormalizedDanmaku(live_id="live-77", offset=seq, seq=seq, timestamp=moment,
                             timestamp_iso=datetime.fromtimestamp(RUN_EPOCH + at, timezone.utc)
                             .isoformat(timespec="seconds"),
                             relative_time=None, actor_id=1, actor=None,
                             upload_account_id=1, type=1, payload_kind=1, text="来了",
                             raw={"ts": moment})


def test_the_production_collector_slices_a_live_session_and_its_queue_analyzes_it(tmp_path):
    """The chain a real GUI session needs, joined by the real classes end to end.

    The failure this pins is the one a live run hit: the controller handed the collector a
    factory of factories, the collector ended ``failed`` -- terminal -- the gate settled every
    row as no-evidence, and ten recorded minutes ended with nothing analyzable and nothing to
    review. So this test drives the controller's own wiring -- its default collector build,
    a live source, the gate read from the folder, the real queue -- and asserts the whole way
    through: a closed segment gets a slice, the gate opens, and a verdict lands.
    """
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0, 2: 1})
    runner = JobRunner()
    analyzer = CountingAnalyzer()
    data_root = tmp_path / "data"

    def queue_factory(target: Path) -> AnalysisQueue:
        # The default queue's wiring with the pipeline swapped for a fake: the gate is the
        # real one, read from the folder exactly as ``RecordController._default_queue`` reads it.
        return AnalysisQueue(target, root=data_root, analyzer=analyzer, runner=runner,
                             poll_seconds=0.02, expect_recording=True,
                             gate=gate_for(target))

    controller = _controller(tmp_path, backend, runner=runner, analysis_root=data_root,
                             collect_danmaku=True, queue_poll_seconds=0.02,
                             danmaku_poll_seconds=0.02,
                             queue_factory=queue_factory,
                             danmaku_source_factory=lambda manifest: FakeLiveSource(
                                 script=[[_live_danmaku(0, 10.0), _live_danmaku(1, 30.0)]]))

    controller.start(ROOM, folder=folder)
    try:
        # Mid-session: segment 0 closed, its evidence settled (the run's origin is in the past,
        # so the wall clock has passed the window's end), and the collector wrote its slice.
        assert _wait_until(lambda: SessionDanmakuStore(folder).slice_record(0) is not None), \
            "the collector never sliced the closed segment"
    finally:
        controller.stop(wait=True)

    # After the stop the queue drains, and the gate let it analyze instead of closing the rows
    # out: the verdict is the artifact the no-evidence path would have refused to produce.
    # Both rows are waited on -- segment 1 only closes at the shutdown, so its slice and its
    # verdict land a beat after segment 0's did.
    assert _wait_until(lambda: all(row.analysis_status == "analyzed"
                                   for row in load_manifest(folder / MANIFEST_NAME).segments)), \
        [(row.analysis_status, row.analysis_notes)
         for row in load_manifest(folder / MANIFEST_NAME).segments]
    manifest = load_manifest(folder / MANIFEST_NAME)
    assert analyzer.calls == [0, 1], "each segment once, under its own key"
    assert segment_key(manifest, 0) == f"{ROOM}-seg000000"
    for row in manifest.segments:
        assert "2 burst(s)" in row.analysis_notes
        assert NO_EVIDENCE_NOTE not in (row.analysis_notes or "")

    # What M2 would read: the slice carries the messages sent inside the segment's window.
    slice_path = jsonl_path(data_root, segment_key(manifest, 0))
    with slice_path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    assert [row["session_time"] for row in rows] == [10.0, 30.0]


# ---------------------------------------------------------------------------
# the runtime test limit (the one-minute test mode)
# ---------------------------------------------------------------------------
def test_a_test_duration_ends_the_recording_through_the_ordinary_stop_path(tmp_path):
    """The limit is a runtime override: the recorder is asked to stop the way a user stop
    asks it, the session ends readable, and the user's segment length is untouched."""
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    controller = _controller(tmp_path, backend)
    status = controller.start(ROOM, folder=folder, segment="10m",
                              test_duration_seconds=0.05, wait=True)

    assert status.state == "stopped"
    assert backend.stop_calls == 1, "the recorder was asked to stop, not killed"
    assert status.segment_seconds == 600.0, "the test limit rewrote the user's split length"
    assert "recorded 0.05 s" in (status.message or "")
    manifest = load_manifest(folder / MANIFEST_NAME)
    assert manifest.stop_reason == "recorded 0.05 s"
    assert manifest.segment_seconds == 600.0
    assert status.counts["complete"] == 1, "the open row was closed by the ordinary shutdown"


def test_a_recording_without_a_test_duration_never_ends_by_itself(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0})
    controller = _controller(tmp_path, backend)
    controller.start(ROOM, folder=folder)
    try:
        assert _wait_until(lambda: backend.polls >= 4)
        assert controller.status().state == "recording", "a normal run has no self-stop"
    finally:
        controller.stop()
    assert backend.stop_calls == 1


@pytest.mark.parametrize("bad", [0, -5.0, float("nan"), float("inf"), "soon"])
def test_a_bad_test_duration_is_refused_before_anything_starts(tmp_path, bad):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _controller(tmp_path, backend)
    with pytest.raises(RecordControlError, match="test duration"):
        controller.start(ROOM, test_duration_seconds=bad)
    assert controller.status().state == "idle"
    assert backend.started == 0
