"""Offscreen tests for the GUI Recording page.

The page is thin, so these tests are about thinness: every number on screen has to come
from the controller's snapshot, a click has to become exactly one controller call, and a
recording has to run on the shared job runner rather than the GUI thread.

No test here reaches the network or launches FFmpeg. Normal widget tests inject a fake
controller; the two that exercise real threading use the fake recording backend from
``test_recording`` on the bridge's own runner.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication                       # noqa: E402
from PySide6.QtWidgets import QApplication                       # noqa: E402

from test_recording import ROOM, FakeBackend, _resolver          # noqa: E402
from app.gui.core.session import Session                         # noqa: E402
from app.gui.qt.jobs_qt import JobBridge                         # noqa: E402
from app.gui.qt.main_window import MainWindow                    # noqa: E402
from app.gui.qt.recording_page import (TEST_DURATION_SECONDS,        # noqa: E402
                                       RecordingPage, analysis_root,
                                       build_controller, recordings_root)
from app.recording.control import (RecordControlError,           # noqa: E402
                                   RecordController, RecordStatus)
from app.recording.import_session import (ImportStatus, parse_alignment)   # noqa: E402
from app.recording.presets import PRESETS, seconds_for            # noqa: E402
from app.recording.queue import AnalysisQueue                    # noqa: E402
from app.clips.extract import ffprobe_duration                   # noqa: E402

IDLE = RecordStatus(state="idle", counts={}, to_analyze=[], analysis_counts={},
                    result={})


def _status(**overrides: Any) -> RecordStatus:
    """A snapshot with the shape the page reads, filled in with harmless defaults."""
    values: Dict[str, Any] = {"counts": {}, "to_analyze": [], "analysis_counts": {},
                              "result": {}}
    values.update(overrides)
    return RecordStatus(**values)


class FakeController:
    """The three verbs the page uses, with the calls written down instead of executed."""

    def __init__(self, script: Optional[List[RecordStatus]] = None) -> None:
        self.recordings_root = Path("X:/recordings")
        self.calls: List[Any] = []
        #: The keyword arguments the last start carried, so a test can see the runtime
        #: test limit without widening the ``calls`` tuples every pinned test compares.
        self.last_start_kwargs: Dict[str, Any] = {}
        self._script = list(script or [])
        self._status = IDLE

    def status(self) -> RecordStatus:
        return self._status

    def start(self, room_id: str, *, segment: Any = None, **kwargs) -> RecordStatus:
        self.calls.append(("start", room_id, segment))
        self.last_start_kwargs = dict(kwargs)
        if self._script:
            self._status = self._script.pop(0)
        else:
            self._status = _status(state="recording", room_id=room_id,
                                   job_name=f"recording-{room_id}",
                                   segment_seconds=seconds_for(segment))
        return self._status

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> RecordStatus:
        self.calls.append(("stop", wait))
        if self._script:
            self._status = self._script.pop(0)
        else:
            self._status = _status(state="stopped", room_id=self._status.room_id,
                                   job_name=self._status.job_name,
                                   counts={"complete": 1}, segments=1,
                                   recorded_seconds=1200.0, last_index=0,
                                   last_status="complete",
                                   last_analysis_status="unanalyzed",
                                   analysis_counts={"unanalyzed": 1})
        return self._status


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def bridge(qapp):
    return JobBridge()


@pytest.fixture(autouse=True)
def _english_ui():
    """Pin the UI language: the page's words come from the i18n tables.

    The language is global state that survives between test modules, so without this the
    expected strings would depend on whichever module ran last.
    """
    from app.i18n import set_language
    set_language("en_US")
    yield


def _page(bridge, controller=None, session=None, importer=None) -> RecordingPage:
    page = RecordingPage(session or Session(), bridge,
                         controller=controller or FakeController(),
                         importer=importer or FakeImporter())
    return page


def _pump(timeout: float = 5.0, *, until=lambda: True) -> bool:
    """Deliver queued worker-thread events to the GUI thread."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        QCoreApplication.processEvents()
        if until():
            return True
        time.sleep(0.005)
    QCoreApplication.processEvents()
    return bool(until())


def _live_controller(tmp_path: Path, backend: FakeBackend,
                     bridge: JobBridge, **kwargs) -> RecordController:
    """A real controller on the bridge's runner: same threads the window would use."""
    kwargs.setdefault("poll_interval", 0.02)
    kwargs.setdefault("stop_timeout", 1.0)
    kwargs.setdefault("clock", lambda: datetime(2026, 10, 4, 12, 30, 0))
    return RecordController(_resolver(), backend,
                            recordings_root=tmp_path / "recordings",
                            runner=bridge.runner,
                            duration_probe=lambda path: 1200.0,
                            segment="20m", **kwargs)


def _fake_queue(tmp_path: Path, created: List[AnalysisQueue], runner) -> Any:
    """The production queue class with a fake analyzer, for GUI tests that must not run a
    pipeline. ``created`` is how a test counts the queues one Start produced."""
    def build(folder: Path) -> AnalysisQueue:
        queue = AnalysisQueue(folder, root=tmp_path / "data",
                              analyzer=lambda key, video: {"ok": True, "detail": "fake verdict"},
                              runner=runner, poll_seconds=0.02, expect_recording=True)
        created.append(queue)
        return queue
    return build


# --- the page in the shell -----------------------------------------------------

def test_the_recording_page_is_in_the_navigation(tmp_path, qapp):
    window = MainWindow(Session())
    try:
        assert isinstance(window.recording_page, RecordingPage)
        assert window.pages.widget(1) is window.recording_page
        window.nav.setCurrentRow(1)
        assert window.pages.currentIndex() == 1
    finally:
        window.deleteLater()


def test_the_page_calls_the_existing_controller_not_a_copy_of_it(tmp_path, qapp):
    """No second recorder: one controller, one runner, and no subprocess in this module."""
    window = MainWindow(Session())
    try:
        controller = window.recording_page.controller
        assert isinstance(controller, RecordController)
        assert controller.runner is window.bridge.runner
    finally:
        window.deleteLater()

    module = sys.modules[RecordingPage.__module__]
    assert not hasattr(module, "subprocess")
    for name in ("build_command", "Popen", "segments_dir", "run_pipeline"):
        assert not hasattr(RecordingPage, name)


# --- inputs --------------------------------------------------------------------

def test_the_room_id_field_is_what_gets_recorded(bridge):
    controller = FakeController()
    page = _page(bridge, controller)
    page.room_edit.setText(" 90000003 ")
    page.start_button.click()
    assert controller.calls == [("start", "90000003", "20m")]


def test_an_empty_room_id_is_refused_before_the_controller_is_asked(bridge):
    controller = FakeController()
    page = _page(bridge, controller)
    page.room_edit.setText("   ")
    page.start_button.click()
    assert controller.calls == []
    assert "room id" in page.message_label.text()


def test_the_segment_choice_offers_the_recorder_presets(bridge):
    page = _page(bridge)
    count = page.segment_choice.count()
    keys = [page.segment_choice.itemData(i) for i in range(count)]
    presets = [preset.key for preset in PRESETS]
    assert keys[:len(presets)] == presets
    # The one extra entry carries the runtime limit itself, not a preset key.
    assert keys[len(presets):] == [TEST_DURATION_SECONDS]
    assert page.selected_segment() == "20m"
    assert seconds_for(page.selected_segment()) == 1200.0
    page.segment_choice.setCurrentIndex(0)
    assert seconds_for(page.selected_segment()) == 600.0


# --- start / stop -------------------------------------------------------------

def test_starting_renders_the_snapshot_the_controller_returned(bridge):
    page = _page(bridge)
    page.room_edit.setText(ROOM)
    page.start_button.click()
    # The controller already says ``recording`` because its job is posted, but no manifest
    # exists yet -- nothing on disk proves a file is open, so the page says "starting".
    assert page.state_label.text() == "starting"
    assert page.start_button.isEnabled() is False
    assert page.stop_button.isEnabled() is True

    page.render(_status(state="recording", room_id=ROOM, manifest=Path("X:/recording.json")))
    assert page.state_label.text() == "recording"


def test_stopping_asks_without_waiting_for_the_recorder(bridge):
    controller = FakeController([
        _status(state="recording", room_id=ROOM, job_name=f"recording-{ROOM}"),
        _status(state="stopping", room_id=ROOM, job_name=f"recording-{ROOM}"),
    ])
    page = _page(bridge, controller)
    page.room_edit.setText(ROOM)
    page.start_button.click()
    page.stop_button.click()
    assert controller.calls == [("start", ROOM, "20m"), ("stop", False)]
    assert page.state_label.text() == "stopping..."
    # The recorder is still shutting down, so the page must not invite another recording.
    assert page.start_button.isEnabled() is False


def test_status_labels_follow_every_controller_state(bridge):
    page = _page(bridge)
    once = Path("X:/recordings/session/recording.json")
    for state, label in (("idle", "not recording"), ("recording", "recording"),
                         ("stopping", "stopping..."), ("stopped", "stopped"),
                         ("failed", "error")):
        page.render(_status(state=state, manifest=once))
        assert page.state_label.text() == label


# --- what the recorder left behind --------------------------------------------

def test_the_queue_summary_and_latest_segment_come_from_the_manifest(bridge):
    page = _page(bridge)
    page.render(_status(
        state="recording", segments=4, last_index=3, last_status="recording",
        last_analysis_status="unanalyzed", recorded_seconds=3600.0,
        analysis_counts={"unanalyzed": 2, "analyzing": 1, "analyzed": 1, "failed": 0}))
    assert page.queue_label.text() == "2 pending, 1 analyzing, 1 analyzed"
    # An open segment has no measured length, so the page names the configured split instead
    # of inventing an elapsed figure.
    assert page.segment_label.text() == ("#3 is being written -- the recorder splits "
                                         "every 1200 s")
    assert page.latest_label.text() == "#3 -- unanalyzed"
    assert "01:00:00" in page.recorded_label.text()
    assert "not a wall clock" in page.recorded_label.text()

    page.render(_status(
        state="stopped", segments=1, last_index=0, last_status="complete",
        last_duration_seconds=62.548, last_analysis_status="analyzed",
        analysis_counts={"analyzed": 1}))
    assert page.segment_label.text() == "#0 -- complete, 62.5 s"


def test_an_error_is_shown_instead_of_a_blank_label(bridge):
    controller = FakeController()
    controller.fail = "room 999 is not broadcasting (replay/offline)"

    def start(room_id, **kwargs):
        raise RecordControlError(controller.fail)

    controller.start = start                                    # type: ignore[method-assign]
    page = _page(bridge, controller)
    page.room_edit.setText("999")
    page.start_button.click()
    assert page.message_label.text() == controller.fail
    assert page.state_label.text() == "not recording"
    assert page.start_button.isEnabled() is True

    page.render(_status(state="failed", error="ffmpeg exited with code 1"))
    assert "ffmpeg exited with code 1" in page.message_label.text()


def test_reloading_the_page_reports_the_disk_and_invents_nothing(bridge):
    controller = FakeController()
    page = _page(bridge, controller)
    first_texts = (page.state_label.text(), page.segment_label.text(),
                   page.queue_label.text(), page.latest_label.text())
    page.refresh()
    page.refresh()
    assert (page.state_label.text(), page.segment_label.text(),
            page.queue_label.text(), page.latest_label.text()) == first_texts
    assert first_texts[0] == "not recording"
    assert first_texts[1:] == ("no segment yet", "nothing recorded yet", "--")
    assert controller.calls == []

    # Once a session exists, reloading shows the manifest again -- not what the last
    # render happened to leave on the labels.
    done = _status(state="stopped", segments=2, last_index=1, last_status="complete",
                   last_analysis_status="analyzed", analysis_counts={"analyzed": 2})
    controller._status = done
    page.refresh()
    rendered = (page.segment_label.text(), page.queue_label.text(),
                page.latest_label.text())
    assert rendered == ("#1 -- complete", "2 analyzed", "#1 -- analyzed")
    page.refresh()
    assert (page.segment_label.text(), page.queue_label.text(),
            page.latest_label.text()) == rendered


def test_the_page_keeps_reading_the_disk_while_a_queue_is_still_working(bridge):
    """A verdict that lands after the recording ended still has to reach the screen.

    Found against a real live stream on 2026-10-04: the poll was tied to "am I recording",
    so it stopped with the recorder while an analysis queue started elsewhere was still
    moving rows. The queue label froze at "2 pending" while the manifest said 0.
    """
    controller = FakeController()
    page = _page(bridge, controller)
    mid = _status(state="stopped", job_name="recording-1", segments=4, last_index=3,
                  last_status="complete", last_analysis_status="failed",
                  analysis_counts={"unanalyzed": 2, "failed": 2})
    controller._status = mid
    page.refresh()
    assert page.poll.isActive() is True

    # The queue finishes the two rows; the page picks it up on its own next tick.
    controller._status = _status(state="stopped", job_name="recording-1", segments=4,
                                 last_index=3, last_status="complete",
                                 last_analysis_status="failed",
                                 analysis_counts={"failed": 4})
    page.poll.timeout.emit()
    assert page.queue_label.text() == "4 failed"

    # Nothing left that can change, so the page stops reading.
    page.refresh()
    assert page.poll.isActive() is False


# --- real threading ------------------------------------------------------------

def test_the_ui_stays_responsive_while_a_recording_runs(tmp_path, qapp, bridge):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _live_controller(tmp_path, backend, bridge)
    page = RecordingPage(Session(), bridge, controller=controller)
    page.room_edit.setText(ROOM)

    started = time.monotonic()
    page.start_recording()
    assert time.monotonic() - started < 0.5, "the page waited for the recorder"
    assert page.state_label.text() in ("starting", "recording")
    assert threading.current_thread() is threading.main_thread()
    assert bridge.active == [f"recording-{ROOM}"]

    assert _pump(until=lambda: page.segment_label.text().startswith("#0 is being written"))
    assert page.state_label.text() == "recording"
    assert page.isEnabled() and page.room_edit.text() == ROOM

    page.stop_recording()
    _pump(until=lambda: page.state_label.text() == "stopped")
    assert page.state_label.text() == "stopped", page.message_label.text()
    assert backend.started == 1 and backend.stop_calls == 1
    assert bridge.active == []
    assert page.start_button.isEnabled() is True
    page.deleteLater()


def test_a_second_start_cannot_produce_a_second_recording(tmp_path, qapp, bridge):
    backend = FakeBackend(tmp_path, steps={1: 0})
    controller = _live_controller(tmp_path, backend, bridge)
    page = RecordingPage(Session(), bridge, controller=controller)
    page.room_edit.setText(ROOM)
    page.start_recording()
    try:
        # The recorder starts a moment later on the worker thread.
        assert _pump(until=lambda: backend.started == 1)
        # The button is disabled while a session is active, and the guard behind it holds
        # even when a test bypasses the widget.
        assert page.start_button.isEnabled() is False
        with pytest.raises(RecordControlError, match="already recording"):
            controller.start("90000003")
        page.start_button.click()
        assert backend.started == 1
        assert controller.active_room() == ROOM
    finally:
        controller.stop()
    page.deleteLater()


def test_recordings_root_follows_the_project_or_the_setting(tmp_path, qapp):
    session = Session()
    assert recordings_root(session) == Path.cwd() / "recordings"

    class _Project:
        root = tmp_path / "project"

    session.project = _Project()
    assert recordings_root(session) == tmp_path / "project" / "recordings"

    session.settings.set("recording", "root", str(tmp_path / "elsewhere"))
    assert recordings_root(session) == tmp_path / "elsewhere"


# --- V0.4: the page drives a recording *and* the queue that analyzes it -------------

class StrictController(FakeController):
    """Only the verbs the page is allowed to use; reaching for anything else fails the test.

    ``__getattr__`` runs solely for attributes that do not exist, so this is a real guard
    against the page growing its own queue handling: a page that asked for ``controller.runner``
    or ``controller.queue`` would blow up here instead of quietly duplicating a layer.
    """

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the page reached for controller.{name}, which it does not own")


def test_the_page_asks_the_controller_for_nothing_but_start_stop_status(bridge):
    controller = StrictController()
    page = _page(bridge, controller)
    page.room_edit.setText(ROOM)
    page.start_button.click()
    page.refresh()
    page.poll.timeout.emit()
    page.stop_button.click()
    assert controller.calls == [("start", ROOM, "20m"), ("stop", False)]


def test_the_page_module_knows_nothing_about_queues_or_pipelines(bridge):
    """One queue implementation, and it is not in the GUI layer."""
    module = sys.modules[RecordingPage.__module__]
    for name in ("AnalysisQueue", "AnalysisJob", "JobRunner", "run_pipeline", "pipeline"):
        assert not hasattr(module, name), f"the page imported {name} -- that is a second owner"
    assert not any(callable(getattr(RecordingPage, attr, None))
                   and "queue" in attr and not attr.endswith("_label")
                   for attr in dir(RecordingPage))


def test_the_page_wires_the_artifacts_root_into_the_controller(tmp_path, qapp, bridge):
    """The GUI's own controller is a queue-owning one, on the window's shared runner.

    ``_default_queue`` is the builder the production path uses, so this checks the wiring the
    page actually depends on: one queue per session folder, the artifacts root as its output
    folder, the window's runner as its thread, and the flag that keeps a resumed session's
    queue from reading the previous run's manifest as its own ending.
    """
    class _Project:
        root = tmp_path / "project"
        artifact_root = tmp_path / "project" / "data"

    session = Session()
    session.project = _Project()
    controller = build_controller(session, bridge)

    assert controller.analysis_root == tmp_path / "project" / "data"
    assert analysis_root(session) == tmp_path / "project" / "data"
    assert analysis_root(Session()) == Path.cwd() / "data"

    queue = controller._default_queue(tmp_path / "recordings" / "session-1")
    assert queue.folder == tmp_path / "recordings" / "session-1"
    assert queue.root == tmp_path / "project" / "data"
    assert queue.runner is bridge.runner
    assert queue.expect_recording is True


def test_the_page_module_knows_nothing_about_queues_or_pipelines(bridge):
    """One queue implementation, and it is not in the GUI layer."""
    module = sys.modules[RecordingPage.__module__]
    for name in ("AnalysisQueue", "AnalysisJob", "JobRunner", "run_pipeline"):
        assert not hasattr(module, name), f"the page imported {name} -- that is a second owner"

    page = _page(bridge)
    assert not [name for name, value in vars(page).items() if isinstance(value, AnalysisQueue)], \
        "the page holds a queue object; the controller owns that lifecycle"


def test_a_second_start_never_produces_a_second_queue(tmp_path, qapp, bridge):
    backend = FakeBackend(tmp_path / "segments", steps={1: 0})
    created: List[AnalysisQueue] = []
    # A moving clock because a person starting a second recording is in a new minute: two
    # sessions, two folders, two queues -- one each, never a second for a live session.
    starts = count(1)

    def clock() -> datetime:
        return datetime(2026, 10, 4, 12, 30) + timedelta(minutes=next(starts))

    controller = _live_controller(tmp_path, backend, bridge,
                                  analysis_root=tmp_path / "data", clock=clock,
                                  queue_factory=_fake_queue(tmp_path, created, bridge.runner))
    page = RecordingPage(Session(), bridge, controller=controller)
    page.room_edit.setText(ROOM)

    page.start_recording()
    try:
        assert _pump(until=lambda: len(created) == 1), "Start produced no queue"
        with pytest.raises(RecordControlError, match="already recording"):
            controller.start("90000003")
        assert page.start_button.isEnabled() is False
        page.start_button.click()            # a test could bypass the widget; the guard holds
        # The recorder reaches the backend on its own thread, so the wait is the same one the
        # tests above do -- the count that must not move is both of them, not the queue's alone.
        assert _pump(until=lambda: backend.started == 1 and len(created) == 1)
        assert len(created) == 1 and backend.started == 1
    finally:
        page.stop_recording()
        assert _pump(timeout=20.0, until=lambda: len(created) == 1 and not bridge.active)

        # A new session gets its own single queue -- the old one ended with its session.
        page.start_recording()
        assert _pump(timeout=20.0, until=lambda: len(created) == 2)
        assert len(created) == 2 and created[0] is not created[1]
        assert created[0].folder != created[1].folder, "one queue per session folder"
        page.stop_recording()
        assert _pump(timeout=20.0, until=lambda: bridge.active == [])
    page.deleteLater()


def test_a_page_start_runs_one_recording_and_one_queue_that_drains_after_it(
        tmp_path, qapp, bridge):
    backend = FakeBackend(tmp_path / "segments", steps={1: 0})
    created: List[AnalysisQueue] = []
    controller = _live_controller(tmp_path, backend, bridge,
                                  analysis_root=tmp_path / "data",
                                  queue_factory=_fake_queue(tmp_path, created, bridge.runner))
    page = RecordingPage(Session(), bridge, controller=controller)
    page.room_edit.setText(ROOM)

    page.start_recording()
    assert _pump(until=lambda: len(created) == 1), "Start produced no queue"
    assert _pump(until=lambda: any(name.startswith("analysis-queue")
                                   for name in bridge.active)), bridge.active
    assert len(created) == 1 and created[0].runner is bridge.runner
    assert _pump(until=lambda: page.analysis_label.text().startswith(("watching", "working")))

    page.stop_recording()
    assert page.state_label.text() in ("stopping...", "stopped"), page.state_label.text()
    assert _pump(timeout=20.0, until=lambda: page.analysis_label.text().startswith("drained")), \
        page.analysis_label.text()
    assert _pump(timeout=20.0, until=lambda: bridge.active == [])

    assert page.queue_label.text() == "1 analyzed"
    assert page.latest_label.text() == "#0 -- analyzed"
    assert page.poll.isActive() is False, "the page keeps reading a queue that has finished"
    assert len(created) == 1
    page.deleteLater()


def test_the_analysis_row_shows_the_queue_states_the_controller_reports(bridge):
    page = _page(bridge)
    shown = (("idle", 0, "idle"),
             ("watching", 0, "watching -- 0 segment(s) processed by this queue"),
             ("working", 1, "working -- 1 segment(s) processed by this queue"),
             ("drained", 2, "drained -- 2 segment(s) processed by this queue"),
             ("stopped", 2, "stopped -- 2 segment(s) processed by this queue"))
    for state, processed, expected in shown:
        page.render(_status(state="recording", queue_state=state, queue_processed=processed))
        assert page.analysis_label.text() == expected
        assert "#666" in page.analysis_label.styleSheet()

    page.render(_status(state="recording", queue_state="failed", queue_processed=0,
                        queue_error="the analysis queue did not start: no writable folder"))
    assert page.analysis_label.text().startswith("error")
    assert "#c33" in page.analysis_label.styleSheet()
    assert "no writable folder" in page.message_label.text()


def test_the_page_keeps_polling_while_the_queue_drains_after_the_recorder(bridge):
    """Stop ends the recording; the screen still has to follow the queue to its ending."""
    from app.gui.core.jobs import JobEvent

    controller = FakeController()
    page = _page(bridge, controller)
    working = _status(state="stopped", job_name="recording-1", segments=2,
                      queue_state="working", queue_job_name="analysis-queue-session",
                      queue_processed=1, last_index=1, last_status="complete",
                      last_analysis_status="analyzed",
                      analysis_counts={"unanalyzed": 1, "analyzed": 1})
    controller._status = working
    page.refresh()
    assert page.poll.isActive() is True
    assert page.analysis_label.text().startswith("working")

    drained = _status(state="stopped", job_name="recording-1", segments=2,
                      queue_state="drained", queue_job_name="analysis-queue-session",
                      queue_processed=2, last_index=1, last_status="complete",
                      last_analysis_status="analyzed", analysis_counts={"analyzed": 2})
    controller._status = drained
    # A queue event counts as much as the recorder's own -- that is how the drain gets shown.
    page._on_event(JobEvent(kind="progress", job="analysis-queue-session",
                            message="segment 1 analyzed"))
    assert page.analysis_label.text().startswith("drained")
    assert page.queue_label.text() == "2 analyzed"
    assert page.poll.isActive() is False

    # An event from somebody else's job must not wake this page.
    page.poll.start()
    page._on_event(JobEvent(kind="progress", job="cut-clips-elsewhere", message="other work"))
    assert page.poll.isActive() is True


def test_a_record_only_controller_says_so_instead_of_looking_stuck(bridge):
    page = _page(bridge)
    page.render(_status(state="stopped", session_status="stopped", queue_state="idle",
                        segments=1, last_index=0, last_status="complete",
                        last_analysis_status="unanalyzed",
                        analysis_counts={"unanalyzed": 1}))
    assert page.analysis_label.text() == "idle"
    assert "no artifacts folder" in page.message_label.text()


# --- the stop button, the frozen backend words, and the test mode -------------------

def test_the_stop_button_tint_keeps_fluent_icon_spacing(bridge):
    """The overlap fix: the tint is one appended rule, not a replacement of Fluent's sheet.

    A bare ``setStyleSheet`` dropped the ``PushButton[hasIcon=true]`` padding rule with it,
    which is what left the CANCEL icon on top of the label.
    """
    page = _page(bridge)
    assert "hasIcon" in page.stop_button.styleSheet()

    page.render(_status(state="recording", manifest=Path("X:/recording.json")))
    armed = page.stop_button.styleSheet()
    assert "#c33" in armed, "an armed Stop button is not tinted"
    assert "hasIcon" in armed, "the tint replaced Fluent's sheet; the icon padding is gone"

    page.render(_status(state="idle"))
    plain = page.stop_button.styleSheet()
    assert "#c33" not in plain
    assert "hasIcon" in plain
    # Both buttons keep the Fluent rule they are drawn with.
    assert "hasIcon" in page.start_button.styleSheet()


def test_the_frozen_status_words_are_shown_in_the_interface_language(bridge):
    from app.i18n import set_language

    page = _page(bridge)
    set_language("zh_CN")
    page.retranslate()
    page.render(_status(state="stopped", manifest=Path("X:/recording.json"),
                        session_status="stopped", alignment_status="unverified",
                        danmaku_state="failed", last_index=3, last_status="complete",
                        last_duration_seconds=62.5, last_analysis_status="unanalyzed"))

    assert page.state_label.text() == "已停止"
    assert page.alignment_label.text() == "未校验"
    assert page.danmaku_state_label.text() == "失败"
    assert page.segment_label.text() == "#3 -- 已完成，62.5 秒"
    assert page.latest_label.text() == "#3 -- 未分析"
    assert "会话 已停止" in page.message_label.text()


def test_the_recorder_stop_sentence_is_re_worded_and_a_foreign_error_passes_through(bridge):
    from app.i18n import set_language

    page = _page(bridge)
    set_language("zh_CN")
    page.render(_status(state="stopped", manifest=Path("X:/recording.json"),
                        message="stopped by the user"))
    assert page.message_label.text() == "用户已停止"

    page.render(_status(state="stopped", manifest=Path("X:/recording.json"),
                        message="recorded 60 s"))
    assert page.message_label.text() == "已录制 60 秒"

    page.render(_status(state="stopped", manifest=Path("X:/recording.json"),
                        message="asking the recorder to stop"))
    assert page.message_label.text() == "正在请求录制器停止"

    # Not one of the recorder's own sentences: shown as it came, never guessed at.
    page.render(_status(state="failed", error="room 999 is not broadcasting (replay/offline)"))
    assert page.message_label.text() == "room 999 is not broadcasting (replay/offline)"


def test_the_test_mode_is_off_by_default_and_sends_a_runtime_limit(bridge):
    controller = FakeController()
    page = _page(bridge, controller)
    assert page.selected_test_seconds() is None, "the test mode must default to off"

    page.room_edit.setText(ROOM)
    page.start_button.click()
    assert controller.last_start_kwargs == {"test_duration_seconds": None}
    assert page.selected_segment() == "20m", "a normal start is unchanged"

    page.stop_button.click()
    page.segment_choice.setCurrentIndex(page.segment_choice.count() - 1)
    assert page.selected_test_seconds() == 60.0
    page.start_button.click()
    assert controller.last_start_kwargs == {"test_duration_seconds": 60.0}
    assert page.selected_segment() == "20m"
    assert seconds_for(page.selected_segment()) == 1200.0, \
        "the test mode rewrote the user's segment setting"

    page.stop_button.click()
    page.segment_choice.setCurrentIndex(1)
    assert page.selected_test_seconds() is None, "a real preset turns the limit back off"
    assert page.selected_segment() == "20m"


def test_the_one_minute_choice_lives_in_the_segment_combo(bridge):
    """The user asked where the 1-minute option was: it is the last entry of the Segment
    combo, annotated with its own name -- visible on the page, no separate row."""
    from PySide6.QtWidgets import QLabel
    from app.i18n import tr

    page = _page(bridge)
    combo = page.segment_choice
    assert page.isAncestorOf(combo), "the combo is not in the page's layout tree"
    assert combo.isVisibleTo(page), "the combo is hidden"

    assert isinstance(combo.currentData(), str), "the combo must default to a real preset"
    assert page.selected_test_seconds() is None
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert texts[:len(PRESETS)] == [tr("segment_preset_minutes", n=f"{p.minutes:g}")
                                    for p in PRESETS]
    assert texts[len(PRESETS)] == tr("test_mode_option_one_minute")
    assert not hasattr(page, "test_mode_choice"), "the separate test row is still there"
    assert tr("segment_label") in [w.text() for w in page.findChildren(QLabel)], \
        "the row has no 分段 / Segment caption"

    combo.setCurrentIndex(combo.count() - 1)
    assert combo.currentText() == tr("test_mode_option_one_minute")
    assert page.selected_test_seconds() == TEST_DURATION_SECONDS


def test_the_mode_row_names_the_test_only_while_that_run_is_on_screen(bridge):
    controller = FakeController()
    page = _page(bridge, controller)
    page.room_edit.setText(ROOM)
    assert page.mode_label.text() == "Normal"

    page.segment_choice.setCurrentIndex(page.segment_choice.count() - 1)
    page.start_recording()
    assert page.mode_label.text() == "1-minute test mode"
    assert page.segment_choice.isEnabled() is False, "the running run owns the choice"

    page.stop_recording()
    assert page.mode_label.text() == "Normal", "a finished test is not still running"
    assert page.segment_choice.isEnabled() is True


def test_a_test_run_records_for_its_limit_and_ends_through_the_normal_stop(
        tmp_path, qapp, bridge):
    """The whole point of the mode: Start, at most the limit, then the ordinary ending --
    the recorder is asked to stop, the queue drains, and the page shows the final state."""
    backend = FakeBackend(tmp_path / "segments", steps={1: 0})
    created: List[AnalysisQueue] = []
    controller = _live_controller(tmp_path, backend, bridge,
                                  analysis_root=tmp_path / "data",
                                  queue_factory=_fake_queue(tmp_path, created, bridge.runner))
    page = RecordingPage(Session(), bridge, controller=controller)
    page.room_edit.setText(ROOM)
    last = page.segment_choice.count() - 1
    page.segment_choice.setCurrentIndex(last)
    # The shipped entry is 60 s; the seam is its own data, so the same path is proven
    # without a test that waits a minute.
    page.segment_choice.setItemData(last, 0.001)

    page.start_recording()
    # Asserted from the snapshot start() returns, before anything is pumped: this run's limit is
    # a millisecond, so by the time the queue exists the recorder has usually already ended and
    # the mode row has correctly gone back to naming the normal mode (asserted at the end).
    assert page.mode_label.text() == "1-minute test mode"
    assert _pump(until=lambda: len(created) == 1)
    assert _pump(timeout=20.0, until=lambda: page.state_label.text() == "stopped"), \
        page.message_label.text()
    assert backend.stop_calls == 1, "the limit ends a run the ordinary way, not by a kill"
    assert "recorded 0.001 s" in page.message_label.text()
    assert _pump(timeout=20.0, until=lambda: page.analysis_label.text().startswith("drained"))
    assert page.queue_label.text() == "1 analyzed"
    assert page.mode_label.text() == "Normal", "the test row does not outlive its run"
    assert page.poll.isActive() is False
    page.deleteLater()


# --- 导入外部回放: the import card --------------------------------------------------------

LIVE = "archive-live-77"
CLOCK_TEXT = "2026-10-05 20:00:00"


class FakeImporter:
    """The importer verbs the page uses; the archive walk and its queue stay out of the GUI."""

    def __init__(self, script: Optional[List[ImportStatus]] = None) -> None:
        self.recordings_root = Path("X:/recordings")
        self.calls: List[Any] = []
        self._script = list(script or [])
        self._status = ImportStatus()

    def status(self) -> ImportStatus:
        return self._status

    def start(self, *, videos: Any, live_id: str, room_id: str = "",
              aligned_at: Any = None) -> ImportStatus:
        self.calls.append(("start", list(videos), live_id, room_id, aligned_at))
        if self._script:
            self._status = self._script.pop(0)
        else:
            self._status = ImportStatus(state="importing", live_id=live_id,
                                        folder=self.recordings_root / f"import-{live_id}",
                                        progress=0.5, message="1200/2400 archived danmaku")
        return self._status

    def cancel(self, *, wait: bool = False) -> ImportStatus:
        self.calls.append(("cancel", wait))
        self._status = ImportStatus(state="cancelled", live_id=self._status.live_id,
                                    folder=self._status.folder)
        return self._status


class StrictImporter:
    """Only start/cancel/status: a page that reached into the walk would fail here."""

    def __init__(self) -> None:
        self.recordings_root = Path("X:/recordings")
        self.seen: List[str] = []

    def status(self) -> ImportStatus:
        self.seen.append("status")
        return ImportStatus()

    def start(self, **kwargs) -> ImportStatus:
        self.seen.append("start")
        return ImportStatus(state="importing", live_id=LIVE,
                            folder=self.recordings_root / f"import-{LIVE}")

    def cancel(self, **kwargs) -> ImportStatus:
        self.seen.append("cancel")
        return ImportStatus(state="cancelled", live_id=LIVE,
                            folder=self.recordings_root / f"import-{LIVE}")

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the page reached for importer.{name}, which it does not own")


def _filled(page: RecordingPage) -> None:
    """The three facts, typed the way a person would type them."""
    page.import_videos = [Path("X:/replay/part1.mp4"), Path("X:/replay/part2.mp4")]
    page.import_live_edit.setText(LIVE)
    page.import_room_edit.setText(ROOM)
    page.import_align_edit.setText(CLOCK_TEXT)


def test_the_import_card_sends_the_live_id_the_files_and_the_typed_clock(bridge):
    importer = FakeImporter()
    page = _page(bridge, importer=importer)
    _filled(page)

    page.import_start_button.click()

    assert importer.calls == [("start", page.import_videos, LIVE, ROOM,
                               parse_alignment(CLOCK_TEXT))]
    assert page.import_state_label.text() == "Reading the danmaku archive"
    assert page.import_detail_label.text() == "Archive danmaku read: 50%"
    assert page.import_start_button.isEnabled() is False
    assert page.import_cancel_button.isEnabled() is True
    assert page.import_live_edit.isEnabled() is False
    assert page.import_poll.isActive() is True
    page.deleteLater()


def test_a_missing_fact_is_refused_before_the_importer_is_asked(bridge):
    """The clock especially: an import with a guessed alignment mis-maps every message."""
    cases = [
        (lambda page: page.import_live_edit.setText(""),
         "Enter the archive's live id first"),
        (lambda page: setattr(page, "import_videos", []), "Choose the replay files first"),
        (lambda page: page.import_align_edit.setText("around eight"),
         "Type the alignment time, e.g. 2026-10-05 20:00:00"),
    ]
    for break_fact, expected in cases:
        importer = FakeImporter()
        page = _page(bridge, importer=importer)
        _filled(page)
        break_fact(page)

        page.import_start_button.click()

        assert importer.calls == [], str(break_fact)
        assert page.import_detail_label.text() == expected
        page.deleteLater()


def test_the_import_card_shows_what_the_importer_wrote(tmp_path, bridge):
    folder = tmp_path / "recordings" / f"import-{LIVE}-20261005-200000"
    ready = ImportStatus(
        state="ready", folder=folder, live_id=LIVE, queue_state="drained",
        summary={"records": 412, "unmapped": 6, "segments": 2,
                 "sliced": [f"{LIVE}-seg000000", f"{LIVE}-seg000001"]})
    importer = FakeImporter([ready])
    page = _page(bridge, importer=importer)
    _filled(page)

    emitted: List[str] = []
    page.sessionReady.connect(lambda path: emitted.append(path))
    page.import_start_button.click()
    page.refresh_import()
    page.refresh_import()

    assert page.import_state_label.text() == "Import finished, ready to review"
    assert ("412 danmaku (6 outside the replay's window), 2 segment(s), 2 sliced."
            in page.import_detail_label.text())
    assert page.import_folder_label.text() == f"Session folder: {folder}"
    assert emitted == [str(folder)], "the hand-off to review fires once, not on every poll"
    assert page.import_start_button.isEnabled() is True
    assert page.import_poll.isActive() is False
    page.deleteLater()


def test_a_refused_import_shows_the_importers_sentence_and_hands_nothing_over(tmp_path, bridge):
    folder = tmp_path / "recordings" / f"import-{LIVE}-20261005-200000"
    importer = FakeImporter([ImportStatus(state="failed", folder=folder, live_id=LIVE,
                                         error="b.mp4: no duration could be measured")])
    page = _page(bridge, importer=importer)
    _filled(page)

    emitted: List[str] = []
    page.sessionReady.connect(lambda path: emitted.append(path))
    page.import_start_button.click()

    assert page.import_state_label.text() == "Import failed"
    assert page.import_detail_label.text() == "b.mp4: no duration could be measured"
    assert emitted == []
    page.deleteLater()


def test_cancelling_an_import_is_the_importers_verb(bridge):
    importer = FakeImporter()
    page = _page(bridge, importer=importer)
    _filled(page)
    page.import_start_button.click()
    importer.calls.clear()

    page.import_cancel_button.click()

    assert importer.calls == [("cancel", False)]
    assert page.import_state_label.text() == "Import cancelled"
    assert page.import_poll.isActive() is False
    page.deleteLater()


def test_the_page_asks_the_importer_for_nothing_but_start_cancel_status(bridge):
    importer = StrictImporter()
    page = _page(bridge, importer=importer)
    _filled(page)
    page.import_start_button.click()
    page.import_cancel_button.click()
    page.refresh_import()
    page.poll.timeout.emit()

    assert importer.seen[0] == "status"
    assert set(importer.seen) == {"status", "start", "cancel"}
    page.deleteLater()


def test_the_pages_importer_is_wired_to_the_project_and_the_archive_api(tmp_path, qapp, bridge):
    """The real importer, over a settings object -- no socket, no ffprobe run in this test."""
    session = Session()
    session.settings.set("recording", "root", str(tmp_path / "recordings"))
    session.settings.set("media", "ffprobe", "ffprobe-not-here")
    page = RecordingPage(session, bridge, controller=FakeController())

    assert page.importer.recordings_root == tmp_path / "recordings"
    assert page.importer.analysis_root == analysis_root(session)
    assert page.importer.client is None, "a real import builds its client from settings"
    api = session.settings.api_settings()
    assert page.importer.settings.danmaku_base_url == api.danmaku_base_url
    assert page.importer.probe is not ffprobe_duration
    assert page.importer.probe(Path("X:/gone.mp4")) is None
    page.deleteLater()


def test_the_import_card_never_becomes_a_second_pipeline(bridge):
    """The same layering pin as the recording, one layer over: no walk, no queue in the page."""
    module = sys.modules[RecordingPage.__module__]
    for name in ("ImportReplayJob", "import_replay", "DanmakusApiLiveSource",
                 "collect_archive"):
        assert not hasattr(module, name), f"the page imported {name} -- that is a second owner"
    page = _page(bridge, importer=FakeImporter())
    assert not any(isinstance(value, AnalysisQueue) for value in vars(page).values())
    page.deleteLater()
