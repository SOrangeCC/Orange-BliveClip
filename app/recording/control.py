"""Record control: the start / stop / status surface between the GUI and the recorder.

The layering this module exists to keep straight::

    GUI  ->  RecordController  -->  RecordingJob   -->  RecordingBackend  -->  ffmpeg
                        |
                        +--------  DanmakuCollectionJob -> LiveDanmakuSource  (live danmaku)
                        |
                        +--------  AnalysisQueue  -->  AnalysisJob       -->  run_pipeline

So the window never builds an argv, never holds a ``Popen``, and never polls a process: it
calls :meth:`RecordController.start`, :meth:`stop`, :meth:`status`, and subscribes to the
job events the controller forwards. All of the recorder's knowledge about files and
subprocesses stays one layer down.

Given an ``analysis_root`` the controller also **owns the queue's lifecycle** for the session
it starts: the queue is posted on the same runner right after the recorder, and it is never
asked to die with the recording -- it drains the segments the recorder closed and ends by
itself (``drained``), which is why one segment is never analyzed twice and a stopped
recording never loses a verdict. Without ``analysis_root`` the controller records only, as in
V0.3.

With ``collect_danmaku`` it owns a third job's lifecycle the same way, posted *before* the queue
because the queue reads its evidence gate from the folder that collector writes into. A
collector that cannot start is a message to show, never a stopped recording: the media is the
expensive part, and a session whose chat endpoint refused is still a session.

The controller is Qt-free and caches nothing about the media: a status snapshot re-reads
``recording.json``, so what the GUI shows is exactly what a later run would resume from.
One recording at a time -- a session is one long-lived recorder process, and a second
concurrent recording is a different feature with different questions (which folder, whose
CPU, whose stop button).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..clips.extract import ffprobe_duration
from ..gui.core.jobs import Job, JobEvent, JobRunner
from .backends import DEFAULT_SEGMENT_SECONDS, RecordingBackend
from .collection import DEFAULT_POLL_SECONDS as DANMAKU_POLL_SECONDS
from .collection import default_source_factory, gate_for
from .job import RecordingJob
from .manifest import ANALYSIS_STATUSES, MANIFEST_NAME, RecordingManifest, load_manifest
from .presets import PresetError, seconds_for
from .queue import DEFAULT_POLL_SECONDS, AnalysisQueue
from .session import map_wallclock_to_session, timeline_of
from .source import StreamResolver

#: The controller's own states. ``stopping`` means the recorder was asked to quit and the
#: job thread has not reported back yet -- the difference matters to a button label.
CONTROLLER_STATES = ("idle", "recording", "stopping", "stopped", "failed")

#: The queue states that mean "there is still something to see". The rest are endings.
QUEUE_LIVE_STATES = ("watching", "working")

TERMINAL_EVENT_KINDS = ("finished", "failed", "cancelled")

STATE_BY_EVENT = {"finished": "stopped", "cancelled": "stopped", "failed": "failed"}


class RecordControlError(RuntimeError):
    """The request cannot be honoured: busy, idle, or no folder was ever chosen."""


@dataclass(frozen=True)
class RecordStatus:
    """Everything the GUI is allowed to show about recording, in one snapshot."""

    state: str = "idle"
    room_id: Optional[str] = None
    folder: Optional[Path] = None
    manifest: Optional[Path] = None
    session_status: Optional[str] = None
    segments: int = 0
    counts: Dict[str, int] = None  # type: ignore[assignment]
    recorded_seconds: float = 0.0
    segment_seconds: float = DEFAULT_SEGMENT_SECONDS
    to_analyze: List[int] = None  # type: ignore[assignment]
    analysis_counts: Dict[str, int] = None  # type: ignore[assignment]
    #: The newest manifest row and how far it got. While a recorder owns a file that row is
    #: the current segment, so the GUI can name it without reading the file itself.
    last_index: Optional[int] = None
    last_status: Optional[str] = None
    last_analysis_status: Optional[str] = None
    #: The newest row's measured duration. Only a closed segment has one; an open row is
    #: ``None`` because this project has no verified clock for a file still being written.
    last_duration_seconds: Optional[float] = None
    #: The queue the controller runs for this session. ``queue_state`` is the queue's own
    #: lifecycle (``idle`` when no queue was asked for), not a re-labelled manifest read.
    queue_state: str = "idle"
    queue_job_name: str = ""
    queue_processed: int = 0
    queue_error: Optional[str] = None
    #: V0.5 session identity and clock. ``elapsed_session_seconds`` is the wall clock mapped
    #: onto the session timeline, so it keeps counting while the recorder is mid-segment --
    #: ``recorded_seconds`` cannot, because no file has measured the open one yet.
    session_id: str = ""
    alignment_status: Optional[str] = None
    elapsed_session_seconds: Optional[float] = None
    #: The live danmaku collector this controller runs for the session, when collection was
    #: asked for. ``danmaku_state`` is ``idle`` when it was not; ``danmaku_records`` counts what
    #: is stored, and ``danmaku_unmapped`` how much of it belongs to no segment.
    danmaku_state: str = "idle"
    danmaku_records: int = 0
    danmaku_unmapped: int = 0
    danmaku_sliced: List[int] = None    # type: ignore[assignment]
    danmaku_error: Optional[str] = None
    job_name: str = ""
    message: str = ""
    error: Optional[str] = None
    result: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.state not in CONTROLLER_STATES:
            raise RecordControlError(f"unknown controller state {self.state!r}")

    @property
    def active(self) -> bool:
        return self.state in ("recording", "stopping")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "room_id": self.room_id,
            "folder": None if self.folder is None else str(self.folder),
            "manifest": None if self.manifest is None else str(self.manifest),
            "session_status": self.session_status,
            "segments": self.segments,
            "counts": dict(self.counts or {}),
            "recorded_seconds": self.recorded_seconds,
            "segment_seconds": self.segment_seconds,
            "to_analyze": list(self.to_analyze or []),
            "analysis_counts": dict(self.analysis_counts or {}),
            "last_index": self.last_index,
            "last_status": self.last_status,
            "last_analysis_status": self.last_analysis_status,
            "last_duration_seconds": self.last_duration_seconds,
            "queue_state": self.queue_state,
            "queue_job_name": self.queue_job_name,
            "queue_processed": self.queue_processed,
            "queue_error": self.queue_error,
            "session_id": self.session_id,
            "alignment_status": self.alignment_status,
            "elapsed_session_seconds": self.elapsed_session_seconds,
            "danmaku_state": self.danmaku_state,
            "danmaku_records": self.danmaku_records,
            "danmaku_unmapped": self.danmaku_unmapped,
            "danmaku_sliced": list(self.danmaku_sliced or []),
            "danmaku_error": self.danmaku_error,
            "job_name": self.job_name,
            "message": self.message,
            "error": self.error,
        }


def _idle() -> RecordStatus:
    return RecordStatus(counts={}, to_analyze=[], analysis_counts={}, danmaku_sliced=[],
                        result={})


def session_folder_name(room_id: str, when: Optional[datetime] = None) -> str:
    """A sortable, room-identifying folder name for one recording session."""
    return f"{str(room_id).strip()}-{(when or datetime.now()):%Y%m%d-%H%M%S}"


@dataclass
class _Session:
    """The live bookkeeping for one started recording."""

    room_id: str
    folder: Path
    job: Job
    handle: Any = None
    state: str = "recording"
    segment_seconds: float = DEFAULT_SEGMENT_SECONDS
    message: str = ""
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    #: The queue this controller started for this folder, plus the two things only the
    #: queue itself knows: its job name and why it refused to run.
    queue: Any = None
    queue_job: str = ""
    queue_error: Optional[str] = None
    #: The danmaku collector for this folder, same three fields for the same three reasons.
    collector: Any = None
    collector_job: str = ""
    collector_error: Optional[str] = None


class RecordController:
    """Start and stop one background recording at a time, and report on it."""

    def __init__(self, resolver: StreamResolver, backend: RecordingBackend, *,
                 recordings_root: Optional[Path] = None,
                 runner: Optional[JobRunner] = None,
                 on_event: Optional[Callable[[JobEvent], None]] = None,
                 segment: Any = None,
                 poll_interval: float = 5.0,
                 stop_timeout: float = 10.0,
                 analysis_root: Optional[Path] = None,
                 queue_poll_seconds: float = DEFAULT_POLL_SECONDS,
                 queue_factory: Optional[Callable[[Path], Any]] = None,
                 collect_danmaku: bool = False,
                 danmaku_poll_seconds: float = DANMAKU_POLL_SECONDS,
                 collector_factory: Optional[Callable[[Path], Any]] = None,
                 danmaku_source_factory: Optional[Callable[[Any], Any]] = None,
                 danmaku_settings: Optional[Any] = None,
                 duration_probe: Optional[Callable[[Path], Optional[float]]] = ffprobe_duration,
                 clock: Callable[[], datetime] = datetime.now) -> None:
        self.resolver = resolver
        self.backend = backend
        self.recordings_root = None if recordings_root is None else Path(recordings_root)
        self.on_event = on_event
        self._runner = runner if runner is not None else JobRunner()
        #: Register as a watcher of whichever runner is in play. When the GUI hands over its
        #: shared runner, this is the only way the controller learns that its job ended --
        #: without it the session would sit in ``recording`` forever.
        self._runner.add_listener(self._publish)
        #: Normalized segment length in seconds, or None for the backend default. GUI
        #: preset wording never reaches this layer -- see :mod:`app.recording.presets`.
        self._segment_seconds = None if segment is None else seconds_for(segment)
        self.poll_interval = float(poll_interval)
        self.stop_timeout = float(stop_timeout)
        #: The artifacts **base** (the pipeline's ``--out-dir``, ``<project>/data``). With it
        #: the controller also runs the session's :class:`AnalysisQueue`; without it a
        #: recording is recorded and analyzed by whoever asked for the analysis.
        self.analysis_root = None if analysis_root is None else Path(analysis_root)
        self.queue_poll_seconds = float(queue_poll_seconds)
        self._queue_factory = queue_factory or self._default_queue
        #: V0.5: collect this session's danmaku while it records, so M2 has evidence about a
        #: live that is still happening. Needs an ``analysis_root`` to write slices into, the
        #: same base the queue reads -- one artifacts layout, one owner per file.
        self.collect_danmaku = bool(collect_danmaku) and self.analysis_root is not None
        self.danmaku_poll_seconds = float(danmaku_poll_seconds)
        self._collector_factory = collector_factory or self._default_collector
        #: None keeps the production source (Bilibili's own chat WebSocket, addressed by the
        #: session's room id and configured through ``danmaku_settings``); a test or a CLI passes
        #: a factory that returns a scripted :class:`LiveDanmakuSource`.
        #:
        #: ``danmaku_settings`` is the API :class:`~app.config.settings.Settings`, and it is a
        #: parameter rather than a fresh default because the recorder runs cookie-free while the
        #: chat token call does not: a session has to collect with the cookie the person
        #: configured, not with whatever an unconfigured ``Settings()`` happens to say.
        #:
        #: The default is *built* here, not passed as the function itself:
        #: :func:`default_source_factory` returns the factory the collector later calls with the
        #: manifest -- whose live id only exists once the resolver has answered. Storing the
        #: function handed the job a factory of factories, and its first ``source.name`` read
        #: raised ``AttributeError: 'function' object has no attribute 'name'`` -- which is
        #: exactly what a live GUI session showed before this was fixed.
        self._danmaku_source_factory = (danmaku_source_factory
                                        or default_source_factory(None, danmaku_settings))
        self.duration_probe = duration_probe
        self.clock = clock
        self._current: Optional[_Session] = None
        self._last: Optional[_Session] = None
        self._lock = threading.Lock()

    # --- queries ----------------------------------------------------------------

    @property
    def runner(self) -> JobRunner:
        """The runner this controller posts jobs on -- shared with the GUI when given one."""
        return self._runner

    def status(self) -> RecordStatus:
        """The current snapshot: controller state first, manifest numbers second."""
        with self._lock:
            session = self._current or self._last
            if session is None:
                return _idle()
            return self._status_of(session)

    def active_room(self) -> Optional[str]:
        with self._lock:
            return None if self._current is None else self._current.room_id

    # --- commands ----------------------------------------------------------------

    def start(self, room_id: str, *, folder: Optional[Path] = None,
              segment: Any = None, resume: bool = True,
              test_duration_seconds: Optional[float] = None,
              wait: bool = False) -> RecordStatus:
        """Begin recording ``room_id`` and return immediately (unless ``wait``).

        A bad segment duration is rejected here rather than a layer down: the caller is a
        widget that can show the message, the job can only log it.

        ``test_duration_seconds`` is the runtime test limit -- the one-minute test mode. The
        recorder stops itself once that much wall-clock time has passed and the run ends the
        way a user stop does: the ordinary stop ladder, a closed manifest, and a queue that
        drains what it has. It is a per-run override only: the user's segment length is
        untouched, and the next start without the argument records normally.
        """
        key = str(room_id).strip()
        if not key:
            raise RecordControlError("no room id given")
        limit: Optional[float] = None
        if test_duration_seconds is not None:
            try:
                limit = float(test_duration_seconds)
            except (TypeError, ValueError):
                raise RecordControlError(
                    f"the test duration must be a number of seconds, got "
                    f"{test_duration_seconds!r}") from None
            if not math.isfinite(limit) or limit <= 0:
                raise RecordControlError(
                    f"the test duration must be a positive number of seconds, got {limit!r}")
        with self._lock:
            if self._current is not None and self._current.state == "recording":
                raise RecordControlError(
                    f"already recording room {self._current.room_id} in "
                    f"{self._current.folder}; stop it before starting another")
            try:
                seconds = self._segment_seconds
                if segment is not None:
                    seconds = seconds_for(segment)
                elif seconds is None:
                    seconds = DEFAULT_SEGMENT_SECONDS
            except PresetError as e:
                raise RecordControlError(str(e)) from None
            target = self._target_folder(folder, key)
            job = RecordingJob(key, target, self.resolver, self.backend,
                               segment_seconds=seconds, poll_interval=self.poll_interval,
                               stop_timeout=self.stop_timeout, resume=resume,
                               duration_limit=limit,
                               duration_probe=self.duration_probe)
            session = _Session(room_id=key, folder=target, job=job,
                               segment_seconds=seconds)
            self._current = session
            self._last = None
            handle = None
        try:
            handle = self._runner.start(job)
        except Exception as e:
            with self._lock:
                session.state = "failed"
                session.error = f"the recording job could not start: {e}"
                self._current = None
                self._last = session
            raise RecordControlError(session.error) from e
        session.handle = handle
        if self.collect_danmaku:
            self._start_collector(session)
        if self.analysis_root is not None:
            self._start_queue(session)
        if wait:
            self._join(session, self.stop_timeout + 60.0)
        return self.status()

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> RecordStatus:
        """Ask the running recording to stop and return its status.

        Cancellation is the only lever this layer has, and that is deliberate: the job
        already owns the stop/terminate/kill ladder and the manifest write that follows it.
        """
        with self._lock:
            session = self._current
            if session is None:
                raise RecordControlError("nothing is recording")
            session.state = "stopping"
            session.message = "asking the recorder to stop"
        session.handle.cancel()
        if wait:
            self._join(session, timeout if timeout is not None
                       else self.stop_timeout + self.poll_interval + 30.0)
        return self.status()

    # --- internals ----------------------------------------------------------------

    def _default_queue(self, folder: Path) -> AnalysisQueue:
        """The queue this controller builds for a session it just started.

        ``expect_recording`` is the part worth stating: this queue belongs to a recording
        that may not have written its manifest yet, so a ``stopped`` file in the folder is
        read as "the previous run", never as "this session is done". A factory that builds
        its own queue owns that decision -- the GUI uses this default.

        The gate is the other half of that decision: when this controller collects danmaku, a
        closed segment is only *evidence-complete* once its chat slice has landed, so the queue
        asks the folder. A folder no collector ever wrote (a pre-V0.5 session, or one where
        collection was not asked for) gets no gate and keeps the old behaviour.
        """
        return AnalysisQueue(folder, root=self.analysis_root, runner=self._runner,
                             poll_seconds=self.queue_poll_seconds, expect_recording=True,
                             gate=(gate_for(folder) if self.collect_danmaku else None))

    def _default_collector(self, folder: Path) -> Any:
        """The danmaku collector this controller builds for a session it just started."""
        from .collection import DanmakuCollectionJob

        return DanmakuCollectionJob(folder, root=self.analysis_root,
                                    source_factory=self._danmaku_source_factory,
                                    runner=self._runner,
                                    poll_seconds=self.danmaku_poll_seconds)

    def _start_collector(self, session: _Session) -> None:
        """Post this session's danmaku collector, before its queue.

        Before the queue on purpose: the queue asks the folder for its evidence gate, and the
        gate only exists once a collector has written its state. A collector that cannot start
        is an error to show, never a reason to stop recording -- the recorder does not read
        anything from here, and a session without live danmaku is still a session with media.
        """
        try:
            collector = self._collector_factory(session.folder)
            collector.start()
        except Exception as e:
            with self._lock:
                session.collector_error = f"the danmaku collector did not start: {e}"
            return
        with self._lock:
            session.collector = collector
            session.collector_job = collector.name

    def _settle_collector(self, session: _Session) -> Any:
        """Hand an attached collector its recorder's ending, or stop one that has nothing to do.

        Mirrors :meth:`_settle_queue`: the tail of a live is worth having, so the collector is
        told the recording is over and left to finish its own final pass. The exception is a
        folder with no manifest at all, where there is no session to collect for.
        """
        collector = session.collector
        if collector is None:
            return None
        if (session.folder / MANIFEST_NAME).exists():
            collector.recording_finished()
            return None
        session.collector = None
        session.collector_job = ""
        return collector

    def _start_queue(self, session: _Session) -> None:
        """Post this session's analysis queue on the runner the recorder is already using.

        One queue per session folder, and the controller is the only thing that creates it:
        a page that wanted the same behaviour must ask this controller, not build another.
        A queue that cannot start is an error to show, not a reason to stop recording --
        the media is the expensive part, and the segments stay on disk for a later pass.
        """
        try:
            queue = self._queue_factory(session.folder)
            queue.start()
        except Exception as e:
            with self._lock:
                session.queue_error = f"the analysis queue did not start: {e}"
            return
        orphan = None
        with self._lock:
            session.queue = queue
            session.queue_job = queue.name
            if session.state not in ("recording", "stopping"):
                # The recorder already answered, before this queue was even attached.
                orphan = self._settle_queue(session)
        if orphan is not None:
            orphan.stop(wait=False)

    def _settle_queue(self, session: _Session) -> Any:
        """Hand an attached queue its recorder's ending, or take it away if it can never read one.

        A finished recording does not end its queue: the segments it closed are still work,
        so the queue is told the run is over and left to drain. The single case that must not
        outlive the session is a folder with no manifest at all -- usually a resolve failure
        before any session state was written -- and that queue is cancelled instead, which the
        caller does outside the lock. Returned rather than stopped so the cancel is not made
        while the controller lock is held.
        """
        queue = session.queue
        if queue is None:
            return None
        if (session.folder / MANIFEST_NAME).exists():
            queue.recording_finished()
            return None
        session.queue = None
        session.queue_job = ""
        return queue

    def _join(self, session: _Session, timeout: float) -> None:
        if session.handle is not None and not session.handle.wait(timeout=timeout):
            with self._lock:
                session.message = "the recorder is still shutting down"

    def _publish(self, event: JobEvent) -> None:
        """Update the controller's own view, then hand the event to the GUI's listener."""
        orphans: List[Any] = []
        with self._lock:
            session = self._current
            if session is None or session.job.name != event.job:
                session = self._last if (self._last and self._last.job.name == event.job) else None
            if session is not None and event.kind in TERMINAL_EVENT_KINDS:
                session.state = STATE_BY_EVENT[event.kind]
                # A failure's readable text is in ``message``; ``error`` is only the class
                # name, which is not something to show a person who just typed a room id.
                session.error = (event.message or event.error) if event.kind == "failed" else None
                if event.kind == "failed":
                    session.message = event.message or session.message
                else:
                    # The runner's own ending is generic ("done", "cancelled by the user") and
                    # would mask the recorder's reason -- the sentence a person needs. A
                    # finished job carried its summary out with it, so the reason is read from
                    # there; a cancelled one wrote the same reason into its manifest, and an
                    # empty message is what lets ``_status_of`` read that file instead.
                    session.message = ""
                    if isinstance(event.result, dict):
                        session.message = str(event.result.get("reason") or "")
                if isinstance(event.result, dict):
                    session.result = event.result
                if session is self._current:
                    self._current = None
                self._last = session
                # A finished recording does not end its queue or its collector: the segments
                # and the tail it left behind are still work. The one case that must not
                # outlive the session is a recorder that never wrote a manifest, because then
                # there is no session state for either of them ever to read.
                for settle in (self._settle_collector, self._settle_queue):
                    orphan = settle(session)
                    if orphan is not None:
                        orphans.append(orphan)
        for orphan in orphans:
            orphan.stop(wait=False)
        if self.on_event is not None:
            self.on_event(event)

    def _target_folder(self, folder: Optional[Path], room_id: str) -> Path:
        if folder is not None:
            return Path(folder)
        if self.recordings_root is None:
            raise RecordControlError(
                "no recordings folder: pass folder= or give the controller a "
                "recordings_root")
        return self.recordings_root / session_folder_name(room_id, self.clock())

    def _status_of(self, session: _Session) -> RecordStatus:
        manifest_path = session.folder / MANIFEST_NAME
        values: Dict[str, Any] = {
            "state": session.state,
            "room_id": session.room_id,
            "folder": session.folder,
            "segment_seconds": session.segment_seconds,
            "message": session.message,
            "error": session.error,
            "result": dict(session.result or {}),
            "counts": {},
            "to_analyze": [],
            "analysis_counts": {},
            "last_index": None,
            "last_status": None,
            "last_analysis_status": None,
            "last_duration_seconds": None,
            "queue_state": "idle",
            "queue_job_name": "",
            "queue_processed": 0,
            "queue_error": None,
            "session_id": "",
            "alignment_status": None,
            "elapsed_session_seconds": None,
            "danmaku_state": "idle",
            "danmaku_records": 0,
            "danmaku_unmapped": 0,
            "danmaku_sliced": [],
            "danmaku_error": None,
            "job_name": session.job.name,
        }
        if session.queue is not None:
            queue = session.queue.status()
            values.update({
                "queue_state": queue.state,
                "queue_job_name": session.queue.name,
                "queue_processed": queue.processed,
                "queue_error": queue.error or session.queue_error,
            })
        elif session.queue_error:
            values["queue_error"] = session.queue_error
        if session.collector is not None:
            collector = session.collector.status()
            values.update({
                "danmaku_state": str(collector.get("state") or "idle"),
                "danmaku_records": int(collector.get("records") or 0),
                "danmaku_unmapped": int(collector.get("unmapped") or 0),
                "danmaku_sliced": list(collector.get("sliced_indices") or []),
                "danmaku_error": collector.get("error") or session.collector_error,
            })
        elif session.collector_error:
            values["danmaku_error"] = session.collector_error
        if manifest_path.exists():
            manifest = load_manifest(manifest_path)
            analysis_counts = {status: 0 for status in ANALYSIS_STATUSES}
            for row in manifest.segments:
                analysis_counts[row.analysis_status] += 1
            newest = max(manifest.segments, key=lambda row: row.index, default=None)
            values.update({
                "manifest": manifest_path, "session_status": manifest.status,
                "segments": len(manifest.segments), "counts": manifest.counts(),
                "recorded_seconds": manifest.recorded_seconds(),
                "segment_seconds": manifest.segment_seconds,
                "to_analyze": [s.index for s in manifest.segments_to_analyze()],
                "analysis_counts": analysis_counts,
                "last_index": None if newest is None else newest.index,
                "last_status": None if newest is None else newest.status,
                "last_analysis_status": None if newest is None else newest.analysis_status,
                "last_duration_seconds": None if newest is None else newest.duration_seconds,
                "message": session.message or manifest.stop_reason,
                "session_id": manifest.session_id,
                "alignment_status": manifest.alignment_status,
                "elapsed_session_seconds": _elapsed(manifest, self.clock()),
            })
        return RecordStatus(**values)


def _elapsed(manifest: RecordingManifest, now: datetime) -> Optional[float]:
    """How far into the session the wall clock stands right now, or None.

    Mapped through the session's own run chain rather than subtracted from the manifest's start
    stamp, so the figure stops at the end of a run instead of counting a gap in which nothing was
    recorded, and stays ``None`` for a folder whose recorder never wrote a run at all.
    """
    return map_wallclock_to_session(timeline_of(manifest), now.timestamp())


def status_line(status: RecordStatus) -> str:
    """Compact label for a status bar; mirrors the shape of the jobs' own status line."""
    if status.state == "idle":
        return "recorder: idle"
    counts = status.counts or {}
    line = (f'{status.state} room {status.room_id}: {counts.get("complete", 0)} complete '
            f'segment(s), {status.recorded_seconds:.0f} s recorded, '
            f'{len(status.to_analyze or [])} waiting for analysis')
    if status.queue_state != "idle":
        line += f', analysis queue {status.queue_state}'
    return line
