"""V0.3 orchestration: watch a live session and analyze segments behind the recorder.

The layering stays what :mod:`app.recording.control` documents::

    RecordController -> RecordingJob -> RecordingBackend -> ffmpeg   (writes segments)
    AnalysisQueue    -> AnalysisJob  -> PipelineAnalyzer -> run_pipeline

Nothing here touches the recorder. The queue's only input is ``recording.json``, and its
only output is the analysis fields of the same file, so a slow analysis run cannot stall a
recording: they are two jobs on two threads, and the recorder never waits for anything here.

What one pass guarantees, inherited from :class:`~app.recording.analysis.AnalysisJob`:

* only ``complete`` + ``unanalyzed`` rows are picked up, so a segment the muxer still holds
  is never read, and ``analyzed``/``failed`` rows are never retried by this queue;
* ``analyzing`` left behind by a dead run is re-queued at the start of a pass;
* a row interrupted mid-analysis goes back to ``unanalyzed``, so ``failed`` always means an
  analyzer actually answered -- failure can never read as success.

The loop stops by itself when the session is no longer recording and the queue is empty, so
watching a finished session costs one pass instead of spinning forever. A queue started for a
recording that has not written its manifest yet (:attr:`AnalysisQueue.expect_recording`,
which is what :class:`~app.recording.control.RecordController` asks for) first waits until it
has seen that session live -- otherwise a resume would drain against the previous run's
``stopped`` manifest and abandon every segment the new recorder is about to close. The
controller ends that wait either way, with :meth:`AnalysisQueue.recording_finished`, so a
recording that comes and goes between two passes cannot leave a queue watching forever.

A queue can also be given an *evidence* :attr:`AnalysisQueue.gate`, which is how V0.5 keeps it
from judging a segment whose live danmaku has not landed yet: the gate answers ``work``, ``wait``
or ``settled`` per row, ``wait`` holds the row without touching it, and ``settled`` closes it out
with a note instead of a verdict. Both halves matter -- a queue that ignored ``wait`` would run
M2 on a segment whose chat was still arriving, and one that ignored ``settled`` would watch a
session whose collector had already given up. Without a gate every closed row is ready, exactly
as before live collection existed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..gui.core.jobs import Job, JobCancelled, JobContext, JobHandle, JobRunner, Listener
from .analysis import EVIDENCE_SETTLED, EVIDENCE_WAIT, EVIDENCE_WORK, AnalysisJob, Analyzer, Gate
from .analysis import needs_close_out_note, partition
from .manifest import MANIFEST_NAME, RecordingManifest, load_manifest

#: How long the queue waits when it finds nothing to do. Segments close every
#: ``segment_time`` minutes, so this only bounds the tail-end latency of the last one.
DEFAULT_POLL_SECONDS = 15.0

#: ``idle``: never started. ``watching``: looping with nothing in flight. ``working``: a
#: pass is running. ``drained``: the session ended and the queue emptied. ``stopped``:
#: cancelled by the caller. ``failed``: a pass raised.
QUEUE_STATES = ("idle", "watching", "working", "drained", "stopped", "failed")


class QueueError(RuntimeError):
    """The queue cannot be started or stopped as asked."""


@dataclass(frozen=True)
class QueueStatus:
    """One snapshot of the queue: its own state plus what the manifest says is pending."""

    state: str = "idle"
    folder: Optional[Path] = None
    manifest: Optional[Path] = None
    session_status: Optional[str] = None
    pending: List[int] = None          # type: ignore[assignment]
    analyzing: List[int] = None        # type: ignore[assignment]
    #: Closed, unanalyzed rows whose danmaku evidence has not landed yet but still might. Only
    #: non-empty for a queue that was given a gate; a gateless queue has no such thing to wait on.
    waiting: List[int] = None          # type: ignore[assignment]
    #: Rows the gate settled without evidence: still ``unanalyzed`` on disk, with the note that
    #: says why, and deliberately *not* counted as pending, which is what lets the queue drain.
    closed_out: List[int] = None       # type: ignore[assignment]
    passes: int = 0
    processed: int = 0
    analyzed: int = 0
    failed: int = 0
    requeued: int = 0
    running: bool = False
    message: str = ""
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.state not in QUEUE_STATES:
            raise QueueError(f"unknown queue state {self.state!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "folder": None if self.folder is None else str(self.folder),
            "manifest": None if self.manifest is None else str(self.manifest),
            "session_status": self.session_status,
            "pending": list(self.pending or []),
            "analyzing": list(self.analyzing or []),
            "waiting": list(self.waiting or []),
            "closed_out": list(self.closed_out or []),
            "passes": self.passes,
            "processed": self.processed,
            "analyzed": self.analyzed,
            "failed": self.failed,
            "requeued": self.requeued,
            "running": self.running,
            "message": self.message,
            "error": self.error,
        }


@dataclass
class _Counters:
    """Mutable pass bookkeeping, read only through :meth:`AnalysisQueue.status`."""

    passes: int = 0
    processed: int = 0
    analyzed: int = 0
    failed: int = 0
    requeued: int = 0
    state: str = "idle"
    message: str = ""
    error: Optional[str] = None


class AnalysisQueue(Job):
    """Keep one recording session analyzed, without ever blocking the recorder.

    It is both the job (the loop :meth:`run`) and the small control surface around it
    (:meth:`start`, :meth:`stop`, :meth:`status`) because a queue is bound to exactly one
    session folder -- unlike :class:`~app.recording.control.RecordController`, it never has
    to juggle more than one piece of work, so there is nothing to separate.
    """

    def __init__(self, folder: Path, *, root: Optional[Path] = None,
                 analyzer: Optional[Analyzer] = None,
                 runner: Optional[JobRunner] = None,
                 on_event: Optional[Listener] = None,
                 poll_seconds: float = DEFAULT_POLL_SECONDS,
                 limit: Optional[int] = None,
                 gate: Optional[Gate] = None,
                 stop_when_drained: bool = True,
                 expect_recording: bool = False,
                 sleeper: Callable[[float], None] = time.sleep,
                 name: Optional[str] = None) -> None:
        if root is None and analyzer is None:
            raise QueueError("an analysis queue needs root= (where pipeline artifacts go) "
                             "or an explicit analyzer=")
        self.folder = Path(folder)
        self.manifest_path = self.folder / MANIFEST_NAME
        #: The artifacts *base*: ``run_pipeline`` writes under ``<root>/processed/<key>/``,
        #: so this is ``data`` rather than ``data/processed``. The queue never guesses it.
        self.root = Path(root) if root is not None else self.folder
        self._analyzer = analyzer
        self.poll_seconds = float(poll_seconds)
        if self.poll_seconds <= 0:
            raise QueueError(f"poll_seconds must be positive, got {poll_seconds}")
        if limit is not None and int(limit) <= 0:
            raise QueueError(f"limit must be positive or None, got {limit}")
        self.limit = None if limit is None else int(limit)
        #: Whether a closed row's *evidence* has landed. None means every closed row is ready,
        #: which is what a queue without a live collector has always assumed.
        self.gate = gate
        self.stop_when_drained = bool(stop_when_drained)
        #: True when this queue belongs to a recording that is only about to write its
        #: manifest. Then a manifest that still says ``stopped`` is the *previous* run's
        #: state, not this session's ending, so the queue must keep watching until it has
        #: seen the session live. Left False for a queue started over an already finished
        #: session, which is meant to drain on its first pass.
        self.expect_recording = bool(expect_recording)
        self._saw_recording = False
        #: Set by :meth:`recording_finished`, the controller's way of saying no more
        #: segments will ever appear in this folder. Without it a recorder that started and
        #: ended between two of this queue's passes would never be seen live, and a queue
        #: that expects a recording would then watch a finished session forever.
        self._recorder_finished = False
        self._sleep = sleeper
        self.name = name or f"analysis-queue-{self.folder.name}"
        self._runner = runner if runner is not None else JobRunner(on_event=on_event)
        self._counters = _Counters()
        self._handle: Optional[JobHandle] = None
        self._lock = threading.Lock()

    # --- commands ----------------------------------------------------------------

    @property
    def runner(self) -> JobRunner:
        return self._runner

    def start(self) -> QueueStatus:
        """Post the watching loop on the runner and return immediately."""
        with self._lock:
            if self._handle is not None and self._handle.running:
                raise QueueError(f"{self.name} is already watching {self.folder}")
            self._counters = _Counters(state="watching")
            self._saw_recording = False
            self._recorder_finished = False
            self._handle = self._runner.start(self)
        return self.status()

    def recording_finished(self) -> None:
        """Say that the recording this queue was started for is over.

        Only :class:`~app.recording.control.RecordController` calls it, when the recorder's
        job reports its ending. It is not a stop: the queue still works through the segments
        that session closed, and ends in ``drained`` once they are done. A queue that is not
        given this signal concludes from the manifest alone.
        """
        self._recorder_finished = True

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> QueueStatus:
        """Cancel the loop. A pass in flight finishes its current segment first.

        Cancellation is the only lever here on purpose: :class:`AnalysisJob` already owns
        the "this row had no verdict, put it back" bookkeeping that a stop has to leave
        behind.
        """
        with self._lock:
            handle = self._handle
            if handle is None:
                raise QueueError(f"{self.name} was never started")
        handle.cancel()
        if wait:
            budget = timeout if timeout is not None else self.poll_seconds + 60.0
            if not handle.wait(timeout=budget):
                with self._lock:
                    self._counters.message = "the analysis pass is still running"
        return self.status()

    def status(self) -> QueueStatus:
        """Queue counters plus whatever the manifest says right now."""
        manifest = self._read()
        held = None if manifest is None else self._held(manifest)
        with self._lock:
            counters = self._counters
            running = self._handle is not None and self._handle.running
            state, message, error = counters.state, counters.message, counters.error
            passes, processed = counters.passes, counters.processed
            analyzed, failed, requeued = counters.analyzed, counters.failed, counters.requeued
        held = held or {}
        return QueueStatus(
            state=state,
            folder=self.folder,
            manifest=self.manifest_path if manifest is not None else None,
            session_status=None if manifest is None else manifest.status,
            pending=list(held.get(EVIDENCE_WORK) or []),
            analyzing=list(held.get("stale") or []),
            waiting=list(held.get(EVIDENCE_WAIT) or []),
            closed_out=list(held.get(EVIDENCE_SETTLED) or []),
            passes=passes,
            processed=processed,
            analyzed=analyzed,
            failed=failed,
            requeued=requeued,
            running=running,
            message=message,
            error=error,
        )

    # --- the job ------------------------------------------------------------------

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        try:
            return self._loop(ctx)
        except JobCancelled:
            self._set(state="stopped", message="the queue was stopped")
            raise
        except Exception as e:
            self._set(state="failed", error=f"{type(e).__name__}: {e}")
            raise

    def _loop(self, ctx: JobContext) -> Dict[str, Any]:
        ctx.log(f"watching {self.folder} for closed segments")
        while True:
            result = self.pass_once(ctx)
            if result["drained"] and self.stop_when_drained:
                self._set(state="drained",
                          message="the session ended and its queue emptied")
                ctx.log("session stopped and nothing is left to analyze; the queue is done")
                return self.summary(result)
            ctx.check_cancelled()
            self._sleep(self.poll_seconds)

    def pass_once(self, ctx: JobContext) -> Dict[str, Any]:
        """One round: analyze whatever is closed, then report what the queue looks like.

        Public because a caller (a test, a later CLI flag) may want exactly one round
        without a thread -- the loop above is this call plus a wait.
        """
        manifest = self._read()
        if manifest is None:
            ctx.log(f"no manifest at {self.manifest_path} yet; waiting")
            self._bump()
            return {"pass": 1, "processed": 0, "analyzed": 0, "failed": 0, "requeued": 0,
                    "pending": [], "waiting": [], "closed_out": [], "stale": [],
                    "drained": self._recorder_finished,
                    "session_status": None, "runs": []}

        if manifest.status == "recording":
            self._saw_recording = True
        held = self._held(manifest)
        work, stale, to_note = held[EVIDENCE_WORK], held["stale"], held["to_note"]
        if not (work or stale or to_note):
            self._bump()
            return {"pass": 1, "processed": 0, "analyzed": 0, "failed": 0, "requeued": 0,
                    "pending": work, "waiting": held[EVIDENCE_WAIT],
                    "closed_out": held[EVIDENCE_SETTLED], "stale": stale,
                    "drained": self._ended(manifest) and not held[EVIDENCE_WAIT],
                    "session_status": manifest.status, "runs": []}

        working = self._owns_state()
        if working:
            self._set(state="working")
        try:
            job = AnalysisJob(self.manifest_path, root=self.root,
                              analyzer=self._analyzer, limit=self.limit, gate=self.gate)
            result = job.run(ctx.child(job.name))
            outcome = {"processed": int(result["processed"]),
                       "analyzed": int(result["analyzed"]),
                       "failed": int(result["failed"]),
                       "requeued": int(result["requeued"]),
                       "runs": result["runs"]}
        finally:
            if working:
                self._set(state="watching")

        after = self._read() or manifest
        if after.status == "recording":
            self._saw_recording = True
        still = self._held(after)
        drained = (self._ended(after) and not still[EVIDENCE_WORK]
                   and not still[EVIDENCE_WAIT] and not still["stale"]
                   and not still["to_note"])
        self._bump(outcome)
        return {"pass": 1, "pending": still[EVIDENCE_WORK], "stale": stale,
                "waiting": still[EVIDENCE_WAIT], "closed_out": still[EVIDENCE_SETTLED],
                "drained": drained, "session_status": after.status, **outcome}

    # --- internals -----------------------------------------------------------------

    def _held(self, manifest: RecordingManifest) -> Dict[str, List[int]]:
        """One read of the manifest into the buckets this queue acts on.

        Shared by :meth:`status` and :meth:`pass_once` so the two cannot disagree about what is
        pending, and routed through :func:`~app.recording.analysis.partition` so the evidence
        rule exists in exactly one place.

        The ``stale`` bucket matters: :class:`AnalysisJob` re-queues rows an earlier run left in
        ``analyzing``, and a pass only starts if there is a reason to start one. A queue that
        looked only at ``segments_to_analyze()`` would never recover such a row.

        ``to_note`` is the same argument one step narrower: a row the gate settled still owes its
        note, and until that note exists closing it out is work the queue has not done yet -- so
        it is a reason to start a pass, and a reason not to claim the queue drained.
        """
        buckets = partition(manifest, self.gate)
        return {name: [s.index for s in rows] for name, rows in buckets.items()} | {
            "stale": [s.index for s in manifest.segments
                      if s.analysis_status == "analyzing"],
            "to_note": [s.index for s in buckets[EVIDENCE_SETTLED] if needs_close_out_note(s)]}

    def _owns_state(self) -> bool:
        """Only the loop may move the lifecycle state; a hand-run pass must not fake it."""
        with self._lock:
            return self._counters.state in ("watching", "working")

    def _ended(self, manifest: RecordingManifest) -> bool:
        """Is this session over as far as this queue is allowed to conclude?

        A stopped manifest is normally the answer, and so is the controller's own
        :meth:`recording_finished` -- that signal is what keeps a queue from watching
        forever when its recorder started and ended between two passes, which is a real
        timing on a short run rather than a corner case.

        The one case that must not conclude is a queue started for a recording that has not
        written its manifest yet: on a resume the folder still holds the *previous* run's
        stopped manifest, and draining against that would abandon every segment the new run
        is about to produce. So such a queue waits until it has seen the session live, or
        until the controller says the run is over.
        """
        if self._recorder_finished:
            return True
        if manifest.status == "recording":
            return False
        return self._saw_recording or not self.expect_recording

    def _read(self) -> Optional[RecordingManifest]:
        return load_manifest(self.manifest_path) if self.manifest_path.exists() else None

    def _bump(self, outcome: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._counters.passes += 1
            if outcome:
                self._counters.processed += outcome.get("processed", 0)
                self._counters.analyzed += outcome.get("analyzed", 0)
                self._counters.failed += outcome.get("failed", 0)
                self._counters.requeued += outcome.get("requeued", 0)

    def _set(self, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._counters, key, value)

    def summary(self, last: Dict[str, Any]) -> Dict[str, Any]:
        status = self.status()
        return {
            "queue": self.name,
            "folder": str(self.folder),
            "manifest": str(self.manifest_path),
            "state": status.state,
            "passes": status.passes,
            "processed": status.processed,
            "analyzed": status.analyzed,
            "failed": status.failed,
            "requeued": status.requeued,
            "pending": list(status.pending),
            "waiting": list(status.waiting or []),
            "closed_out": list(status.closed_out or []),
            "last_pass": last,
        }
