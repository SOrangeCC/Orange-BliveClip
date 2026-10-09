"""V0.5 orchestration: collect a session's danmaku while it records, and hand it to M2.

The layering stays the one :mod:`app.recording.control` documents::

    RecordController -> RecordingJob          -> RecordingBackend -> ffmpeg   (writes segments)
    RecordController -> DanmakuCollectionJob  -> LiveDanmakuSource            (writes danmaku)
    RecordController -> AnalysisQueue         -> AnalysisJob   -> run_pipeline (reads both)

Three jobs on three threads, and none of them waits on another. That is the point: a slow
danmaku endpoint must not stall a recorder that is paying for its bytes by the second, and a
recording must not be lost because collection was refused. So this module never touches the
recorder, never raises into it, and treats a refused poll as a state to report
(``degraded`` → ``unavailable``) rather than an error to propagate.

What the job guarantees:

* The cursor is recovered from disk (``state.json`` and the JSONL, whichever is further) before
  the first request, so a resumed session continues collecting instead of re-appending the
  messages it already stored.
* Every message the endpoint returns is stored, including ones that map to no segment --
  a danmaku said during the wall-clock gap between two recorder runs is kept with
  ``session_time = None``. Dropping it would quietly shorten the session's record of itself.
* A segment is sliced only once its *evidence* is settled: the row is closed, and the wall clock
  has passed the segment's end by :attr:`DanmakuCollectionJob.slice_grace`. Slicing early is how
  a segment ends up analyzed with its last minutes of chat missing.
* The artifacts a slice writes are M2's own layout, keyed per segment, so the frozen analysis
  stage consumes them without knowing they came from a live collection -- and with
  ``progress.json`` marked done, a later ``--from-stage fetch`` will not re-collect them.
* At the session's end the slices are rewritten from the stored JSONL, so the artifacts on disk
  are exactly the evidence this session kept, including late-arriving messages.

The one thing deliberately not done here: no fetch of *historical* danmaku. M1's batch collector
owns the raw-page download, and :mod:`app.recording.import_session` owns the session-shaped walk
of an archive; this job only keeps a *live* session's tail. An analysis run that reaches for the
network is a run whose result cannot be reproduced -- see
:data:`app.recording.analysis.DEFAULT_FROM_STAGE`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..danmaku.live import (DanmakuSourceError, LiveDanmakuSource, LiveRecord,
                            SessionDanmakuStore, TERMINAL_COLLECTOR_STATES)
from ..gui.core.jobs import Job, JobCancelled, JobContext, JobHandle, JobRunner
from ..storage import progress
from ..storage.fsutil import atomic_write_text
from ..storage.normalized_store import jsonl_path, write_meta
from .analysis import (EVIDENCE_SETTLED, EVIDENCE_WAIT, EVIDENCE_WORK, segment_key)
from .manifest import MANIFEST_NAME, load_manifest
from .session import (SegmentWindow, map_session_to_wallclock, run_for_epoch, timeline_of)

logger = logging.getLogger(__name__)

#: How long the collector waits between tail polls. The interesting latency is a message's, not
#: a slice's: segments close every ``segment_time`` minutes, so this only bounds how quickly a
#: freshly closed segment gets its evidence.
DEFAULT_POLL_SECONDS = 10.0

#: How many refusals in a row count as "this endpoint is not going to answer". Below
#: :attr:`max_failures` the collector is ``degraded`` and keeps trying, because a mirror API that
#: times out once is normal, and giving up on the first one would lose a session's chat for a
#: transient network.
DEFAULT_MAX_FAILURES = 5

#: A margin on "the wall clock has passed the end of this segment". A message sent at the last
#: second of a segment is indexed by the endpoint a moment after it is sent, and the collector's
#: own clock and the API's differ by roughly this much -- the session model accepts a few seconds
#: of slop rather than pretending to sub-second synchronization.
DEFAULT_SLICE_GRACE_SECONDS = 5.0

SOURCE_STATE_KEYS = ("state", "records", "unmapped", "cursor", "errors", "last_error",
                     "live_id", "room_id", "source")


def default_source_factory(manifest: Any = None,
                           settings: Optional[Any] = None
                           ) -> Callable[[Any], LiveDanmakuSource]:
    """Build the live source for this session from the settings the API layer already uses.

    Addressed by **room id**, not by the session's ``live_id``. That is a corrected key rather
    than a preference: the live id a session stored came from ``get_info``'s ``up_session``, and
    the mirror the old source polled keys its lives by its own uuid, so every live session asked
    the mirror for a document that does not exist and collected nothing. Bilibili's chat server
    is addressed by the same room id the recorder already resolved a stream from, which is on
    every manifest from the first write.

    Returned as a factory because the collector builds its source after the resolver has answered,
    and a session's room id is a fact about that moment rather than about the settings.
    """
    def build(session_manifest: Any) -> LiveDanmakuSource:
        from ..config.settings import Settings
        from ..danmaku.ws import BilibiliWsLiveSource

        room_id = str(getattr(session_manifest, "room_id", "") or "").strip()
        if not room_id:
            raise DanmakuSourceError(
                "this session has no recorded room id, so its chat cannot be addressed")
        return BilibiliWsLiveSource(room_id=room_id, settings=settings or Settings())
    return build


@dataclass
class _CollectorCounters:
    """Mutable run bookkeeping, read only through :meth:`DanmakuCollectionJob.status`."""

    state: str = "idle"
    passes: int = 0
    fetched: int = 0
    stored: int = 0
    unmapped: int = 0
    sliced: int = 0
    errors: int = 0
    cursor: int = 0
    message: str = ""
    error: Optional[str] = None

    def bump(self, **increments: int) -> None:
        for name, amount in increments.items():
            setattr(self, name, getattr(self, name) + int(amount))


class DanmakuCollectionJob(Job):
    """Keep one session's danmaku stored and its closed segments sliced, until told to stop.

    Job *and* control surface, like :class:`~app.recording.queue.AnalysisQueue`, because it is
    bound to exactly one session folder and never has to juggle more than that folder's work.
    """

    name_prefix = "danmaku-collection"

    def __init__(self, folder: Path, *, root: Optional[Path] = None,
                 source: Optional[LiveDanmakuSource] = None,
                 source_factory: Optional[Callable[[Any], LiveDanmakuSource]] = None,
                 store: Optional[SessionDanmakuStore] = None,
                 runner: Optional[JobRunner] = None,
                 poll_seconds: float = DEFAULT_POLL_SECONDS,
                 slice_grace: float = DEFAULT_SLICE_GRACE_SECONDS,
                 max_failures: int = DEFAULT_MAX_FAILURES,
                 stop_when_finished: bool = True,
                 sleeper: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time,
                 name: Optional[str] = None) -> None:
        if root is None:
            raise ValueError("collecting danmaku for analysis needs a pipeline artifacts root")
        self.folder = Path(folder)
        self.manifest_path = self.folder / MANIFEST_NAME
        #: The artifacts base: a slice goes to ``<root>/processed/<segment key>/``, the same
        #: layout ``run_pipeline`` reads. Not ``<root>/processed`` -- that would nest twice.
        self.root = Path(root)
        self._source = source
        self._source_factory = source_factory
        self.store = store or SessionDanmakuStore(self.folder)
        self.poll_seconds = float(poll_seconds)
        if self.poll_seconds <= 0:
            raise ValueError(f"poll_seconds must be positive, got {poll_seconds}")
        self.slice_grace = float(slice_grace)
        self.max_failures = int(max_failures)
        self.stop_when_finished = bool(stop_when_finished)
        self._sleep = sleeper
        self.clock = clock
        self.name = name or f"{self.name_prefix}-{self.folder.name}"
        self._runner = runner if runner is not None else JobRunner()
        self._counters = _CollectorCounters()
        self._handle: Optional[JobHandle] = None
        self._lock = threading.Lock()
        self._recorder_finished = False
        self._seen: set = set()

    # --- control surface ---------------------------------------------------------

    @property
    def runner(self) -> JobRunner:
        return self._runner

    @property
    def source(self) -> Optional[LiveDanmakuSource]:
        return self._source

    def start(self) -> Dict[str, Any]:
        """Post the collection loop and return immediately."""
        with self._lock:
            if self._handle is not None and self._handle.running:
                raise RuntimeError(f"{self.name} is already collecting into {self.folder}")
            self._counters = _CollectorCounters(state="starting")
            self._recorder_finished = False
            self._handle = self._runner.start(self)
        self._write_state(state="starting")
        return self.status()

    def recording_finished(self) -> None:
        """Tell the collector no more segments will appear.

        Not a stop: the tail messages of the last segment are still worth having, so the loop
        does one final round, rewrites every slice from what it stored, and ends in
        ``finished``. Without this signal a collector would poll a live that already ended.
        """
        self._recorder_finished = True

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Cancel the loop. A round in flight finishes what it started first."""
        with self._lock:
            handle = self._handle
            if handle is None:
                raise RuntimeError(f"{self.name} was never started")
        handle.cancel()
        if wait:
            budget = timeout if timeout is not None else self.poll_seconds + 60.0
            if not handle.wait(timeout=budget):
                with self._lock:
                    self._counters.message = "the collection round is still running"
        return self.status()

    def status(self) -> Dict[str, Any]:
        """This run's counters plus the store's, which is what a restart would read."""
        with self._lock:
            counters = self._counters
            running = self._handle is not None and self._handle.running
            values = {
                "job": self.name,
                "state": counters.state,
                "running": running,
                "passes": counters.passes,
                "fetched": counters.fetched,
                "stored": counters.stored,
                "unmapped": counters.unmapped,
                "sliced": counters.sliced,
                "errors": counters.errors,
                "cursor": counters.cursor,
                "message": counters.message,
                "error": counters.error,
            }
        stored = self.store.counts()
        values.update({
            "records": stored["records"],
            "collector_state": self.store.collector_state,
            "terminal": self.store.terminal,
            "sliced_indices": self.store.sliced_indices(),
            "malformed_lines": stored["malformed_lines"],
        })
        return values

    # --- the job -----------------------------------------------------------------

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        try:
            return self._loop(ctx)
        except JobCancelled:
            detail = "the collector was stopped"
            self._set(state="cancelled", message=detail)
            self._write_state(state="cancelled", message=detail)
            raise
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            self._set(state="failed", error=detail)
            self._write_state(state="failed", error=detail)
            raise
        finally:
            # The append handle is the one thing here that holds an OS resource, and on
            # Windows an open handle is also a lock on the file for whoever restarts this
            # session next.
            self.store.close()
            if self._source is not None:
                try:
                    self._source.close()
                except Exception as e:      # a transport that will not close is not a dead session
                    logger.warning("danmaku source %s did not close: %s",
                                   self._source.name, e)


    def _loop(self, ctx: JobContext) -> Dict[str, Any]:
        ctx.log(f"collecting live danmaku for {self.folder}")
        self._restore_cursor()
        while True:
            self._round(ctx)
            if self._recorder_finished and self.stop_when_finished:
                self._final_pass(ctx)
                state = self.status()["state"]
                ctx.log(f"the recording ended; the collector ends {state} with "
                        f"{self.store.counts()['records']} record(s)")
                return self.summary()
            ctx.check_cancelled()
            self._sleep(self.poll_seconds)

    def _round(self, ctx: JobContext) -> None:
        """One poll cycle: fetch what is new, store it, slice what has settled.

        Split out of the loop so a test -- or a caller who wants exactly one cycle -- can drive
        it without a thread, the same way :meth:`AnalysisQueue.pass_once` can be.
        """
        if self.status()["state"] in TERMINAL_COLLECTOR_STATES:
            return
        manifest = load_manifest(self.manifest_path) if self.manifest_path.exists() else None
        if manifest is None:
            # The recorder writes its manifest only after the resolver answers. Nothing to
            # collect against yet, and this is not an error: a live id is the danmaku address,
            # and a folder without a manifest has none.
            self._set(state="starting", message="waiting for the session manifest")
            self._bump(passes=1)
            self._write_state(state="starting", message="waiting for the session manifest")
            return
        if str(manifest.session_id or "") and not timeline_of(manifest).runs:
            # A session-timeline manifest is on disk a moment before its first run is, and the
            # run chain is the only thing that can answer "which second of the media was this
            # said at". Fetching inside that window stored every row of the fetch with
            # ``session_time: None``, and a stored row is never re-mapped -- so those messages
            # stayed out of every slice for the rest of the session. Waiting costs the same few
            # milliseconds a live socket would have lost anyway.
            self._set(state="starting", message="waiting for the recorder's first run")
            self._bump(passes=1)
            self._write_state(state="starting", message="waiting for the recorder's first run")
            return
        if self._source is None and self._source_factory is not None:
            self._open_source(manifest, ctx)
        if self._source is None:
            self._finish_unavailable(ctx, "no live danmaku source could be built for this "
                                          "session; nothing more will be collected")
            return
        self._fetch(ctx, manifest)
        if self._has_rows():
            self._slice_ready(ctx, manifest)
        self._bump(passes=1)

    def _open_source(self, manifest: Any, ctx: JobContext) -> None:
        """Turn the session's live id into a source, or say why there cannot be one."""
        try:
            self._source = self._source_factory(manifest)
        except DanmakuSourceError as e:
            self._finish_unavailable(ctx, str(e))
            return
        except Exception as e:
            self._finish_unavailable(ctx, f"the danmaku source could not be built: "
                                          f"{type(e).__name__}: {e}")
            return
        ctx.log(f"collecting from the {self._source.name} source for room "
                f"{getattr(manifest, 'room_id', '')}")
        self._write_state(state="collecting", live_id=str(manifest.live_id or ""),
                          room_id=str(manifest.room_id or ""), source=self._source.name)

    def _restore_cursor(self) -> None:
        """Start where this session actually got to, not where the last run remembered.

        The higher of the two is the truth: ``state.json`` can be ahead of the JSONL if a crash
        landed between appending and stamping, and the JSONL can be ahead of the state if the
        state write is what failed. Either way a lower cursor would re-request messages already
        stored and append them twice.
        """
        stored = self.store.state_value("cursor", 0)
        try:
            stored = int(stored or 0)
        except (TypeError, ValueError):
            stored = 0
        rows, _ = self.store.read_rows()
        highest = max([int(row.get("seq") or 0) for row in rows], default=-1)
        cursor = max(stored, highest + 1)
        with self._lock:
            self._counters.cursor = cursor
        self._seen = {int(row.get("seq")) for row in rows if row.get("seq") is not None}

    # --- fetching ----------------------------------------------------------------

    def _fetch(self, ctx: JobContext, manifest: Any) -> None:
        with self._lock:
            cursor = self._counters.cursor
        try:
            page = self._source.fetch_after(cursor)
        except DanmakuSourceError as e:
            self._note_failure(ctx, str(e))
            return
        except Exception as e:                       # a source must not be able to kill this loop
            self._note_failure(ctx, f"{type(e).__name__}: {e}")
            return

        self._set(errors=0, state="collecting")
        fresh = [r for r in page.records if r.seq not in self._seen]
        self._seen.update(r.seq for r in fresh)
        if fresh:
            timeline = timeline_of(manifest)
            received = self.clock()
            rows = [self._as_record(row, timeline, received, manifest) for row in fresh]
            self.store.append(rows)
            self._bump(fetched=len(page.records), stored=len(rows),
                       unmapped=sum(1 for r in rows if r.session_time is None))
        with self._lock:
            self._counters.cursor = max(cursor, page.cursor)
            cursor = self._counters.cursor
        counts = self.store.counts()
        self._write_state(state="collecting", cursor=cursor,
                          live_id=str(manifest.live_id or ""),
                          room_id=str(manifest.room_id or ""), source=self._source.name,
                          records=counts["records"], unmapped=counts["unmapped"])
        if page.count:
            ctx.log(f"{page.count} new danmaku, cursor now {cursor}")

    def _as_record(self, record: Any, timeline: Any, received: float,
                   manifest: Any) -> LiveRecord:
        """Attach session timing to one normalized danmaku.

        The mapping goes through the run chain, so a message from a resumed session's second run
        lands on the session timeline at the right distance from the first run's segments; and a
        message from the gap between them gets ``None`` and stays stored. ``+/-`` a few seconds
        of slop is inherent in an endpoint that timestamps on its own server, which is what
        :attr:`~app.recording.session.SessionTimeline.alignment_status` ``estimated`` means.
        """
        moment = record.timestamp
        epoch = None if moment is None else float(moment) / 1000.0
        run = run_for_epoch(timeline, epoch)
        return LiveRecord(
            record=record,
            session_id=manifest.session_id,
            session_time=None if run is None else run.session_time(epoch),
            received_at=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.gmtime(received)),
            run_id="" if run is None else run.run_id,
        )

    def _note_failure(self, ctx: JobContext, detail: str) -> None:
        """Count a refusal, and stop asking only after enough of them to be sure.

        The recording is untouched either way -- this is a separate job on a separate thread --
        and an unavailable collector is reported as itself, not as a failed session.
        """
        with self._lock:
            self._counters.errors += 1
            errors = self._counters.errors
            give_up = errors >= self.max_failures
        state = "unavailable" if give_up else "degraded"
        self._set(state=state,
                  message=f"the danmaku endpoint did not answer ({errors})",
                  error=detail if give_up else None)
        ctx.log(f"danmaku collection failed ({errors} in a row): {detail}")
        self._write_state(state=state, errors=errors, last_error=detail)
        if give_up:
            self._finish_unavailable(ctx, f"gave up after {errors} refusals: {detail}")

    def _finish_unavailable(self, ctx: JobContext, reason: str) -> None:
        """End collection for this session, without touching the recording or the verdicts.

        The segments a collector never covered stay *without* a slice. That is what makes the
        analysis gate say ``no_evidence`` rather than ``an empty segment``: an endpoint that never
        answered is not proof that nobody typed anything, and writing an empty artifact would
        turn "we did not look" into "nothing was said".
        """
        ctx.log(f"live danmaku collection is unavailable: {reason}")
        self._set(state="unavailable", error=reason, message=reason)
        self._write_state(state="unavailable", error=reason, message=reason,
                          records=self.store.counts()["records"])
        self._recorder_finished = True      # nothing further will ever be collected

    # --- slicing -----------------------------------------------------------------

    def _has_rows(self) -> bool:
        """Has this session ever stored a danmaku, here or in an earlier run?

        The one question guarding a slice. Slicing is how stored rows become M2 input, so a
        collector that stored rows and then lost its endpoint still owes those segments their
        evidence; a collector that never got one answer has nothing, and an empty JSONL written
        for it would say "nobody typed anything" about an endpoint that was never asked.
        """
        with self._lock:
            if self._counters.stored or self._seen:
                return True
        return bool(self.store.read_rows()[0])

    def _slice_ready(self, ctx: JobContext, manifest: Any) -> None:
        """Write the slice for every closed segment whose evidence has settled.

        Called only when the session has rows to write (:meth:`_has_rows`), which is what keeps a
        collector that never got an answer from producing empty artifacts.
        """
        timeline = timeline_of(manifest)
        done = set(self.store.sliced_indices())
        for window in timeline.windows:
            if window.index in done:
                continue
            if not self._settled(timeline, window):
                continue
            self._write_slice(manifest, window, ctx, resliced=False)

    def _settled(self, timeline: Any, window: SegmentWindow) -> bool:
        """Has everything said inside this segment had its chance to arrive?

        Answered from the session's own run chain: the segment's end is a wall-clock moment, the
        collector's cursor has passed it once the clock has, and the grace covers the couple of
        seconds of slop the model allows. ``False`` simply means the next round tries again --
        which is why a slow endpoint delays a slice instead of corrupting one.
        """
        end = map_session_to_wallclock(timeline, window.end)
        if end is None:
            # No run covers it, so it cannot be proven settled. A session whose collector is
            # already ending gets its final pass anyway, from the stored rows.
            return False
        return self.clock() >= end + self.slice_grace

    def _write_slice(self, manifest: Any, window: SegmentWindow, ctx: JobContext, *,
                     resliced: bool) -> Dict[str, Any]:
        facts = write_session_slice(self.store, self.root, manifest, window,
                                    resliced=resliced, log=ctx.log)
        self._bump(sliced=1)
        return facts

    def _final_pass(self, ctx: JobContext) -> None:
        """Close the session: one last fetch, then rebuild every slice from what was stored.

        Rewriting the slices is what makes late-arriving messages (a mirror index that lagged a
        few seconds) reach the artifact a person analyzes, and it makes the end state
        reproducible: the slices on disk are exactly the rows in ``session.jsonl``, no matter
        which rounds happened to run in between.

        A collector that already gave up does not get asked again here: ``unavailable`` is this
        session's answer, and one more polite reply from a mirror that had refused five times
        would quietly rewrite the ending as ``finished``.
        """
        manifest = load_manifest(self.manifest_path) if self.manifest_path.exists() else None
        if self._source is not None and manifest is not None \
                and self.status()["state"] not in TERMINAL_COLLECTOR_STATES:
            self._fetch(ctx, manifest)
        state = self.status()["state"]
        ended = "unavailable" if state == "unavailable" else "finished"
        if manifest is None:
            self._write_state(state=ended, message="the session never wrote a manifest")
            return
        if not self._has_rows():
            # Nothing was ever stored, so there is nothing to slice. The ending stays whatever the
            # collector's own state was, and the gate goes on saying "no evidence is coming".
            message = self._counters.message or "no danmaku was ever stored for this session"
            self._set(state=ended, message=message)
            self._write_state(state=ended, message=message, records=0,
                              slices=len(self.store.sliced_indices()))
            return
        timeline = timeline_of(manifest)
        for window in timeline.windows:
            self._write_slice(manifest, window, ctx, resliced=True)
        message = ("the recording ended and the tail was collected"
                   if ended == "finished" else self._counters.message)
        self._set(state=ended, message=message)
        counts = self.store.counts()
        self._write_state(state=ended, message=message,
                          records=counts["records"], unmapped=counts["unmapped"],
                          slices=len(timeline.windows))

    # --- internals ---------------------------------------------------------------

    def _bump(self, **increments: int) -> None:
        with self._lock:
            self._counters.bump(**increments)

    def _set(self, **changes: Any) -> None:
        with self._lock:
            for name, value in changes.items():
                setattr(self._counters, name, value)

    def _write_state(self, **changes: Any) -> None:
        changes.setdefault("cursor", self._counters.cursor)
        changes.setdefault("records", self.store.counts()["records"])
        self.store.write_state(**changes)

    def summary(self) -> Dict[str, Any]:
        status = self.status()
        return {
            "collector": self.name,
            "folder": str(self.folder),
            "root": str(self.root),
            "state": status["state"],
            "passes": status["passes"],
            "records": status["records"],
            "unmapped": status["unmapped"],
            "sliced": status["sliced_indices"],
            "errors": status["errors"],
            "cursor": status["cursor"],
            "malformed_lines": status["malformed_lines"],
            "error": status["error"],
        }


def write_session_slice(store: SessionDanmakuStore, root: Path,
                        manifest: Any, window: SegmentWindow, *,
                        resliced: bool = False,
                        source: str = "live-session-slice",
                        log: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Turn one segment's stored rows into the artifacts M2 reads, and mark it sliced.

    Module-level because the write is not really the live collector's: it is the rule "a closed
    segment's evidence is ``<root>/processed/<key>/danmaku.jsonl``, and once it exists the segment
    is settled". A session whose chat arrived some other way -- an archive imported after the live
    ended -- owes the same artifact, and a second implementation of it would be a second answer
    to "has this segment landed yet".

    ``source`` is provenance, not decoration: the meta file is what tells a later reader whether
    this chat was collected while the stream was live or reconstructed from someone's archive.
    """
    key = segment_key(manifest, window.index)
    rows = store.rows_in(window.start, window.end)
    target = jsonl_path(root, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    # Written in one replace, not a append-in-place: M2 reads this file as the whole truth
    # about a segment's chat, and a slice a crash left half-written would look like a quiet
    # ending rather than a broken one.
    atomic_write_text(target, text)
    # ``done`` is what stops a later pipeline run from reaching for the network to fill in
    # "missing" danmaku that this session simply never had more of.
    progress.save_progress(root, key, {
        "live_id": key, "total": len(rows), "page_size": None,
        "last_completed_offset": (len(rows) - 1) if rows else -1,
        "last_written_seq": (rows[-1].get("seq") if rows else -1),
        "completed_offsets": [0] if rows else [],
        "done": True,
    })
    write_meta(root, key, {
        "live_id": key, "session_id": manifest.session_id,
        "source": source, "record_count": len(rows),
        "segment_index": window.index,
        "session_start": window.start, "session_end": window.end,
        "session_time_base": manifest.session_time_base,
        "alignment_status": manifest.alignment_status,
        "segment_path": str(window.path),
        "resliced": bool(resliced),
    })
    facts = {"status": "sliced", "rows": len(rows), "key": key,
             "session_start": window.start, "session_end": window.end,
             "segment_path": str(window.path), "resliced": bool(resliced)}
    store.record_slice(window.index, **facts)
    if log is not None:
        log(f"segment {window.index} sliced to {key} ({len(rows)} danmaku)")
    return facts


def evidence_gate(store: SessionDanmakuStore) -> Callable[[Any, Any], str]:
    """The analysis gate for a session whose danmaku is being collected.

    Returns ``work`` / ``wait`` / ``settled`` per row, in the vocabulary
    :mod:`app.recording.analysis` defines: a sliced segment has evidence and may be judged, a
    waiting one is left alone for the next round, and a settled-without-evidence one is closed
    out as unanalyzed-with-a-note instead of being retried forever. The third case is what keeps
    a queue from watching a session whose endpoint never answered: the recorder is gone, the
    collector is gone, and no verdict is going to get any more informative.
    """
    def gate(manifest: Any, segment: Any) -> str:
        answer = store.evidence_for(segment.index)
        return {"sliced": EVIDENCE_WORK, "waiting": EVIDENCE_WAIT,
                "no_evidence": EVIDENCE_SETTLED}[answer]
    return gate


def gate_for(folder: Path) -> Optional[Callable[[Any, Any], str]]:
    """The evidence gate a folder implies, or None when no collector ever wrote there.

    Read from disk rather than handed over in memory, because the queue and the collector are
    separate jobs that may start in either order, may be restarted by separate runs, and in a
    resumed session were arguably started by separate processes. ``recording.json`` already proves
    the session; ``danmaku/state.json`` proves the collector -- so a pre-V0.5 folder, which has
    the first and not the second, keeps the old behaviour of treating every closed segment as
    ready instead of waiting on evidence that will never arrive.
    """
    store = SessionDanmakuStore(Path(folder))
    if not store.dir.exists():
        return None
    return evidence_gate(store)
