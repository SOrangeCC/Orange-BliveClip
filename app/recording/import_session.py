"""Import an externally obtained replay as a recording session.

The recorder and this module answer the same two questions: *which media does this session own*,
and *which wall-clock second is a session second*. A person who got a replay some other way -- a
browser download, a split ``m3u8``, an archive of a live that already ended -- has both answers,
and once they are written down nothing downstream needs to know the media was not captured here.
``recording.json`` makes the folder appear in the session picker, the analysis queue judges its
segments, :class:`~app.gui.core.asr_runtime.SessionAsrJob` finds its rows, and the review table
maps its danmaku back onto files on disk. That is the whole trick: this module produces the same
artifacts through the same writers, and owns no analysis of its own.

:class:`ReplayImporter` is the control object over those functions -- the import is two jobs (the
archive walk, then the queue it hands off to), and sequencing them is what a Qt-free controller
owns rather than a widget.

What is deliberately **not** here:

* a downloader. Fetching a replay's video is a different product decision (credentials, quality
  ceilings, disk) and this layer takes the files a person already has.
* a re-encode or a re-split. Each file handed in becomes one closed segment row in play order;
  the lengths come from ffprobe, so the session timeline is measured rather than arithmetic.
* a guess. If a file's length cannot be measured, the import stops. A row of unknown length
  would be placed on the timeline by the configured split, which for a whole replay is a number
  the session never earned -- and every danmaku mapped onto it would be wrong by minutes.

The alignment is the one input only a person can supply. The danmaku archive stamps each message
with the wall clock it was sent at; the replay file's clock starts at 0 and says nothing about
when the live began. So the caller names the wall-clock moment at the replay's first frame, and
every message is placed by ``session second = send time - that moment``, through the same
:class:`~app.recording.session.RunWindow` mapping a live session uses. The manifest's
``alignment_status`` therefore reads ``estimated`` -- a human read a clock -- and
``offset_to_stream_seconds`` stays ``None``, because nothing here claims where the replay sits
inside the original broadcast. See :data:`app.recording.session.OFFSET_POLICY`.
"""

from __future__ import annotations

import datetime as _dt
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..clips.extract import ffprobe_duration
from ..danmaku.live import (DanmakusApiLiveSource, LiveRecord, SessionDanmakuStore,
                            without_identity)
from ..gui.core.jobs import Job, JobCancelled, JobContext, JobEvent
from .collection import gate_for, write_session_slice
from .manifest import MANIFEST_NAME, new_manifest
from .queue import AnalysisQueue
from .session import map_wallclock_to_session, run_for_epoch, timeline_of

#: How many records to ask the archive for per request. The mirror echoes the limit it was
#: given and 2000 is what M1's own pagination was verified against, so an archive walk costs
#: one request per two thousand messages instead of one per two hundred.
DEFAULT_PAGE_SIZE = 2000

#: Written into each segment's slice ``meta.json``. Provenance, not decoration: a reader has to
#: be able to tell chat collected while the stream was live from chat reconstructed afterwards.
SLICE_SOURCE = "imported-replay-slice"

#: The same statement in ``danmaku/state.json``, next to the collector state vocabulary a
#: session's evidence gate reads.
STORE_SOURCE = "danmakus-archive"

#: How this session's wall clock was established. ``manual`` is honest about the one figure no
#: artifact on disk can confirm, and it is why the alignment status stays ``estimated``.
ALIGNMENT_METHOD = "manual-wallclock"

#: The sentence a manifest carries when the media was handed in rather than captured.
IMPORT_NOTE = "imported replay"


class ReplayImportError(ValueError):
    """The replay, the archive, or the alignment is not in a state to be imported."""


def _now_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def utc_stamp(moment: _dt.datetime) -> str:
    """One of this project's stamps: UTC, second resolution, offset carried."""
    aware = moment if moment.tzinfo is not None else moment.astimezone()
    return aware.astimezone(_dt.timezone.utc).isoformat(timespec="seconds")


def parse_alignment(text: Any) -> _dt.datetime:
    """Read the wall clock a person typed for the replay's first frame.

    Accepts an ISO date-time (``2026-10-05 20:00``, ``...T20:00:00+08:00``) or epoch seconds. A
    naive stamp is read as *local* time, because the moment being described is one the person
    watched on their own wall clock, not a UTC log line.
    """
    raw = str(text or "").strip()
    if not raw:
        raise ReplayImportError("alignment needs the wall clock at the replay's first frame")
    if raw.replace(".", "", 1).isdigit():
        try:
            return _dt.datetime.fromtimestamp(float(raw)).astimezone()
        except (OverflowError, OSError, ValueError) as e:
            raise ReplayImportError(f"{raw!r} is not a usable epoch stamp: {e}") from e
    for candidate in (raw, raw.replace("Z", "+00:00")):
        try:
            moment = _dt.datetime.fromisoformat(candidate)
        except ValueError:
            continue
        return moment if moment.tzinfo is not None else moment.astimezone()
    raise ReplayImportError(f"could not read a date and time from {raw!r} "
                            f"(try 2026-10-05 20:00:00)")


@dataclass(frozen=True)
class ImportRequest:
    """What a person hands this module: the folder to write, the media, and two facts."""

    folder: Path
    videos: Sequence[Path]
    live_id: str
    room_id: str = ""
    aligned_at: Optional[_dt.datetime] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "folder", Path(self.folder))
        files = tuple(Path(v) for v in (self.videos or ()))
        if not files:
            raise ReplayImportError("an import needs at least one video file")
        for video in files:
            if not video.is_file():
                raise ReplayImportError(f"no such video file: {video}")
        object.__setattr__(self, "videos", files)
        if not str(self.live_id or "").strip():
            raise ReplayImportError(
                "an import needs the archive's live id -- that is the key the stored "
                "danmaku are filed under")
        if self.aligned_at is None:
            raise ReplayImportError(
                "an import needs the wall clock at the replay's first frame; without it "
                "there is no way to place a danmaku on the video's timeline")
        if self.aligned_at.tzinfo is None:
            object.__setattr__(self, "aligned_at", self.aligned_at.astimezone())

    @property
    def session_room_id(self) -> str:
        """The room this session is filed under, or the live when no room was given.

        A fallback rather than a requirement: the archive is addressed by live id, and a person
        importing a replay of a room they no longer has the number of should still get a folder
        that names what it holds.
        """
        return str(self.room_id or "").strip() or str(self.live_id).strip()


def build_session(request: ImportRequest, *,
                  probe: Callable[[Path], Optional[float]] = ffprobe_duration
                  ) -> Any:
    """Write ``recording.json`` for the replay: one run, one closed row per file, stopped.

    Uses the manifest's own writers rather than building a document: :meth:`open_run` decides
    where the session's zero sits, :meth:`assign_session_boundaries` stacks the measured lengths
    into ``session_start``/``session_end`` on the ``measured`` basis, and :meth:`stop` is what
    tells a later reader that no further segment is coming.
    """
    origin = request.aligned_at
    target = Path(request.folder)
    if (target / MANIFEST_NAME).exists():
        raise ReplayImportError(
            f"{target} already holds a recording session; an import would overwrite its "
            f"manifest and its segments, so it is refused rather than merged")
    manifest = new_manifest(target, request.session_room_id,
                            live_id=str(request.live_id).strip(),
                            started_at=utc_stamp(origin))
    manifest.source_label = IMPORT_NOTE
    manifest.source_resolver = "external file"
    cursor_seconds = 0.0
    try:
        manifest.open_run(started_at=utc_stamp(origin), start_index=0)
        for index, video in enumerate(request.videos):
            measured = probe(video)
            if measured is None or float(measured) <= 0.0:
                raise ReplayImportError(
                    f"ffprobe could not measure {video.name}, so its length on the session "
                    f"timeline is unknown; refusing to place it by an assumed split")
            start = origin + _dt.timedelta(seconds=cursor_seconds)
            cursor_seconds += float(measured)
            end = origin + _dt.timedelta(seconds=cursor_seconds)
            manifest.upsert_segment(video, index=index, status="complete",
                                    duration_seconds=round(float(measured), 3),
                                    started_at=utc_stamp(start), ended_at=utc_stamp(end),
                                    notes=IMPORT_NOTE)
    except ReplayImportError as e:
        # Say what happened in the folder itself rather than leaving an empty, "recording"
        # session behind: ``failed`` is what a queue and a person both read as unfinished.
        manifest.fail(f"import refused: {e}")
        manifest.save()
        raise
    manifest.assign_session_boundaries()
    manifest.close_run(ended_at=utc_stamp(origin + _dt.timedelta(seconds=cursor_seconds)),
                       reason=IMPORT_NOTE)
    manifest.stop(reason=IMPORT_NOTE)
    manifest.save()
    return manifest


def collect_archive(request: ImportRequest, manifest: Any, *,
                    client: Any = None, settings: Any = None,
                    page_size: int = DEFAULT_PAGE_SIZE,
                    store: Optional[SessionDanmakuStore] = None,
                    log: Optional[Callable[[str], None]] = None,
                    progress: Optional[Callable[[int, Optional[int]], None]] = None,
                    cancel: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Drain the live's archived danmaku into this session's store, mapped to session seconds.

    Walks the same endpoint M1 walks, through :class:`~app.danmaku.live.DanmakusApiLiveSource`,
    so the paging and the normalization are the ones the live path already exercises; the only
    things added here are where the walk stops and what leaves it. An archive page indexes its
    speakers through a table of nicknames and uids, which is exactly what a session folder is not
    supposed to keep, so each row goes through
    :func:`~app.danmaku.live.without_identity` before it is stored.

    ``state`` is written from a ``finally``, so it carries whichever ending actually happened.
    That matters more here than it does for a live session: a walk that ends early -- cancelled,
    or refused mid-page -- leaves a folder that cannot be imported again (its manifest already
    exists), so its state has to say plainly that no more evidence is coming rather than sit in
    ``collecting`` and hold every segment in the gate's waiting bucket forever.
    """
    if store is None:
        store = SessionDanmakuStore(manifest.folder, session_id=manifest.session_id)
    if client is None:
        from ..api.danmaku_client import DanmakuClient
        from ..config.settings import Settings

        client = DanmakuClient(settings or Settings())

    source = DanmakusApiLiveSource(str(manifest.live_id or ""), client, limit=int(page_size))
    timeline = timeline_of(manifest)
    cursor = 0
    total: Optional[int] = None
    pages = 0
    written = 0
    # The state is written from the ``finally`` below, from whichever of these three endings the
    # walk actually took; an empty message means "the walk finished" and is filled in there.
    ending: Dict[str, str] = {"state": "finished", "message": ""}
    try:
        while True:
            if cancel is not None:
                cancel()
            page = source.fetch_after(cursor)
            pages += 1
            if page.total is not None:
                total = page.total if total is None else max(total, page.total)
            rows = [LiveRecord(record=without_identity(record),
                               session_id=manifest.session_id,
                               session_time=map_wallclock_to_session(
                                   timeline, _epoch_of(record)),
                               received_at=_now_stamp(),
                               run_id=_run_id_of(timeline, record))
                    for record in page.records]
            written += store.append(rows)
            if log is not None:
                log(f"archive page at {cursor}: {len(rows)} message(s)")
            if progress is not None:
                progress(cursor + len(rows), total)
            following = int(page.cursor)
            # Three endings, and the stalled one matters most: with nothing left to see, the
            # source answers with the same cursor it was given, so a walk that only trusted
            # ``hasMore`` would keep asking the same question forever.
            if not page.has_more:
                break
            if following <= cursor:
                break
            if total is not None and following >= total:
                break
            cursor = following
    except JobCancelled:
        ending["state"] = "cancelled"
        raise
    except Exception as e:
        ending["state"] = "failed"
        ending["message"] = f"the archive walk stopped: {type(e).__name__}: {e}"
        raise
    finally:
        store.close()
        counts = store.counts()
        store.write_state(state=ending["state"], source=STORE_SOURCE,
                          live_id=str(manifest.live_id), room_id=manifest.room_id,
                          cursor=cursor, pages=pages, records=counts["records"],
                          unmapped=counts["unmapped"], alignment_method=ALIGNMENT_METHOD,
                          aligned_at=utc_stamp(request.aligned_at),
                          message=ending["message"]
                          or f"collected {written} archived message(s)")

    if log is not None:
        log(f"archive collected: {counts['records']} message(s) in {pages} page(s), "
            f"{counts['unmapped']} outside the replay's window")
    return {"pages": pages, "cursor": cursor, "total": total, **counts}


def slice_session(manifest: Any, store: SessionDanmakuStore, root: Path, *,
                  log: Optional[Callable[[str], None]] = None) -> List[Dict[str, Any]]:
    """Give every closed segment its M2 artifact, from the rows this session stored.

    One segment per file handed in, and each slice is the rows whose session second falls inside
    that window -- the same half-open rule the live collector uses, so a message on a boundary
    lands in exactly one slice.
    """
    timeline = timeline_of(manifest)
    return [write_session_slice(store, root, manifest, window,
                                 source=SLICE_SOURCE, log=log)
            for window in timeline.windows]


def import_replay(request: ImportRequest, *, root: Path,
                  client: Any = None, settings: Any = None,
                  page_size: int = DEFAULT_PAGE_SIZE,
                  probe: Callable[[Path], Optional[float]] = ffprobe_duration,
                  log: Optional[Callable[[str], None]] = None,
                  progress: Optional[Callable[[float, str], None]] = None,
                  cancel: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Build the session, collect its archive, slice it, and report what was written.

    ``root`` is the pipeline's artifact base (``<project>/data``) -- the same directory the live
    queue reads and writes, which is why it is required rather than guessed: a slice written
    somewhere else is a slice no analysis pass will find.
    """
    if root is None:
        raise ReplayImportError("an import needs the project's artifact root")
    manifest = build_session(request, probe=probe)
    store = SessionDanmakuStore(manifest.folder, session_id=manifest.session_id)
    collected = collect_archive(request, manifest, client=client, settings=settings,
                                page_size=page_size, store=store, log=log,
                                progress=(None if progress is None
                                          else _page_progress(progress)),
                                cancel=cancel)
    slices = slice_session(manifest, store, Path(root), log=log)
    timeline = timeline_of(manifest)
    summary = {
        "folder": str(manifest.folder),
        "session_id": manifest.session_id,
        "room_id": manifest.room_id,
        "live_id": manifest.live_id,
        "segments": len(timeline.windows),
        "recorded_seconds": timeline.recorded_seconds,
        "alignment_status": manifest.alignment_status,
        "aligned_at": utc_stamp(request.aligned_at),
        "records": collected["records"],
        "unmapped": collected["unmapped"],
        "malformed_lines": collected["malformed_lines"],
        "sliced": [row["key"] for row in slices],
        "source": STORE_SOURCE,
    }
    if log is not None:
        log(f"imported {summary['segments']} file(s) and {summary['records']} danmaku "
            f"into {summary['folder']}")
    return summary


class ImportReplayJob(Job):
    """One import as a job on the application's runner.

    The walk is the reason: an archive of a full live is tens of pages of HTTP, and a GUI thread
    that waited on it would look frozen long before the first segment existed on disk. The result
    is the summary :func:`import_replay` returns, so whoever started it can point the analysis
    queue at the folder it wrote.
    """

    name = "replay-import"

    def __init__(self, request: ImportRequest, *, root: Path, settings: Any = None,
                 client: Any = None, page_size: int = DEFAULT_PAGE_SIZE,
                 probe: Callable[[Path], Optional[float]] = ffprobe_duration) -> None:
        self.request = request
        self.root = Path(root)
        self.settings = settings
        self.client = client
        self.page_size = int(page_size)
        self.probe = probe

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        return import_replay(self.request, root=self.root, client=self.client,
                             settings=self.settings, page_size=self.page_size,
                             probe=self.probe, log=ctx.log,
                             progress=ctx.progress, cancel=ctx.check_cancelled)


def analysis_queue_for(folder: Path, *, root: Path, runner: Any = None,
                       poll_seconds: Optional[float] = None) -> AnalysisQueue:
    """The queue an imported session gets: its own gate, and no recorder to wait for.

    ``expect_recording`` is False on purpose. The manifest already says ``stopped``, and a queue
    that expected a recording would hold off judging rows because it had never seen this session
    live -- the opposite of what an import wants, which is to analyze everything it was handed
    and end.
    """
    kwargs: Dict[str, Any] = {"root": Path(root), "runner": runner,
                              "expect_recording": False, "gate": gate_for(folder)}
    if poll_seconds is not None:
        kwargs["poll_seconds"] = float(poll_seconds)
    return AnalysisQueue(Path(folder), **kwargs)


#: The states one import passes through. ``importing`` is the archive walk, ``analyzing`` is
#: the queue the walk handed off to, and ``ready`` means the folder has nothing left to run --
#: which is the moment the review page can be built, the same hand-off a recording makes.
IMPORT_STATES = ("idle", "importing", "analyzing", "ready", "failed", "cancelled")

_TERMINAL_EVENT_KINDS = ("finished", "failed", "cancelled")


@dataclass(frozen=True)
class ImportStatus:
    """The snapshot a page renders: where one import is, and what it wrote."""

    state: str = "idle"
    folder: Optional[Path] = None
    live_id: str = ""
    message: str = ""
    error: Optional[str] = None
    progress: Optional[float] = None
    queue_state: str = "idle"
    summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.state in ("importing", "analyzing")


@dataclass
class _Import:
    """The bookkeeping for one started import."""

    folder: Path
    live_id: str
    job: ImportReplayJob
    state: str = "importing"
    message: str = ""
    error: Optional[str] = None
    progress: Optional[float] = None
    summary: Dict[str, Any] = field(default_factory=dict)
    #: Filled before the queue is posted, so the queue's first event already has a record to
    #: land on. A name learned after ``start()`` would race the worker thread the same way the
    #: collector's run registration once did.
    queue_name: str = ""
    queue_state: str = "idle"
    handle: Any = None
    #: The queue object itself, not just its handle: :meth:`AnalysisQueue.stop` is how this
    #: import asks it to end, and the queue owns what it does with that request.
    queue: Any = None


class ReplayImporter:
    """Own an imported replay the way :class:`~app.recording.control.RecordController` owns a
    recording: it posts the work, watches its own jobs on the shared runner, and answers
    :meth:`status` with a snapshot a page can render.

    The hand-off is the reason this is a control object rather than a function a widget calls.
    An import is two jobs -- the archive walk, then that folder's analysis queue -- and a GUI
    thread that sequenced them would either block or re-post the queue on every repaint. Here the
    queue is started by the event that says the walk finished, on the worker thread, and the page
    only ever reads :meth:`status`.

    One import at a time: the walk and its queue belong to one folder, and a second import that
    raced the first would write a manifest into a folder the first is still filling.
    """

    def __init__(self, *, recordings_root: Path, analysis_root: Path, runner: Any,
                 settings: Any = None, client: Any = None,
                 probe: Callable[[Path], Optional[float]] = ffprobe_duration,
                 page_size: int = DEFAULT_PAGE_SIZE,
                 clock: Callable[[], Any] = lambda: _dt.datetime.now(),
                 queue_factory: Optional[Callable[[Path], Any]] = None) -> None:
        self.recordings_root = Path(recordings_root)
        self.analysis_root = Path(analysis_root)
        self._runner = runner
        self.settings = settings
        #: The archive's ``get_page`` seam. None means the job builds the real client from
        #: ``settings`` -- and a test hands in a scripted one so no import opens a socket.
        self.client = client
        self.probe = probe
        self.page_size = int(page_size)
        self.clock = clock
        self._queue_factory = queue_factory or self._default_queue
        self._current: Optional[_Import] = None
        self._last: Optional[_Import] = None
        self._lock = threading.Lock()
        runner.add_listener(self._observe)

    # --- queries ---------------------------------------------------------------

    def status(self) -> ImportStatus:
        with self._lock:
            record = self._current or self._last
        return _snapshot(record) if record is not None else ImportStatus()

    def folder_for(self, live_id: str) -> Path:
        """A new session folder for one live, named the way the recorder names its own.

        ``import-`` leads the name because a person reads this folder in the session picker
        beside the recordings they made, and a replay of someone else's live should not look
        like something this machine captured.
        """
        key = str(live_id).strip()
        if not key:
            raise ReplayImportError("an import needs the archive's live id")
        return self.recordings_root / f"import-{key}-{self.clock():%Y%m%d-%H%M%S}"

    # --- commands ----------------------------------------------------------------

    def start(self, *, videos: Sequence[Path], live_id: str, room_id: str = "",
              aligned_at: Optional[_dt.datetime] = None,
              folder: Optional[Path] = None) -> ImportStatus:
        """Validate, post the walk, and return the snapshot. Never blocks."""
        request = ImportRequest(folder=Path(folder) if folder is not None
                                else self.folder_for(live_id),
                                videos=videos, live_id=live_id, room_id=room_id,
                                aligned_at=aligned_at)
        job = ImportReplayJob(request, root=self.analysis_root, settings=self.settings,
                              client=self.client, page_size=self.page_size,
                              probe=self.probe)
        with self._lock:
            if self._current is not None:
                raise ReplayImportError(
                    f"an import is already running for {self._current.folder}; "
                    f"wait for it or cancel it before starting another")
            record = _Import(folder=request.folder, live_id=str(live_id).strip(), job=job)
            self._current = record
            self._last = None
        try:
            record.handle = self._runner.start(job)
        except Exception as e:
            with self._lock:
                record.state = "failed"
                record.error = f"the import job could not start: {e}"
                self._current = None
                self._last = record
            raise ReplayImportError(record.error) from e
        return _snapshot(record)

    def cancel(self, *, wait: bool = False) -> ImportStatus:
        """Ask the running import to stop; a walk in flight finishes its current page first."""
        with self._lock:
            record = self._current
            if record is None:
                return _snapshot(self._last) if self._last is not None else ImportStatus()
        if record.queue is not None:
            record.queue.stop(wait=False)
        if record.handle is not None:
            record.handle.cancel()
        if wait and record.handle is not None:
            record.handle.wait(30.0)
        return self.status()

    # --- events --------------------------------------------------------------------

    def _observe(self, event: JobEvent) -> None:
        """Fold one event from the shared runner into this import, ignoring other jobs'."""
        started: Optional[_Import] = None
        with self._lock:
            record = self._match(event.job)
            if record is None:
                return
            if event.kind == "progress":
                record.progress = event.progress
                record.message = str(event.message or record.message)
            elif event.kind == "finished" and record.state == "importing":
                if isinstance(event.result, dict):
                    record.summary = dict(event.result)
                record.state = "analyzing"
                started = record
            elif event.kind == "finished":
                record.state = "ready"
                record.queue_state = "drained"
                self._finish(record)
            elif event.kind == "cancelled":
                record.state = "cancelled"
                record.error = None
                record.message = str(event.message or "")
                self._finish(record)
            elif event.kind == "failed":
                # ``message`` is the readable sentence; ``error`` is only the class name.
                record.state = "failed"
                record.error = event.message or event.error
                self._finish(record)
        if started is not None:
            self._begin_analysis(started)
        return None

    def _begin_analysis(self, record: _Import) -> None:
        """Hand the folder to its analysis queue -- the same hand-off a recording makes.

        The queue's name is registered *before* it is posted: a worker thread emits its own
        ``started`` event the moment it begins, and an event that matches no record would leave
        this import sitting in ``analyzing`` after its queue had already drained.
        """
        try:
            queue = self._queue_factory(record.folder)
        except Exception as e:
            with self._lock:
                record.state = "failed"
                record.error = f"the analysis queue could not be built: {e}"
                self._finish(record)
            return
        with self._lock:
            record.queue_name = str(getattr(queue, "name", "") or "")
            record.queue = queue
            if record is not self._current:
                return          # cancelled or ended while the queue was being built
        try:
            queue.start()
        except Exception as e:
            with self._lock:
                record.state = "failed"
                record.error = f"the analysis queue could not start: {e}"
                self._finish(record)

    def _default_queue(self, folder: Path) -> AnalysisQueue:
        return analysis_queue_for(folder, root=self.analysis_root, runner=self._runner)

    # --- internals ----------------------------------------------------------------

    def _match(self, job_name: str) -> Optional[_Import]:
        """Whose import is this event about? Only this object's own two jobs count."""
        for record in (self._current, self._last):
            if record is not None and job_name in (record.job.name, record.queue_name):
                return record
        return None

    def _finish(self, record: _Import) -> None:
        """Move an ended import out of ``_current`` so a second one can be started."""
        if record is self._current:
            self._current = None
        self._last = record


def _snapshot(record: _Import) -> ImportStatus:
    return ImportStatus(state=record.state, folder=record.folder, live_id=record.live_id,
                        message=record.message, error=record.error, progress=record.progress,
                        queue_state=record.queue_state, summary=dict(record.summary))


# --- internals -------------------------------------------------------------------

def _epoch_of(record: Any) -> Optional[float]:
    """A message's own send timestamp, in the seconds the run chain counts in."""
    timestamp = getattr(record, "timestamp", None)
    return None if timestamp is None else float(timestamp) / 1000.0


def _run_id_of(timeline: Any, record: Any) -> str:
    run = run_for_epoch(timeline, _epoch_of(record))
    return "" if run is None else run.run_id


def _page_progress(progress: Callable[[float, str], None]) -> Callable[[int, Optional[int]], None]:
    """Turn (seen, total) into the fraction a job context wants.

    No total, no percentage: an archive that does not say how big it is gets log lines rather
    than a bar that would have to invent a denominator.
    """
    def report(seen: int, total: Optional[int]) -> None:
        if not total:
            return
        progress(min(1.0, float(seen) / float(total)), f"{seen}/{total} archived danmaku")
    return report
