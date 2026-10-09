"""Recording manifest: the JSON state file that makes segmented recording resumable.

One manifest per recording session. It answers the questions an analyzer (and a human)
needs after the fact, without re-reading the media: which room was recorded, when, into
which segments, is each segment complete, and has it already been analyzed. Segments are
keyed by index so a re-run after a crash updates the same row instead of appending a
duplicate -- the record of "already processed" is what keeps M1-M6 from being re-run on
files it has seen.

The shape follows the rest of the project: a versioned JSON document written atomically
through :func:`app.storage.fsutil.write_json`, paths relative to the manifest folder when
that is possible.

This file has two writers -- :class:`~app.recording.job.RecordingJob` and
:class:`~app.recording.analysis.AnalysisJob` -- and each holds its own in-memory copy while
the other keeps working. Every field therefore has exactly one owner
(:data:`ANALYSIS_ROW_FIELDS` vs :data:`RECORDER_ROW_FIELDS`, plus the session fields the
recorder owns), and each writer merges the other's fields out of the file immediately before
it saves: :meth:`RecordingManifest.adopt_analysis_state` and
:meth:`RecordingManifest.adopt_recording_state`. Persistence that is not field-owning is not
safe here -- a whole-document write from a stale copy silently deletes the other side's
progress, which is the bug this layer was built to make impossible.

Merging is only half of it: each writer saves through :meth:`RecordingManifest.save_adopting_analysis`
or :meth:`RecordingManifest.save_adopting_recording`, which hold
:func:`app.storage.fsutil.advisory_lock` across the merge *and* the write. Otherwise a retried
replace can publish a merge that is seconds out of date, and a verdict lost that way reopens a
finished segment.

Schema 1.1 adds the session timeline: :attr:`RecordingManifest.session_id` (one identity that
survives every resume of a session), :attr:`RecordingManifest.runs` (one entry per recorder
process, with the session second each one started at) and, per closed row,
:attr:`~Segment.session_start` / :attr:`~Segment.session_end` in the single canonical base this
project counts new recordings in -- seconds since this session's media started
(:data:`SESSION_TIME_BASE`). That base is **not** livestream time and the file says so:
:attr:`RecordingManifest.alignment_status` is ``estimated`` only when a wall-clock origin and a
measured segment duration both back it, and there is no field for an offset to broadcast time
because no evidence here establishes one. A 1.0 folder still loads -- its rows simply have no
boundaries, which reads as ``None`` rather than as a suspicious zero.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..storage import fsutil
from .backends import redact_signed_url

SCHEMA_VERSION = "1.1"

#: Schema 1.0 sessions are still readable: every 1.1 addition has a default, so a folder
#: recorded before the session clock existed loads with its boundaries unset rather than
#: being refused or repaired. Writing a 1.0 file is not offered -- a session either has the
#: clock or it does not.
SUPPORTED_SCHEMAS = ("1.0", SCHEMA_VERSION)
MANIFEST_NAME = "recording.json"

#: A segment is "recording" while the writer owns it, "complete" once the recorder closed
#: it, "incomplete" if the process died holding it, and "missing" if the file is gone.
SEGMENT_STATUSES = ("recording", "complete", "incomplete", "missing")
ANALYSIS_STATUSES = ("unanalyzed", "analyzing", "analyzed", "failed")
SESSION_STATUSES = ("recording", "stopped", "failed")

#: What a segment row's session boundary is built from. ``unset`` is an open row, ``measured``
#: is a row whose duration came from ffprobe, and ``requested`` is the configured split used
#: because no probe answered. The difference is not cosmetic: a whole session of ``requested``
#: rows means its timeline is arithmetic, not measurement, and :attr:`alignment_status` says
#: so.
SESSION_TIME_BASES = ("unset", "measured", "requested")

#: The canonical time base for a session recorded from here on: seconds counted from the media
#: start of *this recording session*. It is not livestream time, not Bilibili's displayed
#: uptime, and not stream time inside the container -- FFmpeg writes each segment with
#: ``-reset_timestamps 1``, so every file's own clock restarts at 0 and nothing on disk says
#: where in the broadcast the session began. See :mod:`app.recording.session`.
SESSION_TIME_BASE = "session_seconds_since_media_start"

#: ``estimated`` -- the session has a wall-clock media origin and at least one segment whose
#: duration was measured, so session seconds rest on evidence with a known +-few-second
#: sloppiness. ``unverified`` -- they do not yet. There is deliberately no third value saying
#: "aligned with the livestream": no artifact here establishes that, and a status that
#: implied it would be a fabricated precision.
ALIGNMENT_ESTIMATED = "estimated"
ALIGNMENT_UNVERIFIED = "unverified"
ALIGNMENT_STATUSES = (ALIGNMENT_ESTIMATED, ALIGNMENT_UNVERIFIED)

#: Who may change what, and therefore who has to look before writing. Two processes save
#: the same document: :class:`~app.recording.job.RecordingJob` owns a row's lifecycle and
#: the session's fate, :class:`~app.recording.analysis.AnalysisJob` owns the verdict.
ANALYSIS_ROW_FIELDS = ("analysis_status", "analysis_notes")
RECORDER_ROW_FIELDS = ("status", "started_at", "ended_at", "duration_seconds",
                       "size_bytes", "notes", "session_start", "session_end",
                       "session_time_basis")
RECORDER_SESSION_FIELDS = ("status", "stopped_at", "stop_reason", "live_id", "source_url",
                           "source_label", "source_resolver",
                           "session_id", "media_started_at", "session_time_base", "runs")


class ManifestError(ValueError):
    """The manifest on disk is not readable or not this schema."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_now_stamp() -> str:
    """The public stamp this layer writes with, injectable where a test needs one."""
    return _now()


def to_epoch_seconds(value: Optional[str]) -> Optional[float]:
    """Read one of this file's ISO-8601 stamps back as epoch seconds, or None.

    Every writer here stamps in UTC, but a stamp is only parsed through
    :func:`datetime.fromisoformat`, which keeps whatever offset the text carried -- so a
    hand-edited or future-local stamp is interpreted as it says rather than as assumed UTC.
    """
    text = str(value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def new_session_id(room_id: str, when: Optional[datetime] = None) -> str:
    """A stable, readable identity for one recording session.

    Built from the room and the wall clock rather than a uuid4 hex because it is going to
    appear in folder names, GUI labels and export file names, where ``7f3c9a...`` tells
    nobody anything. It is generated once, at ``new_manifest``, and survives every resume.
    """
    return f"r{str(room_id).strip()}-{(when or datetime.now(timezone.utc)):%Y%m%dT%H%M%S}"


def _relative(folder: Path, path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(folder).resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def _optional_float(value: Any) -> Optional[float]:
    """Read a number that may honestly be absent, and only that."""
    return None if value is None else float(value)


@dataclass(frozen=True)
class Segment:
    """One recorded piece of the stream, plus what has been done with it.

    ``notes`` is the recorder's own field (open/close/failure text); ``analysis_notes`` is
    the analysis pass's. The two writers share the file, and a single free-text column would
    belong to both at once -- whichever side wrote last would overwrite the other's sentence.

    ``session_start``/``session_end`` are the row's position on the **session** timeline
    (:data:`SESSION_TIME_BASE`), and ``session_time_basis`` says whether they rest on a
    measured duration or on the configured split. They are interval bounds, not a mapping to
    broadcast time: the segment file's own clock starts at 0 again, so a row's seconds inside
    its file are ``t - session_start``, and no row claims where the session sat in the live.
    """

    index: int
    path: str                      # relative to the manifest folder, else absolute
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    size_bytes: Optional[int] = None
    status: str = "recording"
    analysis_status: str = "unanalyzed"
    notes: str = ""
    analysis_notes: str = ""
    #: Where this segment sits on the session timeline, in session seconds: the closed
    #: interval is ``[session_start, session_end)``. Both are ``None`` while the row is open,
    #: because a segment being written has no verified end.
    session_start: Optional[float] = None
    session_end: Optional[float] = None
    session_time_basis: str = "unset"

    def __post_init__(self) -> None:
        if self.status not in SEGMENT_STATUSES:
            raise ManifestError(f"unknown segment status {self.status!r}")
        if self.analysis_status not in ANALYSIS_STATUSES:
            raise ManifestError(f"unknown analysis status {self.analysis_status!r}")
        if self.session_time_basis not in SESSION_TIME_BASES:
            raise ManifestError(f"unknown session time basis {self.session_time_basis!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "path": self.path,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "size_bytes": self.size_bytes,
            "status": self.status,
            "analysis_status": self.analysis_status,
            "notes": self.notes,
            "analysis_notes": self.analysis_notes,
            "session_start": self.session_start,
            "session_end": self.session_end,
            "session_time_basis": self.session_time_basis,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Segment":
        try:
            return cls(
                index=int(raw["index"]),
                path=str(raw["path"]),
                started_at=raw.get("started_at"),
                ended_at=raw.get("ended_at"),
                duration_seconds=raw.get("duration_seconds"),
                size_bytes=raw.get("size_bytes"),
                status=str(raw.get("status") or "recording"),
                analysis_status=str(raw.get("analysis_status") or "unanalyzed"),
                notes=str(raw.get("notes") or ""),
                # Written by this build; a session recorded before it only has the verdict
                # text in ``notes``, which stays untouched because the recorder owns nothing
                # there to reclaim.
                analysis_notes=str(raw.get("analysis_notes") or ""),
                # A 1.0 row has no session boundary, which reads as None rather than 0.0:
                # zero would be a claim about where the segment sits on a clock the file
                # never kept.
                session_start=_optional_float(raw.get("session_start")),
                session_end=_optional_float(raw.get("session_end")),
                session_time_basis=str(raw.get("session_time_basis") or "unset"),
            )
        except KeyError as e:
            raise ManifestError(f"segment row is missing {e.args[0]!r}") from None


@dataclass
class RecordingManifest:
    """The recording session and its segment rows, backed by one JSON file.

    ``session_id`` is the stable identity of the *session*, not of one recorder process: a
    run that is stopped and resumed keeps the id it was created with, so the segments, the
    collected danmaku and any later export all refer to one thing. ``media_started_at`` is the
    wall clock at which the recorder process opened the stream -- the origin every session
    second is counted from, and the reason the mapping can be re-derived after the fact
    instead of trusted from memory.
    """

    path: Path
    room_id: str
    live_id: Optional[str]
    segment_seconds: float
    started_at: str
    status: str = "recording"
    stopped_at: Optional[str] = None
    stop_reason: str = ""
    source_url: Optional[str] = None
    segments: List[Segment] = None  # type: ignore[assignment]
    session_id: str = ""
    media_started_at: Optional[str] = None
    session_time_base: str = SESSION_TIME_BASE
    #: Which provider answered and what it called this stream -- metadata that is worth having
    #: after the fact and safe to keep. :attr:`source_url` is written without its query (see
    #: :meth:`to_dict`), so these two tell a reader where the source came from.
    source_label: str = ""
    source_resolver: str = ""
    #: One entry per recorder process this session ran through, oldest first. A session that
    #: was stopped and resumed has more than one run, and the gap between them is real time in
    #: which **nothing was recorded** -- which is exactly why a wall-clock-to-session-seconds
    #: mapping needs the chain rather than one origin stamp. See
    #: :func:`app.recording.session.map_wallclock_to_session`.
    runs: List[Dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.segments is None:
            self.segments = []
        if self.runs is None:
            self.runs = []
        if self.status not in SESSION_STATUSES:
            raise ManifestError(f"unknown session status {self.status!r}")

    # --- reading ---------------------------------------------------------------

    @property
    def folder(self) -> Path:
        return Path(self.path).parent

    @property
    def media_origin(self) -> Optional[float]:
        """The session's wall-clock origin in epoch seconds, or None if the file never kept one.

        A 1.0 session has no ``media_started_at``, so its seconds have no anchor a mapping
        could use -- which is reported as ``unverified``, not quietly defaulted to zero.
        """
        return to_epoch_seconds(self.media_started_at)

    @property
    def alignment_status(self) -> str:
        """How much the session timeline can be trusted, derived rather than stored.

        Derived on purpose: it is a statement about the other fields, and a stored one could
        disagree with them after a resume. ``estimated`` needs both an origin to count from
        and at least one closed segment whose length was actually measured.
        """
        if self.media_origin is None:
            return ALIGNMENT_UNVERIFIED
        if not any(s.session_time_basis == "measured" for s in self.segments):
            return ALIGNMENT_UNVERIFIED
        return ALIGNMENT_ESTIMATED

    def get(self, index: int) -> Optional[Segment]:
        for segment in self.segments:
            if segment.index == index:
                return segment
        return None

    def find(self, path: Path) -> Optional[Segment]:
        """Locate a row by file, whether the caller holds a relative or absolute path."""
        wanted = _relative(self.folder, Path(path))
        for segment in self.segments:
            if segment.path == wanted or segment.path == str(path):
                return segment
        return None

    def resolve(self, segment: Segment) -> Path:
        p = Path(segment.path)
        return p if p.is_absolute() else self.folder / p

    def counts(self) -> Dict[str, int]:
        out = {status: 0 for status in SEGMENT_STATUSES}
        for segment in self.segments:
            out[segment.status] += 1
        return out

    def recorded_seconds(self) -> float:
        return round(sum(segment.duration_seconds or 0.0 for segment in self.segments), 3)

    def session_cursor(self) -> float:
        """The session second at which the next closed segment begins.

        Stacked from the rows that already have boundaries, so it is the same number whether
        one run wrote them or three: a resumed session continues the timeline where the
        interrupted one left off instead of restarting at 0.0, and the wall-clock gap between
        the runs belongs to no segment at all.
        """
        ends = [s.session_end for s in self.segments if s.session_end is not None]
        return round(max(ends, default=0.0), 3)

    def current_run(self) -> Optional[Dict[str, Any]]:
        """The run the recorder is in now: the last one opened, unless it was already closed."""
        for run in reversed(self.runs or []):
            if not run.get("ended_at"):
                return run
        return None

    def segments_to_analyze(self) -> List[Segment]:
        """Closed segments nobody has analyzed -- the queue M1-M6 would consume.

        A "recording" row is deliberately excluded: analyzing a file the recorder still
        holds would read a truncated container.
        """
        return [s for s in self.segments
                if s.status == "complete" and s.analysis_status == "unanalyzed"]

    # --- writing ---------------------------------------------------------------

    def adopt_analysis_state(self) -> int:
        """Recorder-side merge: take verdicts another writer saved, keep my lifecycle.

        The recorder holds an in-memory copy for the whole session and rewrites the entire
        document on every poll. Without this it would re-publish analysis fields it never
        read, which reopens a segment a concurrent pass had already judged -- and a finished
        segment would then be analyzed again on every poll. Reproduced against a real live
        stream on 2026-10-04: 3 segments produced 6 analysis runs.
        """
        return self._adopt_from_disk(ANALYSIS_ROW_FIELDS, ())

    def adopt_recording_state(self) -> int:
        """Analysis-side merge: take the recorder's latest lifecycle, keep my verdicts.

        An analysis pass reads the manifest once and saves after each state change, while
        the recorder keeps appending and closing rows. A blind save would drop rows the
        recorder added mid-pass and could reopen a session the recorder already stopped.
        """
        return self._adopt_from_disk(RECORDER_ROW_FIELDS, RECORDER_SESSION_FIELDS)

    def save_adopting_analysis(self) -> Path:
        """The recorder's save: merge the verdicts in, then write, as one locked step."""
        return self._locked_save(self.adopt_analysis_state)

    def save_adopting_recording(self) -> Path:
        """The analysis side's save: merge the recorder's lifecycle in, then write."""
        return self._locked_save(self.adopt_recording_state)

    def _locked_save(self, adopt) -> Path:
        """Merge and write inside :func:`fsutil.advisory_lock`, never one without the other.

        Merging is only correct if nobody writes between the read it is based on and the
        replace that publishes it. A refused replace is retried for up to a second, so
        without the lock the recorder can land a document built from a merge that predates an
        analysis verdict -- which reads back as ``unanalyzed`` and gets that segment analyzed
        a second time. Observed against the V0.4 queue on 2026-10-04: two segments, three
        analysis runs.
        """
        with fsutil.advisory_lock(self.path):
            adopt()
            return self.save()

    def _adopt_from_disk(self, row_fields, session_fields) -> int:
        """Read-modify-write: pull in only the fields the other writer owns.

        Rows this copy has never seen are appended whole, so a save cannot delete a segment
        the other writer created. Only rows whose adopted fields *differ* are rewritten,
        which keeps an honest downgrade working: a pass that deliberately puts a dead run's
        ``analyzing`` row back to ``unanalyzed`` wrote that itself, so it is not fighting its
        own read.

        The two field sets are disjoint, which is why a merge is possible at all: ``notes``
        carries the recorder's lifecycle sentence and ``analysis_notes`` the verdict's, so
        neither side has to give up text it wrote.
        """
        if not self.path.exists():
            return 0
        disk = load_manifest(self.path)
        adopted = 0
        on_disk = {s.index: s for s in disk.segments}
        for position, segment in enumerate(self.segments):
            other = on_disk.get(segment.index)
            if other is None:
                continue
            changes = {name: getattr(other, name) for name in row_fields
                       if getattr(other, name) != getattr(segment, name)}
            if changes:
                self.segments[position] = replace(segment, **changes)
                adopted += 1
        known = {s.index for s in self.segments}
        for other in disk.segments:
            if other.index not in known:
                self.segments.append(other)
                known.add(other.index)
                adopted += 1
        for name in session_fields:
            if getattr(disk, name) != getattr(self, name):
                setattr(self, name, getattr(disk, name))
        return adopted

    def open_run(self, *, started_at: str, start_index: int,
                 run_id: Optional[str] = None) -> Dict[str, Any]:
        """Register the recorder process that is starting, and where it sits on the timeline.

        ``session_start`` is taken from the rows the previous runs closed, which is what makes
        a resumed session's second run know that its own first segment is *not* at 0.0 -- the
        wall clock restarted, the recorded media did not.
        """
        moment = str(started_at or "").strip()
        if not moment:
            raise ManifestError("a run needs the wall clock it started at")
        # Refreshed here rather than trusted from the caller, and then read per row instead of
        # from the session's total: this run starts where the segments *before its first index*
        # end. A folder that already holds rows this run will not own -- which a resume can, and
        # any hand-edited document will -- must not move the new run's zero.
        self.assign_session_boundaries()
        before = [s.session_end for s in self.segments
                  if s.index < int(start_index) and s.session_end is not None]
        run = {"run_id": run_id or f"{self.session_id or self.room_id}-{len(self.runs) + 1}",
               "started_at": moment, "ended_at": None, "stop_reason": "",
               "start_index": int(start_index),
               "session_start": round(max(before, default=0.0), 3)}
        self.runs = list(self.runs or []) + [run]
        self.media_started_at = self.media_started_at or moment
        return run

    def close_run(self, *, ended_at: str, reason: str) -> Optional[Dict[str, Any]]:
        """Stamp the running entry with how it ended, or do nothing if there is no open run.

        A recorder that died before it ever started a run (a resolve failure, say) has nothing
        to close, and inventing an entry would put a process on the timeline that never ran.
        """
        run = self.current_run()
        if run is None:
            return None
        run["ended_at"] = str(ended_at or "").strip() or None
        run["stop_reason"] = str(reason or "")
        return run

    def assign_session_boundaries(self) -> List[Segment]:
        """Give every closed row its interval on the session timeline.

        The rule is deliberately arithmetic and re-derivable: walk the rows in index order and
        stack their lengths, starting at 0.0 = the moment the recorder opened the stream. A
        closed row's measured duration is used when ffprobe answered (basis ``measured``) and
        the configured split when it did not (basis ``requested``), because a segment the
        recorder never measured still occupies time on the timeline and an empty gap would be
        a worse fiction than a labelled estimate.

        Idempotent, so the recorder calls it on every save: durations do not change once a row
        is closed, which means boundaries a resumed session recomputes are the boundaries the
        interrupted run wrote. A row still being written is skipped -- its end is not known,
        and inventing it is exactly what this project's no-invented-offset rule forbids.
        """
        touched: List[Segment] = []
        cursor = 0.0
        for segment in sorted(self.segments, key=lambda s: s.index):
            if segment.status == "recording":
                continue
            measured = segment.duration_seconds
            basis = "measured" if measured is not None else "requested"
            length = float(measured) if measured is not None else float(self.segment_seconds)
            start, end = round(cursor, 3), round(cursor + length, 3)
            cursor = end
            if (segment.session_start, segment.session_end,
                    segment.session_time_basis) == (start, end, basis):
                continue
            updated = replace(segment, session_start=start, session_end=end,
                              session_time_basis=basis)
            self._swap(segment, updated)
            touched.append(updated)
        return touched

    def upsert_segment(self, path: Path, *, index: Optional[int] = None,
                       **changes: Any) -> Segment:
        """Add or update the row for ``path``; existing fields are kept unless changed.

        ``started_at`` is the exception that must never be refreshed: the row remembers when
        the recorder opened the file, not when the manifest was last looked at.
        """
        rel = _relative(self.folder, Path(path))
        existing = self.find(path)
        row = index if index is not None else (existing.index if existing
                                               else len(self.segments))
        merged = {"path": rel,
                  "started_at": existing.started_at if existing else _now()}
        if Path(path).is_file():
            merged["size_bytes"] = Path(path).stat().st_size
        merged.update(changes)
        if existing is None:
            segment = replace(Segment(index=row, path=rel), **_only(merged, Segment))
            self.segments.append(segment)
        else:
            fields = _only(merged, Segment)
            fields["index"] = row
            segment = replace(existing, **fields)
            self.segments = [segment if s.index == existing.index else s
                             for s in self.segments]
        return segment

    def mark_analysis(self, index: int, status: str,
                      analysis_notes: str = "") -> Segment:
        """Record what the analysis side thinks, in the field only it writes."""
        segment = self.get(index) or _missing(index)
        updated = replace(segment, analysis_status=status,
                          analysis_notes=analysis_notes or segment.analysis_notes)
        self._swap(segment, updated)
        return updated

    def mark_status(self, index: int, status: str, **changes: Any) -> Segment:
        """Move a segment row to another recording status, refreshing its stats."""
        segment = self.get(index) or _missing(index)
        if status not in SEGMENT_STATUSES:
            raise ManifestError(f"unknown segment status {status!r}")
        path = self.resolve(segment)
        fields = {"status": status}
        fields.update(changes)
        if path.is_file():
            fields.setdefault("size_bytes", path.stat().st_size)
            if status != "recording":
                fields.setdefault("ended_at", _now())
        elif status in ("complete", "incomplete"):
            fields["status"] = "missing"
        self._swap(segment, replace(segment, **fields))
        return self.get(index)  # type: ignore[return-value]

    def closed_count(self) -> int:
        return sum(1 for s in self.segments if s.status == "complete")

    def mark_open_segments_incomplete(self, reason: str) -> List[Segment]:
        """Called when the recorder dies: a row still owned by nobody cannot be trusted."""
        touched = []
        for segment in list(self.segments):
            if segment.status == "recording":
                updated = replace(segment, status="incomplete",
                                  notes=notes_with(segment.notes, reason))
                self._swap(segment, updated)
                touched.append(updated)
        return touched

    def stop(self, reason: str = "stopped by the user") -> None:
        self.status = "stopped"
        self.stopped_at = _now()
        self.stop_reason = reason
        self.mark_open_segments_incomplete(reason)

    def fail(self, reason: str) -> None:
        self.status = "failed"
        self.stopped_at = _now()
        self.stop_reason = reason
        self.mark_open_segments_incomplete(reason)

    def _swap(self, old: Segment, new: Segment) -> None:
        self.segments = [new if s.index == old.index else s for s in self.segments]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "room_id": self.room_id,
            "live_id": self.live_id,
            "segment_seconds": self.segment_seconds,
            "started_at": self.started_at,
            "media_started_at": self.media_started_at,
            "session_time_base": self.session_time_base,
            "alignment_status": self.alignment_status,
            "runs": [dict(run) for run in self.runs or []],
            "status": self.status,
            "stopped_at": self.stopped_at,
            "stop_reason": self.stop_reason,
            # The at-rest rule for this file: a stream url is stored with its query removed.
            # A playurl's query is the expiring authorization the CDN checks, and a manifest
            # outlives that window, so keeping it whole would write a live authorization into
            # a document people copy into bug reports. ``redact_signed_url`` is idempotent, so
            # a value already stored this way round-trips unchanged.
            "source_url": None if self.source_url is None
            else redact_signed_url(self.source_url),
            "source_label": self.source_label,
            "source_resolver": self.source_resolver,
            "segments": [s.to_dict() for s in sorted(self.segments, key=lambda s: s.index)],
        }

    def save(self) -> Path:
        fsutil.write_json(self.path, self.to_dict())
        return self.path


def _only(values: Dict[str, Any], cls) -> Dict[str, Any]:
    allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return {k: v for k, v in values.items() if k in allowed}


def notes_with(notes: str, note: str) -> str:
    return note if not notes else f"{notes}; {note}"


def _missing(index: int) -> Segment:
    raise ManifestError(f"no segment index {index} in this manifest")


def new_manifest(folder: Path, room_id: str, *, live_id: Optional[str] = None,
                 segment_seconds: float = 1200.0, source_url: Optional[str] = None,
                 started_at: Optional[str] = None,
                 session_id: Optional[str] = None) -> RecordingManifest:
    """Create (and write) a manifest for a session that has not recorded anything yet."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if segment_seconds <= 0:
        raise ManifestError(f"segment_seconds must be positive, got {segment_seconds}")
    when = datetime.fromisoformat(started_at) if started_at else datetime.now(timezone.utc)
    manifest = RecordingManifest(
        path=folder / MANIFEST_NAME, room_id=str(room_id), live_id=live_id,
        segment_seconds=float(segment_seconds),
        started_at=started_at or _now(), source_url=source_url,
        session_id=session_id or new_session_id(room_id, when))
    manifest.save()
    return manifest


def load_manifest(path: Path) -> RecordingManifest:
    """Read a manifest back. An existing file is never silently replaced or repaired."""
    p = Path(path)
    if p.is_dir():
        p = p / MANIFEST_NAME
    if not p.exists():
        raise ManifestError(f"no manifest at {p}")
    raw = fsutil.read_json_dict(p)
    version = str(raw.get("schema_version") or "")
    if version not in SUPPORTED_SCHEMAS:
        raise ManifestError(f"unsupported manifest schema {version!r} "
                            f"(this build reads {', '.join(SUPPORTED_SCHEMAS)} "
                            f"and writes {SCHEMA_VERSION})")
    for key in ("room_id", "segment_seconds", "started_at"):
        if key not in raw:
            raise ManifestError(f"manifest {p} is missing {key!r}")
    try:
        segments = [Segment.from_dict(row) for row in raw.get("segments") or []]
    except (ManifestError, TypeError, ValueError) as e:
        raise ManifestError(f"manifest {p} has a bad segment row: {e}") from e
    base = str(raw.get("session_time_base") or SESSION_TIME_BASE)
    if base != SESSION_TIME_BASE:
        raise ManifestError(f"manifest {p} counts seconds in {base!r}, which this build "
                            f"cannot map; the only supported base is {SESSION_TIME_BASE!r}")
    return RecordingManifest(
        path=p, room_id=str(raw["room_id"]),
        live_id=raw.get("live_id"), segment_seconds=float(raw["segment_seconds"]),
        started_at=str(raw["started_at"]), status=str(raw.get("status") or "recording"),
        stopped_at=raw.get("stopped_at"), stop_reason=str(raw.get("stop_reason") or ""),
        source_url=raw.get("source_url"), segments=segments,
        # A 1.0 file has neither. An empty id is a real state, not a defect to paper over:
        # a session whose identity was never recorded cannot be cited by later work, and
        # nothing here should pretend to have minted one after the fact.
        session_id=str(raw.get("session_id") or ""),
        media_started_at=raw.get("media_started_at"),
        session_time_base=base,
        source_label=str(raw.get("source_label") or ""),
        source_resolver=str(raw.get("source_resolver") or ""),
        runs=[dict(run) for run in raw.get("runs") or [] if isinstance(run, dict)])
