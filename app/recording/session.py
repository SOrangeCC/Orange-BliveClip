"""The session timeline: one canonical clock for a recording, and the way in and out of it.

**What a session second is.** ``session_time`` counts seconds from the moment a recording
session's media started -- first the recorder process opening the stream, then every segment it
closed, stacked. It is *not* livestream time, not the uptime the page displays, and not the
number FFmpeg writes inside a file: segments are muxed with ``-reset_timestamps 1``, so each
file's own clock restarts at 0. The one figure that is known for certain is how much media was
recorded and in which file it sits, and that is what this module exposes.

**What is deliberately missing.** No offset from session time to broadcast time is computed,
estimated or defaulted to zero anywhere here: nothing on disk establishes it, and applying a
guessed one would shift every danmaku, candidate and clip out of place while looking like it
worked. :data:`OFFSET_POLICY` mirrors :mod:`app.pipeline.timebase`, and
:attr:`SessionTimeline.offset_to_stream_seconds` stays ``None`` -- the slot a future,
evidence-backed correction would fill in. Until something fills it, session time is only ever
used against session time.

**Why runs matter.** A session can be resumed: its folder then holds segments from two recorder
processes and a wall-clock gap between them in which nothing was recorded. :attr:`SessionTimeline.runs`
keeps each process's window (wall clock in, session second in), so mapping a wall-clock reading
onto the timeline is exact inside a run and honestly ``None`` in a gap. Collapsing the two runs
onto one origin would silently slide the second run's media across the timeline by the length of
the interruption.

Everything here is a read-only view of ``recording.json`` (see :mod:`app.recording.manifest`),
which the recorder and the analysis queue both write. Nothing here owns business logic a widget
could duplicate: the GUI, the danmaku collector and the export layers all go through these
functions, so the mapping exists exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .manifest import (ALIGNMENT_ESTIMATED, SESSION_TIME_BASE, RecordingManifest, Segment,
                       to_epoch_seconds)

#: Same rule as :data:`app.pipeline.timebase.POLICY`: an offset is never applied silently.
OFFSET_POLICY = "no_silent_offset"

#: How far a session-local figure is allowed to be off before it stops being worth quoting.
#: Segment boundaries come from measured durations, and the danmaku side's clock is the API's
#: send time, so a couple of seconds of slop is inherent -- the brief accepts it and this
#: module records it rather than pretending the number is exact.
SESSION_TOLERANCE_SECONDS = 3.0

#: The segment file's clock starts over at 0 because of ``-reset_timestamps 1``, so a
#: position inside a segment is derived from the segment's own start, never from its content.
SEGMENT_LOCAL_BASE = "file_seconds_from_segment_start"


@dataclass(frozen=True)
class SegmentWindow:
    """One closed segment's place on the session timeline, ``[start, end)``."""

    index: int
    path: Path
    start: float
    end: float
    #: Measured when ffprobe answered the recorder; ``None`` for a row whose length was never
    #: measured and whose boundary therefore came from the configured split.
    duration_seconds: Optional[float]
    basis: str

    @property
    def length(self) -> float:
        return round(self.end - self.start, 3)

    def contains(self, session_time: float) -> bool:
        """Half-open, because two neighbours share a boundary second exactly.

        A message at the seam belongs to the segment that starts there -- the file holding it
        is the one whose clock reads 0 at that instant -- and half-open intervals are what keep
        a boundary record in exactly one slice instead of none or both.
        """
        return self.start <= session_time < self.end

    def local_time(self, session_time: float) -> Optional[float]:
        """Seconds into this segment's file, or None if the time is not inside it.

        No clamping: a position outside the window would seek to a frame that is not the one
        being asked about, and a caller that needs to fall back can say so explicitly.
        """
        return round(session_time - self.start, 3) if self.contains(session_time) else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "path": str(self.path),
            "start": self.start,
            "end": self.end,
            "duration_seconds": self.duration_seconds,
            "session_time_basis": self.basis,
        }


@dataclass(frozen=True)
class RunWindow:
    """One recorder process: the wall clock it ran at, and the session seconds it wrote."""

    run_id: str
    started_at: Optional[float]
    ended_at: Optional[float]
    session_start: float
    start_index: int
    #: Whether this run is still the one the recorder is in, i.e. nothing closed it.
    open: bool = False

    def contains(self, epoch_seconds: float) -> bool:
        if self.started_at is None:
            return False
        if epoch_seconds < self.started_at:
            return False
        return self.ended_at is None or epoch_seconds < self.ended_at

    def session_time(self, epoch_seconds: float) -> Optional[float]:
        """Map a wall-clock reading to a session second through this run, or None.

        A run that has not ended is allowed to answer for a reading past its last closed
        segment: the recorder is still writing, so that time is on the timeline and simply has
        no file boundary yet. A run that *has* ended does not -- past its stop the media
        stopped, and anything later is a gap.
        """
        if self.started_at is None:
            return None
        offset = epoch_seconds - self.started_at
        if offset < 0:
            return None
        return round(self.session_start + offset, 3)

    @property
    def to_dict(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "started_at": self.started_at,
                "ended_at": self.ended_at, "session_start": self.session_start,
                "start_index": self.start_index, "open": self.open}


@dataclass(frozen=True)
class SessionTimeline:
    """The read-only session view a mapping question gets answered from."""

    session_id: str
    room_id: str
    live_id: Optional[str]
    folder: Path
    #: Wall-clock epoch seconds of the session's first recorder start, or None for a 1.0 folder.
    origin: Optional[float]
    base: str
    alignment_status: str
    segment_seconds: float
    windows: Tuple[SegmentWindow, ...] = ()
    runs: Tuple[RunWindow, ...] = ()
    #: Always None here, and never a number: no artifact in a recording folder says where the
    #: session sat inside the broadcast. It exists so that if evidence ever does turn up, one
    #: field carries it instead of every caller inventing its own.
    offset_to_stream_seconds: Optional[float] = None
    offset_policy: str = OFFSET_POLICY

    @property
    def estimated(self) -> bool:
        return self.alignment_status == ALIGNMENT_ESTIMATED

    @property
    def recorded_seconds(self) -> float:
        """Session seconds the media actually covers -- the top of the last closed window."""
        return round(max([w.end for w in self.windows], default=0.0), 3)

    def window(self, index: int) -> Optional[SegmentWindow]:
        return next((w for w in self.windows if w.index == index), None)

    def segment_at(self, session_time: Optional[float]) -> Optional[SegmentWindow]:
        """Which segment file holds a session second, or None.

        None means one of three honest things: no time was given, the time is past what has
        been recorded, or it falls in a boundary the recorder never wrote. Callers must show
        that rather than clamp to the nearest segment.
        """
        if session_time is None:
            return None
        return next((w for w in self.windows if w.contains(session_time)), None)

    def local_time(self, index: int,
                   session_time: Optional[float]) -> Optional[float]:
        """Seek position inside segment ``index`` for a session second."""
        window = self.window(index)
        return None if window is None else window.local_time(session_time)

    def session_time_to_video_position(self, session_time: Optional[float]
                                       ) -> Optional[Tuple[int, float]]:
        """``(segment index, seconds into that file)`` for a session second, or None.

        This is the only way to turn a session second into something FFmpeg can seek to, and it
        goes through the segment's own start because every file's clock was reset. A tuple, not
        a single number: an offset without its file is meaningless.
        """
        window = self.segment_at(session_time)
        if window is None:
            return None
        return window.index, round(session_time - window.start, 3)

    def uncovered(self) -> List[Tuple[float, float]]:
        """Gaps between closed segments, in session seconds.

        Normally empty. A non-empty entry means the recorder stopped and restarted and left an
        interval no file covers -- the timeline is continuous by construction, so a gap here can
        only come from a row whose length was never measured, and showing it beats hiding it.
        """
        gaps: List[Tuple[float, float]] = []
        ordered = sorted(self.windows, key=lambda w: w.index)
        for previous, current in zip(ordered, ordered[1:]):
            if current.start > previous.end:
                gaps.append((previous.end, current.start))
        return gaps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "room_id": self.room_id,
            "live_id": self.live_id,
            "folder": str(self.folder),
            "origin": self.origin,
            "session_time_base": self.base,
            "alignment_status": self.alignment_status,
            "segment_seconds": self.segment_seconds,
            "recorded_seconds": self.recorded_seconds,
            "offset_to_stream_seconds": self.offset_to_stream_seconds,
            "offset_policy": self.offset_policy,
            "tolerance_seconds": SESSION_TOLERANCE_SECONDS,
            "runs": [run.to_dict for run in self.runs],
            "segments": [w.to_dict() for w in self.windows],
            "uncovered": self.uncovered(),
        }


def timeline_of(manifest: RecordingManifest) -> SessionTimeline:
    """Build the session view of one manifest. Pure read, so any layer may call it."""
    return SessionTimeline(
        session_id=manifest.session_id,
        room_id=manifest.room_id,
        live_id=manifest.live_id,
        folder=manifest.folder,
        origin=manifest.media_origin,
        base=manifest.session_time_base,
        alignment_status=manifest.alignment_status,
        segment_seconds=manifest.segment_seconds,
        windows=tuple(_window(manifest, s) for s in _bounded(manifest)),
        runs=tuple(_run(run) for run in manifest.runs or []),
    )


def _bounded(manifest: RecordingManifest) -> List[Segment]:
    """Rows that have a place on the timeline, oldest first.

    An unbounded row is a segment a schema 1.0 recorder wrote or one still being written; both
    stay out of the view rather than being defaulted to 0.0, which would stack the session's
    whole history on top of its first second.
    """
    return sorted([s for s in manifest.segments
                   if s.session_start is not None and s.session_end is not None],
                  key=lambda s: s.index)


def _window(manifest: RecordingManifest, segment: Segment) -> SegmentWindow:
    return SegmentWindow(index=segment.index, path=manifest.resolve(segment),
                         start=float(segment.session_start),
                         end=float(segment.session_end),
                         duration_seconds=segment.duration_seconds,
                         basis=segment.session_time_basis)


def _run(raw: Dict[str, Any]) -> RunWindow:
    return RunWindow(run_id=str(raw.get("run_id") or ""),
                     started_at=to_epoch_seconds(raw.get("started_at")),
                     ended_at=to_epoch_seconds(raw.get("ended_at")),
                     session_start=float(raw.get("session_start") or 0.0),
                     start_index=int(raw.get("start_index") or 0),
                     open=not raw.get("ended_at"))


def run_for_epoch(timeline: SessionTimeline,
                  epoch_seconds: Optional[float]) -> Optional[RunWindow]:
    """Which recorder run was alive at a wall-clock moment, or None.

    Exposed because a mapped message is only as trustworthy as the run that maps it: storing the
    run id next to the session second is what lets a later reader tell "recorded during run 2"
    from "fell in the gap between runs", without re-deriving the chain.
    """
    if epoch_seconds is None:
        return None
    for run in timeline.runs:
        if run.contains(epoch_seconds):
            return run
    return None


def map_wallclock_to_session(timeline: SessionTimeline,
                             epoch_seconds: Optional[float]) -> Optional[float]:
    """Where a wall-clock reading sits on the session timeline, or None.

    Answered per run, oldest first, and only inside a run's own window. ``None`` is the
    expected answer for a gap between two runs and for anything before the session started:
    there was no media at those moments, so there is no session second to report, and forcing
    one would move danmaku onto the timeline that the recorder never captured.
    """
    run = run_for_epoch(timeline, epoch_seconds)
    # A session with no run chain at all (a schema 1.0 folder) still has an origin-free
    # timeline; nothing to map through, and that is reported rather than approximated.
    return None if run is None else run.session_time(epoch_seconds)


def map_datetime_to_session(timeline: SessionTimeline,
                            moment: Optional[datetime]) -> Optional[float]:
    """The stamp a person reads in a log line, mapped. Naive times are read as local."""
    if moment is None:
        return None
    return map_wallclock_to_session(timeline, moment.timestamp())


def map_session_to_wallclock(timeline: SessionTimeline,
                             session_time: Optional[float]) -> Optional[float]:
    """The other direction: when on the wall clock a session second was being recorded.

    Only a run that is still open, or a second inside a closed run's window, gets an answer.
    This is what lets the collector say "the segment ending at session second 1200 is not
    complete until the wall clock passes 12:20", instead of slicing a file whose last seconds
    have not been fetched yet and calling the gap evidence that nothing was said.
    """
    if session_time is None:
        return None
    for run in timeline.runs:
        if session_time < run.session_start:
            continue
        if run.ended_at is not None and session_time > run.session_start + (
                run.ended_at - run.started_at if run.started_at is not None else 0.0):
            continue
        if run.started_at is None:
            return None
        return round(run.started_at + (session_time - run.session_start), 3)
    return None

