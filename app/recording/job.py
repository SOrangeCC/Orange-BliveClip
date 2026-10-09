"""RecordingJob: room id -> resolved stream -> segmented files on disk -> manifest.

This is the first milestone of background recording, and it is deliberately not a GUI
feature: the job runs on the existing Qt-free :class:`~app.gui.core.jobs.Job` runner, so a
recording keeps writing and keeps its manifest current whether the window is idle, busy, or
closed by the user between polls. The GUI's only role is to start the job, display its
events, and ask for cancellation.

What the job guarantees:

* One FFmpeg process owns the whole session (the segment split happens inside it), so a
  crash cannot leave a half-restarted recorder.
* Every segment discovered on disk gets a manifest row keyed by its index, and rows are
  only ever *closed* once the muxer has moved past them. A row still marked ``recording``
  is never offered for analysis.
* The manifest is rewritten atomically after each change, so an interrupted run leaves a
  readable document that a later run can resume from instead of duplicating work.
* Stopping goes through the backend and always happens -- including when the job is
  cancelled or the poll loop raises.
* The session keeps a clock of its own: one ``session_id`` per folder, one run entry per
  recorder process with the wall clock it opened the stream at, and a
  ``[session_start, session_end)`` interval on every closed row, stacked from measured
  segment lengths. Session seconds are *recorded media* seconds, not broadcast time -- which
  nothing here can establish, and which the job therefore never writes.
* What ``recording.json`` says about the stream is its url without the query, plus the
  resolver name and label, so a folder describes its source without repeating it.

What it does not do: it never contacts Bilibili itself. Resolution goes through a
:class:`~app.recording.source.StreamResolver`, so the only implementation that knows about
playurl endpoints is :class:`~app.recording.bilibili.BilibiliStreamResolver`, and the job
stays testable with a source that has been verified by hand.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..clips.extract import ffprobe_duration
from ..gui.core.jobs import Job, JobContext
from .backends import (DEFAULT_SEGMENT_SECONDS, RecordingBackend, RecordingError,
                       RecordingHandle, StreamSource, segment_index, segments_dir)
from .manifest import (MANIFEST_NAME, RecordingManifest, Segment, load_manifest,
                       new_manifest, utc_now_stamp)
from .source import StreamResolver


class RecordingJob(Job):
    """Record ``room_id`` into ``folder`` until cancelled, the limit is reached, or the
    recorder stops on its own."""

    def __init__(self, room_id: str, folder: Path, resolver: StreamResolver,
                 backend: RecordingBackend, *,
                 segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
                 poll_interval: float = 5.0, stop_timeout: float = 10.0,
                 duration_limit: Optional[float] = None,
                 live_id: Optional[str] = None, resume: bool = True,
                 duration_probe: Optional[Callable[[Path], Optional[float]]] = ffprobe_duration,
                 sleeper: Callable[[float], None] = time.sleep,
                 clock: Callable[[], str] = utc_now_stamp,
                 name: Optional[str] = None) -> None:
        self.room_id = str(room_id).strip()
        if not self.room_id:
            raise RecordingError("a recording job needs a room id")
        if segment_seconds <= 0:
            raise RecordingError(f"segment_seconds must be positive, got {segment_seconds}")
        self.folder = Path(folder)
        self.resolver = resolver
        self.backend = backend
        self.segment_seconds = float(segment_seconds)
        self.poll_interval = float(poll_interval)
        self.stop_timeout = float(stop_timeout)
        self.duration_limit = None if duration_limit is None else float(duration_limit)
        self.live_id = live_id
        self.resume = resume
        self.duration_probe = duration_probe
        self._sleep = sleeper
        self.clock = clock
        self.name = name or f"recording-{self.room_id}"

    # --- job --------------------------------------------------------------------

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        source = self.resolver.resolve(self.room_id)
        ctx.log(f"room {self.room_id} resolved through the {self.resolver.name} resolver")
        manifest = self._open_manifest(source, ctx)
        handle: Optional[RecordingHandle] = None
        exit_code: Optional[int] = None
        died = False
        reason = "stopped by the user"
        try:
            try:
                handle = self.backend.start(source, segments_dir(manifest.folder),
                                             manifest.segment_seconds,
                                             start_number=self._next_index(manifest))
            except Exception as e:
                ctx.log(f"recorder could not start: {e}")
                manifest.fail(f"could not start the recorder: {e}")
                self._save(manifest)
                raise
            ctx.log(f"recording with the {self.backend.name} backend into {handle.out_dir}")
            self._open_run(manifest, handle, ctx)
            started = time.monotonic()
            while True:
                ctx.check_cancelled()
                status = self.backend.poll(handle)
                self._sync(manifest, handle, ctx)
                if not status.running:
                    exit_code = status.return_code
                    died = status.error is not None
                    reason = status.error or "the recorder finished"
                    break
                elapsed = time.monotonic() - started
                if self.duration_limit is not None and elapsed >= self.duration_limit:
                    reason = f"recorded {self.duration_limit:g} s"
                    break
                fraction = (None if self.duration_limit is None
                            else min(1.0, elapsed / self.duration_limit))
                ctx.progress(fraction, self._describe(manifest))
                self._sleep(self.poll_interval)
        finally:
            summary = self._shutdown(manifest, handle, ctx, exit_code=exit_code,
                                     died=died, reason=reason)
        for line in self._report(summary):
            ctx.log(line)
        return summary

    # --- manifest ---------------------------------------------------------------

    def _save(self, manifest: RecordingManifest) -> None:
        """Write the manifest without erasing what a concurrent analysis pass decided.

        This side owns a row's lifecycle and the session's fate; the analysis side owns
        ``analysis_status``/``analysis_notes``. :meth:`RecordingManifest.adopt_analysis_state`
        pulls in only the fields it does not own before every write, which is what makes
        :class:`~app.recording.analysis.AnalysisJob` safe to run on the same session: without
        it, every poll would rewrite the analysis fields from a copy that never read them and
        a finished segment would be analyzed again. The save does that merge and the write
        under the manifest lock, so a retried replace cannot publish a stale merge.

        The session boundaries are recomputed on the way in, from this copy's own rows, so
        every document a reader can see on disk states where each closed segment sits.
        """
        manifest.assign_session_boundaries()
        manifest.save_adopting_analysis()

    def _open_manifest(self, source: StreamSource, ctx: JobContext) -> RecordingManifest:
        path = self.folder / MANIFEST_NAME
        if not path.exists():
            manifest = new_manifest(self.folder, self.room_id,
                                    live_id=self.live_id or source.live_id,
                                    segment_seconds=self.segment_seconds,
                                    source_url=source.redacted_url)
            self._note_source(manifest, source)
            self._save(manifest)
            return manifest
        if not self.resume:
            raise RecordingError(f"{path} already exists; use a new folder or resume=True")
        manifest = load_manifest(path)
        if manifest.room_id != self.room_id:
            raise RecordingError(f"{path} belongs to room {manifest.room_id}, "
                                 f"not {self.room_id}")
        stale = manifest.mark_open_segments_incomplete("left over from an interrupted run")
        if stale:
            ctx.log(f"{len(stale)} row(s) from the interrupted run are now marked incomplete")
        manifest.status = "recording"
        manifest.stopped_at = None
        manifest.stop_reason = ""
        manifest.source_url = source.redacted_url
        self._note_source(manifest, source)
        # Only fill in what an older session never learned; a recorded live id is kept.
        manifest.live_id = manifest.live_id or source.live_id
        self._save(manifest)
        ctx.log(f"resuming recording session {path}")
        return manifest

    def _note_source(self, manifest: RecordingManifest, source: StreamSource) -> None:
        """Record which resolver answered and what it called the stream.

        What reaches the file is :attr:`~app.recording.backends.StreamSource.redacted_url`, so
        the label and the resolver name are what tells a later reader which CDN and stream file
        this session used.
        """
        manifest.source_label = str(source.label or "")
        manifest.source_resolver = self.resolver.name

    def _open_run(self, manifest: RecordingManifest, handle: RecordingHandle,
                  ctx: JobContext) -> None:
        """Say when this recorder process opened the stream, and where it sits on the timeline.

        This stamp is the session's clock origin: the danmaku side counts seconds from here,
        and a resumed session gets a *second* entry rather than a rewritten first one, because
        the wall clock and the recorded media part company across the gap between runs. Keeping
        both is what lets a later mapping say "this message fell in a gap" instead of shifting
        it onto the timeline anyway.
        """
        started_at = str(handle.started_at or "") or self.clock()
        run = manifest.open_run(started_at=started_at, start_index=self._next_index(manifest))
        self._save(manifest)
        ctx.log(f"session {manifest.session_id or manifest.room_id} run {run['run_id']} opened "
                f"at session second {run['session_start']:.3f}")

    def _next_index(self, manifest: RecordingManifest) -> int:
        return max([segment.index for segment in manifest.segments], default=-1) + 1

    def _sync(self, manifest: RecordingManifest, handle: Optional[RecordingHandle],
              ctx: JobContext) -> bool:
        """Give every segment file the recorder wrote a row, and close the ones it left."""
        if handle is None:
            return False
        found: Dict[int, Path] = {}
        for path in self.backend.segments(handle):
            index = segment_index(path)
            if index is not None:
                found[index] = path
        changed = False
        for index, path in sorted(found.items()):
            if manifest.get(index) is None:
                manifest.upsert_segment(path, index=index, status="recording")
                ctx.log(f"segment {index} opened")
                changed = True
        newest = max(found, default=-1)
        for segment in list(manifest.segments):
            if segment.status == "recording" and segment.index < newest:
                self._close(manifest, segment.index, ctx, note="closed by the segment muxer")
                changed = True
        if changed:
            self._save(manifest)
        return changed

    def _close(self, manifest: RecordingManifest, index: int, ctx: JobContext,
               note: str) -> Segment:
        changes: Dict[str, Any] = {}
        if self.duration_probe is not None:
            duration = self.duration_probe(manifest.resolve(manifest.get(index)))
            if duration is not None:
                changes["duration_seconds"] = round(float(duration), 3)
        segment = manifest.mark_status(index, "complete", notes=note, **changes)
        ctx.log(f"segment {index} complete "
                f"({segment.size_bytes or 0} bytes, {segment.duration_seconds or 0.0:.1f} s)")
        return segment

    def _close_open(self, manifest: RecordingManifest, ctx: JobContext, note: str) -> None:
        for segment in list(manifest.segments):
            if segment.status == "recording":
                self._close(manifest, segment.index, ctx, note=note)

    def _shutdown(self, manifest: RecordingManifest, handle: Optional[RecordingHandle],
                  ctx: JobContext, *, exit_code: Optional[int], died: bool,
                  reason: str) -> Dict[str, Any]:
        if handle is None:
            return self._summary(manifest, reason)
        if self.backend.poll(handle).running:
            status = self.backend.stop(handle, timeout=self.stop_timeout)
            exit_code = status.return_code
            ctx.log(f"recorder stopped, exit code {status.return_code}")
        self._sync(manifest, handle, ctx)
        if died:
            manifest.fail(reason)
        elif exit_code == 0:
            # A clean exit means FFmpeg finalized the file it was holding; the row can be
            # trusted even though it is shorter than the requested segment length.
            self._close_open(manifest, ctx, note="closed by a graceful stop")
            manifest.stop(reason)
        else:
            manifest.stop(reason)
        # The run closes with the recorder, whichever way it ended: an open entry would claim
        # a process is still writing media that stopped long ago.
        manifest.close_run(ended_at=self.clock(), reason=reason)
        self._save(manifest)
        return self._summary(manifest, reason)

    def _summary(self, manifest: RecordingManifest, reason: str) -> Dict[str, Any]:
        queue: List[Segment] = manifest.segments_to_analyze()
        return {
            "room_id": manifest.room_id,
            "live_id": manifest.live_id,
            "manifest": str(manifest.path),
            "session_id": manifest.session_id,
            "session_status": manifest.status,
            "alignment_status": manifest.alignment_status,
            "session_seconds": manifest.session_cursor(),
            "runs": len(manifest.runs or []),
            "reason": reason,
            "segment_seconds": manifest.segment_seconds,
            "segments": len(manifest.segments),
            "counts": manifest.counts(),
            "recorded_seconds": manifest.recorded_seconds(),
            "to_analyze": [segment.index for segment in queue],
        }

    def _describe(self, manifest: RecordingManifest) -> str:
        closed = manifest.closed_count()
        open_rows = manifest.counts()["recording"]
        return (f"{closed} segment(s) complete, {open_rows} being written, "
                f"{manifest.recorded_seconds():.0f} s recorded")

    def _report(self, summary: Dict[str, Any]) -> List[str]:
        return [f'session {summary["session_status"]}: {summary["reason"]}',
                f'{summary["segments"]} segment row(s), '
                f'{len(summary["to_analyze"])} ready for analysis']
