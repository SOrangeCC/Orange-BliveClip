"""AnalysisJob: the queue that turns finished segments into pipeline runs.

The recording side writes segments and says which ones are closed; the analysis side has
to walk that queue, run each segment exactly once, and remember the verdict. That is all
this module does -- no M1-M6 logic lives here. The default analyzer calls
:func:`app.pipeline.runner.run_pipeline`, so a segment goes through the same frozen stage
registry, artifact reuse and ``pipeline.json`` recording that the CLI drives.

Guarantees the job owns:

* Only ``complete`` + ``unanalyzed`` rows are ever picked up (``segments_to_analyze``), so
  a file the recorder still holds is never read and a finished segment is never re-run.
* The manifest is saved *before* the pipeline starts and again immediately after it
  answers, so a crash mid-run leaves a readable document instead of silent re-queues.
* One segment failing does not stop the rest of the queue.
* Every save merges the recorder's current lifecycle out of the file first
  (:meth:`RecordingManifest.adopt_recording_state`), so a pass that ran while the recorder
  closed or added a segment cannot publish the stale copy it read at startup.

What is deliberately not here: ``cut-clips`` and the ASR stages. A segment is written with
``-reset_timestamps 1``, so its clock restarts at 0 while pipeline candidates are
stream-relative, and nothing on disk establishes the offset between the two -- guessing it
would mis-cut every clip. So v1 runs the danmaku-side stages only, and the danmaku for a
segment key has to exist before that range can produce anything (see
:data:`DEFAULT_FROM_STAGE`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..gui.core.jobs import Job, JobCancelled, JobContext
from ..pipeline.runner import run_pipeline
from .manifest import RecordingManifest, Segment, load_manifest

#: A segment is analyzed under its own key, never under the live's: a live-wide candidate
#: list is not evidence about one 20-minute piece, and sharing a key would let the second
#: segment "succeed" by reading the first one's artifacts.
SEGMENT_KEY_SUFFIX = "seg"

#: The stage range a recorded segment can be put through without inventing a time offset.
#: ``fetch`` is excluded on purpose: an analysis run must never reach for the network.
DEFAULT_FROM_STAGE = "analyze-danmaku"
DEFAULT_TO_STAGE = "analyze-highlights"

#: analyzer(live_id, video) -> {"ok", "status", "exit_code", "detail", "artifacts"}
Analyzer = Callable[[str, Path], Dict[str, Any]]

#: What an analysis pass may do with one closed segment, as answered by a
#: :data:`Gate`: its danmaku evidence has landed (``work``), has not landed yet but may still
#: (``wait``), or never will (``settled``).
EVIDENCE_WORK = "work"
EVIDENCE_WAIT = "wait"
EVIDENCE_SETTLED = "settled"

EVIDENCE_ANSWERS = (EVIDENCE_WORK, EVIDENCE_WAIT, EVIDENCE_SETTLED)

#: gate(manifest, segment) -> one of :data:`EVIDENCE_ANSWERS`. Absent means every closed,
#: unanalyzed segment is ready, which is how the queue behaved before live danmaku collection
#: existed and still is how a caller without a collector runs.
Gate = Callable[[RecordingManifest, Segment], str]

#: The note a settled-without-evidence row carries. It says what is missing and why, because a
#: bare "unanalyzed" would read as "nobody got round to it yet".
NO_EVIDENCE_NOTE = ("closed without danmaku evidence: the session's collector ended before this "
                    "segment was sliced, so no verdict is coming")


def segment_key(manifest: RecordingManifest, index: int) -> str:
    """The pipeline ``live_id`` this segment is analyzed under."""
    base = manifest.live_id or manifest.room_id
    return f"{base}-{SEGMENT_KEY_SUFFIX}{index:06d}"


def partition(manifest: RecordingManifest, gate: Optional[Gate], *,
              rows: Optional[List[Segment]] = None) -> Dict[str, List[Segment]]:
    """Sort closed rows into ``work`` / ``wait`` / ``settled``, by the one rule.

    Shared because the job and the queue must not disagree: a job that analyzed a row the queue
    was holding, or a queue that drained while a job still had work, would both come from
    evaluating the evidence in two places. Without a gate every row is work, which is the
    pre-collection behaviour and still what a caller without a collector gets.
    """
    pending = manifest.segments_to_analyze() if rows is None else list(rows)
    out: Dict[str, List[Segment]] = {EVIDENCE_WORK: [], EVIDENCE_WAIT: [],
                                     EVIDENCE_SETTLED: []}
    if gate is None:
        out[EVIDENCE_WORK] = pending
        return out
    for row in pending:
        answer = gate(manifest, row)
        if answer not in EVIDENCE_ANSWERS:
            raise ValueError(f"the evidence gate answered {answer!r} for segment {row.index}, "
                             f"which is not one of {EVIDENCE_ANSWERS}")
        out[answer].append(row)
    return out


def needs_close_out_note(row: Segment) -> bool:
    """Has a settled row's note actually been written?

    The queue starts a pass for such a row even though there is nothing to analyze: the note is
    the artifact that tells a person (and the next pass) that no verdict is coming, and a row the
    gate settled but nobody annotated would leave the queue with a reason to run forever.
    """
    return NO_EVIDENCE_NOTE not in (row.analysis_notes or "")


def _verdict(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Condense a ``run_pipeline`` summary into the verdict the manifest stores."""
    exit_code = summary.get("exit_code")
    status = str(summary.get("status") or "unknown")
    stuck: List[str] = []
    for row in summary.get("stages") or []:
        state = str(row.get("status") or "")
        if state in ("failed", "blocked"):
            name = row.get("name") or row.get("stage") or "stage"
            reason = str(row.get("reason") or "").strip()
            stuck.append(f"{name} {state}" + (f": {reason}" if reason else ""))
    artifacts = dict(summary.get("artifacts") or {})
    return {
        "ok": exit_code == 0,
        "status": status,
        "exit_code": exit_code,
        "detail": "; ".join(stuck) or status,
        "artifacts": artifacts,
    }


class PipelineAnalyzer:
    """The default analyzer: one frozen M6 pipeline run per segment, nothing else.

    Injectable as :data:`Analyzer` -- it is a callable, so a caller (or a test) can swap
    in any other way of turning ``live_id`` + ``video`` into a verdict.
    """

    def __init__(self, root: Path, *,
                 from_stage: Optional[str] = DEFAULT_FROM_STAGE,
                 to_stage: Optional[str] = DEFAULT_TO_STAGE,
                 asr_backend: str = "none",
                 window_size: float = 5.0,
                 min_burst_score: float = 0.5,
                 pipeline: Callable[..., Dict[str, Any]] = run_pipeline) -> None:
        self.root = Path(root)
        self.from_stage = from_stage
        self.to_stage = to_stage
        self.asr_backend = asr_backend
        self.window_size = float(window_size)
        self.min_burst_score = float(min_burst_score)
        self.pipeline = pipeline

    def __call__(self, live_id: str, video: Path) -> Dict[str, Any]:
        summary = self.pipeline(
            self.root,
            str(live_id),
            video=Path(video),
            from_stage=self.from_stage,
            to_stage=self.to_stage,
            asr_backend=self.asr_backend,
            window_size=self.window_size,
            min_burst_score=self.min_burst_score,
        )
        return _verdict(summary)


class AnalysisJob(Job):
    """Drain ``segments_to_analyze()`` for one recording session."""

    def __init__(self, manifest_path: Path, *, root: Path,
                 analyzer: Optional[Analyzer] = None,
                 limit: Optional[int] = None,
                 gate: Optional[Gate] = None,
                 name: Optional[str] = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = Path(root)
        self._analyzer = analyzer
        #: Whether a segment's *evidence* is ready, asked per row before any pipeline runs.
        self.gate = gate
        self.limit = None if limit is None else int(limit)
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit must be positive, got {self.limit}")
        self.name = name or f"analysis-{self.manifest_path.parent.name}"

    # --- job --------------------------------------------------------------------

    def _save(self, manifest: RecordingManifest) -> None:
        """Write verdicts without erasing what the recorder did to the same file.

        The mirror image of :meth:`~app.recording.job.RecordingJob._save`. This side owns
        ``analysis_status``/``analysis_notes`` and nothing else, so the recorder's lifecycle
        fields, its session fields and any segment row it appended since this pass read the
        manifest are all adopted before the document is written again -- under the manifest
        lock, so a verdict cannot be merged from a read that went stale while the write waited
        and then overwritten by the recorder.
        """
        manifest.save_adopting_recording()

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        manifest = load_manifest(self.manifest_path)
        stale = self._requeue_interrupted(manifest, ctx)
        held = partition(manifest, self.gate)
        queue = held[EVIDENCE_WORK]
        waiting = [s.index for s in held[EVIDENCE_WAIT]]
        settled = self._close_out(manifest, held[EVIDENCE_SETTLED], ctx)
        if self.limit is not None:
            queue = queue[:self.limit]
        analyzer = self._analyzer or PipelineAnalyzer(self.root)
        ctx.log(f"{len(queue)} segment(s) ready for analysis, "
                f"{len(manifest.segments)} row(s) in the manifest"
                + (f", {len(waiting)} waiting on danmaku evidence" if waiting else "")
                + (f", {len(settled)} closed without evidence" if settled else ""))
        runs: List[Dict[str, Any]] = []
        in_flight: Optional[int] = None
        try:
            for position, segment in enumerate(queue):
                ctx.check_cancelled()
                in_flight = segment.index
                outcome = self._one(manifest, segment, analyzer, ctx,
                                     position=position, total=len(queue))
                in_flight = None
                runs.append(outcome)
                ctx.log(f"segment {outcome['index']}: {outcome['analysis_status']}"
                        f" -- {outcome['detail']}")
        finally:
            # A row the job was holding when it stopped has no verdict, so it must not
            # look finished: "failed" is reserved for an analyzer that actually answered.
            if in_flight is not None:
                manifest.mark_analysis(in_flight, "unanalyzed",
                                       analysis_notes="interrupted before the pipeline answered")
                self._save(manifest)
        return self._summary(manifest, runs, stale, waiting=waiting, settled=settled)

    def _close_out(self, manifest: RecordingManifest, rows: List[Segment],
                   ctx: JobContext) -> List[int]:
        """Say plainly which rows will never get a verdict, and leave them unanalyzed.

        The status stays ``unanalyzed`` because that is the truth -- no analyzer answered -- and
        the note is what stops the queue from asking again. Turning it into ``failed`` would
        claim an analyzer ran, and ``analyzed`` would claim it found something. A row that already
        carries the note is reported but not rewritten, so a pass that keeps seeing it cannot
        touch the manifest every poll.
        """
        if not rows:
            return []
        fresh = [s for s in rows if needs_close_out_note(s)]
        if fresh:
            for segment in fresh:
                manifest.mark_analysis(segment.index, "unanalyzed",
                                       analysis_notes=NO_EVIDENCE_NOTE)
            self._save(manifest)
        indices = [s.index for s in rows]
        if fresh:
            ctx.log(f"segment(s) {[s.index for s in fresh]} closed with no danmaku evidence; "
                    f"no verdict is coming")
        return indices

    def _one(self, manifest: RecordingManifest, segment: Segment, analyzer: Analyzer,
             ctx: JobContext, *, position: int, total: int) -> Dict[str, Any]:
        key = segment_key(manifest, segment.index)
        video = manifest.resolve(segment)
        ctx.progress(position / total, f"segment {segment.index} -> {key}")
        if not video.exists():
            manifest.mark_analysis(segment.index, "failed",
                                   analysis_notes=f"no such file: {video}")
            self._save(manifest)
            return {"index": segment.index, "key": key,
                    "analysis_status": "failed", "detail": f"segment file is missing: {video}"}

        manifest.mark_analysis(segment.index, "analyzing",
                               analysis_notes=f"running as {key}")
        self._save(manifest)
        try:
            verdict = analyzer(key, video)
        except JobCancelled:
            # A cooperative analyzer that was asked to stop has not given a verdict, and a
            # row must never be closed on a non-answer. The caller's ``finally`` puts it back.
            raise
        except Exception as e:            # one bad segment must not lose the others
            verdict = {"ok": False, "detail": f"analyzer raised {type(e).__name__}: {e}"}
        ok = bool(verdict.get("ok"))
        detail = str(verdict.get("detail") or ("done" if ok else "failed"))
        analysis_note = f"{key}: {detail}"
        if ok:
            highlights = (verdict.get("artifacts") or {}).get("highlights")
            if highlights:
                analysis_note = f"{analysis_note} -> {highlights}"
        manifest.mark_analysis(segment.index, "analyzed" if ok else "failed",
                               analysis_notes=analysis_note)
        self._save(manifest)
        ctx.progress((position + 1) / total, f"segment {segment.index} {analysis_note}")
        return {"index": segment.index, "key": key, "ok": ok,
                "analysis_status": "analyzed" if ok else "failed",
                "status": verdict.get("status"), "exit_code": verdict.get("exit_code"),
                "detail": detail}

    def _requeue_interrupted(self, manifest: RecordingManifest,
                             ctx: JobContext) -> int:
        """Drop ``analyzing`` rows a dead run left behind so this pass can pick them up.

        Only safe because one job owns a session at a time; the pipeline itself skips
        artifacts it already produced, so a re-queue costs a plan check, not duplicated
        work.
        """
        stale = [s for s in manifest.segments if s.analysis_status == "analyzing"]
        for segment in stale:
            manifest.mark_analysis(segment.index, "unanalyzed",
                                   analysis_notes="left analyzing by an interrupted run")
        if stale:
            self._save(manifest)
            ctx.log(f"{len(stale)} segment(s) left 'analyzing' by an earlier run were "
                    f"put back in the queue")
        return len(stale)

    def _summary(self, manifest: RecordingManifest, runs: List[Dict[str, Any]],
                 stale: int, *, waiting: Optional[List[int]] = None,
                 settled: Optional[List[int]] = None) -> Dict[str, Any]:
        closed_out = set(settled or [])
        remaining = [s.index for s in manifest.segments_to_analyze() if s.index not in closed_out]
        return {
            "manifest": str(manifest.path),
            "room_id": manifest.room_id,
            "live_id": manifest.live_id,
            "processed": len(runs),
            "analyzed": sum(1 for r in runs if r["analysis_status"] == "analyzed"),
            "failed": sum(1 for r in runs if r["analysis_status"] == "failed"),
            "requeued": stale,
            "remaining": remaining,
            "waiting": list(waiting or []),
            "settled": list(settled or []),
            "runs": runs,
        }
