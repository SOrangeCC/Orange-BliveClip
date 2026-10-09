"""Run the candidate-driven ASR pipeline (M3A).

Wires: read M2 candidates -> build ASR ranges (persisted) -> for each range,
transcribe (or reuse a saved raw output) -> normalize -> append to the
normalized transcript -> record per-range status.

This module is the only place that knows about resume semantics; the individual
steps live in :mod:`app.asr.ranges`, :mod:`app.asr.backend`, and
:mod:`app.asr.transcript`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analysis.runner import candidates_path
from ..storage import fsutil
from . import transcript
from .backend import ASRBackend, AudioRef
from .ranges import (
    DEFAULT_CONTEXT_AFTER,
    DEFAULT_CONTEXT_BEFORE,
    DEFAULT_MERGE_GAP,
    build_ranges,
)

logger = logging.getLogger(__name__)


@dataclass
class ASRRunResult:
    live_id: str
    range_count: int
    transcribed: int = 0     # ranges where the model actually ran this pass
    skipped_done: int = 0    # ranges already done before this pass (resume)
    reused_raw: int = 0      # ranges whose saved raw output was re-normalized
    failed: int = 0          # ranges that errored this pass (retryable next run)
    transcript_segments: int = 0  # total segments in the transcript after this pass
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0


def _stream_end(payload: Dict[str, Any]) -> Optional[float]:
    sd = payload.get("stream_duration")
    return None if sd is None else float(sd)


def _load_candidates(root: Path, live_id: str) -> Dict[str, Any]:
    cpath = candidates_path(root, live_id)
    if not cpath.exists():
        raise FileNotFoundError(f"candidates.json not found: {cpath}")
    return fsutil.read_json_dict(cpath)


def run_asr(
    root: Path,
    live_id: str,
    backend: ASRBackend,
    context_before: float = DEFAULT_CONTEXT_BEFORE,
    context_after: float = DEFAULT_CONTEXT_AFTER,
    merge_gap: float = DEFAULT_MERGE_GAP,
    audio_source: Optional[str] = None,
    force: bool = False,
) -> ASRRunResult:
    """Run (or resume) the ASR pipeline for one live.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose M2 ``candidates.json`` to read.
        backend: the :class:`~app.asr.backend.ASRBackend` to use.
        context_before / context_after / merge_gap: range-building knobs
            (defaults 60 / 60 / 0.0 -- see :func:`app.asr.ranges.build_ranges`).
        audio_source: opaque string handed to the backend to locate audio.
            ``None`` is fine for M3A (no real audio); a real M3B backend
            resolves it to an actual file/stream.
        force: if True, reprocess every range from scratch (clears saved
            state and re-transcribes). Default False = resume.

    Resume / interruption semantics (force=False):
      * a range whose status is ``done`` is skipped (its audio is not
        re-processed);
      * a range with a saved valid raw output but not yet ``done`` (a crash
        happened between writing raw and marking done) is re-normalized from
        the raw output -- the model is NOT re-run;
      * a range that failed last time (status ``error``) is retried;
      * after every range the status file is rewritten atomically, so an
        interruption always leaves a consistent, resumable state.
    """
    root = Path(root)
    payload = _load_candidates(root, live_id)
    intervals = payload.get("candidates", [])
    s_end = _stream_end(payload)
    source = audio_source if audio_source is not None else f"processed/{live_id}"

    # 1) Build + persist the ASR ranges artifact (deterministic, model-free).
    ranges = build_ranges(intervals, s_end, context_before, context_after, merge_gap)
    transcript.write_ranges(
        root,
        live_id,
        ranges,
        meta={
            "parameters": {
                "context_before": context_before,
                "context_after": context_after,
                "merge_gap": merge_gap,
                "backend": backend.name,
                "audio_source": source,
            },
            "candidate_count": len(intervals),
            "stream_duration": s_end,
        },
    )

    if force:
        # Reprocess from scratch: drop saved state so nothing is reused.
        _truncate_transcript(root, live_id)
        status: Dict[str, Dict[str, Any]] = {}
        in_transcript = set()
    else:
        status = transcript.read_status(root, live_id)
        in_transcript = transcript.transcript_range_ids(root, live_id)

    result = ASRRunResult(live_id=live_id, range_count=len(ranges))

    for r in ranges:
        if not force and status.get(r.id, {}).get("status") == "done":
            result.skipped_done += 1
            continue

        # A valid raw output can be re-normalized without re-running the model.
        raw: Optional[dict] = None
        if not force and transcript.raw_path(root, live_id, r.id).exists():
            try:
                maybe = transcript.read_raw(root, live_id, r.id)
                if isinstance(maybe, dict):
                    raw = maybe
                    result.reused_raw += 1
            except (ValueError, OSError):
                raw = None  # corrupt raw -> fall through and re-run

        if raw is None:
            try:
                raw = backend.transcribe(
                    AudioRef(source=source, start=r.start, end=r.end)
                )
                transcript.write_raw(root, live_id, r.id, raw)
                result.transcribed += 1
            except Exception as e:  # per-range failure -> record, keep going
                status[r.id] = {"status": "error", "error": repr(e)}
                transcript.write_status(root, live_id, status)
                result.failed += 1
                result.errors.append(f"{r.id}: {e!r}")
                continue

        # Normalize (cheap, deterministic) and append if this range is new.
        if r.id not in in_transcript:
            for i, seg in enumerate(backend.normalize(raw)):
                seg_abs = {
                    "range_id": r.id,
                    "index": i,
                    "start": round(r.start + float(seg.get("start", 0.0)), 3),
                    "end": round(r.start + float(seg.get("end", 0.0)), 3),
                    "text": seg.get("text", ""),
                }
                transcript.append_transcript(root, live_id, seg_abs)
                in_transcript.add(r.id)

        status[r.id] = {
            "status": "done",
            "backend": backend.name,
            "raw": transcript.raw_path(root, live_id, r.id).name,
        }
        transcript.write_status(root, live_id, status)

    result.transcript_segments = len(transcript.read_transcripts(root, live_id))
    return result


def _truncate_transcript(root: Path, live_id: str) -> None:
    """Start a fresh (empty) transcript file atomically (used by force)."""
    fsutil.atomic_write_text(transcript.transcripts_path(root, live_id), "")
