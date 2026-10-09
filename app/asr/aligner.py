"""Forced-alignment stage: refine ASR transcription into precise timestamps.

This is a *separate concern* from :mod:`app.asr.backend` (``ASRBackend`` turns
audio into a coarse transcription; a :class:`ForcedAligner` turns *already
confirmed* transcription text + audio into precise per-word / per-character
timestamps). It therefore gets its own abstraction, its own orchestrator, and
its own persistence artifacts -- **no frozen M1/M2/M3A file is modified**.

Design notes
------------
* **Mirrors the frozen ASRBackend contract.** A :class:`ForcedAligner`
  implements ``align(request) -> native raw dict`` + ``normalize(raw) ->
  List[Segment]`` (range-relative seconds), the same two-method split as
  :class:`~app.asr.backend.ASRBackend`. ``normalize`` is a cheap, deterministic
  ms->seconds conversion that re-runs nothing, so a saved raw output
  re-normalizes for free on resume -- exactly like M3A.

* **Range-relative timestamps; absolute conversion is explicit.** ``normalize``
  emits segments relative to the range's own audio start (seconds). The
  :func:`run_alignment` orchestrator adds ``range.start`` to land them on the
  absolute live timeline, the same way the frozen ``run_asr`` does for ASR.
  The aligner itself never sees absolute time.

* **Separate persistence artifacts.** Alignment output is written to its own
  files (``aligned_raw/<id>.json``, ``alignments.jsonl``, ``aligned_status.json``)
  alongside -- but never overwriting -- the frozen ASR artifacts
  (``asr_raw/``, ``transcripts.jsonl``, ``asr_status.json``). The frozen ASR
  transcript is left intact; downstream consumers read ``alignments.jsonl`` when
  precise word/character timing is available.

* **Read-only reuse of frozen helpers.** The orchestrator sources the
  *confirmed* ASR transcription + detected language per range by reading the
  frozen ``asr_raw/<id>.json`` artifacts (via :mod:`app.asr.transcript`,
  read-only). It does not modify them. A pluggable ``text_provider`` hook lets
  callers (and tests) supply text without touching the ASR artifacts.

* **Lazy, optional heavy dependencies.** The real Qwen3 aligner imports
  ``torch`` / ``transformers`` / ``numpy`` *inside methods only*, so importing
  this module is safe in the plain project environment (no ML stack) and the
  baseline test suite stays green.

* **Stdlib-only base layer.** The ABC, the fake, the orchestrator, and the
  persistence helpers use only the standard library plus the frozen
  :mod:`app.storage.fsutil` / :mod:`app.asr.transcript` / :mod:`app.asr.wav`
  adapters.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..storage import fsutil
from ..storage.normalized_store import processed_dir
from . import transcript
from .backend import Segment
from .ranges import ASRRange

logger = logging.getLogger(__name__)

#: Maximum supported alignment window, in seconds. The Qwen3-ForcedAligner
#: checkpoint supports up to 5 minutes of speech; inputs exceeding this MUST
#: fail clearly (never be silently truncated). Enforced by concrete backends.
MAX_ALIGNMENT_SECONDS: float = 300.0

# --- persistence artifacts (separate from the frozen ASR artifacts) ---------
ALIGNED_RAW_DIR = "aligned_raw"
ALIGNMENTS_FILE = "alignments.jsonl"
ALIGNED_STATUS_FILE = "aligned_status.json"


def aligned_raw_dir(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / ALIGNED_RAW_DIR


def aligned_raw_path(root: Path, live_id: str, range_id: str) -> Path:
    return aligned_raw_dir(root, live_id) / f"{range_id}.json"


def alignments_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / ALIGNMENTS_FILE


def aligned_status_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / ALIGNED_STATUS_FILE


def write_aligned_raw(root: Path, live_id: str, range_id: str, raw: dict) -> Path:
    """Persist a range's native aligner output verbatim (atomic)."""
    p = aligned_raw_path(root, live_id, range_id)
    fsutil.write_json(p, raw)
    return p


def read_aligned_raw(root: Path, live_id: str, range_id: str) -> dict:
    return fsutil.read_json_dict(aligned_raw_path(root, live_id, range_id))


class _AlignJsonlHandle:
    """Tiny append + fsync wrapper for the alignments JSONL (mirrors M3A)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a", encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._f.close()
        return False

    def append(self, obj: Dict[str, Any]) -> None:
        import json

        self._f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        import os

        self._f.flush()
        os.fsync(self._f.fileno())


def append_alignment(root: Path, live_id: str, segment: Dict[str, Any]) -> None:
    """Append one normalized alignment segment to ``alignments.jsonl`` (durable)."""
    p = alignments_path(root, live_id)
    with _AlignJsonlHandle(p) as f:
        f.append(segment)
        f.flush()


def alignment_range_ids(root: Path, live_id: str) -> set:
    """Range ids already present in ``alignments.jsonl`` (resume safety check)."""
    import json

    p = alignments_path(root, live_id)
    ids: set = set()
    if not p.exists():
        return ids
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = rec.get("range_id")
            if rid:
                ids.add(rid)
    return ids


def read_alignments(root: Path, live_id: str) -> List[Dict[str, Any]]:
    import json

    p = alignments_path(root, live_id)
    out: List[Dict[str, Any]] = []
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def read_aligned_status(root: Path, live_id: str) -> Dict[str, Dict[str, Any]]:
    p = aligned_status_path(root, live_id)
    if not p.exists():
        return {}
    try:
        return fsutil.read_json_dict(p).get("ranges", {})
    except (ValueError, OSError):
        return {}


def write_aligned_status(
    root: Path, live_id: str, status: Dict[str, Dict[str, Any]]
) -> Path:
    """Persist per-range alignment state atomically (called after every range)."""
    p = aligned_status_path(root, live_id)
    fsutil.write_json(p, {"live_id": live_id, "ranges": status})
    return p


# --- the aligner abstraction ------------------------------------------------
@dataclass(frozen=True)
class AlignRequest:
    """Everything a :class:`ForcedAligner` needs to align one ASR range.

    Attributes:
        range_id: the ASR range being aligned (names the extracted WAV).
        audio_path: path to the range's extracted WAV (``<range_id>.wav``).
        range_start: the range's start on the absolute live timeline, in
            seconds. The aligner itself returns *range-relative* timestamps;
            this value is carried along so the orchestrator can convert to
            absolute time explicitly (it is not consumed by ``align``).
        range_end: the range's end on the absolute live timeline (seconds).
        text: the *confirmed* ASR transcription for this range. May be empty
            (aligners must handle empty text safely and return no segments
            rather than calling the model).
        language: optional language hint (a full name or ISO code). ``None``
            means "unknown" -- aligners must handle this safely (default
            tokenization / no language-specific tokenizer).
        granularity: optional hint for word vs character alignment
            (``"word"`` / ``"char"`` / ``None``). Honored only when the
            underlying API exposes both; otherwise the backend's default
            applies.
    """

    range_id: str
    audio_path: Path
    range_start: float
    range_end: float
    text: str
    language: Optional[str] = None
    granularity: Optional[str] = None


class ForcedAligner(ABC):
    """Model-agnostic forced-aligner contract (mirrors :class:`ASRBackend`).

    Concrete backends implement two methods:

    * ``align(request) -> dict`` -- run the alignment model over the range's
      extracted WAV + confirmed text + language and return a JSON-serializable
      *native* raw dict (backend-specific shape, carrying range-relative
      ``begin_ms`` / ``end_ms`` / ``text`` segments).
    * ``normalize(raw) -> List[Segment]`` -- a cheap, deterministic conversion
      of the native raw dict to range-relative ``{start, end, text}`` segments
      (seconds). Re-runs nothing; a saved raw re-normalizes for free on resume.
    """

    name: str = "forced-aligner"

    @abstractmethod
    def align(self, request: AlignRequest) -> dict:
        """Align one range -> native raw dict (range-relative timestamps)."""
        raise NotImplementedError

    @abstractmethod
    def normalize(self, raw: dict) -> List[Segment]:
        """Convert the native raw dict to range-relative ``{start, end, text}``."""
        raise NotImplementedError


class FakeForcedAligner(ForcedAligner):
    """Deterministic, dependency-free aligner for tests (mirrors FakeASRBackend).

    Ignores the audio and the model entirely. Splits the confirmed text on
    whitespace and distributes the range's duration evenly across the tokens,
    so the output is a stable function of ``(text, duration)`` with no ML
    stack and no invented *model* timestamps -- the timing is a deterministic
    placeholder, clearly labeled via ``backend == "fake-aligner"``.
    """

    name = "fake-aligner"

    def align(self, request: AlignRequest) -> dict:
        text = (request.text or "").strip()
        duration_s = max(0.0, request.range_end - request.range_start)
        if not text or duration_s <= 0.0:
            segments: List[dict] = []
        else:
            tokens = text.split()
            if not tokens:
                tokens = [text]
            step_ms = int(round(duration_s * 1000.0 / len(tokens)))
            segments = []
            for i, tok in enumerate(tokens):
                begin = i * step_ms
                end = (i + 1) * step_ms if i < len(tokens) - 1 else int(round(duration_s * 1000.0))
                segments.append({"begin_ms": begin, "end_ms": end, "text": tok})
        return {
            "backend": self.name,
            "range_id": request.range_id,
            "language": request.language,
            "text": text,
            "granularity": request.granularity,
            "duration_s": round(duration_s, 3),
            "segments": segments,
        }

    def normalize(self, raw: dict) -> List[Segment]:
        segs: List[Segment] = []
        for seg in raw.get("segments", []):
            segs.append(
                {
                    "start": seg.get("begin_ms", 0) / 1000.0,
                    "end": seg.get("end_ms", 0) / 1000.0,
                    "text": seg.get("text", ""),
                }
            )
        return segs


# --- the orchestrator (resume semantics parallel to the frozen runner) ------
@dataclass
class AlignmentRunResult:
    live_id: str
    range_count: int
    aligned: int = 0          # ranges where the aligner actually ran this pass
    skipped_done: int = 0     # ranges already done before this pass (resume)
    reused_raw: int = 0       # ranges whose saved raw output was re-normalized
    skipped_no_text: int = 0  # ranges with no confirmed ASR text to align
    failed: int = 0           # ranges that errored this pass (retryable next run)
    alignment_segments: int = 0  # total segments in alignments.jsonl after this pass
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0


#: A callable that returns the confirmed ``(text, language)`` for a range, or
#: ``None`` if the range has no text to align. Defaults to reading the frozen
#: ``asr_raw/<id>.json`` artifact produced by the ASR stage.
TextProvider = Callable[[Path, str, str], Optional[Dict[str, Any]]]


def _default_text_provider(
    root: Path, live_id: str, range_id: str
) -> Optional[Dict[str, Any]]:
    """Read the confirmed ASR transcription + language from the frozen asr_raw.

    Returns ``None`` (range is skipped, not failed) when the ASR raw artifact is
    absent or carries no transcription text -- alignment cannot run without
    confirmed text.
    """
    p = transcript.raw_path(root, live_id, range_id)
    if not p.exists():
        return None
    try:
        raw = transcript.read_raw(root, live_id, range_id)
    except (ValueError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("transcription") or raw.get("text") or "").strip()
    if not text:
        return None
    return {"text": text, "language": raw.get("language")}


def _truncate_alignments(root: Path, live_id: str) -> None:
    """Start a fresh (empty) alignments file atomically (used by force)."""
    fsutil.atomic_write_text(alignments_path(root, live_id), "")


def run_alignment(
    root: Path,
    live_id: str,
    aligner: ForcedAligner,
    *,
    ranges: Optional[List[ASRRange]] = None,
    audio_dir: Optional[Path] = None,
    text_provider: Optional[TextProvider] = None,
    force: bool = False,
) -> AlignmentRunResult:
    """Run (or resume) forced alignment for one live.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose ranges to align.
        aligner: the :class:`ForcedAligner` to use.
        ranges: override the range index (a list of :class:`ASRRange`); when
            omitted the ranges are read lazily from the frozen
            ``asr_ranges.json`` (read-only reuse).
        audio_dir: override the WAV directory (defaults to the frozen
            :func:`app.asr.audio.audio_dir`); mainly for tests.
        text_provider: callable ``(root, live_id, range_id) -> {"text", ...} |
            None`` supplying the confirmed ASR text per range. Defaults to
            reading the frozen ``asr_raw/<id>.json`` artifacts (read-only).
        force: if True, reprocess every range from scratch (clears saved
            alignment state). Default False = resume.

    Resume / interruption semantics (force=False) -- parallel to the frozen
    ``run_asr``:
      * a range whose alignment status is ``done`` is skipped;
      * a range with a saved valid raw output but not yet ``done`` is
        re-normalized from the raw output -- the aligner is NOT re-run;
      * a range that failed last time (status ``error``) is retried;
      * a range with no confirmed ASR text is skipped (not failed);
      * after every range the status file is rewritten atomically, so an
        interruption always leaves a consistent, resumable state.

    The frozen ASR artifacts (``asr_raw/``, ``transcripts.jsonl``,
    ``asr_status.json``) are never modified.
    """
    from . import audio

    root = Path(root)
    if ranges is None:
        ranges = transcript.read_ranges(root, live_id)
    if audio_dir is None:
        audio_dir = audio.audio_dir(root, live_id)
    else:
        audio_dir = Path(audio_dir)
    if text_provider is None:
        text_provider = _default_text_provider

    if force:
        _truncate_alignments(root, live_id)
        status: Dict[str, Dict[str, Any]] = {}
        in_alignments = set()
    else:
        status = read_aligned_status(root, live_id)
        in_alignments = alignment_range_ids(root, live_id)

    result = AlignmentRunResult(live_id=live_id, range_count=len(ranges))

    for r in ranges:
        # Source the confirmed ASR text + language for this range (read-only).
        text_info = text_provider(root, live_id, r.id)
        if text_info is None or not str(text_info.get("text", "")).strip():
            # No confirmed text -> nothing to align. Not a failure.
            result.skipped_no_text += 1
            continue

        if not force and status.get(r.id, {}).get("status") == "done":
            result.skipped_done += 1
            continue

        request = AlignRequest(
            range_id=r.id,
            audio_path=audio_dir / f"{r.id}.wav",
            range_start=r.start,
            range_end=r.end,
            text=str(text_info.get("text", "")).strip(),
            language=text_info.get("language"),
        )

        # A valid raw output can be re-normalized without re-running the aligner.
        raw: Optional[dict] = None
        if not force and aligned_raw_path(root, live_id, r.id).exists():
            try:
                maybe = read_aligned_raw(root, live_id, r.id)
                if isinstance(maybe, dict):
                    raw = maybe
                    result.reused_raw += 1
            except (ValueError, OSError):
                raw = None  # corrupt raw -> fall through and re-run

        if raw is None:
            try:
                raw = aligner.align(request)
                write_aligned_raw(root, live_id, r.id, raw)
                result.aligned += 1
            except Exception as e:  # per-range failure -> record, keep going
                status[r.id] = {"status": "error", "error": repr(e)}
                write_aligned_status(root, live_id, status)
                result.failed += 1
                result.errors.append(f"{r.id}: {e!r}")
                continue

        # Normalize (cheap, deterministic) and append if this range is new.
        if r.id not in in_alignments:
            for i, seg in enumerate(aligner.normalize(raw)):
                seg_abs = {
                    "range_id": r.id,
                    "index": i,
                    "start": round(r.start + float(seg.get("start", 0.0)), 3),
                    "end": round(r.start + float(seg.get("end", 0.0)), 3),
                    "text": seg.get("text", ""),
                }
                append_alignment(root, live_id, seg_abs)
                in_alignments.add(r.id)

        status[r.id] = {
            "status": "done",
            "backend": aligner.name,
            "raw": aligned_raw_path(root, live_id, r.id).name,
        }
        write_aligned_status(root, live_id, status)

    result.alignment_segments = len(read_alignments(root, live_id))
    return result
