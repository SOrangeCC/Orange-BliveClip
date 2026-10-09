"""ASR audio extraction (M3B infrastructure step).

The missing piece between M3A's persisted :mod:`asr_ranges` and a *real* ASR
backend: for every range in ``asr_ranges.json``, cut the exact ``[start, end]``
span out of the source livestream recording and write a deterministic,
ASR-friendly WAV (PCM s16le / 16 kHz / mono) -- one file per range, named
``<range_id>.wav``.

This module is deliberately *model-agnostic* and *M3A-agnostic*:

* it never imports or references any ASR backend (the contract in
  :mod:`app.asr.backend` is untouched);
* it never re-derives or modifies ranges -- it reads the ranges M3A already
  persisted via :func:`app.asr.transcript.read_ranges` and only consumes them;
* it adds no runtime dependencies beyond the system ``ffmpeg`` executable.

Resume / interruption semantics mirror :mod:`app.asr.runner`: the per-range
status JSON is the single source of truth, rewritten atomically after every
range, so an interruption always leaves a consistent, resumable state.
"""

from __future__ import annotations

import logging
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..storage import fsutil
from ..storage.normalized_store import processed_dir
from .ranges import ASRRange
from . import transcript

logger = logging.getLogger(__name__)

#: Windows gives a console child of a console-less parent (the packaged GUI) a black window of
#: its own. This changes only how the process is spawned, never what it is asked to do.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

AUDIO_DIR = "audio"
AUDIO_STATUS_FILE = "audio_status.json"

DEFAULT_FORMAT = "wav"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1

#: Supported audio output formats. M3B ships only ``wav`` (PCM s16le); other
#: entries are reserved for future backends that prefer flac/opus.
SUPPORTED_FORMATS = ("wav",)


# --- paths ------------------------------------------------------------------
def audio_dir(root: Path, live_id: str) -> Path:
    """Directory holding the extracted per-range audio files."""
    return processed_dir(root, live_id) / AUDIO_DIR


def audio_path(root: Path, live_id: str, range_id: str, ext: str = DEFAULT_FORMAT) -> Path:
    """Deterministic per-range audio path: ``processed/<id>/audio/<range_id>.<ext>``."""
    return audio_dir(root, live_id) / f"{range_id}.{ext}"


def audio_status_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / AUDIO_STATUS_FILE


# --- per-range status (resume state) ----------------------------------------
def read_audio_status(root: Path, live_id: str) -> Dict[str, Dict[str, Any]]:
    """Return ``{range_id: {status, ...}}``; ``{}`` if no status file yet.

    Mirrors :func:`app.asr.transcript.read_status` (same wrapper schema).
    """
    p = audio_status_path(root, live_id)
    if not p.exists():
        return {}
    try:
        return fsutil.read_json_dict(p).get("ranges", {})
    except (ValueError, OSError):
        return {}


def write_audio_status(root: Path, live_id: str,
                       status: Dict[str, Dict[str, Any]]) -> Path:
    """Persist per-range extraction state atomically (called after every range)."""
    p = audio_status_path(root, live_id)
    fsutil.write_json(p, {"live_id": live_id, "ranges": status})
    return p


# --- validation -------------------------------------------------------------
def validate_range(r: ASRRange, stream_end: Optional[float]) -> Optional[str]:
    """Return ``None`` if ``r`` is a usable audio span, else an error string.

    Does NOT mutate or re-derive the range -- only inspects the frozen
    :class:`ASRRange` M3A already produced.
    """
    if r.start < 0:
        return f"{r.id}: start {r.start} < 0"
    if r.end <= r.start:
        return f"{r.id}: end {r.end} <= start {r.start}"
    if stream_end is not None and r.end > stream_end + 1e-6:
        return f"{r.id}: end {r.end} > stream_end {stream_end}"
    return None


# --- ffmpeg -----------------------------------------------------------------
def build_ffmpeg_args(video: str, start: float, end: float, out_path: str,
                      sample_rate: int = DEFAULT_SAMPLE_RATE,
                      channels: int = DEFAULT_CHANNELS,
                      fmt: str = DEFAULT_FORMAT) -> List[str]:
    """Build the ffmpeg argument vector for one range extraction.

    - ``-ss`` *before* ``-i``: fast input seek + decode forward to the exact
      frame (``accurate_seek`` is on by default for single-segment inputs) --
      both fast and boundary-accurate.
    - ``-t {duration}`` (not ``-to``): the end is duration-relative to the
      seeked start, independent of option placement, so the range boundary is
      preserved exactly.
    - ``-vn`` drops any video stream; ``pcm_s16le`` / ``-ar`` / ``-ac`` give
      the ASR-friendly WAV (PCM s16le, 16 kHz, mono by default).
    - ``-f {fmt}`` pins the output muxer *explicitly*. This matters because the
      file is written to a temporary ``.tmp.part`` path whose suffix ffmpeg
      cannot map to a container; the explicit muxer keeps output deterministic
      (always WAV) regardless of the temp filename.
    """
    duration = max(0.0, end - start)
    return [
        "ffmpeg", "-y", "-nostdin",
        "-ss", f"{start}",
        "-i", str(video),
        "-t", f"{duration}",
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(int(sample_rate)),
        "-ac", str(int(channels)),
        "-f", str(fmt),
        str(out_path),
    ]


def _is_valid_wav(path: Path, sample_rate: int, channels: int) -> bool:
    """Cheap, stdlib-only WAV header sanity check.

    Confirms a RIFF/WAVE container, PCM format (audio_format == 1), the
    requested sample rate / channel count, and a non-empty ``data`` chunk.
    Catches corrupt, truncated, or partially-written outputs without needing
    any audio library.
    """
    try:
        with path.open("rb") as f:
            riff = f.read(12)
            if len(riff) < 12 or riff[0:4] != b"RIFF" or riff[8:12] != b"WAVE":
                return False
            # Walk the chunks to find 'fmt ' and 'data'.
            fmt: Optional[Tuple[int, int, int, int]] = None  # audio_fmt, ch, rate, bits
            data_size = 0
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid = hdr[0:4]
                size = struct.unpack("<I", hdr[4:8])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    if len(body) >= 16:
                        audio_fmt, nch, rate, _brate, _balign, bits = struct.unpack(
                            "<HHIIHH", body[:16]
                        )
                        fmt = (audio_fmt, nch, rate, bits)
                    else:
                        return False
                elif cid == b"data":
                    data_size = size
                    # data is usually last; no need to read its body.
                    f.seek(size, 1)
                else:
                    f.seek(size, 1)
                # WORD-align (chunks are even-aligned; size is already correct
                # for even sizes; odd sizes have a padding byte).
                if size % 2:
                    f.seek(1, 1)
            if fmt is None:
                return False
            audio_fmt, nch, rate, bits = fmt
            if audio_fmt != 1:  # 1 = PCM
                return False
            if nch != int(channels):
                return False
            if rate != int(sample_rate):
                return False
            if bits != 16:  # pcm_s16le
                return False
            if data_size <= 0:
                return False
            return True
    except OSError:
        return False


def extract_one(video: str, r: ASRRange, out_path: Path,
                sample_rate: int = DEFAULT_SAMPLE_RATE,
                channels: int = DEFAULT_CHANNELS,
                fmt: str = DEFAULT_FORMAT,
                ffmpeg: str = "ffmpeg") -> None:
    """Extract one range to ``out_path`` via ffmpeg, atomically.

    ffmpeg writes to a ``.tmp.part`` sibling; on success it is
    :func:`os.replace`-d into place (mirrors :func:`fsutil.atomic_write_text`).
    On failure the temp file is removed and the exception propagates so the
    caller can record an ``error`` status.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp.part")
    args = build_ffmpeg_args(video, r.start, r.end, str(tmp), sample_rate, channels, fmt)
    # Replace the leading "ffmpeg" with the resolved executable path, if any.
    if ffmpeg and ffmpeg != "ffmpeg":
        args[0] = ffmpeg
    try:
        # capture stderr so failures are legible in the status file; ffmpeg
        # writes its progress/diagnostics to stderr.
        proc = subprocess.run(args, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"ffmpeg exit {proc.returncode}: {err[-500:]}")
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced no output")
        os.replace(tmp, out_path)
    except BaseException:
        # Best-effort cleanup of the temp file on any failure.
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


# --- orchestration ----------------------------------------------------------
@dataclass
class ExtractResult:
    live_id: str
    range_count: int
    extracted: int = 0       # ranges actually extracted this pass
    skipped_done: int = 0    # ranges with valid existing audio (resume)
    failed: int = 0          # ranges that errored this pass (retryable)
    errors: List[str] = field(default_factory=list)
    audio_dir: str = ""

    @property
    def ok(self) -> bool:
        return self.failed == 0


#: Signature of the per-range extractor (seam for tests). Default is
#: :func:`extract_one`. Returns nothing; raises on failure.
Extractor = Callable[[ASRRange, Path], None]


def _stream_end_from_ranges(ranges: List[ASRRange]) -> Optional[float]:
    """No reliable stream_end is stored in ``asr_ranges.json``; return None.

    (The candidates.json ``stream_duration`` is the authoritative bound; here
    we only have the ranges artifact, so upper-bound clamping is not applied.)
    """
    return None


def run_extract_audio(
    root: Path,
    live_id: str,
    video: str,
    force: bool = False,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    fmt: str = DEFAULT_FORMAT,
    extractor: Optional[Extractor] = None,
) -> ExtractResult:
    """Extract (or resume) per-range ASR audio for one live.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose ``asr_ranges.json`` to read.
        video: path to the source recording (a video or audio file ffmpeg can
            decode). The caller is expected to have validated its existence.
        force: if True, reprocess every range from scratch (clears saved
            status and removes existing audio files). Default False = resume.
        sample_rate / channels / fmt: output audio parameters. ``fmt`` must be
            ``wav`` (the only supported format in M3B).
        extractor: per-range extraction callable ``(range, out_path)`` used as
            the seam for tests; defaults to the real ffmpeg-based
            :func:`extract_one`.

    Resume / interruption semantics (force=False):
      * a range whose status is ``done`` *and* whose output file exists *and*
        passes the WAV sanity check (correct sample rate / channels / PCM) is
        skipped -- its audio is not re-extracted;
      * a range whose file is missing or invalid (corrupt/partial/truncated)
        is re-extracted even if its status says ``done`` (self-healing);
      * a range that failed last time (status ``error``) is retried;
      * after every range the status file is rewritten atomically, so an
        interruption always leaves a consistent, resumable state.
    """
    root = Path(root)
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported audio format {fmt!r}; expected one of {SUPPORTED_FORMATS}")

    ranges = transcript.read_ranges(root, live_id)
    result = ExtractResult(
        live_id=live_id,
        range_count=len(ranges),
        audio_dir=str(audio_dir(root, live_id)),
    )
    if not ranges:
        # Nothing to do; still (re)write an empty status for consistency.
        if force:
            _remove_audio_files(root, live_id)
        write_audio_status(root, live_id, {})
        return result

    stream_end = _stream_end_from_ranges(ranges)

    # Bound the extractor's parameters so the seam only needs (range, out_path).
    if extractor is None:
        def _real(r: ASRRange, out_path: Path) -> None:
            extract_one(video, r, out_path, sample_rate=sample_rate,
                        channels=channels, fmt=fmt)
        extract_fn: Extractor = _real
    else:
        extract_fn = extractor

    if force:
        _remove_audio_files(root, live_id)
        status: Dict[str, Dict[str, Any]] = {}
    else:
        status = read_audio_status(root, live_id)

    for r in ranges:
        out = audio_path(root, live_id, r.id, fmt)

        # Validate the range itself before any ffmpeg call.
        verr = validate_range(r, stream_end)
        if verr is not None:
            status[r.id] = {"status": "error", "error": verr}
            write_audio_status(root, live_id, status)
            result.failed += 1
            result.errors.append(verr)
            continue

        # Resume: skip only if status says done AND the file is genuinely valid.
        if not force and status.get(r.id, {}).get("status") == "done":
            if out.exists() and _is_valid_wav(out, sample_rate, channels):
                result.skipped_done += 1
                continue
            # else: status lies (missing/invalid file) -> fall through & re-extract.

        try:
            extract_fn(r, out)
            result.extracted += 1
        except Exception as e:  # per-range failure -> record, keep going
            status[r.id] = {"status": "error", "error": repr(e)}
            write_audio_status(root, live_id, status)
            result.failed += 1
            result.errors.append(f"{r.id}: {e!r}")
            # Remove any partial output so a later resume doesn't trust it.
            try:
                if out.exists():
                    out.unlink()
            except OSError:
                pass
            continue

        status[r.id] = {
            "status": "done",
            "file": out.name,
            "start": round(r.start, 3),
            "end": round(r.end, 3),
            "duration": round(r.end - r.start, 3),
            "sample_rate": int(sample_rate),
            "channels": int(channels),
            "format": fmt,
        }
        write_audio_status(root, live_id, status)

    return result


def _remove_audio_files(root: Path, live_id: str) -> None:
    """Remove the per-live audio directory (used by ``--force``)."""
    d = audio_dir(root, live_id)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)


def ffmpeg_available(ffmpeg: str = "ffmpeg") -> bool:
    """True if a usable ffmpeg executable is on PATH."""
    return shutil.which(ffmpeg) is not None
