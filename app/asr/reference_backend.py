"""WAV-consuming reference ASR backend (M3B).

The missing link between M3A's extracted per-range WAV files and the frozen,
model-agnostic :class:`~app.asr.backend.ASRBackend` contract. Where
:class:`~app.asr.backend.FakeASRBackend` ignores the audio and emits a
placeholder, this backend *actually decodes the WAV samples* and derives its
segments from them, so "WAV in -> timestamped segments out" is real and
testable with no model and no ML dependency.

Design notes
------------
* **Model-agnostic.** It satisfies the same two-method contract as every other
  backend (``transcribe`` -> native raw dict; ``normalize`` -> range-relative
  segments) and is therefore swappable with a real engine (Qwen3-ASR, FunASR,
  Whisper, ...) without touching the pipeline. The reference *content* is a
  deterministic **energy-based segmentation** (per-frame RMS -> active frames
  -> merged segments); the per-segment ``text`` is a fixed placeholder token
  (``"speech"``) because no real recognizer runs here. A real backend replaces
  only this module's internals.

* **The raw/normalize split is preserved.** ``transcribe`` returns a rich,
  JSON-serializable native dict (frame/energy stats + ``[begin_ms, end_ms,
  text]`` segments); ``normalize`` is a cheap, deterministic ms->seconds
  conversion that re-runs nothing -- so a saved raw output re-normalizes for
  free on resume, exactly like M3A.

* **Input location is resolved, not redesigned.** The frozen ``run_asr`` hands
  a backend an :class:`~app.asr.backend.AudioRef` carrying ``(start, end)`` but
  *no range id*, while M3A names its WAVs ``<range_id>.wav``. This backend maps
  ``(round(start,3), round(end,3)) -> range_id`` from the persisted
  ``asr_ranges.json`` (written by ``run_asr`` *before* any ``transcribe``
  call). No interface is changed; this is pure input-location logic.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple

from . import audio, transcript, wav
from .backend import ASRBackend, AudioRef, Segment
from .ranges import (
    ASRRange,
    DEFAULT_CONTEXT_AFTER,
    DEFAULT_CONTEXT_BEFORE,
    DEFAULT_MERGE_GAP,
)
from .runner import ASRRunResult, run_asr

logger = logging.getLogger(__name__)

#: Fixed placeholder token for each segment's text (no real recognizer here).
REFERENCE_TEXT = "speech"


class ReferenceWavBackend(ASRBackend):
    """A deterministic reference backend that consumes the extracted WAVs.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose ``processed/<live_id>/audio/`` to read.
        audio_dir: override the WAV directory (defaults to
            :func:`app.asr.audio.audio_dir`); mainly for tests.
        ranges: override the range index (a list of :class:`ASRRange`); when
            omitted the ranges are read lazily from ``asr_ranges.json``.
        frame_ms: analysis frame length in ms (default 20).
        energy_threshold: per-frame RMS above which the frame counts as
            "active" (default 0.01 on the ``[-1, 1]`` scale).
        min_segment_ms: minimum segment duration in ms; shorter bursts are
            dropped (default 80).
    """

    name = "reference-wav"

    def __init__(
        self,
        root,
        live_id,
        *,
        audio_dir=None,
        ranges: Optional[List[ASRRange]] = None,
        frame_ms: float = 20.0,
        energy_threshold: float = 0.01,
        min_segment_ms: float = 80.0,
    ):
        self._root = Path(root)
        self._live_id = str(live_id)
        self._audio_dir = (
            Path(audio_dir) if audio_dir is not None
            else audio.audio_dir(self._root, self._live_id)
        )
        self._ranges_override = ranges
        self._frame_ms = float(frame_ms)
        self._energy_threshold = float(energy_threshold)
        self._min_segment_ms = float(min_segment_ms)
        self._index_cache: Optional[dict] = None

    # --- range resolution (input location) --------------------------------
    def _ensure_index(self) -> dict:
        """Build (and cache) the ``(start, end) -> range_id`` index."""
        if self._index_cache is None:
            ranges = (
                self._ranges_override
                if self._ranges_override is not None
                else transcript.read_ranges(self._root, self._live_id)
            )
            self._index_cache = {
                (round(r.start, 3), round(r.end, 3)): r.id for r in ranges
            }
        return self._index_cache

    def _wav_path(self, range_id: str) -> Path:
        return self._audio_dir / f"{range_id}.wav"

    def _resolve_range_id(self, audio_ref: AudioRef) -> str:
        """Map an ``AudioRef`` (no id) to the range id of its WAV file."""
        idx = self._ensure_index()
        key = (round(audio_ref.start, 3), round(audio_ref.end, 3))
        if key in idx:
            return idx[key]
        start_key = round(audio_ref.start, 3)
        for (s, _e), rid in idx.items():  # fall back to a start-only match
            if s == start_key:
                return rid
        raise ValueError(
            f"no ASR range matches AudioRef(start={audio_ref.start}, "
            f"end={audio_ref.end}); known ranges: {sorted(idx)}"
        )

    # --- deterministic, sample-consuming segmentation ---------------------
    def _segment(
        self, samples: List[float], sample_rate: int
    ) -> Tuple[List[Tuple[float, float, float, bool]], List[Tuple[float, float, float]]]:
        """Frame the samples, RMS each frame, and merge active frames to segments.

        Returns ``(frames, segments)`` where each frame is
        ``(start_ms, end_ms, rms, active)`` and each segment is
        ``(start_ms, end_ms, peak_rms)``. Fully deterministic: the same samples
        always yield the same output.
        """
        if sample_rate <= 0 or not samples:
            return [], []
        frame_len = max(1, int(round(sample_rate * self._frame_ms / 1000.0)))
        frames: List[Tuple[float, float, float, bool]] = []
        for i in range(0, len(samples), frame_len):
            chunk = samples[i:i + frame_len]
            if not chunk:
                break
            acc = 0.0
            for x in chunk:
                acc += x * x
            rms = math.sqrt(acc / len(chunk))
            start_ms = i * 1000.0 / sample_rate
            end_ms = (i + len(chunk)) * 1000.0 / sample_rate
            frames.append((start_ms, end_ms, rms, rms > self._energy_threshold))

        segments: List[Tuple[float, float, float]] = []
        cur_start: Optional[float] = None
        cur_end = 0.0
        cur_peak = 0.0
        for start_ms, end_ms, rms, active in frames:
            if active:
                if cur_start is None:
                    cur_start, cur_end, cur_peak = start_ms, end_ms, rms
                else:
                    cur_end = end_ms
                    if rms > cur_peak:
                        cur_peak = rms
            elif cur_start is not None:
                segments.append((cur_start, cur_end, cur_peak))
                cur_start = None
        if cur_start is not None:
            segments.append((cur_start, cur_end, cur_peak))

        # Drop sub-threshold-duration bursts (single-frame noise).
        segments = [s for s in segments if (s[1] - s[0]) >= self._min_segment_ms]
        return frames, segments

    # --- ASRBackend contract ---------------------------------------------
    def transcribe(self, audio_ref: AudioRef) -> dict:
        """Decode the range's extracted WAV and emit the native raw output."""
        rid = self._resolve_range_id(audio_ref)
        wav_path = self._wav_path(rid)
        if not wav_path.exists():
            raise FileNotFoundError(f"missing extracted WAV for range {rid}: {wav_path}")
        loaded = wav.load_wav(wav_path)
        samples = wav.to_mono_float(loaded)
        frames, segments = self._segment(samples, loaded.sample_rate)
        n_active = sum(1 for f in frames if f[3])
        peak_rms = max((f[2] for f in frames), default=0.0)
        mean_rms = (sum(f[2] for f in frames) / len(frames)) if frames else 0.0
        return {
            "backend": self.name,
            "source": audio_ref.source,
            "range_id": rid,
            "sample_rate": loaded.sample_rate,
            "channels": loaded.channels,
            "n_frames": loaded.n_frames,
            "duration_s": round(loaded.duration, 3),
            "frame_ms": self._frame_ms,
            "energy_threshold": self._energy_threshold,
            "n_active_frames": n_active,
            "peak_rms": round(peak_rms, 6),
            "mean_rms": round(mean_rms, 6),
            "segments": [
                {
                    "begin_ms": int(round(s)),
                    "end_ms": int(round(e)),
                    "text": REFERENCE_TEXT,
                    "peak_rms": round(p, 6),
                }
                for (s, e, p) in segments
            ],
        }

    def normalize(self, raw: dict) -> List[Segment]:
        """Convert the native raw dict to range-relative ``{start,end,text}``."""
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


def run_asr_from_wavs(
    root,
    live_id,
    *,
    force: bool = False,
    context_before: float = DEFAULT_CONTEXT_BEFORE,
    context_after: float = DEFAULT_CONTEXT_AFTER,
    merge_gap: float = DEFAULT_MERGE_GAP,
    **backend_kwargs,
) -> ASRRunResult:
    """M3B connector: run the frozen ``run_asr`` pipeline with the reference WAV backend.

    Builds a :class:`ReferenceWavBackend` bound to this live's extracted WAVs
    and hands it to the frozen :func:`app.asr.runner.run_asr`, so all raw /
    transcript / status persistence and resume semantics are handled by the
    existing, unchanged M3A code. ``backend_kwargs`` are forwarded to the
    backend constructor (e.g. ``frame_ms``, ``energy_threshold``).
    """
    backend = ReferenceWavBackend(root, live_id, **backend_kwargs)
    return run_asr(
        root,
        live_id,
        backend,
        context_before=context_before,
        context_after=context_after,
        merge_gap=merge_gap,
        force=force,
    )
