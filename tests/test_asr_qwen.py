"""M3B tests: Qwen3-ASR production backend (``app/asr/qwen_backend.py``).

Tiered like the other ASR test files:
  * ``Qwen3ASRBackend`` unit tests that need no files and no weights
    (range resolution, pure ``normalize``, WAV validation, lightweight
    constructor);
  * a frozen-pipeline wiring test that runs the real
    ``run_asr`` / ``run_asr_from_qwen`` connector with the backend's
    ``transcribe`` stubbed (so the persistence / resume path is exercised
    without any model);
  * ONE real-model integration test, skipped unless local weights are
    provided via the ``BLIVE_QWEN_ASR_MODEL`` env var. The test suite must
    never download weights on its own.

All WAV fixtures are synthesized with the stdlib ``wave`` module -- no
ffmpeg required.
"""

from __future__ import annotations

import array
import json
import math
import os
import wave
from pathlib import Path

from helpers import run_standalone
from app.asr import build_ranges, transcript as t
from app.asr import wav as wavmod
from app.asr.backend import AudioRef
from app.asr.ranges import ASRRange
from app.asr.qwen_backend import (
    DEFAULT_MODEL_ID,
    Qwen3ASRBackend,
    run_asr_from_qwen,
)

LIVE = "asr-qwen-test"


# ---------------------------------------------------------------------------
# WAV fixture synthesis (stdlib only, no ffmpeg)
# ---------------------------------------------------------------------------
def _make_wav(path, seconds, amplitude=0.5, frequency=440.0, sr=16000,
              channels=1, sample_width=2):
    """Write a real WAV file (16-bit or 8-bit PCM, mono/stereo)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(sr * seconds)))
    if sample_width == 2:
        buf = array.array("h")
        for i in range(n):
            v = int(round(amplitude * 32767 * math.sin(2 * math.pi * frequency * i / sr)))
            for _ in range(channels):
                buf.append(v)
    elif sample_width == 1:
        buf = array.array("B")
        for i in range(n):
            v = int(round(128 + amplitude * 127 * math.sin(2 * math.pi * frequency * i / sr)))
            for _ in range(channels):
                buf.append(v & 0xFF)
    else:
        raise ValueError("test helper supports only 1- or 2-byte samples")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sample_width)
        w.setframerate(sr)
        w.writeframes(buf.tobytes())
    return path


def _write_candidates(root, candidates, stream_duration=1000.0):
    live_dir = root / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "live_id": LIVE,
        "candidate_count": len(candidates),
        "stream_duration": stream_duration,
        "candidates": [
            {"start": s, "end": e, "duration": e - s,
             "peak_count": 1, "peak_ratio": 3.0, "total_count": 1, "score": 0.6}
            for s, e in candidates
        ],
    }
    (live_dir / "candidates.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_range_wavs(root, candidates, stream_duration=1000.0,
                      context_before=60.0, context_after=60.0, merge_gap=0.0):
    """Write one tone WAV per derived range, named <range_id>.wav."""
    ranges = build_ranges(candidates, stream_duration, context_before,
                          context_after, merge_gap)
    for r in ranges:
        _make_wav(root / "processed" / LIVE / "audio" / f"{r.id}.wav",
                  seconds=max(0.1, r.duration), amplitude=0.5, frequency=440)
    return ranges


# ---------------------------------------------------------------------------
# Qwen3ASRBackend: lightweight constructor, resolution, pure normalize
# ---------------------------------------------------------------------------
def test_backend_name_and_default_checkpoint():
    assert Qwen3ASRBackend.name == "qwen3-asr"
    assert DEFAULT_MODEL_ID == "Qwen/Qwen3-ASR-1.7B-hf"


def test_backend_constructor_is_lightweight(tmp_path):
    """Constructing must not load a model or touch disk (no ML stack needed)."""
    b = Qwen3ASRBackend(tmp_path, LIVE,
                        ranges=[ASRRange("r0000", 0.0, 1.0)],
                        audio_dir=tmp_path / "audio")
    assert b._model is None and b._processor is None
    assert not (tmp_path / "audio").exists()  # nothing created eagerly


def test_backend_range_resolution(tmp_path):
    b = Qwen3ASRBackend(tmp_path, LIVE,
                        ranges=[ASRRange("r0000", 10.0, 20.0),
                                ASRRange("r0001", 500.0, 510.0)],
                        audio_dir=tmp_path / "a")
    assert b._resolve_range_id(AudioRef("x", 10.0, 20.0)) == "r0000"
    assert b._resolve_range_id(AudioRef("x", 500.0, 510.0)) == "r0001"
    # start-only fallback when the end is off by a rounding epsilon
    assert b._resolve_range_id(AudioRef("x", 10.0, 19.999)) == "r0000"
    # no match -> clear error
    try:
        b._resolve_range_id(AudioRef("x", 300.0, 310.0))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_backend_normalize_is_pure(tmp_path):
    # The base model emits no timestamps, so a raw dict carries one range-level
    # segment (begin_ms=0 .. end_ms=duration) holding the transcription.
    raw = {
        "backend": "qwen3-asr",
        "language": "Chinese",
        "text": "language Chinese<asr_text>hello world",
        "transcription": "hello world",
        "segments": [
            {"begin_ms": 0, "end_ms": 1500, "text": "hello world"},
        ],
    }
    b = Qwen3ASRBackend(tmp_path, LIVE,
                        ranges=[ASRRange("r0000", 0.0, 10.0)],
                        audio_dir=tmp_path / "audio")
    assert b.normalize(raw) == [
        {"start": 0.0, "end": 1.5, "text": "hello world"},
    ]
    # normalize never touches the model or the filesystem
    assert b._model is None


def test_backend_missing_wav_raises(tmp_path):
    b = Qwen3ASRBackend(tmp_path, LIVE,
                        ranges=[ASRRange("r0000", 0.0, 1.0)],
                        audio_dir=tmp_path / "nope")
    try:
        b.transcribe(AudioRef("x", 0.0, 1.0))
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised


def test_backend_rejects_non16bit_wav(tmp_path):
    a_dir = tmp_path / "audio"
    _make_wav(a_dir / "r0000.wav", seconds=0.1, sample_width=1)  # 8-bit PCM
    b = Qwen3ASRBackend(tmp_path, LIVE,
                        ranges=[ASRRange("r0000", 0.0, 0.1)],
                        audio_dir=a_dir)
    try:
        b.transcribe(AudioRef("x", 0.0, 0.1))
        raised = False
    except ValueError:
        raised = True
    assert raised, "only 16-bit PCM (the M3A contract) is supported"


# ---------------------------------------------------------------------------
# Frozen-pipeline wiring: run_asr_from_qwen with a stubbed transcribe
# ---------------------------------------------------------------------------
def _stub_transcribe(self, audio_ref):
    """Model-free stand-in with the exact same raw-dict shape as transcribe."""
    rid = self._resolve_range_id(audio_ref)
    loaded = wavmod.load_wav(self._wav_path(rid))
    end_ms = max(0, int(round(loaded.duration * 1000.0)))
    return {
        "backend": self.name,
        "source": audio_ref.source,
        "range_id": rid,
        "model": self._model_id,
        "sample_rate": loaded.sample_rate,
        "channels": loaded.channels,
        "n_frames": loaded.n_frames,
        "duration_s": round(loaded.duration, 3),
        "language": "Chinese",
        "text": "language Chinese<asr_text>hello world",
        "transcription": "hello world",
        # base model emits no timestamps -> one range-level segment
        "segments": [{"begin_ms": 0, "end_ms": end_ms, "text": "hello world"}],
    }


def test_run_asr_from_qwen_wires_frozen_pipeline(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    orig = Qwen3ASRBackend.transcribe
    Qwen3ASRBackend.transcribe = _stub_transcribe
    try:
        res = run_asr_from_qwen(root, LIVE)
    finally:
        Qwen3ASRBackend.transcribe = orig
    assert res.ok
    assert res.transcribed == 1
    # Range-level transcript: the base model emits no timestamps, so the single
    # segment spans the whole range -- start == range start (40.0), end == range
    # start + the WAV's duration (== range duration, 130.0).
    segs = t.read_transcripts(root, LIVE)
    assert len(segs) == 1
    s = segs[0]
    assert s["range_id"] == "r0000"
    assert s["start"] == 40.0
    assert s["end"] - s["start"] == 130.0
    assert s["text"] == "hello world"
    # Raw native output stored verbatim: the full model text is preserved and the
    # parsed language/transcription fields are recorded (no invented timestamps).
    raw = t.read_raw(root, LIVE, "r0000")
    assert raw["backend"] == "qwen3-asr"
    assert raw["language"] == "Chinese"
    assert raw["transcription"] == "hello world"
    assert raw["text"] == "language Chinese<asr_text>hello world"
    assert t.read_status(root, LIVE)["r0000"]["status"] == "done"


def test_run_asr_from_qwen_resume_skips(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    orig = Qwen3ASRBackend.transcribe
    Qwen3ASRBackend.transcribe = _stub_transcribe
    try:
        first = run_asr_from_qwen(root, LIVE)
        second = run_asr_from_qwen(root, LIVE)
    finally:
        Qwen3ASRBackend.transcribe = orig
    assert first.transcribed == 1
    assert second.skipped_done == 1
    assert second.transcribed == 0
    # no duplicate transcript lines after resume
    assert len(t.read_transcripts(root, LIVE)) == 1


# ---------------------------------------------------------------------------
# Real-model integration (skipped unless local weights are provided)
# ---------------------------------------------------------------------------
def _local_model_dir():
    p = os.environ.get("BLIVE_QWEN_ASR_MODEL")
    if p and Path(p).is_dir():
        return p
    return None


def test_model_integration_real_weights(tmp_path):
    """End-to-end with real Qwen3-ASR weights. SKIPPED unless the
    BLIVE_QWEN_ASR_MODEL env var points at a local checkpoint directory --
    the suite must never download weights on its own."""
    model = _local_model_dir()
    if model is None:
        return  # no local weights -> skip (plain return, standalone-safe)
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    res = run_asr_from_qwen(root, LIVE, model=model)
    assert res.ok
    assert res.transcribed == 1
    segs = t.read_transcripts(root, LIVE)
    assert len(segs) >= 1
    s = segs[0]
    assert s["range_id"] == "r0000"
    assert s["text"].strip()
    raw = t.read_raw(root, LIVE, "r0000")
    assert raw["backend"] == "qwen3-asr"
    # Parsed output carries a transcription and (auto-detected) language; the
    # verbatim model text is preserved. No timestamps are requested from the
    # base model, so the output is a single range-level segment.
    assert raw["transcription"].strip()
    assert "language" in raw
    assert "text" in raw
    assert len(raw["segments"]) == 1
    assert raw["segments"][0]["begin_ms"] == 0


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
