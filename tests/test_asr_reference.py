"""M3B tests: WAV loading adapter + WAV-consuming reference ASR backend.

Tiered like ``test_asr.py``:
  * pure ``wav`` unit tests (decode, mix-down, header validation)
  * ``ReferenceWavBackend`` unit tests (deterministic, sample-consuming
    segmentation; uses explicit ``ranges`` / ``audio_dir`` so no files or
    ``asr_ranges.json`` are required)
  * full-pipeline integration via the frozen ``run_asr`` /
    ``run_asr_from_wavs`` connector, writing real artifacts to a temp dir and
    exercising resume / force.

All WAV fixtures are synthesized with the stdlib ``wave`` module -- no ffmpeg
required. One end-to-end test (real M3A ffmpeg extraction -> reference backend)
is guarded by ``shutil.which("ffmpeg")`` and skipped when ffmpeg is absent.
"""

from __future__ import annotations

import array
import json
import math
import shutil
import wave
from pathlib import Path

from helpers import run_standalone
from app.asr import build_ranges, transcript as t, audio as a
from app.asr import wav as wavmod
from app.asr.backend import AudioRef
from app.asr.ranges import ASRRange
from app.asr.reference_backend import ReferenceWavBackend, run_asr_from_wavs

LIVE = "asr-ref-test"


# ---------------------------------------------------------------------------
# WAV fixture synthesis (stdlib only, no ffmpeg)
# ---------------------------------------------------------------------------
def _make_wav(path, seconds, amplitude=0.5, frequency=440.0, sr=16000,
              channels=1, sample_width=2):
    """Write a real WAV file. ``sample_width`` of 1 or 2 is supported (the test
    only needs 8-bit to exercise the non-16-bit rejection path)."""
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


def _backend(tmp_path, seconds, amplitude=0.5, frequency=440.0):
    """A backend with a single range [0, seconds] and a matching WAV on disk."""
    a_dir = tmp_path / "audio"
    a_dir.mkdir(parents=True, exist_ok=True)
    _make_wav(a_dir / "r0000.wav", seconds=seconds, amplitude=amplitude,
              frequency=frequency)
    ranges = [ASRRange(id="r0000", start=0.0, end=seconds)]
    b = ReferenceWavBackend(tmp_path, LIVE, audio_dir=a_dir, ranges=ranges)
    return b, AudioRef(source="x", start=0.0, end=seconds)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# wav.py: loading + decoding
# ---------------------------------------------------------------------------
def test_load_wav_roundtrip(tmp_path):
    p = _make_wav(tmp_path / "a.wav", seconds=1.0, amplitude=0.5,
                  frequency=440, sr=16000, channels=1, sample_width=2)
    la = wavmod.load_wav(p)
    assert la.sample_rate == 16000
    assert la.channels == 1
    assert la.sample_width == 2
    assert la.n_frames == 16000
    assert abs(la.duration - 1.0) < 1e-6
    assert len(la.pcm) == 16000 * 1 * 2  # frames * channels * bytes/sample


def test_load_wav_rejects_non_wav(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"this is not a wave file, just some garbage bytes........")
    try:
        wavmod.load_wav(p)
        raised = False
    except (wave.Error, EOFError, ValueError):
        raised = True
    assert raised, "loading a non-WAVE file must raise"


def test_to_mono_float_mono_amplitude_range(tmp_path):
    p = _make_wav(tmp_path / "s.wav", seconds=0.1, amplitude=1.0, frequency=440)
    la = wavmod.load_wav(p)
    m = wavmod.to_mono_float(la)
    assert len(m) == la.n_frames
    assert all(-1.0 - 1e-9 <= x <= 1.0 + 1e-9 for x in m)
    # a full-scale 440 Hz sine peaks close to 1.0 (not exactly, due to sampling)
    assert max(abs(x) for x in m) > 0.9


def test_to_mono_float_stereo_mixdown(tmp_path):
    p = _make_wav(tmp_path / "st.wav", seconds=0.05, amplitude=0.5,
                  frequency=440, channels=2)
    la = wavmod.load_wav(p)
    assert la.channels == 2
    m = wavmod.to_mono_float(la)
    # mix-down yields one sample per frame, not per channel
    assert len(m) == la.n_frames
    assert all(-1.0 <= x <= 1.0 for x in m)


def test_to_mono_float_rejects_non16bit(tmp_path):
    p = _make_wav(tmp_path / "b8.wav", seconds=0.05, amplitude=0.5,
                  frequency=440, sample_width=1)
    la = wavmod.load_wav(p)
    assert la.sample_width == 1
    try:
        wavmod.to_mono_float(la)
        raised = False
    except ValueError:
        raised = True
    assert raised, "to_mono_float must reject non-16-bit PCM"


# ---------------------------------------------------------------------------
# ReferenceWavBackend: deterministic, sample-consuming segmentation
# ---------------------------------------------------------------------------
def test_reference_transcribe_tone_produces_segments(tmp_path):
    b, ref = _backend(tmp_path, seconds=1.0, amplitude=0.5, frequency=440)
    raw = b.transcribe(ref)
    assert raw["backend"] == "reference-wav"
    assert raw["range_id"] == "r0000"
    assert raw["sample_rate"] == 16000
    assert raw["n_frames"] == 16000
    segs = b.normalize(raw)
    # a full-range tone is active throughout -> exactly one segment
    assert len(segs) == 1
    s = segs[0]
    assert {"start", "end", "text"} <= set(s)
    assert s["text"] == "speech"
    assert 0.0 <= s["start"] < s["end"] <= 1.0 + 1e-6


def test_reference_transcribe_silent_yields_no_segments(tmp_path):
    b, ref = _backend(tmp_path, seconds=1.0, amplitude=0.0, frequency=440)
    raw = b.transcribe(ref)
    assert raw["n_active_frames"] == 0
    assert b.normalize(raw) == []


def test_reference_transcribe_is_deterministic(tmp_path):
    b, ref = _backend(tmp_path, seconds=0.5, amplitude=0.5, frequency=440)
    assert b.transcribe(ref) == b.transcribe(ref)


def test_reference_transcribe_consumes_samples(tmp_path):
    """A tone burst in the middle of silence must localize to that region."""
    # build a 1.0s wav that is silent, then a tone from t=0.4..0.6
    a_dir = tmp_path / "audio"
    a_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    n = sr  # 1.0s
    buf = array.array("h")
    for i in range(n):
        tsec = i / sr
        if 0.4 <= tsec < 0.6:
            v = int(round(0.6 * 32767 * math.sin(2 * math.pi * 440 * tsec)))
        else:
            v = 0
        buf.append(v)
    with wave.open(str(a_dir / "r0000.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(buf.tobytes())
    ranges = [ASRRange(id="r0000", start=0.0, end=1.0)]
    b = ReferenceWavBackend(tmp_path, LIVE, audio_dir=a_dir, ranges=ranges)
    raw = b.transcribe(AudioRef(source="x", start=0.0, end=1.0))
    segs = b.normalize(raw)
    assert len(segs) == 1
    # the single segment should sit inside (and near) the [0.4, 0.6] tone burst
    assert 0.3 <= segs[0]["start"] <= 0.5
    assert 0.5 <= segs[0]["end"] <= 0.7


def test_reference_normalize_is_pure(tmp_path):
    raw = {
        "backend": "reference-wav",
        "segments": [
            {"begin_ms": 100, "end_ms": 300, "text": "speech", "peak_rms": 0.3},
            {"begin_ms": 500, "end_ms": 700, "text": "speech", "peak_rms": 0.2},
        ],
    }
    b = ReferenceWavBackend(tmp_path, LIVE,
                            ranges=[ASRRange("r0000", 0.0, 1.0)],
                            audio_dir=tmp_path / "audio")
    assert b.normalize(raw) == [
        {"start": 0.1, "end": 0.3, "text": "speech"},
        {"start": 0.5, "end": 0.7, "text": "speech"},
    ]


def test_reference_missing_wav_raises(tmp_path):
    b = ReferenceWavBackend(tmp_path, LIVE,
                            ranges=[ASRRange("r0000", 0.0, 1.0)],
                            audio_dir=tmp_path / "nope")
    try:
        b.transcribe(AudioRef(source="x", start=0.0, end=1.0))
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised


def test_reference_range_resolution_no_match(tmp_path):
    b = ReferenceWavBackend(tmp_path, LIVE,
                            ranges=[ASRRange("r0000", 0.0, 1.0)],
                            audio_dir=tmp_path / "a")
    try:
        b._resolve_range_id(AudioRef(source="x", start=50.0, end=60.0))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_reference_range_resolution_start_fallback(tmp_path):
    b = ReferenceWavBackend(tmp_path, LIVE,
                            ranges=[ASRRange("r0000", 10.0, 20.0)],
                            audio_dir=tmp_path / "a")
    # end differs slightly but start matches -> still resolves to r0000
    assert b._resolve_range_id(AudioRef(source="x", start=10.0, end=19.999)) == "r0000"


# ---------------------------------------------------------------------------
# Integration: frozen run_asr + ReferenceWavBackend (resume / force)
# ---------------------------------------------------------------------------
def _write_range_wavs(root, candidates, stream_duration=1000.0,
                      context_before=60.0, context_after=60.0, merge_gap=0.0):
    """Write one tone WAV per derived range, named <range_id>.wav."""
    ranges = build_ranges(candidates, stream_duration, context_before,
                          context_after, merge_gap)
    for r in ranges:
        _make_wav(a.audio_path(root, LIVE, r.id), seconds=r.duration,
                  amplitude=0.5, frequency=440)
    return ranges


def test_run_asr_from_wavs_writes_transcript(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    ranges = _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    assert len(ranges) == 1
    res = run_asr_from_wavs(root, LIVE)
    assert res.ok
    assert res.range_count == 1
    assert res.transcribed == 1
    # ranges artifact + transcript both present
    assert len(t.read_ranges(root, LIVE)) == 1
    segs = t.read_transcripts(root, LIVE)
    assert len(segs) == 1
    s = segs[0]
    assert s["range_id"] == "r0000"
    # absolute times = range start (40) + range-relative segment times
    assert abs(s["start"] - 40.0) < 0.05
    assert abs(s["end"] - 170.0) < 0.05
    assert s["text"] == "speech"
    # raw output stored verbatim, tagged with the reference backend
    raw = t.read_raw(root, LIVE, "r0000")
    assert raw["backend"] == "reference-wav"
    assert raw["sample_rate"] == 16000
    assert "segments" in raw
    # status done
    assert t.read_status(root, LIVE)["r0000"]["status"] == "done"


def test_run_asr_from_wavs_resume_skips(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    first = run_asr_from_wavs(root, LIVE)
    assert first.transcribed == 1
    second = run_asr_from_wavs(root, LIVE)
    assert second.skipped_done == 1
    assert second.transcribed == 0
    # no duplicate transcript lines
    assert len(t.read_transcripts(root, LIVE)) == 1


def test_run_asr_from_wavs_force_reruns(tmp_path):
    root = tmp_path
    _write_candidates(root, [(100.0, 110.0)], stream_duration=1000.0)
    _write_range_wavs(root, [(100.0, 110.0)], stream_duration=1000.0)
    run_asr_from_wavs(root, LIVE)
    forced = run_asr_from_wavs(root, LIVE, force=True)
    assert forced.transcribed == 1
    assert forced.skipped_done == 0
    assert len(t.read_transcripts(root, LIVE)) == 1


def test_run_asr_from_wavs_multiple_ranges(tmp_path):
    root = tmp_path
    cands = [(10.0, 20.0), (500.0, 510.0)]
    _write_candidates(root, cands, stream_duration=1000.0)
    ranges = _write_range_wavs(root, cands, stream_duration=1000.0)
    assert len(ranges) == 2
    res = run_asr_from_wavs(root, LIVE)
    assert res.ok
    assert res.range_count == 2
    assert res.transcribed == 2
    segs = t.read_transcripts(root, LIVE)
    assert len(segs) == 2
    # one segment per range, chronological, each within its range
    assert segs[0]["start"] < segs[1]["start"]
    r0, r1 = ranges[0], ranges[1]
    assert r0.start <= segs[0]["start"] < segs[0]["end"] <= r0.end + 1e-6
    assert r1.start <= segs[1]["start"] < segs[1]["end"] <= r1.end + 1e-6


def test_end_to_end_ffmpeg_extract_then_reference(tmp_path):
    """Full M3A->M3B chain (real ffmpeg extraction). Skipped without ffmpeg."""
    if not _ffmpeg_available():
        return  # no ffmpeg on this machine; the stdlib-fixture tests cover M3B
    root = tmp_path
    cands = [(10.0, 20.0)]
    _write_candidates(root, cands, stream_duration=1000.0)
    # M3A needs asr_ranges.json to extract from; write it from the same ranges.
    ranges = build_ranges(cands, 1000.0, 60.0, 60.0, 0.0)
    t.write_ranges(root, LIVE, ranges, meta={"parameters": {}})
    # a 1000s synthetic base audio (a 440 Hz sine) for M3A to cut from
    base = root / "base.wav"
    _make_wav(base, seconds=1000.0, amplitude=0.5, frequency=440)
    ares = a.run_extract_audio(root, LIVE, str(base))
    assert ares.ok and ares.extracted == 1
    # now M3B consumes the extracted WAVs
    res = run_asr_from_wavs(root, LIVE)
    assert res.ok
    assert res.transcribed == 1
    assert len(t.read_transcripts(root, LIVE)) == 1


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
