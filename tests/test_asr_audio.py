"""M3B audio extraction tests: path generation, range validation, status
persistence, resume / force / retry / interruption-safety, and CLI argument
parsing. Pure unit tests run without ffmpeg; ffmpeg-dependent integration
tests are guarded and skipped gracefully when ffmpeg is absent.

Test seam: ``run_extract_audio`` accepts an ``extractor`` callable so the
resume/force/retry logic is exercised with a deterministic stub instead of the
real ffmpeg subprocess. This mirrors the M3A pattern of injecting
``FakeASRBackend``.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from helpers import run_standalone
from app.asr import audio
from app.asr import transcript as t
from app.asr.ranges import ASRRange
from app.cli.main import build_parser

LIVE = "audio-test"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_asr_ranges(root: Path, ranges: list, stream_duration: float = 200.0):
    """Write a minimal ``asr_ranges.json`` (mirrors M3A's write_ranges output)."""
    live_dir = root / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "live_id": LIVE,
        "range_count": len(ranges),
        "parameters": {},
        "ranges": [
            {"id": rid, "start": s, "end": e, "duration": e - s}
            for rid, s, e in ranges
        ],
    }
    (live_dir / "asr_ranges.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_wav_bytes(sample_rate: int = 16000, channels: int = 1,
                    num_samples: int = 48000) -> bytes:
    """Return a minimal valid WAV (PCM s16le) as bytes, for stub extraction."""
    bits = 16
    byte_rate = sample_rate * channels * (bits // 8)
    block_align = channels * (bits // 8)
    data_size = num_samples * channels * (bits // 8)
    fmt_chunk = struct.pack("<HHIIHH", 1, channels, sample_rate,
                            byte_rate, block_align, bits)
    buf = bytearray()
    # RIFF header
    buf += b"RIFF"
    buf += struct.pack("<I", 36 + data_size)
    buf += b"WAVE"
    # fmt chunk
    buf += b"fmt "
    buf += struct.pack("<I", 16)
    buf += fmt_chunk
    # data chunk
    buf += b"data"
    buf += struct.pack("<I", data_size)
    buf += b"\x00" * data_size
    return bytes(buf)


def _stub_extractor_ok(r: ASRRange, out_path: Path) -> None:
    """Deterministic stub: writes a valid WAV for any range."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 1 second of audio per range unit (generous; just needs to be valid).
    out_path.write_bytes(_make_wav_bytes(num_samples=16000))


class _FlakyExtractor:
    """Raises on first call, succeeds on subsequent calls (mirrors Flaky in test_asr)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, r: ASRRange, out_path: Path) -> None:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("boom")
        _stub_extractor_ok(r, out_path)


# ---------------------------------------------------------------------------
# path generation
# ---------------------------------------------------------------------------
def test_audio_path_deterministic(tmp_path: Path):
    p = audio.audio_path(tmp_path, LIVE, "r0000")
    assert p == tmp_path / "processed" / LIVE / "audio" / "r0000.wav"


def test_audio_path_custom_ext(tmp_path: Path):
    p = audio.audio_path(tmp_path, LIVE, "r0001", ext="flac")
    assert p.name == "r0001.flac"


def test_audio_dir_under_processed(tmp_path: Path):
    d = audio.audio_dir(tmp_path, LIVE)
    assert d == tmp_path / "processed" / LIVE / "audio"


def test_audio_status_path(tmp_path: Path):
    p = audio.audio_status_path(tmp_path, LIVE)
    assert p == tmp_path / "processed" / LIVE / "audio_status.json"


# ---------------------------------------------------------------------------
# range validation
# ---------------------------------------------------------------------------
def test_validate_range_valid():
    r = ASRRange(id="r0000", start=10.0, end=20.0)
    assert audio.validate_range(r, stream_end=None) is None


def test_validate_range_valid_with_stream_end():
    r = ASRRange(id="r0000", start=10.0, end=20.0)
    assert audio.validate_range(r, stream_end=30.0) is None


def test_validate_range_negative_start():
    r = ASRRange(id="r0000", start=-1.0, end=20.0)
    err = audio.validate_range(r, stream_end=None)
    assert err is not None and "start" in err and "< 0" in err


def test_validate_range_end_le_start():
    r = ASRRange(id="r0000", start=20.0, end=20.0)
    err = audio.validate_range(r, stream_end=None)
    assert err is not None and "<=" in err


def test_validate_range_end_past_stream():
    r = ASRRange(id="r0000", start=10.0, end=55.0)
    err = audio.validate_range(r, stream_end=50.0)
    assert err is not None and "stream_end" in err


def test_validate_range_zero_start_ok():
    r = ASRRange(id="r0000", start=0.0, end=5.0)
    assert audio.validate_range(r, stream_end=None) is None


# ---------------------------------------------------------------------------
# status persistence
# ---------------------------------------------------------------------------
def test_status_round_trip(tmp_path: Path):
    status = {"r0000": {"status": "done", "file": "r0000.wav"}}
    audio.write_audio_status(tmp_path, LIVE, status)
    loaded = audio.read_audio_status(tmp_path, LIVE)
    assert loaded == status


def test_status_missing_file_returns_empty(tmp_path: Path):
    assert audio.read_audio_status(tmp_path, LIVE) == {}


def test_status_corrupt_json_returns_empty(tmp_path: Path):
    live_dir = tmp_path / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    (live_dir / "audio_status.json").write_text("not json", encoding="utf-8")
    assert audio.read_audio_status(tmp_path, LIVE) == {}


# ---------------------------------------------------------------------------
# WAV validity
# ---------------------------------------------------------------------------
def test_is_valid_wav_accepts_good(tmp_path: Path):
    p = tmp_path / "good.wav"
    p.write_bytes(_make_wav_bytes())
    assert audio._is_valid_wav(p, 16000, 1) is True


def test_is_valid_wav_rejects_wrong_rate(tmp_path: Path):
    p = tmp_path / "wrong_rate.wav"
    p.write_bytes(_make_wav_bytes(sample_rate=44100))
    assert audio._is_valid_wav(p, 16000, 1) is False


def test_is_valid_wav_rejects_wrong_channels(tmp_path: Path):
    p = tmp_path / "stereo.wav"
    p.write_bytes(_make_wav_bytes(channels=2))
    assert audio._is_valid_wav(p, 16000, 1) is False


def test_is_valid_wav_rejects_missing(tmp_path: Path):
    assert audio._is_valid_wav(tmp_path / "nope.wav", 16000, 1) is False


def test_is_valid_wav_rejects_truncated(tmp_path: Path):
    p = tmp_path / "trunc.wav"
    p.write_bytes(_make_wav_bytes()[:20])  # header only, no data chunk
    assert audio._is_valid_wav(p, 16000, 1) is False


def test_is_valid_wav_rejects_not_wav(tmp_path: Path):
    p = tmp_path / "not_wav.txt"
    p.write_text("hello", encoding="utf-8")
    assert audio._is_valid_wav(p, 16000, 1) is False


# ---------------------------------------------------------------------------
# run_extract_audio: stub-based (no ffmpeg required)
# ---------------------------------------------------------------------------
def test_extract_creates_audio_and_status(tmp_path: Path):
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.ok
    assert res.extracted == 1
    assert res.range_count == 1
    # Output file exists.
    out = audio.audio_path(tmp_path, LIVE, "r0000")
    assert out.exists()
    # Status is done.
    st = audio.read_audio_status(tmp_path, LIVE)
    assert st["r0000"]["status"] == "done"
    assert st["r0000"]["file"] == "r0000.wav"


def test_resume_skips_done_ranges(tmp_path: Path):
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    # First pass: extract.
    first = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert first.extracted == 1
    # Second pass: should skip (no duplicate extraction).
    second = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert second.skipped_done == 1
    assert second.extracted == 0


def test_resume_reextracts_corrupt_file(tmp_path: Path):
    """Status says done but the file is invalid -> self-healing re-extract."""
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    # First pass: extract.
    audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    # Corrupt the file.
    out = audio.audio_path(tmp_path, LIVE, "r0000")
    out.write_text("corrupt", encoding="utf-8")
    # Resume: should re-extract because file is invalid.
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.extracted == 1
    assert res.skipped_done == 0
    assert audio._is_valid_wav(out, 16000, 1)


def test_resume_reextracts_missing_file(tmp_path: Path):
    """Status says done but file was deleted -> re-extract."""
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    # Delete the file.
    out = audio.audio_path(tmp_path, LIVE, "r0000")
    out.unlink()
    # Resume: re-extract.
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.extracted == 1
    assert res.skipped_done == 0


def test_failed_range_is_recorded_and_retried(tmp_path: Path):
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    flaky = _FlakyExtractor()
    first = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=flaky,
    )
    assert first.failed == 1
    assert not first.ok
    assert first.errors and "r0000" in first.errors[0]
    st = audio.read_audio_status(tmp_path, LIVE)
    assert st["r0000"]["status"] == "error"
    # No output file for the failed range.
    assert not audio.audio_path(tmp_path, LIVE, "r0000").exists()

    # Second pass with a working extractor -> retries.
    second = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert second.failed == 0
    assert second.extracted == 1
    assert audio.audio_path(tmp_path, LIVE, "r0000").exists()


def test_force_reprocesses_from_scratch(tmp_path: Path):
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    # First pass.
    audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert audio.read_audio_status(tmp_path, LIVE)["r0000"]["status"] == "done"
    # Force: reprocess.
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
        force=True,
    )
    assert res.extracted == 1
    assert res.skipped_done == 0


def test_interrupt_safety_partial_then_resume(tmp_path: Path):
    """Process first range manually, then resume -> only untouched range extracted."""
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0), ("r0001", 50.0, 60.0)])

    # Manually "complete" r0000 to simulate an interruption after one range.
    out0 = audio.audio_path(tmp_path, LIVE, "r0000")
    _stub_extractor_ok(
        ASRRange(id="r0000", start=10.0, end=20.0), out0
    )
    audio.write_audio_status(tmp_path, LIVE, {
        "r0000": {"status": "done", "file": "r0000.wav"},
    })
    # Resume: only r0001 is extracted.
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.skipped_done == 1
    assert res.extracted == 1
    assert audio.audio_path(tmp_path, LIVE, "r0001").exists()


def test_invalid_range_recorded_as_failed(tmp_path: Path):
    """A range with end <= start is recorded as failed, not silently dropped."""
    _write_asr_ranges(tmp_path, [("r0000", 20.0, 10.0)])  # reversed
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.failed == 1
    assert not res.ok
    st = audio.read_audio_status(tmp_path, LIVE)
    assert st["r0000"]["status"] == "error"


def test_empty_ranges_no_extraction(tmp_path: Path):
    _write_asr_ranges(tmp_path, [])
    res = audio.run_extract_audio(
        tmp_path, LIVE, video="ignored.mp4", extractor=_stub_extractor_ok,
    )
    assert res.ok
    assert res.range_count == 0
    assert res.extracted == 0


def test_unsupported_format_rejected(tmp_path: Path):
    import pytest
    _write_asr_ranges(tmp_path, [("r0000", 10.0, 20.0)])
    with pytest.raises(ValueError, match="unsupported"):
        audio.run_extract_audio(
            tmp_path, LIVE, video="ignored.mp4",
            fmt="mp3", extractor=_stub_extractor_ok,
        )


# ---------------------------------------------------------------------------
# ffmpeg command construction
# ---------------------------------------------------------------------------
def test_build_ffmpeg_args_shape():
    args = audio.build_ffmpeg_args("video.mp4", 10.0, 20.0, "/out/r0000.wav")
    # -ss before -i (input seek = fast + accurate)
    assert args[0] == "ffmpeg"
    ss_idx = args.index("-ss")
    i_idx = args.index("-i")
    assert ss_idx < i_idx, "-ss must precede -i for fast+accurate seek"
    # -t (duration), not -to
    assert "-t" in args
    assert "-to" not in args
    # ASR-friendly defaults
    assert "pcm_s16le" in args
    assert "16000" in args
    # -vn present (no video)
    assert "-vn" in args


def test_build_ffmpeg_args_custom_params():
    args = audio.build_ffmpeg_args("vid.mkv", 0.0, 5.0, "out.wav",
                                   sample_rate=8000, channels=2)
    assert "8000" in args
    assert "2" in args


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------
def test_extract_audio_args_defaults():
    p = build_parser()
    args = p.parse_args(["extract-asr-audio", "--live-id", "abc", "--video", "vid.mp4"])
    assert args.command == "extract-asr-audio"
    assert args.live_id == "abc"
    assert args.video == "vid.mp4"
    assert args.out_dir == "data"
    assert args.format == "wav"
    assert args.sample_rate == 16000
    assert args.channels == 1
    assert args.force is False
    assert args.verbose is False


def test_extract_audio_args_custom():
    p = build_parser()
    args = p.parse_args([
        "extract-asr-audio", "--live-id", "abc", "--video", "vid.mp4",
        "--out-dir", "out", "--format", "wav",
        "--sample-rate", "8000", "--channels", "2", "--force", "-v",
    ])
    assert args.out_dir == "out"
    assert args.sample_rate == 8000
    assert args.channels == 2
    assert args.force is True
    assert args.verbose is True


def test_extract_audio_bad_format_rejected():
    import pytest
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["extract-asr-audio", "--live-id", "abc",
                       "--video", "vid.mp4", "--format", "mp3"])


def test_extract_audio_missing_live_id_rejected():
    import pytest
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["extract-asr-audio", "--video", "vid.mp4"])


def test_extract_audio_missing_video_rejected():
    import pytest
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["extract-asr-audio", "--live-id", "abc"])


# ---------------------------------------------------------------------------
# ffmpeg-dependent integration tests (skipped if ffmpeg absent)
# ---------------------------------------------------------------------------
def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _generate_sine_wav(out_path: Path, duration: float = 10.0,
                       sample_rate: int = 16000) -> None:
    """Create a short sine-wave WAV fixture via ffmpeg's lavfi source."""
    import subprocess
    args = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={duration}",
        "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1",
        str(out_path),
    ]
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg fixture generation failed: {proc.stderr.decode('utf-8', 'replace')[:300]}")


def _generate_video_with_audio(out_path: Path, duration: float = 10.0,
                               sample_rate: int = 16000) -> None:
    """Create a tiny video+audio fixture via ffmpeg's lavfi sources."""
    import subprocess
    args = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
        "-f", "lavfi", "-i", f"color=c=black:s=64x64:d={duration}:r=1",
        "-shortest",
        "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1",
        "-vcodec", "rawvideo",
        str(out_path),
    ]
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg video fixture generation failed: {proc.stderr.decode('utf-8', 'replace')[:300]}")


def test_ffmpeg_extract_subrange(tmp_path: Path):
    """Real ffmpeg: extract [2.0, 5.0] from a 10s sine WAV → ~3s output."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    base = tmp_path / "base.wav"
    _generate_sine_wav(base, duration=10.0)
    _write_asr_ranges(tmp_path, [("r0000", 2.0, 5.0)])
    res = audio.run_extract_audio(
        tmp_path, LIVE, video=str(base),
    )
    assert res.ok
    assert res.extracted == 1
    out = audio.audio_path(tmp_path, LIVE, "r0000")
    assert out.exists()
    assert audio._is_valid_wav(out, 16000, 1)
    # Duration check: ~3 seconds (allow ±0.2s for seek granularity).
    size = out.stat().st_size
    # WAV header = 44 bytes; data = size - 44; samples = data / 2 (16-bit mono)
    data_bytes = size - 44
    dur = data_bytes / (16000 * 2)
    assert 2.8 <= dur <= 3.2, f"expected ~3s, got {dur:.3f}s"


def test_ffmpeg_resume_skips_done(tmp_path: Path):
    """Real ffmpeg: second pass skips already-extracted ranges."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    base = tmp_path / "base.wav"
    _generate_sine_wav(base, duration=10.0)
    _write_asr_ranges(tmp_path, [("r0000", 2.0, 5.0)])
    first = audio.run_extract_audio(tmp_path, LIVE, video=str(base))
    assert first.extracted == 1
    second = audio.run_extract_audio(tmp_path, LIVE, video=str(base))
    assert second.skipped_done == 1
    assert second.extracted == 0


def test_ffmpeg_force_reextracts(tmp_path: Path):
    """Real ffmpeg: --force re-extracts even done ranges."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    base = tmp_path / "base.wav"
    _generate_sine_wav(base, duration=10.0)
    _write_asr_ranges(tmp_path, [("r0000", 2.0, 5.0)])
    audio.run_extract_audio(tmp_path, LIVE, video=str(base))
    res = audio.run_extract_audio(tmp_path, LIVE, video=str(base), force=True)
    assert res.extracted == 1
    assert res.skipped_done == 0


def test_ffmpeg_video_with_audio_vn_drops_video(tmp_path: Path):
    """Real ffmpeg: -vn correctly drops the video stream from a video+audio source."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    base = tmp_path / "base.mkv"
    _generate_video_with_audio(base, duration=10.0)
    _write_asr_ranges(tmp_path, [("r0000", 2.0, 5.0)])
    res = audio.run_extract_audio(tmp_path, LIVE, video=str(base))
    assert res.ok
    out = audio.audio_path(tmp_path, LIVE, "r0000")
    assert out.exists()
    # Must be a valid WAV (audio-only, no video muxed in).
    assert audio._is_valid_wav(out, 16000, 1)


def test_ffmpeg_multiple_ranges(tmp_path: Path):
    """Real ffmpeg: extract two non-overlapping ranges from a 10s source."""
    import pytest
    if not _ffmpeg_available():
        pytest.skip("ffmpeg not available")
    base = tmp_path / "base.wav"
    _generate_sine_wav(base, duration=10.0)
    _write_asr_ranges(tmp_path, [("r0000", 0.0, 3.0), ("r0001", 7.0, 10.0)])
    res = audio.run_extract_audio(tmp_path, LIVE, video=str(base))
    assert res.ok
    assert res.extracted == 2
    assert audio.audio_path(tmp_path, LIVE, "r0000").exists()
    assert audio.audio_path(tmp_path, LIVE, "r0001").exists()
    assert audio._is_valid_wav(audio.audio_path(tmp_path, LIVE, "r0000"), 16000, 1)
    assert audio._is_valid_wav(audio.audio_path(tmp_path, LIVE, "r0001"), 16000, 1)


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
