"""Forced-aligner unit + resume tests.

Covers the two-method aligner contract (``align`` -> native raw dict,
``normalize`` -> range-relative segments), language / granularity resolution,
the failure paths (missing WAV, oversized audio, unsupported language), the
range-relative -> absolute timestamp conversion in :func:`run_alignment`, and
the resume / retry / force semantics. The Qwen connector is exercised with
``_load`` and every post-``_load`` object mocked so **no real model weights,
no ML stack, and no network access** are required -- the base Python 3.14
environment (no numpy / torch / transformers) runs every test.

Conventions mirror :mod:`test_asr` / :mod:`test_asr_qwen`: a lightweight fake
aligner, a ``tmp_path`` fixture, ``try`` / ``except`` error assertions (so the
file also runs standalone via :func:`helpers.run_standalone`), and no
``pytest``-only constructs in the happy paths.
"""

from __future__ import annotations

import sys
import types
import wave
from pathlib import Path

from helpers import run_standalone

from app.asr.aligner import (
    AlignRequest,
    FakeForcedAligner,
    read_alignments,
    read_aligned_raw,
    read_aligned_status,
    run_alignment,
    write_aligned_raw,
    write_aligned_status,
)
from app.asr import qwen_aligner
from app.asr.ranges import ASRRange

LIVE = "aligner-test"


# --- fixtures / helpers ------------------------------------------------------
def _make_wav(path: Path, seconds: float, amplitude: float = 0.3,
              frequency: float = 440.0, sr: int = 16000, channels: int = 1,
              sample_width: int = 2) -> Path:
    """Synthesize a 16-bit PCM WAV with the stdlib ``wave`` module (no ffmpeg)."""
    import array
    import math

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * seconds)
    buf = array.array("h")
    for i in range(n):
        v = int(amplitude * 32767 * math.sin(2 * math.pi * frequency * i / sr))
        for _ in range(channels):
            buf.append(max(-32768, min(32767, v)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sample_width)
        w.setframerate(sr)
        w.writeframes(buf.tobytes())
    return path


def _aligner(root: Path, **kw) -> qwen_aligner.Qwen3ForcedAligner:
    """Cheap Qwen aligner bound to a throwaway live (no model loaded)."""
    return qwen_aligner.Qwen3ForcedAligner(root, LIVE, **kw)


def _request(text: str = "hello world", language=None, granularity=None,
             range_id: str = "r0000", audio_path: Path = None,
             range_start: float = 0.0, range_end: float = 10.0) -> AlignRequest:
    if audio_path is None:
        audio_path = Path("nonexistent-range.wav")
    return AlignRequest(
        range_id=range_id,
        audio_path=Path(audio_path),
        range_start=range_start,
        range_end=range_end,
        text=text,
        language=language,
        granularity=granularity,
    )


class _CountingAligner(FakeForcedAligner):
    """FakeForcedAligner that counts ``align`` calls (to prove no re-run)."""

    def __init__(self):
        self.calls = 0

    def align(self, request):
        self.calls += 1
        return super().align(request)


# --- 1. language code / name resolution --------------------------------------
def test_language_code_and_name_resolution():
    # ISO codes -> full names.
    assert qwen_aligner.resolve_language("en") == "English"
    assert qwen_aligner.resolve_language("ZH") == "Chinese"   # case-insensitive
    assert qwen_aligner.resolve_language("ja") == "Japanese"
    # Full names pass through (any case).
    assert qwen_aligner.resolve_language("English") == "English"
    assert qwen_aligner.resolve_language("english") == "English"
    assert qwen_aligner.resolve_language("German") == "German"
    # Missing / empty -> None (align with the default tokenizer).
    assert qwen_aligner.resolve_language(None) is None
    assert qwen_aligner.resolve_language("") is None
    assert qwen_aligner.resolve_language("   ") is None


# --- 2. unsupported language error ------------------------------------------
def test_unsupported_language_error():
    for bad in ("Klingon", "xx", "gibberish"):
        raised = False
        try:
            qwen_aligner.resolve_language(bad)
        except ValueError:
            raised = True
        assert raised, f"{bad!r} should raise ValueError"
    # The error is a ValueError (not an opaque crash) and the message is actionable.
    try:
        qwen_aligner.resolve_language("Klingon")
    except ValueError as e:
        assert "supported" in str(e).lower()


# --- 3. granularity behavior -------------------------------------------------
def test_granularity_behavior():
    g = qwen_aligner.granularity_tokens
    # "auto" / None -> pass transcript unchanged (None).
    assert g("hello world", None, "English") is None
    assert g("hello world", "auto", "English") is None
    # "word" on a space-delimited script -> natural word split (None).
    assert g("hello world", "word", "English") is None
    # "char" -> one token per character, whitespace dropped.
    assert g("hi there", "char", "English") == "h i t h e r e"
    assert g("AB", "char", None) == "A B"
    # granularity matching is case-insensitive.
    assert g("hi", "CHAR", "English") == "h i"
    # invalid granularity -> ValueError.
    raised = False
    try:
        g("hello", "sentence", "English")
    except ValueError:
        raised = True
    assert raised


# --- 4. normalize normal output ----------------------------------------------
def test_normalize_normal_output():
    aligner = _aligner(Path("."))
    raw = {
        "segments": [
            {"begin_ms": 0, "end_ms": 500, "text": "a"},
            {"begin_ms": 500, "end_ms": 1500, "text": "b"},
        ]
    }
    segs = aligner.normalize(raw)
    assert segs == [
        {"start": 0.0, "end": 0.5, "text": "a"},
        {"start": 0.5, "end": 1.5, "text": "b"},
    ]
    # Values are floats (seconds), ms/1000.
    assert all(isinstance(s["start"], float) and isinstance(s["end"], float)
               for s in segs)


# --- 5. normalize empty output -----------------------------------------------
def test_normalize_empty_output():
    aligner = _aligner(Path("."))
    assert aligner.normalize({"segments": []}) == []
    assert aligner.normalize({}) == []  # no segments key -> no segments


# --- 6. empty transcript skips the model call --------------------------------
def test_empty_transcript_skips_model_call():
    root = Path(".")
    aligner = _aligner(root)

    def boom():
        raise AssertionError("the model must not load for an empty transcript")

    aligner._load = boom  # sentinel: raises if alignment reaches the model
    req = _request(text="", language="en", audio_path=Path("does-not-exist.wav"))
    raw = aligner.align(req)
    assert raw["skipped"] == "empty_transcription"
    assert raw["units"] == 0
    assert raw["segments"] == []


# --- 7. range-relative timestamps --------------------------------------------
def test_relative_timestamps():
    # normalize emits range-RELATIVE seconds -- it never sees range.start, so it
    # cannot (and does not) offset by it. The orchestrator adds r.start later.
    aligner = _aligner(Path("."))
    raw = {"segments": [{"begin_ms": 1000, "end_ms": 2000, "text": "x"}]}
    segs = aligner.normalize(raw)
    assert segs == [{"start": 1.0, "end": 2.0, "text": "x"}]
    # Not shifted to an absolute base (would be 11.0 / 12.0 for a 10s-start range).
    assert segs[0]["start"] == 1.0, "normalize must stay range-relative"


# --- 8. language propagation --------------------------------------------------
def test_language_propagation():
    # Constructor default applies when the request carries no language.
    a = _aligner(Path("."), language="en")
    assert a.align(_request(text="", language=None))["language"] == "English"

    # A request-level language overrides the constructor default.
    b = _aligner(Path("."), language="fr")
    assert b.align(_request(text="", language="en"))["language"] == "English"
    assert b.align(_request(text="", language="en"))["requested_language"] == "en"

    # Neither set -> None (align with the default tokenizer).
    c = _aligner(Path("."), language=None)
    assert c.align(_request(text="", language=None))["language"] is None


# --- 9. char granularity transcript shaping -----------------------------------
def test_char_granularity_transcript_shaping():
    g = qwen_aligner.granularity_tokens
    # Every character becomes its own token; runs of whitespace collapse.
    assert g("hi there", "char", None) == "h i t h e r e"
    assert g("  spaced   out  ", "char", "English") == "s p a c e d o u t"
    # Mixed alnum is fine at char granularity (only word is CJK-restricted).
    assert g("a1 b2", "char", None) == "a 1 b 2"


# --- 10. CJK word granularity rejection ---------------------------------------
def test_cjk_word_granularity_rejection():
    g = qwen_aligner.granularity_tokens
    # CJK detection.
    assert qwen_aligner.has_cjk("你好") is True
    assert qwen_aligner.has_cjk("hello") is False
    assert qwen_aligner.has_cjk("こんにちは") is True  # kana
    # word granularity is refused for char-level scripts (raised, not degraded).
    for text in ("你好世界", "hello 世界"):
        raised = False
        try:
            g(text, "word", "Chinese")
        except ValueError:
            raised = True
        assert raised, f"{text!r} + word should raise ValueError"
    # ... but char granularity is still allowed for the same CJK text.
    assert g("你好", "char", "Chinese") == "你 好"


# --- 11. missing WAV error ----------------------------------------------------
def test_missing_wav_error():
    aligner = _aligner(Path("."))
    req = _request(text="hello world", language="en",
                   audio_path=Path("no-such-range.wav"))
    raised = False
    try:
        aligner.align(req)
    except FileNotFoundError:
        raised = True
    assert raised, "missing extracted WAV must raise FileNotFoundError"


# --- 12. oversized audio duration rejection -----------------------------------
def test_oversized_audio_duration_rejection():
    from app.asr.wav import LoadedAudio

    root = Path(".")
    aligner = _aligner(root, max_seconds=10.0)
    wav_path = Path("oversized.wav")
    wav_path.touch()  # must exist so the existence check passes

    # Patch load_wav to report a 60s clip (60 > max_seconds 10s).
    fake = LoadedAudio(path=wav_path, sample_rate=16000, channels=1,
                       sample_width=2, n_frames=16000 * 60, pcm=b"")
    orig = qwen_aligner.wav.load_wav
    qwen_aligner.wav.load_wav = lambda p: fake
    try:
        raised = False
        try:
            aligner.align(_request(text="hello", language="en", audio_path=wav_path))
        except ValueError:
            raised = True
        assert raised, "oversized audio must raise ValueError, never truncate"
    finally:
        qwen_aligner.wav.load_wav = orig
        if wav_path.exists():
            wav_path.unlink()


# --- 13. no invented timestamps / no padding ----------------------------------
def test_no_invented_timestamps_no_padding():
    aligner = _aligner(Path("."))
    # normalize must reproduce exactly what the raw carries -- one in, one out,
    # in order, with identical values. No segments are inserted to "fill" a range.
    raw = {"segments": [{"begin_ms": 120, "end_ms": 480, "text": "only"}]}
    segs = aligner.normalize(raw)
    assert len(segs) == 1
    assert segs[0] == {"start": 0.12, "end": 0.48, "text": "only"}
    # A model that returns fewer timestamps than tokens yields fewer segments.
    raw2 = {"segments": [
        {"begin_ms": 0, "end_ms": 100, "text": "a"},
        {"begin_ms": 100, "end_ms": 200, "text": "b"},
    ]}
    assert len(aligner.normalize(raw2)) == 2
    # An empty result stays empty (no filler/default segment).
    assert aligner.normalize({"segments": []}) == []


# --- 14. integration writes absolute timestamps -------------------------------
def test_integration_writes_absolute_timestamps(tmp_path):
    ranges = [ASRRange("r0001", 10.0, 20.0)]  # 10s range starting at t=10
    text_provider = lambda root, live_id, rid: {"text": "one two three", "language": "en"}

    result = run_alignment(tmp_path, LIVE, FakeForcedAligner(),
                           ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert result.ok and result.aligned == 1

    segs = read_alignments(tmp_path, LIVE)
    assert len(segs) == 3
    # Absolute: the first segment starts at range.start (10.0), not 0.0.
    assert segs[0]["start"] == 10.0
    assert segs[0]["range_id"] == "r0001"
    # The last segment ends at range.end (20.0).
    assert segs[-1]["end"] == 20.0
    # Each record carries its absolute start/end in seconds.
    assert all(10.0 <= s["start"] < s["end"] <= 20.0 for s in segs)


# --- 15. resume skips completed ranges ----------------------------------------
def test_resume_skips_completed_ranges(tmp_path):
    ranges = [ASRRange("r0001", 10.0, 20.0), ASRRange("r0002", 30.0, 40.0)]
    text_provider = lambda root, live_id, rid: {"text": "alpha beta", "language": "en"}

    first = run_alignment(tmp_path, LIVE, _CountingAligner(),
                          ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert first.ok and first.aligned == 2 and first.skipped_done == 0

    # A fresh resume pass: both ranges are already done -> skipped, aligner never runs.
    counting = _CountingAligner()
    second = run_alignment(tmp_path, LIVE, counting,
                           ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert second.skipped_done == 2
    assert second.aligned == 0
    assert counting.calls == 0, "completed ranges must not re-run the aligner"
    # The alignments file is untouched (no duplicates appended).
    assert len(read_alignments(tmp_path, LIVE)) == 4  # 2 ranges x 2 tokens


# --- 16. failed range is recorded and retried ---------------------------------
def test_failed_range_recorded_and_retried(tmp_path):
    ranges = [ASRRange("r0001", 0.0, 5.0), ASRRange("r0002", 10.0, 15.0)]
    text_provider = lambda root, live_id, rid: {"text": "hi there", "language": "en"}

    class FlakyAligner(FakeForcedAligner):
        def __init__(self, fail_once):
            self._fail_once = fail_once
            self._tried = set()

        def align(self, request):
            if (self._fail_once and request.range_id == "r0002"
                    and request.range_id not in self._tried):
                self._tried.add(request.range_id)
                raise RuntimeError("simulated transient failure")
            return super().align(request)

    flaky = FlakyAligner(fail_once=True)
    first = run_alignment(tmp_path, LIVE, flaky,
                          ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert first.failed == 1 and first.ok is False
    # The failed range is recorded as an error; the good range is done.
    status = read_aligned_status(tmp_path, LIVE)
    assert status["r0002"]["status"] == "error"
    assert status["r0001"]["status"] == "done"

    # Retry with a healthy aligner: the failed range is retried, the done one skipped.
    retry = run_alignment(tmp_path, LIVE, FakeForcedAligner(),
                          ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert retry.failed == 0 and retry.ok
    assert retry.skipped_done == 1   # r0001
    assert retry.aligned == 1        # r0002 retried
    assert read_aligned_status(tmp_path, LIVE)["r0002"]["status"] == "done"
    # Both ranges now have alignments (2 ranges x 2 tokens).
    assert len(read_alignments(tmp_path, LIVE)) == 4


# --- 17. force reruns completed ranges ----------------------------------------
def test_force_reruns_completed_ranges(tmp_path):
    ranges = [ASRRange("r0001", 0.0, 5.0), ASRRange("r0002", 10.0, 15.0)]
    text_provider = lambda root, live_id, rid: {"text": "lorem ipsum", "language": "en"}

    run_alignment(tmp_path, LIVE, FakeForcedAligner(),
                  ranges=ranges, audio_dir=tmp_path, text_provider=text_provider)
    assert read_aligned_status(tmp_path, LIVE)["r0001"]["status"] == "done"

    # force=True: everything is re-run from scratch (no skips), even when done.
    counting = _CountingAligner()
    forced = run_alignment(tmp_path, LIVE, counting,
                           ranges=ranges, audio_dir=tmp_path, text_provider=text_provider,
                           force=True)
    assert forced.aligned == 2
    assert forced.skipped_done == 0
    assert counting.calls == 2, "force must re-run every range"
    # No duplicate segment lines are appended for an already-aligned range.
    assert len(read_alignments(tmp_path, LIVE)) == 4


# --- 18. Qwen connector smoke test (no real inference) -------------------------
def test_qwen_connector_smoke(tmp_path):
    """The Qwen connector drives the expected processor/model wiring.

    A real :class:`Qwen3ForcedAligner` (with ``_load`` mocked) is handed to
    :func:`run_alignment` -- the same orchestrator
    ``run_alignment_from_qwen`` wraps -- and every object used *after*
    ``_load`` (the lazy ``numpy`` / ``torch`` imports and the processor /
    model) is faked, so the test runs in the base Python environment with no
    ML stack and no weights.
    """
    # ---- fake numpy (align imports `numpy as np` and calls np.asarray) ------
    fake_np = types.ModuleType("numpy")

    def _asarray(obj, dtype=None):
        return obj

    fake_np.asarray = _asarray
    fake_np.float32 = "float32"

    # ---- fake torch (align imports torch and uses torch.no_grad) ------------
    fake_torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_torch.no_grad = lambda: _NoGrad()

    # ---- fake model output / model ------------------------------------------
    class _Out:
        logits = [0.1, 0.2, 0.3]

    class _Model:
        device = "cpu"
        config = types.SimpleNamespace(timestamp_token_id=1234)

        def __call__(self, **kwargs):
            return _Out()

        def eval(self):
            return self

    model = _Model()

    # ---- fake processor: exercises the documented forced-aligner path -------
    class _Processor:
        timestamp_segment_time = 0.1

        def prepare_forced_aligner_inputs(self, audio, transcript, language,
                                          sampling_rate, return_tensors="pt"):
            assert return_tensors == "pt"
            return {"input_ids": [1, 2, 3]}, [["one", "two"]]

        def decode_forced_alignment(self, logits, input_ids, word_lists,
                                    timestamp_token_id):
            assert timestamp_token_id == 1234  # model.config.timestamp_token_id
            return [[
                {"text": "one", "start_time": 0.0, "end_time": 0.5},
                {"text": "two", "start_time": 0.5, "end_time": 1.25},
            ]]

    processor = _Processor()

    # A real, small 16-bit WAV so load_wav / to_mono_float succeed for real.
    wav_path = _make_wav(tmp_path / "r0001.wav", seconds=2.0)

    aligner = qwen_aligner.Qwen3ForcedAligner(
        tmp_path, LIVE, audio_dir=tmp_path, language="en"
    )
    aligner._load = lambda: (processor, model)  # the seam: no real weights

    # Inject the fakes only if the real libs are absent (base env).
    installed = {m: m in sys.modules for m in ("numpy", "torch")}
    saved = {m: sys.modules.get(m) for m in ("numpy", "torch")}
    sys.modules["numpy"] = fake_np
    sys.modules["torch"] = fake_torch
    try:
        ranges = [ASRRange("r0001", 0.0, 2.0)]
        text_provider = lambda root, live_id, rid: {"text": "one two", "language": "en"}
        result = run_alignment(
            tmp_path, LIVE, aligner,
            ranges=ranges, audio_dir=tmp_path,
            text_provider=text_provider,
        )
    finally:
        for m in ("numpy", "torch"):
            if installed[m]:
                sys.modules[m] = saved[m]
            else:
                sys.modules.pop(m, None)

    assert result.ok and result.aligned == 1, f"connector failed: {result.errors}"

    # The raw the connector persisted is the Qwen backend's native dict.
    raw = read_aligned_raw(tmp_path, LIVE, "r0001")
    assert raw["backend"] == "qwen3-forced-aligner"
    assert raw["units"] == 2            # tokens from the processor
    assert raw["aligned_units"] == 2    # timestamps the model returned
    assert raw["segments"] == [
        {"begin_ms": 0, "end_ms": 500, "text": "one"},
        {"begin_ms": 500, "end_ms": 1250, "text": "two"},
    ]

    # ... and the orchestrator turned them into absolute (range-relative here,
    # since r0001 starts at 0) segments in alignments.jsonl.
    segs = read_alignments(tmp_path, LIVE)
    assert len(segs) == 2
    assert segs[0] == {"range_id": "r0001", "index": 0, "start": 0.0,
                       "end": 0.5, "text": "one"}
    assert segs[1]["start"] == 0.5 and segs[1]["end"] == 1.25


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
