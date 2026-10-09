"""Qwen3-ASR production ASR backend (M3B).

The real-model counterpart of
:class:`~app.asr.reference_backend.ReferenceWavBackend`. It satisfies the same
frozen, model-agnostic :class:`~app.asr.backend.ASRBackend` contract
(``transcribe`` -> native raw dict; ``normalize`` -> range-relative segments)
so it is a drop-in for the frozen :func:`app.asr.runner.run_asr` pipeline with
**no changes to any existing module**.

Design notes
------------
* **Lazy, optional heavy dependencies.** ``torch`` / ``transformers`` /
  ``numpy`` are imported *inside methods only*. Importing this module is
  therefore safe in the plain project environment (no ML stack), which is why
  the existing test suite stays green without PyTorch installed.

* **Official Qwen3-ASR Transformers entry point.** The model is loaded as
  :class:`transformers.Qwen3ASRForConditionalGeneration` and each range is run
  through ``processor.apply_transcription_request(audio, language, prompt)`` ->
  ``model.generate`` -> ``processor.decode(..., return_format="parsed")``.
  That is the path documented by the ``Qwen/Qwen3-ASR-1.7B-hf`` checkpoint; it
  yields plain transcription text plus a detected ``language`` -- **no
  word/segment timestamps**.

* **No timestamps, no aligner.** The base model does not emit timestamp blocks
  (those require the separate ``Qwen3-ForcedAligner`` wrapper, which is
  deliberately out of scope here). The output is therefore represented as a
  **range-level transcript**: a single segment spanning the whole range carrying
  the transcription. No invented ``[HH:MM:SS,mmm ...]`` syntax is parsed.

* **Native raw output is kept verbatim.** ``transcribe`` returns a
  JSON-serializable dict containing the model's *full decoded output* (``text``)
  plus the parsed ``language`` / ``transcription``. The verbatim text is never
  mutated; the segment is a pure function of the parsed transcription.

* **Consumes the frozen M3A WAVs.** Audio is read with the frozen
  :mod:`app.asr.wav` adapter (``pcm_s16le`` -> mono floats in ``[-1, 1]``) and
  handed to the processor as a numpy float32 array at the WAV's own sample
  rate. No ``soundfile`` / ``librosa`` dependency is introduced.

* **Input location is resolved, not redesigned.** The frozen ``run_asr`` hands
  a backend an :class:`~app.asr.backend.AudioRef` carrying ``(start, end)`` but
  *no range id*, while M3A names its WAVs ``<range_id>.wav``. As in the
  reference backend, ``(round(start,3), round(end,3)) -> range_id`` is mapped
  from the persisted ``asr_ranges.json`` (written by ``run_asr`` *before* any
  ``transcribe`` call). No interface is changed.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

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

#: Default checkpoint (HF transformers layout, loaded by
#: ``Qwen3ASRForConditionalGeneration`` / ``AutoProcessor``).
DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"

#: Environment variable naming a local checkpoint directory (or any model id),
#: so an offline machine can point at shipped weights. Mirrors
#: ``BLIVE_QWEN_FORCED_ALIGNER_MODEL`` in :mod:`app.asr.qwen_aligner`.
MODEL_ENV_VAR = "BLIVE_ASR_MODEL"

#: Default context/hotword system prompt. ``None`` means "no system prompt" so
#: the model auto-detects the language and emits plain transcription. A caller
#: may pass hotwords / domain context here to bias the transcription.
DEFAULT_PROMPT: Optional[str] = None


class Qwen3ASRBackend(ASRBackend):
    """Real Qwen3-ASR backend over the frozen M3A per-range WAVs.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose ``processed/<live_id>/audio/`` to read.
        model: checkpoint id or local dir; when omitted it comes from
            :data:`MODEL_ENV_VAR`, else :data:`DEFAULT_MODEL_ID`. Weights are
            loaded lazily on the first ``transcribe`` call and cached on the
            instance.
        audio_dir: override the WAV directory (defaults to
            :func:`app.asr.audio.audio_dir`); mainly for tests.
        ranges: override the range index (a list of :class:`ASRRange`); when
            omitted the ranges are read lazily from ``asr_ranges.json``.
        device: ``"cuda"`` / ``"cpu"`` / a torch device string; default
            ``"cuda"`` when CUDA is available, else ``"cpu"``.
        dtype: torch dtype string (``"float16"`` / ``"bfloat16"`` /
            ``"float32"``); default ``"float16"`` on CUDA, ``"float32"`` on CPU.
        language: force the transcription language (a full name or ISO code);
            ``None`` lets the model auto-detect it and emit it in the output.
        prompt: optional system prompt for hotwords / domain context (default
            :data:`DEFAULT_PROMPT` == ``None``); this biases transcription and
            does **not** request timestamps.
        max_new_tokens: generation cap (default 2048).
        **gen_kwargs: forwarded to ``model.generate`` (e.g.
            ``temperature=0.0``).

    The constructor is cheap and side-effect free: no model load, no file
    reads, no heavy imports -- so the baseline test suite (plain Python, no
    torch) can import and even instantiate this class safely.
    """

    name = "qwen3-asr"

    def __init__(
        self,
        root,
        live_id,
        *,
        model: Optional[str] = None,
        audio_dir=None,
        ranges: Optional[List[ASRRange]] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = DEFAULT_PROMPT,
        max_new_tokens: int = 2048,
        **gen_kwargs,
    ):
        self._root = Path(root)
        self._live_id = str(live_id)
        self._audio_dir = (
            Path(audio_dir) if audio_dir is not None
            else audio.audio_dir(self._root, self._live_id)
        )
        self._model_id = model or os.environ.get(MODEL_ENV_VAR) or DEFAULT_MODEL_ID
        self._ranges_override = ranges
        self._device = device
        self._dtype = dtype
        self._language = language
        self._prompt = prompt
        self._max_new_tokens = int(max_new_tokens)
        self._gen_kwargs = gen_kwargs
        self._index_cache: Optional[dict] = None
        self._model = None
        self._processor = None

    # --- lazy model loading (heavy imports stay out of module scope) -------
    def _effective_device(self) -> str:
        if self._device:
            return self._device
        import torch  # lazy

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _effective_dtype(self, device: str):
        if self._dtype:
            return getattr(__import__("torch"), self._dtype)
        return "float16" if device.startswith("cuda") else "float32"

    def _load(self):
        """Load processor + model once; return ``(processor, model)``."""
        if self._model is not None:
            return self._processor, self._model
        try:
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        except ImportError as e:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "Qwen3ASRBackend requires the ML stack "
                "(transformers + torch). Install them in the dedicated "
                "ASR venv (.venv-asr) and rerun."
            ) from e
        device = self._effective_device()
        dtype = self._effective_dtype(device)
        logger.info(
            "loading Qwen3-ASR %s (device=%s dtype=%s) -- first call only",
            self._model_id, device, dtype,
        )
        processor = AutoProcessor.from_pretrained(self._model_id)
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            self._model_id,
            dtype=dtype,
            device_map=device,
        )
        model.eval()
        self._processor = processor
        self._model = model
        return processor, model

    # --- range resolution (input location; mirrors the reference backend) --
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

    # --- ASRBackend contract ----------------------------------------------
    def transcribe(self, audio_ref: AudioRef) -> dict:
        """Run Qwen3-ASR over the range's extracted WAV -> native raw dict.

        The frozen ``run_asr`` catches per-range exceptions and records an
        ``error`` status, so any failure here (missing WAV, model error,
        missing ML stack) is retryable on the next pass -- same resume
        semantics as every other backend.
        """
        rid = self._resolve_range_id(audio_ref)
        wav_path = self._wav_path(rid)
        if not wav_path.exists():
            raise FileNotFoundError(f"missing extracted WAV for range {rid}: {wav_path}")
        loaded = wav.load_wav(wav_path)
        if loaded.sample_width != 2:
            raise ValueError(
                f"range {rid}: only 16-bit PCM WAVs are supported "
                f"(got sample_width={loaded.sample_width})"
            )
        samples = wav.to_mono_float(loaded)

        import numpy as np  # lazy

        waveform = np.asarray(samples, dtype=np.float32)
        processor, model = self._load()

        # Official one-step entry point: builds the chat (optional system
        # prompt from `prompt`, user audio, assistant prefill), applies the
        # template, and tokenizes. `sampling_rate` is forwarded to the feature
        # extractor; M3A WAVs are already 16 kHz.
        inputs = processor.apply_transcription_request(
            audio=waveform,
            language=self._language,
            prompt=self._prompt,
            sampling_rate=loaded.sample_rate,
            return_tensors="pt",
        )
        import torch  # lazy

        def _to_model(v):
            if not hasattr(v, "to"):
                return v
            # The processor emits floating-point tensors (Whisper-style audio
            # ``input_features``) as float32, but the CUDA default loads the
            # model float16. Matching only the device left those float32 audio
            # features reaching the float16 audio-tower ``conv2d1`` and raising
            # "Input type (float) and bias type (c10::Half) should be the same".
            # Cast floating-point tensors to ``model.dtype``; integer/bool
            # tensors (attention masks, position ids) are only moved.
            if torch.is_tensor(v) and v.is_floating_point():
                return v.to(model.device, dtype=model.dtype)
            return v.to(model.device)

        model_inputs = {k: _to_model(v) for k, v in inputs.items()}
        gen_kwargs = {"max_new_tokens": self._max_new_tokens, **self._gen_kwargs}

        with torch.no_grad():
            out_ids = model.generate(**model_inputs, **gen_kwargs)
        if hasattr(out_ids, "sequences"):  # GenerateOutput wrapper
            out_ids = out_ids.sequences
        in_len = model_inputs["input_ids"].shape[1]
        generated = out_ids[:, in_len:]

        # Parsed output: {"language": ..., "transcription": ...}; also keep the
        # verbatim decoded text so the raw artifact is lossless.
        parsed = processor.decode(generated, return_format="parsed")
        if isinstance(parsed, (list, tuple)):
            parsed = parsed[0] if len(parsed) else {}
        raw_text = processor.decode(generated, return_format="raw")
        if isinstance(raw_text, (list, tuple)):
            raw_text = raw_text[0] if len(raw_text) else ""

        transcription = str(parsed.get("transcription") or "").strip()
        duration_ms = max(0, int(round(loaded.duration * 1000.0)))
        # The base model emits no timestamps, so the transcription is held as a
        # single range-level segment spanning the whole range.
        segments = (
            [{"begin_ms": 0, "end_ms": duration_ms, "text": transcription}]
            if transcription
            else []
        )
        return {
            "backend": self.name,
            "source": audio_ref.source,
            "range_id": rid,
            "model": self._model_id,
            "sample_rate": loaded.sample_rate,
            "channels": loaded.channels,
            "n_frames": loaded.n_frames,
            "duration_s": round(loaded.duration, 3),
            "language": parsed.get("language"),
            "text": str(raw_text).strip(),
            "transcription": transcription,
            "segments": segments,
        }

    def normalize(self, raw: dict) -> List[Segment]:
        """Convert the native raw dict to range-relative ``{start,end,text}``.

        Pure and deterministic (ms -> seconds); never re-runs the model, so a
        saved raw output re-normalizes for free on resume.
        """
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


def run_asr_from_qwen(
    root,
    live_id,
    *,
    force: bool = False,
    context_before: float = DEFAULT_CONTEXT_BEFORE,
    context_after: float = DEFAULT_CONTEXT_AFTER,
    merge_gap: float = DEFAULT_MERGE_GAP,
    **backend_kwargs,
) -> ASRRunResult:
    """M3B connector: run the frozen ``run_asr`` pipeline with Qwen3-ASR.

    Builds a :class:`Qwen3ASRBackend` bound to this live's extracted WAVs and
    hands it to the frozen :func:`app.asr.runner.run_asr`, so all raw /
    transcript / status persistence and resume semantics are handled by the
    existing, unchanged M3A code. ``backend_kwargs`` are forwarded to the
    backend constructor (e.g. ``model``, ``device``, ``language``,
    ``max_new_tokens``).
    """
    backend = Qwen3ASRBackend(root, live_id, **backend_kwargs)
    return run_asr(
        root,
        live_id,
        backend,
        context_before=context_before,
        context_after=context_after,
        merge_gap=merge_gap,
        force=force,
    )
