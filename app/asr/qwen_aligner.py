"""Qwen3-ForcedAligner production backend (forced alignment stage).

The real-model counterpart of :class:`~app.asr.aligner.FakeForcedAligner`. It
satisfies the model-agnostic :class:`~app.asr.aligner.ForcedAligner` contract
(``align`` -> native raw dict; ``normalize`` -> range-relative segments) so it is
a drop-in for :func:`app.asr.aligner.run_alignment` with **no changes to any
existing module** -- including the frozen M1/M2/M3A/M3B files.

Design notes
------------
* **A separate model, not an ASR mode.** Forced alignment is a *different*
  checkpoint (:data:`DEFAULT_MODEL_ID`) from the ASR model
  (``Qwen/Qwen3-ASR-1.7B-hf``). It does not transcribe; it takes audio + already
  confirmed text + (optionally) a language and returns one timestamp per token.
  Nothing here touches :mod:`app.asr.qwen_backend`.

* **Official Transformers-native interface.** There is no dedicated
  ``Qwen3ForcedAligner`` model family: the aligner pairs a token-classification
  head (:class:`transformers.Qwen3ASRForTokenClassification`) with the *same*
  processor as ASR (:class:`transformers.Qwen3ASRProcessor`), driven by three
  documented methods::

      inputs, word_lists = processor.prepare_forced_aligner_inputs(
          audio, transcript, language)
      logits = model(**inputs).logits
      items = processor.decode_forced_alignment(
          logits, inputs["input_ids"], word_lists,
          model.config.timestamp_token_id)

  ``items`` is ``list[list[{text, start_time, end_time}]]`` with **seconds**
  relative to the start of the audio handed in.

* **Timestamps come from the aligner, never from ASR.** If the model returns no
  (or fewer) timestamps than expected, that range simply yields fewer segments.
  No timestamp is ever estimated, interpolated, or copied from the ASR stage --
  see requirement: "Do not invent timestamps from ASR output."

* **Lazy, optional heavy dependencies.** ``torch`` / ``transformers`` / ``numpy``
  are imported *inside methods only*, and the constructor performs no model load,
  no file reads, and no env-var reads beyond resolving the checkpoint id. The
  plain (no-ML) test environment can import and even instantiate this class.

* **Device / dtype are not hard-coded.** No CUDA assumption anywhere: the device
  defaults to CUDA *if available*, else CPU, and the dtype defaults to float32
  on CPU (the checkpoint's native bfloat16 fails on CPU).

* **No silent downloads and no silent truncation.** A local checkpoint directory
  is loaded with ``local_files_only=True``. Inputs longer than the checkpoint's
  5-minute alignment window raise instead of being cut down, and unsupported
  languages raise instead of being silently re-tokenized.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

from . import audio, wav
from .aligner import (
    MAX_ALIGNMENT_SECONDS,
    AlignRequest,
    AlignmentRunResult,
    ForcedAligner,
    TextProvider,
    run_alignment,
)
from .backend import Segment
from .ranges import ASRRange

logger = logging.getLogger(__name__)

#: Default checkpoint (HF transformers layout, loaded by
#: ``Qwen3ASRForTokenClassification`` + ``AutoProcessor``).
DEFAULT_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B-hf"

#: Environment variable naming a local checkpoint directory (or any model id).
MODEL_ENV_VAR = "BLIVE_QWEN_FORCED_ALIGNER_MODEL"

#: Languages the ForcedAligner checkpoint supports (full names, exactly as
#: validated by ``FORCED_ALIGNER_LANGUAGES`` in the processor). Declared here so
#: that language handling works without importing ``transformers``.
ALIGNER_LANGUAGE_CODES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
}

#: Full language names accepted by the aligner.
ALIGNER_LANGUAGE_NAMES = frozenset(ALIGNER_LANGUAGE_CODES.values())

#: Japanese / Korean need optional third-party tokenizers (nagisa / soynlp). They
#: are NOT installed here; the backend surfaces the library's ImportError as a
#: clear, actionable error instead of silently tokenizing badly.
TOKENIZER_REQUIRED_LANGUAGES = {"Japanese", "Korean"}

#: Accepted ``granularity`` values. ``None`` == ``"auto"``.
GRANULARITIES = ("auto", "word", "char")

_CJK_RANGES = (
    (0x3400, 0x4DBF),    # CJK Ext A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0x3040, 0x30FF),    # Kana
    (0xAC00, 0xD7AF),    # Hangul syllables
    (0x20000, 0x2A6DF),  # CJK Ext B
)


def _is_cjk_char(ch: str) -> bool:
    """True for characters the aligner tokenizer emits individually."""
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def has_cjk(text: str) -> bool:
    """True when the text contains characters the aligner splits per-character."""
    return any(_is_cjk_char(c) for c in text)


def resolve_language(language: Optional[str]) -> Optional[str]:
    """Resolve a language hint to a full aligner-supported name.

    Accepts full names (``"English"``, ``"english"``) or ISO codes (``"en"``).
    Returns ``None`` -- meaning "no language hint", i.e. the aligner's default
    tokenizer -- when ``language`` is missing/empty.

    Raises:
        ValueError: if the language is recognized neither as an aligner language
            nor as any known code. The caller gets the supported list rather
            than an opaque failure from inside ``transformers``. The
            orchestrator records this per range and continues, so one
            unsupported range does not abort a live.
    """
    if language is None:
        return None
    raw = str(language).strip()
    if not raw:
        return None
    if raw in ALIGNER_LANGUAGE_NAMES:
        return raw
    lowered = raw.lower()
    if lowered in ALIGNER_LANGUAGE_CODES:
        return ALIGNER_LANGUAGE_CODES[lowered]
    titled = raw.title()
    if titled in ALIGNER_LANGUAGE_NAMES:
        return titled
    raise ValueError(
        f"language {raw!r} is not supported by the forced aligner "
        f"(supported: {sorted(ALIGNER_LANGUAGE_NAMES)}; codes: "
        f"{sorted(ALIGNER_LANGUAGE_CODES)}). Pass language=None to align with "
        f"the default tokenizer."
    )


def granularity_tokens(text: str, granularity: Optional[str], language: Optional[str]) -> Optional[str]:
    """Return the transcript to hand to the aligner for the requested granularity.

    The ForcedAligner API has **no** granularity switch: tokenization comes from
    ``processor.split_words_for_alignment`` and is language-driven (categories of
    characters such as in Japanese and Chinese are emitted individually,
    space-delimited scripts produce whole words). Granularity is therefore made
    configurable by *pre-shaping the transcript*, which the tokenizer reproduces
    exactly:

    * ``"auto"`` / ``None`` -> pass the transcript unchanged; granularity follows
      the language (char-level for languages which
      require character-level tokenization, word-level otherwise).
    * ``"char"`` -> pass every character separated by a space, so the tokenizer
      emits exactly one token per character for any language.
    * ``"word"`` -> the natural word-level split. Available for space-delimited
      scripts only: splitting Chinese/Japanese text into *words* needs a
      tokenizer the aligner interface does not expose, so this raises rather
      than silently degrading to character-level output.

    Returns ``None`` for ``"auto"`` (caller passes the original transcript).
    """
    gran = (granularity or "auto").strip().lower()
    if gran not in GRANULARITIES:
        raise ValueError(
            f"granularity {granularity!r} is invalid; expected one of "
            f"{list(GRANULARITIES)} or None."
        )
    if gran == "auto":
        return None
    if gran == "char":
        return " ".join(c for c in text if not c.isspace())
    # "word": only meaningful where the language already splits on whitespace.
    if has_cjk(text):
        raise ValueError(
            "granularity='word' is not available for text containing "
            "char-level scripts -- the ForcedAligner API exposes no word "
            "tokenizer for it. Use 'char' or 'auto'."
        )
    return None


class Qwen3ForcedAligner(ForcedAligner):
    """Real Qwen3-ForcedAligner over the frozen M3A per-range WAVs.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live whose ranges are being aligned (used only to default
            ``audio_dir``).
        model: checkpoint id or local dir. Defaults to the
            :data:`MODEL_ENV_VAR` env var when set, else :data:`DEFAULT_MODEL_ID`.
            Weights load lazily on the first real ``align`` call.
        audio_dir: override the WAV directory (defaults to
            :func:`app.asr.audio.audio_dir`); mainly for tests.
        ranges: optional :class:`ASRRange` override (unused by this backend
            itself -- alignment is driven by :class:`AlignRequest` -- accepted
            for symmetry with the ASR backends).
        device: ``"cuda"`` / ``"cpu"`` / a torch device string; default ``"cuda"``
            when CUDA is available, else ``"cpu"``. Nothing is hard-coded.
        dtype: torch dtype string (``"float16"`` / ``"bfloat16"`` /
            ``"float32"``); default ``"float16"`` on CUDA, ``"float32"`` on CPU.
        language: default language used when an :class:`AlignRequest` carries
            none (a full name or ISO code).
        granularity: default granularity used when a request carries none:
            ``"auto"`` (language-driven, the default), ``"word"``, or ``"char"``.
        max_seconds: alignment window cap (default
            :data:`~app.asr.aligner.MAX_ALIGNMENT_SECONDS` == 300 s). Inputs
            longer than this raise instead of being truncated.

    The constructor is cheap and side-effect free: no model load, no file or
    network access, no heavy imports.
    """

    name = "qwen3-forced-aligner"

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
        granularity: Optional[str] = None,
        max_seconds: Optional[float] = None,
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
        self._granularity = granularity
        self._max_seconds = (
            float(max_seconds) if max_seconds is not None else MAX_ALIGNMENT_SECONDS
        )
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
        # The checkpoint's native bfloat16 raises at runtime on CPU.
        return "float16" if device.startswith("cuda") else "float32"

    @staticmethod
    def _local_files_only(model_id: str) -> bool:
        """True when the checkpoint is an explicit local path.

        Requirement: never download silently. An explicitly configured local
        directory is therefore loaded with ``local_files_only=True`` so a
        missing file errors instead of reaching out to the network.
        """
        try:
            return Path(model_id).is_dir()
        except (OSError, ValueError):
            return False

    def _load(self):
        """Load processor + token-classification model once -> ``(proc, model)``."""
        if self._model is not None:
            return self._processor, self._model
        try:
            from transformers import AutoProcessor, Qwen3ASRForTokenClassification
        except ImportError as e:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "Qwen3ForcedAligner requires the ML stack "
                "(transformers + torch). Install them in the dedicated ASR "
                "venv (.venv-asr) and rerun."
            ) from e
        device = self._effective_device()
        dtype = self._effective_dtype(device)
        offline = self._local_files_only(self._model_id)
        logger.info(
            "loading Qwen3-ForcedAligner %s (device=%s dtype=%s "
            "local_files_only=%s) -- first call only",
            self._model_id, device, dtype, offline,
        )
        processor = AutoProcessor.from_pretrained(
            self._model_id, local_files_only=offline
        )
        model = Qwen3ASRForTokenClassification.from_pretrained(
            self._model_id,
            dtype=dtype,
            device_map=device,
            local_files_only=offline,
        )
        model.eval()
        self._processor = processor
        self._model = model
        return processor, model

    # --- ForcedAligner contract -------------------------------------------
    def align(self, request: AlignRequest) -> dict:
        """Align one range's confirmed text -> native raw dict.

        Steps: empty text short-circuits (no model call); the WAV is validated
        (exists, 16-bit PCM) and its duration checked against the alignment
        window **before** any model work (never truncated); the language and
        granularity are resolved and validated; then the aligner runs and its
        timestamps -- and nothing else -- become the segments.
        """
        transcript = str(request.text or "").strip()
        duration_s = round(max(0.0, request.range_end - request.range_start), 3)
        language = resolve_language(
            request.language if request.language is not None else self._language
        )
        granularity = request.granularity or self._granularity
        shaped = granularity_tokens(transcript, granularity, language)

        base = {
            "backend": self.name,
            "range_id": request.range_id,
            "model": self._model_id,
            "range_start": request.range_start,
            "range_end": request.range_end,
            "duration_s": duration_s,
            "requested_language": request.language,
            "language": language,
            "granularity": granularity or "auto",
            "text": transcript,
            "max_seconds": self._max_seconds,
            "segments": [],
        }

        # Empty / whitespace-only transcription: nothing to align. Not an error,
        # and no model call is made.
        if not transcript:
            base.update({"skipped": "empty_transcription", "units": 0})
            return base

        if language in TOKENIZER_REQUIRED_LANGUAGES:
            # Surface the optional-tokenizer requirement as a clear, actionable
            # error rather than letting an ImportError escape from deep inside
            # transformers (nagisa / soynlp are not installed in this env).
            import importlib.util

            required = "nagisa" if language == "Japanese" else "soynlp"
            if importlib.util.find_spec(required) is None:
                raise ImportError(
                    f"{language} forced alignment requires the `{required}` "
                    f"package, which is not installed. Install it in the "
                    f"dedicated ASR venv, or align with language=None."
                )

        wav_path = Path(request.audio_path)
        if not wav_path.exists():
            raise FileNotFoundError(
                f"missing extracted WAV for range {request.range_id}: {wav_path}"
            )
        loaded = wav.load_wav(wav_path)
        if loaded.sample_width != 2:
            raise ValueError(
                f"range {request.range_id}: only 16-bit PCM WAVs are supported "
                f"(got sample_width={loaded.sample_width})"
            )

        # Requirement: validate the model's maximum supported input duration and
        # fail clearly. Never truncate the audio or the text.
        if loaded.duration > self._max_seconds:
            raise ValueError(
                f"range {request.range_id}: audio is {loaded.duration:.3f}s, "
                f"which exceeds the ForcedAligner's maximum supported input "
                f"duration of {self._max_seconds:.3f}s. Split the range into "
                f"shorter windows instead of truncating."
            )

        samples = wav.to_mono_float(loaded)
        import numpy as np  # lazy

        waveform = np.asarray(samples, dtype=np.float32)
        processor, model = self._load()

        transcript_for_model = shaped if shaped is not None else transcript
        inputs, word_lists = processor.prepare_forced_aligner_inputs(
            audio=waveform,
            transcript=transcript_for_model,
            language=language,
            sampling_rate=loaded.sample_rate,
            return_tensors="pt",
        )
        model_inputs = {
            k: (v.to(model.device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }
        import torch  # lazy

        with torch.no_grad():
            logits = model(**model_inputs).logits

        items = processor.decode_forced_alignment(
            logits,
            model_inputs["input_ids"],
            word_lists,
            model.config.timestamp_token_id,
        )
        items = items[0] if items else []

        # Native items are (text, start_time, end_time) in seconds, relative to
        # the start of this range's audio. Convert to the project's ms-based raw
        # convention (matching the frozen ASR raw shape) and leak no Qwen object.
        segments = [
            {
                "begin_ms": int(round(float(it.get("start_time", 0.0)) * 1000.0)),
                "end_ms": int(round(float(it.get("end_time", 0.0)) * 1000.0)),
                "text": str(it.get("text", "")),
            }
            for it in items
        ]

        base.update(
            {
                "sample_rate": loaded.sample_rate,
                "channels": loaded.channels,
                "n_frames": loaded.n_frames,
                "duration_s": round(loaded.duration, 3),
                "timestamp_segment_time": getattr(
                    processor, "timestamp_segment_time", None
                ),
                "units": len(word_lists[0]) if word_lists else 0,
                "aligned_units": len(segments),
                "segments": segments,
            }
        )
        if len(segments) != base["units"]:
            logger.warning(
                "range %s: aligner returned %d timestamps for %d tokens",
                request.range_id, len(segments), base["units"],
            )
        return base

    def normalize(self, raw: dict) -> List[Segment]:
        """Convert the native raw dict to range-relative ``{start,end,text}``.

        Pure and deterministic (ms -> seconds). Never re-runs the model, so a
        saved raw re-normalizes for free on resume -- same split as the frozen
        ASR backends.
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


def run_alignment_from_qwen(
    root,
    live_id,
    *,
    force: bool = False,
    ranges: Optional[List[ASRRange]] = None,
    audio_dir=None,
    text_provider: Optional[TextProvider] = None,
    **backend_kwargs,
) -> AlignmentRunResult:
    """Connector: run :func:`app.asr.aligner.run_alignment` with Qwen3-ForcedAligner.

    Builds a :class:`Qwen3ForcedAligner` bound to this live's extracted WAVs and
    hands it to the model-agnostic orchestrator, so all raw / alignment /
    status persistence and resume semantics are handled by
    :mod:`app.asr.aligner`. ``backend_kwargs`` are forwarded to the backend
    constructor (e.g. ``model``, ``device``, ``language``, ``granularity``).
    """
    aligner = Qwen3ForcedAligner(root, live_id, **backend_kwargs)
    return run_alignment(
        root,
        live_id,
        aligner,
        ranges=ranges,
        audio_dir=audio_dir,
        text_provider=text_provider,
        force=force,
    )
