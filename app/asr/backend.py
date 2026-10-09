"""A tiny, model-agnostic ASR backend interface (M3A).

The point of this module is to keep the rest of the pipeline (ranges,
persistence, resume) *completely independent of any specific ASR model*. The
business logic only ever talks to the :class:`ASRBackend` contract below; it
never imports or references Qwen3-ASR, FunASR, Whisper, or anything else.

A backend has exactly two responsibilities:

* ``transcribe(audio) -> raw``
    Run the model over one range of audio and return its *native* output as a
    JSON-serializable dict. This is the "raw ASR output" and is persisted
    verbatim (see :mod:`app.asr.transcript`).

* ``normalize(raw) -> [ {start, end, text}, ... ]``
    Convert a native raw dict into *range-relative* segments (seconds, relative
    to the start of the range). This step is cheap and deterministic and does
    NOT call the model -- which is what makes a saved raw output reusable on
    resume without re-running the model.

A real backend (e.g. Qwen3-ASR via FunASR) will be added in M3B. Until then,
:class:`FakeASRBackend` provides a deterministic, dependency-free implementation
so the whole pipeline (ranges -> persist -> resume) can be exercised and tested
without any model or audio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Union

# A segment of normalized text. ``start``/``end`` are range-relative seconds.
Segment = Dict[str, Union[float, str]]


@dataclass(frozen=True)
class AudioRef:
    """Identifies one contiguous span of audio to transcribe.

    ``source`` is an opaque string the backend uses to locate the audio (a file
    path, a stream id, ...). ``start``/``end`` are relative seconds within that
    source and delimit the span. The business logic never inspects these except
    to pass them through.
    """

    source: str
    start: float
    end: float


class ASRBackend(ABC):
    """The minimal contract every ASR implementation satisfies.

    Only two methods. No configuration knobs are part of the contract on purpose
    -- keep the abstraction tiny. Concrete backends can add their own
    constructor arguments for model paths / device / etc.
    """

    #: short stable identifier, e.g. "fake", "qwen3-asr"
    name: str = "abstract"

    @abstractmethod
    def transcribe(self, audio: AudioRef) -> dict:
        """Transcribe ``audio`` and return the model's *native* output (a dict).

        Implementations return whatever the model actually emits (text,
        word/segment timestamps, confidence, ...), keyed however that model
        prefers. It must be JSON-serializable so it can be persisted raw.
        """
        raise NotImplementedError

    @abstractmethod
    def normalize(self, raw: dict) -> List[Segment]:
        """Convert a native ``raw`` dict to range-relative ``{start,end,text}`` segments.

        Must be deterministic and must not re-run the model, so a persisted raw
        output can be re-normalized on resume for free.
        """
        raise NotImplementedError


class FakeASRBackend(ASRBackend):
    """Deterministic, dependency-free backend for testing the pipeline end-to-end.

    It emits a single segment spanning the whole range whose text is derived
    only from the audio times. Native output uses millisecond timestamps (like
    many real ASR models do); :meth:`normalize` converts them to seconds --
    exercising the raw -> normalized split without any model.
    """

    name = "fake"

    def transcribe(self, audio: AudioRef) -> dict:
        dur = max(0.0, audio.end - audio.start)
        begin_ms = 0
        end_ms = int(round(dur * 1000))
        text = f"[fake {audio.start:.1f}-{audio.end:.1f}]"
        return {
            "backend": self.name,
            "source": audio.source,
            "text": text,
            "segments": [
                {"begin_ms": begin_ms, "end_ms": end_ms, "text": text}
            ],
        }

    def normalize(self, raw: dict) -> List[Segment]:
        segs = []
        for seg in raw.get("segments", []):
            segs.append(
                {
                    "start": seg.get("begin_ms", 0) / 1000.0,
                    "end": seg.get("end_ms", 0) / 1000.0,
                    "text": seg.get("text", ""),
                }
            )
        return segs
