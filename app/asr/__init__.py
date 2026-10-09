"""Candidate-driven ASR infrastructure (M3A).

Turns M2 highlight candidates into ASR transcription ranges, runs them through
a pluggable, model-agnostic :class:`~app.asr.backend.ASRBackend`, and persists
the results as an intermediate ranges artifact plus a normalized transcript
store that later milestones (LLM analysis, precise clip boundaries, subtitle
generation) reuse.

M3A is *infrastructure only*: it ships a deterministic, dependency-free
:class:`~app.asr.backend.FakeASRBackend` so the whole pipeline (ranges ->
persist -> resume) is testable without any ASR model or audio. A real backend
(e.g. Qwen3-ASR) is a M3B concern and is not imported here.

No external packages; pure standard library.
"""

from .ranges import (
    ASRRange,
    build_ranges,
    DEFAULT_CONTEXT_BEFORE,
    DEFAULT_CONTEXT_AFTER,
    DEFAULT_MERGE_GAP,
)
from .backend import ASRBackend, FakeASRBackend, AudioRef
from .runner import run_asr, ASRRunResult
from . import transcript

__all__ = [
    "ASRRange",
    "build_ranges",
    "DEFAULT_CONTEXT_BEFORE",
    "DEFAULT_CONTEXT_AFTER",
    "DEFAULT_MERGE_GAP",
    "ASRBackend",
    "FakeASRBackend",
    "AudioRef",
    "run_asr",
    "ASRRunResult",
    "transcript",
]
