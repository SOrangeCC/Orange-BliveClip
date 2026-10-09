"""LLM adapter interface for optional semantic enrichment (M4).

Status: reserved seam, not in use. ``build_adapter`` accepts only ``"null"``, so
every production run of M4 uses :class:`NullLLMAdapter` and no LLM is contacted.
M4's review direction uses ``app.highlights.review.ReviewAdapter`` instead; that
interface is likewise unimplemented beyond the manual adapter.

This module defines the contract between the M4 pipeline and an optional
local LLM backend. It is deliberately minimal and can be extended later
without touching the scoring core.

Adapter interface
-----------------
A concrete adapter must implement the single method:

    analyze(candidate: dict, transcript: str | None) -> LLMAnalysis

LLMAnalysis is a frozen dataclass with fields:
    relevance: float   # 0-1, semantic relevance / topic quality
    novelty: float     # 0-1, how novel this moment is relative to surrounding context
    summary: str       # brief human-readable summary (may be empty)

Null adapter
------------
:class:`NullLLMAdapter` is the default. It returns zero scores and an empty
summary, making it safe to use when no LLM is configured.

Usage
-----
The scoring pipeline always produces a deterministic score from danmaku + ASR
signals. The LLM layer runs *after* scoring and may adjust the final ranking
if configured. The basic path (null LLM) is always functional.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class LLMAnalysis:
    """Output from an LLM adapter's analysis of one candidate."""
    relevance: float     # 0-1; semantic relevance / topic quality
    novelty: float       # 0-1; novelty vs surrounding context
    summary: str         # human-readable summary; empty if unavailable

    @staticmethod
    def zero() -> "LLMAnalysis":
        return LLMAnalysis(relevance=0.0, novelty=0.0, summary="")


class LLMAdapter(ABC):
    """Contract for an LLM-backed semantic enrichment layer."""

    name: str = "abstract"

    @abstractmethod
    def analyze(
        self,
        candidate: Dict[str, Any],
        transcript: Optional[str],
    ) -> LLMAnalysis:
        """Analyze one candidate and return a structured semantic assessment.

        Args:
            candidate: the scored M4 candidate dict (includes timing, scores).
            transcript: the concatenated ASR text for this candidate's span,
                or None if no transcript data exists.

        Returns an LLMAnalysis. Implementations should be robust: if the LLM
        is unavailable or returns malformed output, return LLMAnalysis.zero().
        """
        raise NotImplementedError


class NullLLMAdapter(LLMAdapter):
    """No-op adapter: always returns zero scores. Used when no LLM is configured."""

    name = "null"

    def analyze(
        self,
        candidate: Dict[str, Any],
        transcript: Optional[str],
    ) -> LLMAnalysis:
        return LLMAnalysis.zero()


# --- convenience -------------------------------------------------------------
def build_adapter(name: str = "null", **kwargs) -> LLMAdapter:
    """Resolve an adapter name to an instance.

    Currently only ``"null"`` is supported. Future names (e.g. ``"local"`` for
    a llama-server-backed adapter) can be added here without changing call sites.
    """
    if name == "null":
        return NullLLMAdapter()
    raise ValueError(f"unknown LLM adapter: {name!r}")
