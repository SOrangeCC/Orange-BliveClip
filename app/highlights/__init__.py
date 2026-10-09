"""M4: highlight evidence, machine pre-ranking and manual review.

M4 takes the already-available M2 danmaku analysis signals and M3B ASR
transcripts and produces structured, ranked highlight candidates, then a
review package a human decides on. The human selection
(`reviewed_highlights.json`) is what the downstream clipping stage consumes.

Pipeline
--------
M2 candidates.json  ──┐
                       ├──► scorer ──► ranked candidates ──► review package ──► human decision
M3B transcripts.jsonl ┘

Current mode is MANUAL: the machine score is pre-ranking and evidence, never
the final judgement. `ReviewAdapter` reserves the interface for a future
automated reviewer; only `ManualReviewAdapter` is implemented, so nothing here
calls an LLM. `app.highlights.llm` is an unused seam whose sole live
implementation is `NullLLMAdapter`.

Deterministic scoring formula
-----------------------------
score = (0.45 * norm_danmaku) + (0.35 * norm_transcript_density) + (0.20 * norm_temporal_concentration)
clamped to [0, 1]

Where:
  norm_danmaku              = existing M2 burst score (0–1)
  norm_transcript_density   = min(1, latin_units / TARGET_WORDS
                                      + cjk_units / TARGET_CJK_UNITS)
                              TARGET_WORDS = 100, TARGET_CJK_UNITS = 1500
                              ("unit" = text unit; one character for CJK scripts)
  norm_temporal_concentration = min(1, (unique_units / total_units) * concentration_boost)
                              concentration_boost = 2.0

This keeps danmaku signal dominant (45%) while giving ASR meaningful
influence (35%) and rewarding tight, focused moments (20%). Density measures
how much text is present and is explicitly *not* the definition of a highlight.
"""

from __future__ import annotations

from .types import HighlightCandidate, ScoreBreakdown
from .scorer import score_candidates as score_highlights
from .pipeline import run_highlights, highlights_path

__all__ = [
    "HighlightCandidate",
    "ScoreBreakdown",
    "score_highlights",
    "run_highlights",
    "highlights_path",
]
