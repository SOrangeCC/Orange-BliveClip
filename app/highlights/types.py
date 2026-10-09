"""Data types for M4 highlight candidates.

All times are relative seconds (same base as M2/M3B). Each HighlightCandidate
extends the M2 Candidate with ASR signals and a composite score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ScoreBreakdown:
    danmaku: float       # normalized M2 burst score (0-1)
    transcript: float   # normalized ASR word density (0-1)
    concentration: float  # normalized lexical diversity (0-1)
    total: float        # weighted sum, clamped to [0, 1]

    def to_dict(self) -> dict:
        return {
            "danmaku": round(self.danmaku, 4),
            "transcript": round(self.transcript, 4),
            "concentration": round(self.concentration, 4),
            "total": round(self.total, 4),
        }


@dataclass
class HighlightCandidate:
    """One candidate highlight, suitable for downstream clipping.

    Fields that come from M2 candidates are preserved verbatim so the
    clipping stage can trace back to the original danmaku signal.
    """

    # --- identity ---
    live_id: str
    rank: int                     # 1-based position after sorting by score

    # --- timing (from M2 Candidate) ---
    start: float
    end: float
    duration: float

    # --- M2 danmaku signals ---
    peak_count: int              # max danmaku count in burst windows
    peak_ratio: float            # peak_count / baseline
    total_count: int             # total danmaku in burst windows
    danmaku_score: float         # M2's own burst score (0-1)

    # --- ASR / transcript signals (None when no M3B data) ---
    transcript_text: Optional[str] = None   # concatenated text in [start, end]
    word_count: int = 0
    unique_word_count: int = 0

    # --- composite score ---
    breakdown: ScoreBreakdown = field(default_factory=ScoreBreakdown)

    def to_dict(self) -> dict:
        return {
            "live_id": self.live_id,
            "rank": self.rank,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "peak_count": self.peak_count,
            "peak_ratio": round(self.peak_ratio, 4),
            "total_count": self.total_count,
            "danmaku_score": round(self.danmaku_score, 4),
            "transcript_text": self.transcript_text,
            "word_count": self.word_count,
            "unique_word_count": self.unique_word_count,
            "score_breakdown": self.breakdown.to_dict(),
        }


# --- helper constructors -----------------------------------------------------

def from_m2_candidate(live_id: str, cand: Any, rank: int, score_breakdown: ScoreBreakdown) -> HighlightCandidate:
    """Build a HighlightCandidate from a raw M2 Candidate dict."""
    return HighlightCandidate(
        live_id=live_id,
        rank=rank,
        start=float(cand["start"]),
        end=float(cand["end"]),
        duration=float(cand["duration"]),
        peak_count=int(cand["peak_count"]),
        peak_ratio=float(cand["peak_ratio"]),
        total_count=int(cand["total_count"]),
        danmaku_score=float(cand["score"]),
        breakdown=score_breakdown,
    )
