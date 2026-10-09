"""Deterministic scoring of M4 highlight candidates (M4).

Given M2 candidates and M3B transcripts, produces ranked HighlightCandidates
with a reproducible composite score.

Scoring formula (fully deterministic):
    score = (0.45 * norm_danmaku) + (0.35 * norm_transcript) + (0.20 * norm_concentration)
    clamped to [0, 1]

Components:
  norm_danmaku        = danmaku_score (0-1), already computed by M2
  norm_transcript     = min(1.0, latin_units / TARGET_WORDS
                                   + cjk_units / TARGET_CJK_UNITS)
                      TARGET_WORDS = 100, TARGET_CJK_UNITS = 1500
  norm_concentration  = min(1.0, (unique_words / max(word_count,1)) * CONC_BOOST)
                      CONC_BOOST = 2.0

The concentration term rewards candidates where the transcript uses a diverse
vocabulary (low repetition), which tends to indicate genuine speech rather
than sustained noise or repeated phrases.

``word`` means *text unit*, not whitespace token (see :func:`_word_stats`):
CJK scripts are written without spaces, so splitting on whitespace alone would
rate a 1600-character Chinese transcript as 1 word and silence the density
feature entirely. Because a CJK unit is a character rather than a word, CJK
units are normalized against their own ceiling (see :data:`TARGET_CJK_UNITS`);
otherwise every real Chinese transcript saturates density at 1.0.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

# Scoring weights (sum to 1.0)
_WEIGHT_DANMAKU = 0.45
_WEIGHT_TRANSCRIPT = 0.35
_WEIGHT_CONCENTRATION = 0.20

# Normalization anchors
TARGET_WORDS = 100.0   # word count at which transcript signal maxes out
CONC_BOOST = 2.0       # multiplies the unique/total ratio before clamping

# Density ceiling for character-script units, kept separate from TARGET_WORDS.
# A CJK unit is one character, and real ASR hands the scorer a whole range of
# continuous speech per candidate (minutes, not seconds), so the 100-word
# anchor is satisfied almost immediately and every backed candidate lands on
# 1.0. Counting CJK in word-equivalents instead (~1.7 characters per Chinese
# word => ~170 units) expresses the same *amount of speech* but leaves no
# headroom at range scale, so the CJK ceiling is set on a time scale: sustained
# Mandarin runs at roughly 300 characters/minute, making 1500 character-units
# about five minutes of continuous speech. The value is a fixed convention, not
# a statistic of any corpus, and it preserves the original question -- how much
# transcript text is present -- without boosting one stream over another.
TARGET_CJK_UNITS = 1500.0

# Scripts that are not word-delimited by whitespace: Han ideographs and the
# Japanese kana. Korean is deliberately absent -- Hangul syllables are written
# space-separated like Latin words, so the whitespace path already counts them.
_CJK_RANGES: Tuple[Tuple[int, int], ...] = (
    (0x3040, 0x30FF),    # Hiragana + Katakana
    (0x3400, 0x4DBF),    # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0x20000, 0x2FA1F),  # CJK Unified Ideographs Extensions B-F
)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


def _is_letter_or_digit(ch: str) -> bool:
    """True for letters and numbers; False for punctuation and separators."""
    return unicodedata.category(ch)[0] in ("L", "N")


def _unitize(token: str) -> List[str]:
    """Split one whitespace token into its text units.

    A token with no CJK stays a single unit, so existing Latin behaviour is
    unchanged. A token containing CJK yields one unit per CJK character plus
    one unit per embedded non-CJK letter/digit run. Punctuation is never a
    unit, and a punctuation-only token therefore yields nothing.
    """
    if not any(_is_cjk(ch) for ch in token):
        return [token] if any(_is_letter_or_digit(ch) for ch in token) else []

    units: List[str] = []
    run: List[str] = []
    for ch in token:
        if not _is_cjk(ch):
            run.append(ch)
            continue
        if run:
            if any(_is_letter_or_digit(c) for c in run):
                units.append("".join(run))
            run = []
        units.append(ch)
    if run and any(_is_letter_or_digit(c) for c in run):
        units.append("".join(run))
    return units


def _text_units(text: Optional[str]) -> List[str]:
    """Return every text unit in ``text``, in order (see :func:`_unitize`)."""
    if not text:
        return []
    units: List[str] = []
    for token in re.split(r"\s+", text.strip().lower()):
        if token:
            units.extend(_unitize(token))
    return units


def _word_stats(text: Optional[str]) -> Tuple[int, int]:
    """Return (word_count, unique_word_count) for a transcript text.

    The text is lowercased and split on whitespace, then each token is
    converted into text units by :func:`_unitize` so CJK-heavy text counts per
    character instead of collapsing to a single word. Empty/None and
    punctuation-only text -> (0, 0).
    """
    units = _text_units(text)
    return len(units), len(set(units))


def _script_split(units: List[str]) -> Tuple[int, int]:
    """Split text units into (latin, cjk) counts.

    :func:`_unitize` emits either a single CJK character or a run of non-CJK
    characters, so the first character decides the bucket and no unit can land
    in both counts.
    """
    cjk = sum(1 for unit in units if _is_cjk(unit[0]))
    return len(units) - cjk, cjk


def _transcript_density(latin_units: int, cjk_units: int) -> float:
    """Normalize transcript volume to [0, 1] on a per-script scale.

    Latin units keep the historical ``count / TARGET_WORDS`` anchor, so
    whitespace-delimited text scores exactly as before. CJK units are divided
    by :data:`TARGET_CJK_UNITS` because they count characters. The two scales
    add, which lets mixed text score by how much of each script it holds
    without double-counting any unit.
    """
    return min(1.0, latin_units / TARGET_WORDS + cjk_units / TARGET_CJK_UNITS)


def _transcript_in_range(
    start: float,
    end: float,
    segments: List[Dict[str, Any]],
) -> Optional[str]:
    """Concatenate all transcript segments that fall within [start, end].

    Segments have absolute start/end (relative to stream start, same as M2).
    Returns the concatenated text or None if no segments overlap.
    """
    parts: List[str] = []
    for seg in segments:
        seg_start = seg.get("start", 0.0)
        seg_end = seg.get("end", 0.0)
        if seg_end < start or seg_start > end:
            continue
        text = seg.get("text", "")
        if text:
            parts.append(text)
    return " ".join(parts) if parts else None


def score_candidates(
    candidates: List[Dict[str, Any]],
    transcripts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Score and rank a list of M2 candidate dicts.

    Args:
        candidates: list of M2 Candidate dicts from candidates.json.
        transcripts: list of M3B transcript segments from transcripts.jsonl.

    Returns candidates sorted by composite score (descending), each annotated
    with the new M4 fields (transcript_text, word_count, unique_word_count,
    score_breakdown) and a 1-based rank.
    """
    if not candidates:
        return []

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        start = float(c["start"])
        end = float(c["end"])

        # ASR signals
        text = _transcript_in_range(start, end, transcripts)
        units = _text_units(text)
        wc, uwc = len(units), len(set(units))
        latin_units, cjk_units = _script_split(units)
        norm_dm = float(c["score"])  # M2 burst score is already 0-1

        # Transcript density
        norm_t = _transcript_density(latin_units, cjk_units)

        # Lexical concentration: diverse vocab signals genuine speech
        ratio = uwc / max(wc, 1)
        norm_c = min(1.0, ratio * CONC_BOOST)

        # Composite
        total = _WEIGHT_DANMAKU * norm_dm + _WEIGHT_TRANSCRIPT * norm_t + _WEIGHT_CONCENTRATION * norm_c
        total = max(0.0, min(1.0, total))

        scored.append({
            **c,
            "transcript_text": text,
            "word_count": wc,
            "unique_word_count": uwc,
            "score_breakdown": {
                "danmaku": round(norm_dm, 4),
                "transcript": round(norm_t, 4),
                "concentration": round(norm_c, 4),
                "total": round(total, 4),
            },
            "_m4_total_score": total,
        })

    # Sort descending by score, stable tie-break by original order
    scored.sort(key=lambda x: x["_m4_total_score"], reverse=True)

    # Assign ranks (1-based)
    for rank, c in enumerate(scored, 1):
        c["rank"] = rank
        del c["_m4_total_score"]

    return scored
