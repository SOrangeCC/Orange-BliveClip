"""M4 (highlights) tests: scoring, ranking, schema, optional inputs.

Test categories (per M4 spec):
  1. candidate generation / pipeline wiring
  2. boundary / time normalization (segments partially overlapping candidates)
  3. deterministic scoring (formula, weights, clamping)
  4. ranking (sort order, rank assignment, tie-break)
  5. empty / no-signal input
  6. malformed / partial input
  7. optional transcript handling (no transcripts, partial overlap)
  8. optional LLM absence (NullLLMAdapter default)
  9. JSON serialization / schema stability
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from helpers import run_standalone

from app.highlights import (
    HighlightCandidate,
    ScoreBreakdown,
    highlights_path,
    run_highlights,
)
from app.highlights.llm import (
    LLMAnalysis,
    NullLLMAdapter,
    build_adapter,
)
from app.highlights.scorer import (
    CONC_BOOST,
    TARGET_CJK_UNITS,
    TARGET_WORDS,
    _script_split,
    _text_units,
    _transcript_density,
    _transcript_in_range,
    _word_stats,
    score_candidates,
)

LIVE = "test-live-m4"


# --- fixture helpers --------------------------------------------------------

def _setup(tmp_path: Path, live_id: str = LIVE) -> Path:
    """Create root dir structure: <root>/processed/<live_id>/."""
    root = tmp_path / "data"
    (root / "processed" / live_id).mkdir(parents=True, exist_ok=True)
    return root


def _write_candidates_json(
    root: Path,
    cands: List[Dict[str, Any]],
    live_id: str = LIVE,
    **extras,
) -> Path:
    payload = {
        "live_id": live_id,
        "candidate_count": len(cands),
        "candidates": cands,
    }
    payload.update(extras)
    p = root / "processed" / live_id / "candidates.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def _write_transcripts_jsonl(
    root: Path,
    segments: List[Dict[str, Any]],
    live_id: str = LIVE,
) -> Path:
    p = root / "processed" / live_id / "transcripts.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for s in segments:
            f.write(json.dumps(s) + "\n")
    return p


def _cand(start, end, peak_count, peak_ratio, total_count, score):
    """Build a minimal M2 candidate dict."""
    return {
        "start": start,
        "end": end,
        "duration": end - start,
        "peak_count": peak_count,
        "peak_ratio": peak_ratio,
        "total_count": total_count,
        "score": score,
    }


def _seg(start, end, text, range_id="r0", index=0):
    return {"range_id": range_id, "index": index, "start": start, "end": end, "text": text}


# --- 1. candidate generation / pipeline wiring -----------------------------

def test_pipeline_writes_highlights_json(tmp_path):
    """End-to-end: M2 candidates + M3B transcripts -> highlights.json."""
    root = _setup(tmp_path)
    _write_candidates_json(root, [
        _cand(0.0, 30.0, peak_count=10, peak_ratio=5.0, total_count=20, score=0.85),
    ])
    _write_transcripts_jsonl(root, [
        _seg(0.0, 5.0, "hello world", index=0),
        _seg(5.0, 15.0, "this is a great moment", index=1),
        _seg(15.0, 30.0, "everyone is laughing", index=2),
    ])

    summary = run_highlights(root, LIVE)

    out = highlights_path(root, LIVE)
    assert out.exists()
    assert summary["highlights_path"] == str(out)
    assert summary["candidate_count"] == 1
    assert summary["transcript_segments_found"] == 3
    assert summary["llm_used"] == "null"

    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["live_id"] == LIVE
    assert obj["candidate_count"] == 1
    assert len(obj["candidates"]) == 1
    c = obj["candidates"][0]
    assert c["rank"] == 1
    assert c["start"] == 0.0
    assert c["end"] == 30.0
    assert "score_breakdown" in c


def test_pipeline_missing_candidates_raises(tmp_path):
    """No M2 file -> FileNotFoundError."""
    root = _setup(tmp_path)
    try:
        run_highlights(root, LIVE)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_highlights_path_layout(tmp_path):
    root = _setup(tmp_path)
    p = highlights_path(root, "L42")
    # OS-portable: check suffix path components
    assert p.name == "highlights.json"
    assert p.parent.name == "L42"
    assert p.parent.parent.name == "processed"


# --- 2. boundary / time normalization --------------------------------------

def test_transcript_segment_completely_outside_range_excluded(tmp_path):
    """Segments before and after candidate window are excluded."""
    cands = [_cand(50.0, 60.0, 5, 2.0, 5, 0.5)]
    segs = [
        _seg(0.0, 10.0, "ignored-before", index=0),
        _seg(20.0, 30.0, "ignored-after", index=1),
        _seg(50.0, 60.0, "kept inside", index=2),
    ]
    out = score_candidates(cands, segs)
    assert len(out) == 1
    assert "kept inside" in out[0]["transcript_text"]
    assert "ignored" not in (out[0]["transcript_text"] or "")


def test_transcript_segment_at_boundary_included():
    """Boundary-touching segments are kept (strict < and > comparisons)."""
    cands = [_cand(10.0, 20.0, 5, 2.0, 5, 0.5)]
    segs = [
        _seg(0.0, 10.0, "ends-at-start", index=0),    # end == cand.start
        _seg(20.0, 30.0, "starts-at-end", index=1),   # start == cand.end
    ]
    out = score_candidates(cands, segs)
    text = out[0]["transcript_text"]
    assert text is not None
    assert "ends-at-start" in text
    assert "starts-at-end" in text


def test_transcript_partial_overlap_uses_entire_segment_text():
    """Scorer keeps the whole segment text when overlap exists (no slicing)."""
    cands = [_cand(10.0, 20.0, 5, 2.0, 5, 0.5)]
    segs = [_seg(5.0, 15.0, "alpha beta gamma", index=0)]
    out = score_candidates(cands, segs)
    assert out[0]["transcript_text"] == "alpha beta gamma"
    assert out[0]["word_count"] == 3


def test_transcript_concatenates_multiple_overlapping_segments():
    """Overlapping and adjacent segments are concatenated into the candidate text."""
    segs = [
        _seg(0.0, 5.0, "alpha beta"),
        _seg(4.0, 10.0, "gamma delta"),
        _seg(10.0, 15.0, "epsilon"),
        _seg(20.0, 25.0, "out"),
    ]
    out = _transcript_in_range(0.0, 15.0, segs)
    assert out is not None
    for token in ("alpha", "beta", "gamma", "delta", "epsilon"):
        assert token in out
    assert "out" not in out


def test_transcript_completely_outside_range_is_none():
    segs = [_seg(0.0, 5.0, "x"), _seg(100.0, 105.0, "y")]
    out = _transcript_in_range(50.0, 60.0, segs)
    assert out is None


# --- 3. deterministic scoring ---------------------------------------------

def test_scoring_formula_matches_spec():
    """Weights: 0.45 danmaku + 0.35 transcript + 0.20 concentration, clamped [0,1]."""
    cands = [_cand(0.0, 30.0, peak_count=10, peak_ratio=5.0, total_count=20, score=0.5)]
    text_words = " ".join(f"w{i}" for i in range(200))
    segs = [_seg(0.0, 30.0, text_words)]
    out = score_candidates(cands, segs)
    bd = out[0]["score_breakdown"]
    assert abs(bd["danmaku"] - 0.5) < 1e-3
    assert abs(bd["transcript"] - 1.0) < 1e-3
    assert abs(bd["concentration"] - 1.0) < 1e-3
    # 0.45*0.5 + 0.35*1.0 + 0.20*1.0 = 0.225 + 0.35 + 0.20 = 0.775
    assert abs(bd["total"] - 0.775) < 1e-6


def test_scoring_clamps_to_one():
    """All components at max must clamp to 1.0."""
    cands = [_cand(0.0, 5.0, 100, 100.0, 200, 1.0)]
    text = " ".join(f"u{i}" for i in range(500))
    segs = [_seg(0.0, 5.0, text)]
    out = score_candidates(cands, segs)
    assert out[0]["score_breakdown"]["total"] <= 1.0
    assert out[0]["score_breakdown"]["total"] == 1.0


def test_scoring_all_zero_components():
    """Zero components clamp to 0.0."""
    cands = [_cand(0.0, 5.0, 0, 0.0, 0, 0.0)]
    out = score_candidates(cands, [])
    assert out[0]["score_breakdown"]["total"] == 0.0
    assert out[0]["transcript_text"] is None
    assert out[0]["word_count"] == 0


def test_target_words_anchor_at_100():
    """word_count == TARGET_WORDS -> norm_transcript == 1.0."""
    cands = [_cand(0.0, 30.0, 1, 1.0, 1, 0.0)]
    text = " ".join("x" for _ in range(int(TARGET_WORDS)))
    segs = [_seg(0.0, 30.0, text)]
    out = score_candidates(cands, segs)
    assert abs(out[0]["score_breakdown"]["transcript"] - 1.0) < 1e-6


def test_concentration_boost_doubles_ratio():
    """Concentration = unique/total * CONC_BOOST, clamped to 1.0."""
    cands = [_cand(0.0, 30.0, 1, 1.0, 1, 0.0)]
    words = [f"w{i}" for i in range(50)] + ["rep"] * 50  # 50 unique / 100 total
    segs = [_seg(0.0, 30.0, " ".join(words))]
    out = score_candidates(cands, segs)
    bd = out[0]["score_breakdown"]
    assert abs(bd["concentration"] - 1.0) < 1e-6


def test_concentration_low_for_repeated_words():
    """Repeated words -> low concentration score."""
    cands = [_cand(0.0, 30.0, 1, 1.0, 1, 0.0)]
    # 1 unique / 100 total -> ratio 0.01 * CONC_BOOST 2.0 = 0.02
    text = " ".join(["same"] * 100)
    segs = [_seg(0.0, 30.0, text)]
    out = score_candidates(cands, segs)
    bd = out[0]["score_breakdown"]
    assert bd["concentration"] < 0.05


def test_scoring_is_deterministic():
    """Same inputs -> identical scores across calls."""
    cands = [
        _cand(0.0, 30.0, 10, 5.0, 20, 0.85),
        _cand(60.0, 90.0, 5, 3.0, 10, 0.6),
    ]
    segs = [
        _seg(0.0, 30.0, "alpha beta gamma delta"),
        _seg(60.0, 90.0, "echo"),
    ]
    out1 = score_candidates(cands, segs)
    out2 = score_candidates(cands, segs)
    assert out1[0]["score_breakdown"]["total"] == out2[0]["score_breakdown"]["total"]
    assert out1[1]["score_breakdown"]["total"] == out2[1]["score_breakdown"]["total"]


# --- 4. ranking ------------------------------------------------------------

def test_ranking_descending_by_score():
    cands = [
        _cand(0.0, 10.0, 5, 2.0, 5, 0.3),
        _cand(20.0, 40.0, 30, 10.0, 60, 0.9),
        _cand(60.0, 80.0, 10, 5.0, 15, 0.6),
    ]
    segs = [
        _seg(0.0, 10.0, "short"),
        _seg(20.0, 40.0, " ".join(f"w{i}" for i in range(150))),
        _seg(60.0, 80.0, " ".join(f"x{i}" for i in range(80))),
    ]
    out = score_candidates(cands, segs)
    assert [c["rank"] for c in out] == [1, 2, 3]
    assert out[0]["start"] == 20.0


def test_ranking_is_one_based():
    out = score_candidates([_cand(0.0, 5.0, 1, 1.0, 1, 0.1)], [])
    assert out[0]["rank"] == 1
    assert min(c["rank"] for c in out) == 1


def test_ranking_tie_break_keeps_input_order():
    """Equal scores: stable sort preserves original order."""
    cands = [
        _cand(0.0, 5.0, 1, 1.0, 1, 0.5),
        _cand(10.0, 15.0, 1, 1.0, 1, 0.5),
        _cand(20.0, 25.0, 1, 1.0, 1, 0.5),
    ]
    out = score_candidates(cands, [])
    assert [c["start"] for c in out] == [0.0, 10.0, 20.0]


# --- 5. empty / no-signal input -------------------------------------------

def test_empty_candidate_list():
    assert score_candidates([], []) == []


def test_no_transcripts_yet(tmp_path):
    """M3B hasn't run; M4 still produces scores from danmaku alone."""
    root = _setup(tmp_path)
    _write_candidates_json(root, [
        _cand(0.0, 20.0, 10, 4.0, 20, 0.8),
    ])
    summary = run_highlights(root, LIVE)
    assert summary["transcript_segments_found"] == 0
    obj = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))
    c = obj["candidates"][0]
    assert c["transcript_text"] is None
    assert c["word_count"] == 0
    assert c["score_breakdown"]["transcript"] == 0.0
    assert c["score_breakdown"]["concentration"] == 0.0
    assert c["score_breakdown"]["danmaku"] == 0.8
    assert abs(c["score_breakdown"]["total"] - 0.45 * 0.8) < 1e-6


def test_candidate_with_no_danmaku_burst_still_scores():
    """Edge case: M2 score=0.0, no transcripts -> total=0 but rank still assigned."""
    cands = [_cand(0.0, 5.0, 0, 0.0, 0, 0.0)]
    out = score_candidates(cands, [])
    assert out[0]["score_breakdown"]["total"] == 0.0
    assert out[0]["rank"] == 1


# --- 6. malformed / partial input -----------------------------------------

def test_malformed_transcripts_jsonl_returns_empty(tmp_path):
    """Corrupt transcripts file does not crash; treated as empty."""
    root = _setup(tmp_path)
    _write_candidates_json(root, [
        _cand(0.0, 10.0, 5, 2.0, 5, 0.6),
    ])
    bad = root / "processed" / LIVE / "transcripts.jsonl"
    bad.write_text("not valid json\n{garbage\n", encoding="utf-8")
    summary = run_highlights(root, LIVE)
    assert summary["transcript_segments_found"] == 0


def test_partial_segment_fields_are_skipped_safely():
    """Segments missing fields are handled; pipeline does not crash."""
    text = _transcript_in_range(0.0, 10.0, [
        {},                                       # no start/end -> defaults to 0
        {"start": 1.0, "end": 2.0, "text": "ok"},
        {"text": "no-times"},                     # missing start/end -> skipped
    ])
    assert text is not None
    assert "ok" in text


def test_partial_segment_missing_text_field():
    """A segment inside range but missing 'text' is skipped silently."""
    text = _transcript_in_range(0.0, 10.0, [
        {"start": 1.0, "end": 2.0},               # inside range, no text
        {"start": 3.0, "end": 4.0, "text": "kept"},
    ])
    assert text == "kept"


def test_candidate_with_missing_keys_raises_keyerror():
    """An M2 candidate missing required keys is a hard error (we don't paper over bugs)."""
    cands = [{"start": 0.0, "end": 5.0}]  # missing score, peak_count, etc.
    try:
        score_candidates(cands, [])
    except KeyError:
        return
    raise AssertionError("expected KeyError on missing M2 keys")


# --- 7. optional transcript handling --------------------------------------

def test_word_stats_empty():
    assert _word_stats(None) == (0, 0)
    assert _word_stats("") == (0, 0)
    assert _word_stats("   \n\t  ") == (0, 0)


def test_word_stats_basic():
    wc, uwc = _word_stats("Hello hello HELLO world")
    assert wc == 4
    assert uwc == 2  # "hello" and "world"


# --- 7b. CJK / mixed-script text units ------------------------------------

def test_word_stats_punctuation_only_is_zero():
    """Punctuation alone is not content, in either script."""
    assert _word_stats("!!! ... ???") == (0, 0)
    assert _word_stats("！！。，、？") == (0, 0)


def test_word_stats_chinese_does_not_collapse_to_one():
    """Whitespace-free Chinese must not be rated as a single word."""
    wc, uwc = _word_stats("大家晚上好今天我们来测试中文转写")
    assert wc > 1
    assert uwc > 1
    assert wc <= len("大家晚上好今天我们来测试中文转写")  # no absurd inflation


def test_word_stats_chinese_punctuation_excluded():
    """Adding Chinese punctuation must not change the meaningful count."""
    plain = "大家晚上好今天我们来测试中文转写"
    punct = "大家晚上好，今天我们来测试中文转写。"
    assert _word_stats(plain)[0] == _word_stats(punct)[0]
    assert _word_stats("大家！") [0] == 2


def test_word_stats_long_cjk_outranks_short_cjk():
    short = _word_stats("大家好")[0]
    long_ = _word_stats("大家晚上好今天我们来测试中文转写功能")[0]
    assert long_ > short


def test_word_stats_repeated_cjk_text_keeps_density_growing():
    """Repetition still grows the unit count while unique stays flat."""
    text = "你好" * 30
    wc, uwc = _word_stats(text)
    assert wc == 60
    assert uwc < wc


def test_word_stats_mixed_cjk_and_latin():
    """Both CJK characters and whitespace-delimited Latin contribute units."""
    wc, _ = _word_stats("大家好 today 我们测试 Qwen3 ASR")
    # 3 + 1 + 4 + 1 + 1 -> CJK chars counted individually, Latin words intact
    assert wc == 10


def test_word_stats_latin_token_untouched_by_hyphens_and_apostrophes():
    """Pure-Latin tokens keep their historical 1-token = 1-unit behaviour."""
    assert _word_stats("well-known don't high-quality")[0] == 3


def test_word_stats_japanese_kana_counted():
    assert _word_stats("おはようございます")[0] > 1


def test_word_stats_korean_uses_whitespace_words():
    """Hangul is space-delimited, so it counts as words rather than syllables."""
    assert _word_stats("안녕하세요 여러분")[0] == 2


def test_density_is_material_for_real_chinese_transcript():
    """A Chinese transcript of >= TARGET_WORDS units gets a nonzero density term.

    This is the M4 effect the CJK correction exists to produce: before it, a
    1600-character transcript counted as ~1 word and scored near zero.
    """
    text = "城市的欢迎有千百种就算爱也会变冷的可是现在抱的你是暖的"
    cands = [_cand(0.0, 30.0, 1, 1.0, 1, 0.0)]
    out = score_candidates(cands, [_seg(0.0, 30.0, text)])
    bd = out[0]["score_breakdown"]
    assert out[0]["word_count"] == len(text)
    assert bd["transcript"] > 0.0
    # Contrast with the same content wrapped in punctuation-only noise.
    punct = score_candidates([_cand(0.0, 30.0, 1, 1.0, 1, 0.0)],
                             [_seg(0.0, 30.0, "，。，。，。")])
    assert punct[0]["score_breakdown"]["transcript"] == 0.0
    assert bd["transcript"] > punct[0]["score_breakdown"]["transcript"]


def test_latin_density_unchanged_by_cjk_correction():
    """The English path must score exactly as it did before the correction."""
    cands = [_cand(0.0, 30.0, 1, 1.0, 1, 0.5)]
    segs = [_seg(0.0, 30.0, " ".join(f"w{i}" for i in range(200)))]
    bd = score_candidates(cands, segs)[0]["score_breakdown"]
    assert abs(bd["total"] - 0.775) < 1e-6


# --- 7c. CJK density normalization ----------------------------------------

def _density_of(text: str) -> float:
    """Density term the scorer would assign to ``text`` as a single segment."""
    out = score_candidates([_cand(0.0, 30.0, 1, 1.0, 1, 0.0)], [_seg(0.0, 30.0, text)])
    return out[0]["score_breakdown"]["transcript"]


def _chinese(n: int) -> str:
    """n CJK characters, drawn from a repeating pool so text stays realistic."""
    pool = "城市的欢迎有千百种就算爱也会变冷的可是现在抱的你是暖的"
    return (pool * (n // len(pool) + 1))[:n]


def test_empty_transcript_density_is_zero():
    """G. No text -> no density, and the anchors cannot invent signal."""
    assert _transcript_density(0, 0) == 0.0
    assert _density_of("") == 0.0
    assert _density_of("   ") == 0.0


def test_punctuation_does_not_raise_cjk_density():
    """F. Punctuation carries no volume, so density must not move on it."""
    plain = "大家晚上好今天我们来测试中文转写"
    punct = "大家晚上好，今天我们来测试中文转写。"
    assert _density_of(plain) == _density_of(punct)
    assert _density_of("，。，。，。") == 0.0


def test_cjk_short_transcript_is_below_long_one():
    """A. Two sub-ceiling Chinese transcripts must not tie at the top."""
    short, long_ = _density_of(_chinese(213)), _density_of(_chinese(900))
    assert 0.0 < short < long_ < 1.0


def test_ordinary_cjk_transcripts_keep_intermediate_density():
    """C. The key success condition: 0 < density < 1 across the real unit range.

    These counts bracket what the real CPU ASR corpus actually produces per
    candidate (213 - 1427 text units), which is the range that previously
    collapsed onto 1.0 under the 100-word anchor.
    """
    densities = [_density_of(_chinese(n)) for n in (213, 400, 603, 909, 1427)]
    assert all(0.0 < d < 1.0 for d in densities), densities
    assert densities == sorted(densities)
    assert len(set(densities)) == len(densities)


def test_cjk_density_saturates_only_far_above_the_latin_anchor():
    """B. Saturation is still reachable, just not at a few seconds of speech."""
    assert _density_of(_chinese(int(TARGET_WORDS))) < 0.1
    assert abs(_density_of(_chinese(int(TARGET_CJK_UNITS))) - 1.0) < 1e-9
    assert _density_of(_chinese(int(TARGET_CJK_UNITS) * 3)) == 1.0


def test_latin_density_formula_is_unchanged():
    """D. Whitespace text keeps counting against TARGET_WORDS exactly."""
    for latin in (1, 20, 50, 99, 100, 200, 1000):
        expected = min(1.0, latin / TARGET_WORDS)
        assert _transcript_density(latin, 0) == expected
    assert abs(_density_of(" ".join(f"w{i}" for i in range(100))) - 1.0) < 1e-9


def test_mixed_script_density_adds_without_double_counting():
    """E. Mixed text scores each script on its own scale, once."""
    text = "大家好 today 我们测试 Qwen3 ASR"
    units = _text_units(text)
    latin, cjk = _script_split(units)
    assert latin + cjk == len(units) == _word_stats(text)[0]  # no unit in both
    assert latin > 0 and cjk > 0
    expected = latin / TARGET_WORDS + cjk / TARGET_CJK_UNITS
    assert abs(_transcript_density(latin, cjk) - expected) < 1e-12
    # Mixed density sits between the two single-script contributions.
    assert _transcript_density(latin, 0) < expected
    assert _transcript_density(0, cjk) < expected
    assert 0.0 < _density_of(text) < 1.0


# --- 8. optional LLM absence ----------------------------------------------

def test_default_adapter_is_null():
    a = build_adapter("null")
    assert isinstance(a, NullLLMAdapter)
    assert a.name == "null"
    out = a.analyze({"rank": 1}, "hello")
    assert isinstance(out, LLMAnalysis)
    assert out.relevance == 0.0
    assert out.novelty == 0.0
    assert out.summary == ""


def test_null_adapter_does_not_mutate_candidates(tmp_path):
    """Default path: no LLM enrichment keys in the output."""
    root = _setup(tmp_path)
    _write_candidates_json(root, [
        _cand(0.0, 10.0, 5, 2.0, 5, 0.5),
    ])
    _write_transcripts_jsonl(root, [_seg(0.0, 10.0, "hello world")])
    run_highlights(root, LIVE)
    obj = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))
    c = obj["candidates"][0]
    assert "llm_analysis" not in c
    assert obj["meta"]["llm_adapter"] == "null"
    assert obj["meta"]["llm_enriched"] is False


def test_unknown_adapter_name_raises():
    try:
        build_adapter("does-not-exist")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_explicit_null_adapter_in_pipeline(tmp_path):
    """Passing NullLLMAdapter explicitly should behave the same as default."""
    root = _setup(tmp_path)
    _write_candidates_json(root, [
        _cand(0.0, 10.0, 5, 2.0, 5, 0.5),
    ])
    _write_transcripts_jsonl(root, [_seg(0.0, 10.0, "hi there")])
    summary = run_highlights(root, LIVE, llm_adapter=NullLLMAdapter())
    assert summary["llm_used"] == "null"
    obj = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))
    assert obj["meta"]["llm_enriched"] is False


# --- 9. JSON serialization / schema stability ------------------------------

def test_highlights_schema_top_level_keys(tmp_path):
    root = _setup(tmp_path)
    _write_candidates_json(root, [_cand(0.0, 10.0, 5, 2.0, 5, 0.5)])
    run_highlights(root, LIVE)
    obj = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))
    for key in ("live_id", "candidate_count", "meta", "candidates"):
        assert key in obj


def test_highlights_meta_block(tmp_path):
    root = _setup(tmp_path)
    _write_candidates_json(root, [_cand(0.0, 10.0, 5, 2.0, 5, 0.5)])
    run_highlights(root, LIVE)
    meta = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))["meta"]
    for key in ("llm_adapter", "scoring_formula", "m2_candidate_count",
                "transcript_segments_found", "llm_enriched"):
        assert key in meta


def test_candidate_required_fields(tmp_path):
    root = _setup(tmp_path)
    _write_candidates_json(root, [_cand(0.0, 10.0, 5, 2.0, 5, 0.5)])
    run_highlights(root, LIVE)
    c = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))["candidates"][0]
    required = {
        "start", "end", "duration", "peak_count", "peak_ratio",
        "total_count", "score",
        "rank",
        "transcript_text", "word_count", "unique_word_count",
        "score_breakdown",
    }
    assert required.issubset(set(c.keys()))


def test_score_breakdown_shape(tmp_path):
    root = _setup(tmp_path)
    _write_candidates_json(root, [_cand(0.0, 10.0, 5, 2.0, 5, 0.5)])
    run_highlights(root, LIVE)
    bd = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))["candidates"][0]["score_breakdown"]
    for key in ("danmaku", "transcript", "concentration", "total"):
        assert key in bd
        assert isinstance(bd[key], (int, float))
        assert 0.0 <= bd[key] <= 1.0


def test_score_breakdown_dataclass_to_dict():
    bd = ScoreBreakdown(danmaku=0.5, transcript=0.3, concentration=0.2,
                        total=0.45 * 0.5 + 0.35 * 0.3 + 0.20 * 0.2)
    d = bd.to_dict()
    assert d["danmaku"] == 0.5
    assert d["transcript"] == 0.3
    assert d["concentration"] == 0.2
    assert abs(d["total"] - (0.45 * 0.5 + 0.35 * 0.3 + 0.20 * 0.2)) < 1e-6


def test_highlights_dataclass_roundtrip():
    bd = ScoreBreakdown(0.5, 0.5, 0.5, 0.5)
    hc = HighlightCandidate(
        live_id="L1", rank=1, start=0.0, end=10.0, duration=10.0,
        peak_count=10, peak_ratio=2.0, total_count=15, danmaku_score=0.7,
        transcript_text="x", word_count=1, unique_word_count=1, breakdown=bd,
    )
    d = hc.to_dict()
    assert d["live_id"] == "L1"
    assert d["rank"] == 1
    assert d["score_breakdown"]["total"] == 0.5


# --- 10. CLI wiring (analyze-highlights) -----------------------------------

def test_cli_analyze_highlights_defaults():
    from app.cli.main import build_parser
    args = build_parser().parse_args(["analyze-highlights", "--live-id", "abc"])
    assert args.command == "analyze-highlights"
    assert args.out_dir == "data"
    assert args.verbose is False


def test_cli_analyze_highlights_writes_highlights_json(tmp_path, capsys):
    from app.cli.main import main
    root = _setup(tmp_path)
    _write_candidates_json(root, [_cand(0.0, 10.0, 5, 2.0, 5, 0.5)])
    rc = main(["analyze-highlights", "--live-id", LIVE, "--out-dir", str(root)])
    assert rc == 0
    obj = json.loads(highlights_path(root, LIVE).read_text(encoding="utf-8"))
    assert obj["candidate_count"] == 1
    assert "highlights:" in capsys.readouterr().out


def test_cli_analyze_highlights_missing_candidates_exits_2(tmp_path, capsys):
    from app.cli.main import main
    root = _setup(tmp_path)
    rc = main(["analyze-highlights", "--live-id", LIVE, "--out-dir", str(root)])
    assert rc == 2
    assert "candidates.json" in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))