"""M4 end-to-end pipeline: load M2 candidates + M3B transcripts, score, rank, persist.

Input (existing artifacts):
  processed/<live_id>/candidates.json    -- M2 output
  processed/<live_id>/transcripts.jsonl  -- M3B output (may not exist)

Output:
  processed/<live_id>/highlights.json    -- ranked M4 highlight candidates

The pipeline is fully deterministic without ASR data: it scores on danmaku
signals alone when transcripts are unavailable. The LLM adapter is optional.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analysis.runner import candidates_path
from ..asr import transcript as asr_transcript
from ..storage import fsutil
from .llm import LLMAdapter, NullLLMAdapter, build_adapter
from .scorer import score_candidates

logger = logging.getLogger(__name__)

FILENAME = "highlights.json"


def highlights_path(root: Path, live_id: str) -> Path:
    """Path to the M4 highlights output file."""
    root = Path(root)
    return root / "processed" / live_id / FILENAME


def _read_candidates(root: Path, live_id: str) -> List[Dict[str, Any]]:
    path = candidates_path(Path(root), live_id)
    if not path.exists():
        raise FileNotFoundError(f"M2 candidates.json not found: {path}")
    obj = fsutil.read_json_dict(path)
    return obj.get("candidates", [])


def _read_transcripts(root: Path, live_id: str) -> List[Dict[str, Any]]:
    path = asr_transcript.transcripts_path(Path(root), live_id)
    if not path.exists():
        return []
    try:
        return asr_transcript.read_transcripts(Path(root), live_id)
    except (json.JSONDecodeError, OSError):
        return []


def _write_highlights(
    root: Path,
    live_id: str,
    candidates: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> Path:
    path = highlights_path(Path(root), live_id)
    payload = {
        "live_id": live_id,
        "candidate_count": len(candidates),
        "meta": meta,
        "candidates": candidates,
    }
    fsutil.write_json(path, payload)
    logger.info("wrote %s (%d candidates)", path, len(candidates))
    return path


def run_highlights(
    root: Path,
    live_id: str,
    llm_adapter: Optional[LLMAdapter] = None,
) -> Dict[str, Any]:
    """Run the M4 pipeline for one live.

    Args:
        root: output root (the dir containing ``processed/``).
        live_id: the live to process.
        llm_adapter: optional LLM enrichment layer. ``None`` uses NullLLMAdapter.

    Returns a summary dict with keys:
        live_id, candidate_count, transcript_segments_found, llm_used,
        highlights_path (str).
    """
    root = Path(root)
    llm_adapter = llm_adapter or build_adapter("null")

    m2_candidates = _read_candidates(root, live_id)
    transcripts = _read_transcripts(root, live_id)

    logger.info(
        "M4: live_id=%s  M2_candidates=%d  transcript_segments=%d  llm=%s",
        live_id, len(m2_candidates), len(transcripts), llm_adapter.name,
    )

    scored = score_candidates(m2_candidates, transcripts)

    if not isinstance(llm_adapter, NullLLMAdapter):
        for c in scored:
            text = c.get("transcript_text")
            analysis = llm_adapter.analyze(c, text)
            c["llm_analysis"] = {
                "relevance": round(analysis.relevance, 4),
                "novelty": round(analysis.novelty, 4),
                "summary": analysis.summary,
            }
        logger.info("LLM enrichment: %d candidates analyzed", len(scored))

    meta = {
        "llm_adapter": llm_adapter.name,
        "scoring_formula": (
            "score = 0.45*norm_danmaku + 0.35*norm_transcript + 0.20*norm_concentration; "
            "norm_transcript = min(1, latin_units/100 + cjk_units/1500); "
            "norm_concentration = min(1, (unique_units/max(total_units,1))*2.0)"
        ),
        "m2_candidate_count": len(m2_candidates),
        "transcript_segments_found": len(transcripts),
        "llm_enriched": llm_adapter.name != "null",
    }

    out_path = _write_highlights(root, live_id, scored, meta)

    return {
        "live_id": live_id,
        "candidate_count": len(scored),
        "transcript_segments_found": len(transcripts),
        "llm_used": llm_adapter.name,
        "highlights_path": str(out_path),
    }