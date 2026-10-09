"""M2 analysis runner: wire timeline + burst + candidates to files.

Reads the normalized danmaku JSONL produced by M1, and writes:
  * one timeline_*.jsonl per requested window size
  * candidates.json (reproducible parameters + baseline + candidate intervals)

Only the absolute ``timestamp`` (ms) and ``payload_kind`` of each record are
used; the stored ``relative_time`` is intentionally NOT read (it depends on a
user-supplied live-start that may be wrong). Relative time is derived here as
``(ts - t0) / 1000`` with ``t0`` = the minimum observed timestamp.
"""

from __future__ import annotations

import json
import logging
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from ..storage import fsutil
from ..storage.normalized_store import meta_path, processed_dir
from .burst import burst_ratio, is_burst
from .candidates import Candidate, CandidateParams, merge_bursts
from .timeline import TEXT_DANMAKU, build_timeline, is_counted, write_timeline

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW_SIZES = (1.0, 5.0, 10.0)


@dataclass
class AnalysisResult:
    live_id: str
    window_size: float
    record_count: int
    text_danmaku_count: int
    stream_duration: float
    baseline: float
    burst_window_count: int
    candidates: List[Candidate]
    extra_windows: dict = field(default_factory=dict)

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


def load_record_times(jsonl_path: Path, policy=TEXT_DANMAKU) -> Tuple[List[int], int, int]:
    """Stream the JSONL once; return (timestamps_ms, total_records, counted_records)."""
    ts: List[int] = []
    total = 0
    counted = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("skipping malformed JSONL line in %s", jsonl_path)
                continue
            total += 1
            if not is_counted(rec.get("payload_kind"), policy):
                continue
            t = rec.get("timestamp")
            if t is None:
                continue
            try:
                t = int(t)
            except (TypeError, ValueError):
                continue
            ts.append(t)
            counted += 1
    return ts, total, counted


def _rel_times(timestamps_ms: List[int]) -> Tuple[List[float], float, Optional[float]]:
    """Convert absolute ms timestamps to relative seconds (t0 = min timestamp)."""
    if not timestamps_ms:
        return [], 0.0, None
    t0 = min(timestamps_ms)
    rel = [(t - t0) / 1000.0 for t in timestamps_ms]
    duration = max(rel)
    return rel, t0, duration


def candidates_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / "candidates.json"


def run_analysis(
    root: Path,
    live_id: str,
    window_size: float = 5.0,
    params: Optional[CandidateParams] = None,
    policy=TEXT_DANMAKU,
    window_sizes: Optional[List[float]] = None,
    write_timelines: bool = True,
) -> AnalysisResult:
    """Run the full M2 pipeline for one live and write its outputs.

    Args:
        root: output root (the dir that contains ``processed/``).
        live_id: the live to analyze.
        window_size: window width used for *burst/candidate* detection.
        params: candidate-tuning knobs (defaults in :class:`CandidateParams`).
        policy: counting policy (default: real user text danmaku only).
        window_sizes: extra timeline sizes to emit (default 1/5/10s).
        write_timelines: whether to write the timeline_*.jsonl files.
    """
    root = Path(root)
    params = params or CandidateParams()
    jsonl = processed_dir(root, live_id) / "danmaku.jsonl"
    if not jsonl.exists():
        raise FileNotFoundError(f"normalized danmaku not found: {jsonl}")

    timestamps_ms, total, counted = load_record_times(jsonl, policy)
    rel, _t0, duration = _rel_times(timestamps_ms)

    # Primary timeline + burst detection at the analysis window size.
    windows = build_timeline(rel, window_size, stream_end=duration)
    baseline = statistics.median([w.count for w in windows]) if windows else 0.0
    burst_flags = [is_burst(w.count, baseline, params.min_score) for w in windows]
    burst_window_count = sum(burst_flags)

    candidates = merge_bursts(windows, burst_flags, params, baseline, stream_end=duration)

    # Optional additional timelines (1s/5s/10s by default).
    written = {}
    if write_timelines:
        for ws in (window_sizes or list(_DEFAULT_WINDOW_SIZES)):
            w = build_timeline(rel, ws, stream_end=duration)
            written[ws] = str(write_timeline(root, live_id, ws, w))

    # Persist candidates.json (reproducible: full parameter set + baseline).
    _write_candidates(root, live_id, window_size, baseline, params, total, counted,
                      duration, burst_window_count, candidates, policy)

    return AnalysisResult(
        live_id=live_id,
        window_size=window_size,
        record_count=total,
        text_danmaku_count=counted,
        stream_duration=duration or 0.0,
        baseline=baseline,
        burst_window_count=burst_window_count,
        candidates=candidates,
        extra_windows=written,
    )


def _write_candidates(
    root, live_id, window_size, baseline, params, total, counted,
    duration, burst_window_count, candidates, policy,
) -> Path:
    payload = {
        "live_id": live_id,
        "window_size": window_size,
        "counting_policy": "all_records" if policy is None else "text_danmaku_only",
        "record_count": total,
        "text_danmaku_count": counted,
        "stream_duration": round(duration, 3) if duration is not None else None,
        "baseline": baseline,
        "burst_window_count": burst_window_count,
        "candidate_count": len(candidates),
        "parameters": {
            "min_score": params.min_score,
            "min_duration": params.min_duration,
            "max_duration": params.max_duration,
            "merge_gap": params.merge_gap,
            "padding_before": params.padding_before,
            "padding_after": params.padding_after,
        },
        "score_formula": (
            "score = clamp01(0.7*burst_score(peak_ratio) "
            "+ 0.3*log1p(peak_count)/log1p(max_peak)); "
            "burst_score(ratio) = (ratio-1)/(ratio+1); ratio = count/max(baseline,1e-6)"
        ),
        "candidates": [c.to_dict() for c in candidates],
    }
    p = candidates_path(root, live_id)
    fsutil.write_json(p, payload)
    logger.info(
        "wrote %s (candidates=%d, burst_windows=%d, baseline=%s)",
        p, len(candidates), burst_window_count, baseline,
    )
    return p
