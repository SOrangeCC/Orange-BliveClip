"""Danmaku time-axis analysis (M2).

Deterministic, non-LLM pipeline that turns the normalized danmaku JSONL into:
  1. fixed time-window statistics (timeline)
  2. baseline + burst detection
  3. merged candidate highlight intervals
  4. a machine-readable candidates.json

Design notes
------------
* Analysis uses the *relative* time of each event (seconds since livestream
  start), never wall-clock timestamps. The M1 collector stores an absolute
  ``timestamp`` (ms) per record; relative time is derived here as
  ``(ts - t0) / 1000`` where ``t0`` is the minimum observed timestamp. This is
  used instead of the stored ``relative_time`` field, which depends on a
  user-supplied live-start that may be wrong.
* The counting policy is configurable; the primary signal is real user text
  danmaku (``payload_kind == 1``). See :mod:`app.analysis.timeline`.
* No external packages; pure standard library.
"""

from .timeline import (
    TEXT_DANMAKU,
    ALL_RECORDS,
    timeline_path,
    build_timeline,
)
from .burst import baseline_stats, burst_ratio, burst_score, is_burst
from .candidates import (
    CandidateParams,
    Candidate,
    merge_bursts,
    clamp_to_stream,
    score_candidate,
)
from .runner import load_record_times, run_analysis, AnalysisResult

__all__ = [
    "TEXT_DANMAKU",
    "ALL_RECORDS",
    "timeline_path",
    "build_timeline",
    "baseline_stats",
    "burst_ratio",
    "burst_score",
    "is_burst",
    "CandidateParams",
    "Candidate",
    "merge_bursts",
    "clamp_to_stream",
    "score_candidate",
    "load_record_times",
    "run_analysis",
    "AnalysisResult",
]
