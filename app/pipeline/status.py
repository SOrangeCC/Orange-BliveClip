"""M6 orchestration state: the ``pipeline.json`` run document.

The document records *orchestration* facts only -- stage statuses, decisions, inputs,
outputs, timings, errors and assurance flags. It deliberately does not duplicate any
business data owned by earlier milestones: candidates live in ``candidates.json``,
ranked highlights in ``highlights.json``, clip results in ``clips.json``. Stage records
reference those files by path.

Writes are atomic (``fsutil.write_json`` -> temp file + ``os.replace``) and happen after
every stage transition, so an interrupt or crash always leaves a valid, truthful
document rather than a half-written one.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..storage import fsutil
from ..storage.normalized_store import processed_dir

STATUS_FILE = "pipeline.json"
PIPELINE_VERSION = 1

#: Closed set of per-stage statuses.
STAGE_STATUSES = ("ok", "skipped", "disabled", "blocked", "failed", "degraded")
#: Closed set of run-level statuses.
RUN_STATUSES = ("ok", "partial", "failed", "blocked", "interrupted", "dry_run")

#: Error classes that decide the exit code independently of the stage status.
_EXIT_BY_ERROR_CLASS = {
    "gpu_unavailable": 4,
    "asr_backend_unavailable": 3,
    "interrupted": 130,
    "unexpected": 1,
}

EXIT_OK = 0
EXIT_PREREQUISITE = 2
EXIT_STAGE_FAILURE = 3
EXIT_HARDWARE = 4


def pipeline_status_path(root: Path, live_id: str) -> Path:
    return processed_dir(root, live_id) / STATUS_FILE


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_state(live_id: str, request: Dict[str, Any]) -> Dict[str, Any]:
    """Return a fresh, empty run document for one pipeline invocation."""
    return {
        "live_id": live_id,
        "pipeline_version": PIPELINE_VERSION,
        "started_at": now_iso(),
        "finished_at": None,
        "status": "running",
        "exit_code": None,
        "request": request,
        "time_base": {},
        "assurance": {
            "cuda_validated": False,
            "asr_validated": False,
            "timeline_alignment_validated": False,
            "highlight_quality_validated": False,
        },
        "warnings": [],
        "counts": {},
        "stages": [],
        "artifacts": {},
    }


def stage_record(
    name: str,
    status: str,
    *,
    reason: Optional[str] = None,
    error_class: Optional[str] = None,
    warnings: Optional[Iterable[str]] = None,
    stale_inputs: bool = False,
    inputs: Optional[Dict[str, Any]] = None,
    outputs: Optional[Dict[str, Any]] = None,
    summary: Optional[Dict[str, Any]] = None,
    device_requested: Optional[str] = None,
    device_used: Optional[str] = None,
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
    elapsed_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Build one stage entry. ``status`` must come from :data:`STAGE_STATUSES`."""
    if status not in STAGE_STATUSES:
        raise ValueError(f"unknown stage status {status!r}; expected one of {STAGE_STATUSES}")
    return {
        "name": name,
        "status": status,
        "reason": reason,
        "error_class": error_class,
        "warnings": list(warnings or ()),
        "stale_inputs": bool(stale_inputs),
        "device_requested": device_requested,
        "device_used": device_used,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed_seconds,
        "inputs": dict(inputs or {}),
        "outputs": dict(outputs or {}),
        "summary": dict(summary or {}),
    }


def upsert_stage(state: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    """Replace (or append) one stage record, keeping registry order."""
    stages: List[Dict[str, Any]] = state["stages"]
    for i, existing in enumerate(stages):
        if existing["name"] == record["name"]:
            stages[i] = record
            break
    else:
        stages.append(record)
    state["counts"] = compute_counts(stages)
    return state


def compute_counts(stages: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-status tallies plus ``ran``/``stages`` (the closure invariant)."""
    counts = {status: 0 for status in STAGE_STATUSES}
    total = 0
    for s in stages:
        total += 1
        status = s.get("status")
        if status in counts:
            counts[status] += 1
    counts["stages"] = total
    counts["ran"] = counts["ok"] + counts["degraded"]
    return counts


def derive_run_status(state: Dict[str, Any]) -> str:
    """Run-level status from stage statuses (see the table in docs/M6.md §5)."""
    stages = state["stages"]
    if any(s["status"] == "failed" and s.get("error_class") == "interrupted" for s in stages):
        return "interrupted"
    if any(s["status"] == "failed" for s in stages):
        return "failed"
    if any(s["status"] == "blocked" for s in stages):
        return "blocked"
    if any(s["status"] == "degraded" for s in stages):
        return "partial"
    return "ok"


def derive_exit_code(state: Dict[str, Any]) -> int:
    """Exit code contract asserted by the CLI tests (docs/M6.md §9).

    Priority: interrupted > unexpected > hardware > stage failure > prerequisite.
    A degraded-but-usable run is exit 0.
    """
    classes = {s.get("error_class") for s in state["stages"] if s.get("error_class")}
    for name in ("interrupted", "unexpected", "gpu_unavailable", "asr_backend_unavailable"):
        if name in classes:
            return _EXIT_BY_ERROR_CLASS[name]
    statuses = {s["status"] for s in state["stages"]}
    if "failed" in statuses:
        return EXIT_STAGE_FAILURE
    if "blocked" in statuses:
        return EXIT_PREREQUISITE
    return EXIT_OK


def finalize(
    state: Dict[str, Any],
    *,
    artifacts: Optional[Dict[str, str]] = None,
    status: Optional[str] = None,
    exit_code: Optional[int] = None,
) -> Dict[str, Any]:
    """Close the document: run status, exit code, artifact index, finish timestamp."""
    state["status"] = status or derive_run_status(state)
    if state["status"] not in RUN_STATUSES and state["status"] != "running":
        raise ValueError(f"unknown run status {state['status']!r}")
    state["exit_code"] = (
        exit_code if exit_code is not None else derive_exit_code(state)
    )
    if artifacts:
        state["artifacts"] = dict(artifacts)
    state["finished_at"] = now_iso()
    state["warnings"] = sorted(
        {w for s in state["stages"] for w in s.get("warnings", ())}
        | set(state.get("warnings", ()))
    )
    state["counts"] = compute_counts(state["stages"])
    return state


def write_state(path: Path, state: Dict[str, Any]) -> Path:
    """Atomically persist the run document."""
    fsutil.write_json(Path(path), state)
    return Path(path)


def read_state(path: Path) -> Dict[str, Any]:
    """Read a previously written run document (``{}`` when absent/unreadable)."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return fsutil.read_json_dict(p)
    except (ValueError, OSError):
        return {}
