"""M6 runner: resolve a request, execute the stage registry, record the truth.

The runner does no media or analysis work of its own. Its whole job is four things:

1. turn CLI/library arguments into a contiguous selected stage range;
2. ask :func:`app.pipeline.stages.plan_stage` what to do (the single source of truth
   shared with ``--dry-run``) and call the frozen milestone entry points when the plan
   says "run";
3. persist ``pipeline.json`` atomically after **every** stage transition, so a crash or
   Ctrl-C leaves a resumable, truthful document;
4. classify what happened into a stage status, an error class and an exit code without
   ever overstating the evidence (the ``assurance`` block).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..api.http import ApiError, HttpError
from . import stages as stage_mod
from . import status as status_mod
from . import timebase
from .stages import (
    ASR_BACKENDS,
    ASR_STAGES,
    ASR_TRANSCRIBE,
    PRODUCER,
    STAGES,
    STAGE_NAMES,
    StageContext,
    StageOutcome,
)

#: Values a caller may ask the ASR model to run on; anything else is a usage error.
ASR_DEVICES = ("cuda", "cpu")

_NETWORK_ERRORS: Tuple[type, ...] = (HttpError, ApiError, ConnectionError, TimeoutError, OSError)


class InvalidRequest(ValueError):
    """A request no stage could honour: unknown stage name, empty range, bad flag value.

    Raised before any work starts so the CLI can report it as a usage problem (exit 2)
    instead of dressing it up as a stage failure.
    """


def _index_of(name: str) -> int:
    try:
        return STAGE_NAMES.index(name)
    except ValueError:
        raise InvalidRequest(
            f"unknown stage {name!r}; expected one of {', '.join(STAGE_NAMES)}"
        ) from None


def resolve_range(
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
) -> Tuple[str, ...]:
    """Contiguous stage range -- the only partial-run model in M6 v1."""
    low = 0 if from_stage is None else _index_of(from_stage)
    high = len(STAGE_NAMES) - 1 if to_stage is None else _index_of(to_stage)
    if low > high:
        raise InvalidRequest(
            f"empty stage range: --from-stage {from_stage!r} runs after "
            f"--to-stage {to_stage!r}"
        )
    return STAGE_NAMES[low:high + 1]


def build_context(
    root: Path,
    live_id: str,
    *,
    video: Optional[Path] = None,
    selected: Tuple[str, ...] = STAGE_NAMES,
    force: bool = False,
    refetch: bool = False,
    asr_backend: str = "none",
    asr_device: Optional[str] = None,
    **options: Any,
) -> StageContext:
    return StageContext(
        root=Path(root),
        live_id=str(live_id),
        selected=tuple(selected),
        video=None if video is None else Path(video),
        force=bool(force),
        refetch=bool(refetch),
        asr_backend=asr_backend,
        asr_device=asr_device,
        options={k: v for k, v in options.items() if v is not None},
    )


def _validate(asr_backend: str, asr_device: Optional[str]) -> None:
    if asr_backend not in ASR_BACKENDS:
        raise InvalidRequest(
            f"unsupported --asr-backend {asr_backend!r}; "
            f"expected one of {', '.join(ASR_BACKENDS)}"
        )
    if asr_device is not None and asr_device not in ASR_DEVICES:
        raise InvalidRequest(
            f"unsupported --asr-device {asr_device!r}; expected one of {', '.join(ASR_DEVICES)}"
        )
    # A missing video file is NOT raised here: it is reported per stage as
    # video_not_found, so pipeline.json records which stage needed the media.


def _classify(exc: BaseException) -> str:
    if isinstance(exc, _NETWORK_ERRORS) and not isinstance(exc, (MemoryError, NotImplementedError)):
        return "network"
    return "unexpected"


def _outcome_of_exception(exc: BaseException) -> StageOutcome:
    return StageOutcome(
        "failed",
        reason=f"{type(exc).__name__}: {exc}",
        error_class=_classify(exc),
    )


def _not_attempted(
    ctx: StageContext,
    spec: stage_mod.StageSpec,
    records: Dict[str, Dict[str, Any]],
) -> Optional[Tuple[str, str, str]]:
    """Return ``(producer, artifact, producer_status)`` when upstream left a hole.

    Only the *dependency* graph halts work, never the linear stage order: an ASR stage
    that failed does not stop ``analyze-highlights`` (M4 scores danmaku-only by design),
    but a failed ``analyze-danmaku`` does stop everything that needs candidates.
    """
    for key in spec.requires:
        if ctx.exists(key):
            continue
        producer = PRODUCER.get(key)
        record = records.get(producer) if producer else None
        if record is not None and record["status"] in ("failed", "blocked"):
            return producer, key, record["status"]
    return None


def _record_for(
    spec: stage_mod.StageSpec,
    outcome: StageOutcome,
    started_at: str,
    elapsed: float,
) -> Dict[str, Any]:
    return status_mod.stage_record(
        spec.name,
        outcome.status,
        reason=outcome.reason,
        error_class=outcome.error_class,
        warnings=outcome.warnings,
        stale_inputs=outcome.stale_inputs,
        inputs=outcome.inputs,
        outputs=outcome.outputs,
        summary=outcome.summary,
        device_requested=outcome.device_requested,
        device_used=outcome.device_used,
        started_at=started_at,
        finished_at=status_mod.now_iso(),
        elapsed_seconds=round(elapsed, 3),
    )


def _plan_rows(ctx: StageContext) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spec in STAGES:
        plan = stage_mod.plan_stage(ctx, spec)
        rows.append({
            "stage": spec.name,
            "action": plan.action,
            "reason": plan.reason,
            "error_class": plan.error_class,
            "stale_inputs": plan.stale_inputs,
            "warnings": list(plan.warnings),
        })
    return rows


def _artifact_index(ctx: StageContext) -> Dict[str, str]:
    keys = ("candidates", "asr_ranges", "transcripts", "highlights", "clips_manifest",
            "clips_dir", "danmaku")
    return {key: str(ctx.path(key)) for key in keys if ctx.exists(key)}


def _asr_block(ctx: StageContext, state: Dict[str, Any]) -> Dict[str, Any]:
    transcribe = next(
        (r for r in state["stages"] if r["name"] == ASR_TRANSCRIBE), None
    )
    backend = state["request"]["asr_backend"]
    return {
        "backend": backend,
        "enabled": backend != "none" and any(
            name in state["request"]["stages"] for name in ASR_STAGES
        ),
        "device_requested": state["request"]["asr_device"],
        "device_used": transcribe.get("device_used") if transcribe else None,
        "stage_status": transcribe.get("status") if transcribe else None,
        "transcript_provenance": stage_mod.transcript_provenance(ctx),
        "cuda_validated": bool(
            transcribe
            and transcribe["status"] == "ok"
            and transcribe.get("device_used") == "cuda"
        ),
    }


def _set_assurance(state: Dict[str, Any], asr: Dict[str, Any]) -> None:
    """Set the honesty flags, then say out loud what they mean.

    These are deliberately conservative: nothing in M6 v1 can prove real ASR quality,
    CUDA execution, a stream/media time correspondence, or the semantic value of a clip.
    """
    alignment = state["time_base"].get("alignment")
    assurance = state["assurance"]
    assurance["cuda_validated"] = asr["cuda_validated"]
    assurance["asr_validated"] = asr["cuda_validated"]
    assurance["timeline_alignment_validated"] = alignment == timebase.ALIGNED
    assurance["highlight_quality_validated"] = False

    warnings = set(state.get("warnings", ()))
    if not assurance["cuda_validated"]:
        warnings.add(
            "CUDA NOT validated: no Qwen3-ASR stage ran on a CUDA device in this run"
        )
    if asr["transcript_provenance"] in ("placeholder", "mixed"):
        warnings.add(
            "saved transcripts contain placeholder ('fake' backend) text: ranking here is "
            "plumbing evidence, not ASR or highlight quality evidence"
        )
    elif asr["transcript_provenance"] == "synthetic":
        warnings.add(
            "transcripts come from the synthetic reference backend, not a speech model"
        )
    if alignment == timebase.UNVERIFIED_PARTIAL:
        warnings.add(
            "stream-time to media-time correspondence NOT proven (file is a partial "
            "recording, offset_seconds stays null)"
        )
    state["warnings"] = sorted(warnings)


def run_pipeline(
    root: Path,
    live_id: str,
    *,
    video: Optional[Path] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    force: bool = False,
    refetch: bool = False,
    asr_backend: str = "none",
    asr_device: Optional[str] = None,
    pre_roll: float = 2.0,
    post_roll: float = 2.0,
    max_clips: int = 10,
    min_clip_duration: float = 1.0,
    duration: Optional[float] = None,
    accurate: bool = False,
    window_size: float = 5.0,
    min_burst_score: float = 0.5,
    dry_run: bool = False,
    llm_adapter: Any = None,
) -> Dict[str, Any]:
    """Orchestrate M1-M5 over one live, resuming from artifacts already on disk.

    Returns a summary dict carrying ``status``, ``exit_code`` and the per-stage records;
    the same content is persisted to ``processed/<live_id>/pipeline.json``.
    """
    selected = resolve_range(from_stage, to_stage)
    _validate(asr_backend, asr_device)

    ctx = build_context(
        root,
        live_id,
        video=video,
        selected=selected,
        force=force,
        refetch=refetch,
        asr_backend=asr_backend,
        asr_device=asr_device,
        window_size=window_size,
        min_burst_score=min_burst_score,
        pre_roll=pre_roll,
        post_roll=post_roll,
        max_clips=max_clips,
        min_clip_duration=min_clip_duration,
        duration=duration,
        accurate=accurate,
    )
    ctx.llm_adapter = llm_adapter

    request = {
        "out_dir": str(Path(root)),
        "video": None if video is None else str(video),
        "stages_requested": [
            "all" if from_stage is None and to_stage is None else f"{from_stage}..{to_stage}"
        ],
        "from_stage": from_stage,
        "to_stage": to_stage,
        "stages": list(selected),
        "force": bool(force),
        "refetch": bool(refetch),
        "asr_backend": asr_backend,
        "asr_device": asr_device,
        "max_clips": int(max_clips),
        "pre_roll": float(pre_roll),
        "post_roll": float(post_roll),
        "min_clip_duration": float(min_clip_duration),
        "duration": None if duration is None else float(duration),
        "accurate": bool(accurate),
        "window_size": float(window_size),
        "min_burst_score": float(min_burst_score),
        "llm_adapter": "null" if llm_adapter is None else type(llm_adapter).__name__,
        "dry_run": bool(dry_run),
    }

    state = status_mod.new_state(ctx.live_id, request)
    state["time_base"] = timebase.probe(
        ctx.root, ctx.live_id, ctx.video, request["duration"]
    )
    state_path = status_mod.pipeline_status_path(ctx.root, ctx.live_id)

    if dry_run:
        rows = _plan_rows(ctx)
        state["status"] = "dry_run"
        state["exit_code"] = status_mod.EXIT_OK
        # Plan warnings are part of the decision, so a dry run surfaces them too.
        dry_warnings = sorted({w for row in rows for w in row["warnings"]})
        return {
            "live_id": ctx.live_id,
            "status": "dry_run",
            "exit_code": status_mod.EXIT_OK,
            "dry_run": True,
            "state_path": str(state_path),
            "plan": rows,
            "stages": rows,
            "counts": {},
            "warnings": dry_warnings,
            "time_base": state["time_base"],
            "asr": _asr_block(ctx, state),
            "request": request,
        }

    status_mod.write_state(state_path, state)

    records: Dict[str, Dict[str, Any]] = {}
    interrupted = False
    for spec in STAGES:
        hole = _not_attempted(ctx, spec, records)
        started_at = status_mod.now_iso()
        t0 = time.monotonic()
        if hole is not None:
            producer, key, producer_status = hole
            outcome = StageOutcome(
                "disabled",
                reason=f"not attempted: stage '{producer}' is {producer_status} and "
                       f"'{key}' is not on disk",
                inputs=stage_mod.describe(ctx, spec.requires),
            )
        else:
            try:
                outcome = stage_mod.run_stage(ctx, spec)
            except KeyboardInterrupt:
                outcome = StageOutcome(
                    "failed", reason="interrupted by user", error_class="interrupted"
                )
                interrupted = True
            except Exception as exc:  # one stage's crash must not lose the run record
                outcome = _outcome_of_exception(exc)
        record = _record_for(spec, outcome, started_at, time.monotonic() - t0)
        records[spec.name] = record
        status_mod.upsert_stage(state, record)
        status_mod.write_state(state_path, state)
        if interrupted:
            break

    if interrupted:
        remaining = [s for s in STAGES if s.name not in records]
        for spec in remaining:
            record = status_mod.stage_record(
                spec.name, "disabled", reason="not attempted: run interrupted"
            )
            records[spec.name] = record
            status_mod.upsert_stage(state, record)
        status_mod.write_state(state_path, state)

    # Re-probe: an executed analyze-danmaku can supply the stream duration the run
    # started without.
    state["time_base"] = timebase.probe(
        ctx.root, ctx.live_id, ctx.video, request["duration"]
    )
    asr = _asr_block(ctx, state)
    state["asr"] = asr
    _set_assurance(state, asr)
    status_mod.finalize(state, artifacts=_artifact_index(ctx))
    status_mod.write_state(state_path, state)

    return {
        "live_id": ctx.live_id,
        "status": state["status"],
        "exit_code": state["exit_code"],
        "dry_run": False,
        "state_path": str(state_path),
        "counts": state["counts"],
        "stages": [
            {
                "stage": r["name"],
                "status": r["status"],
                "reason": r["reason"],
                "error_class": r["error_class"],
            }
            for r in state["stages"]
        ],
        "time_base": state["time_base"],
        "asr": asr,
        "assurance": state["assurance"],
        "warnings": state["warnings"],
        "artifacts": state["artifacts"],
        "request": request,
    }
