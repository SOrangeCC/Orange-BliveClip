"""M6 stage registry: thin adapters that *call* the frozen M1-M5 entry points.

Design rules (docs/M6.md §6, §20):

* No business logic lives here. Every executor delegates to an existing milestone
  function; this module only maps a stage onto that function and interprets its result.
* Reuse/resume decisions come from filesystem predicates on artifacts the earlier
  milestones already write, so a rerun is deterministic and observable.
* :func:`plan_stage` is the single source of truth for "run / skip / disable / block";
  the CLI's ``--dry-run`` prints exactly what the real run will decide.
* Heavy or optional dependencies (ffmpeg, torch, the Bilibili client, qwen) are imported
  lazily inside the executor that needs them, so importing this module -- and testing the
  orchestration -- requires none of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from ..analysis.runner import candidates_path
from ..asr import audio, ranges as ranges_mod, transcript
from ..clips.manifest import clips_manifest_path
from ..config import settings as settings_mod
from ..highlights.pipeline import highlights_path
from ..storage import fsutil, progress
from ..storage.normalized_store import jsonl_path, processed_dir

# ---------------------------------------------------------------- stage model

FETCH = "fetch"
ANALYZE_DANMAKU = "analyze-danmaku"
ASR_RANGES = "asr-ranges"
ASR_AUDIO = "asr-audio"
ASR_TRANSCRIBE = "asr-transcribe"
ANALYZE_HIGHLIGHTS = "analyze-highlights"
CUT_CLIPS = "cut-clips"


@dataclass(frozen=True)
class StageSpec:
    """Static description of one pipeline stage."""

    name: str
    requires: Tuple[str, ...] = ()
    produces: Tuple[str, ...] = ()
    needs_video: bool = False
    needs_ffmpeg: bool = False


STAGES: Tuple[StageSpec, ...] = (
    StageSpec(FETCH, produces=("danmaku", "progress")),
    StageSpec(ANALYZE_DANMAKU, requires=("danmaku",), produces=("candidates",)),
    StageSpec(ASR_RANGES, requires=("candidates",), produces=("asr_ranges",)),
    StageSpec(ASR_AUDIO, requires=("asr_ranges",), produces=("audio_status",),
              needs_video=True, needs_ffmpeg=True),
    StageSpec(ASR_TRANSCRIBE, requires=("candidates",),
              produces=("transcripts", "asr_status")),
    StageSpec(ANALYZE_HIGHLIGHTS, requires=("candidates",), produces=("highlights",)),
    StageSpec(CUT_CLIPS, requires=("highlights",), produces=("clips_manifest", "clips_dir"),
              needs_video=True, needs_ffmpeg=True),
)

STAGE_NAMES: Tuple[str, ...] = tuple(s.name for s in STAGES)
SPEC_BY_NAME: Dict[str, StageSpec] = {s.name: s for s in STAGES}

#: Which stage creates which artifact -- used to tell "this run will produce it" apart
#: from "this prerequisite is genuinely missing".
PRODUCER: Dict[str, str] = {key: spec.name for spec in STAGES for key in spec.produces}

#: ``--asr-backend`` choice -> the ``name`` the frozen backend writes into asr_status.json.
ASR_BACKENDS = ("none", "fake", "reference", "qwen3-asr")
BACKEND_STATUS_NAME = {"fake": "fake", "reference": "reference-wav", "qwen3-asr": "qwen3-asr"}

#: The three stages that only make sense when a transcription backend will consume them.
ASR_STAGES = (ASR_RANGES, ASR_AUDIO, ASR_TRANSCRIBE)

TERMINAL_CLIP_STATUSES = ("done", "error", "duplicate", "skipped")


# ---------------------------------------------------------------- artifacts

_ARTIFACT_PATHS: Dict[str, Callable[[Path, str], Path]] = {
    "danmaku": jsonl_path,
    "progress": progress.progress_path,
    "candidates": candidates_path,
    "asr_ranges": transcript.ranges_path,
    "audio_status": audio.audio_status_path,
    "audio_dir": audio.audio_dir,
    "transcripts": transcript.transcripts_path,
    "asr_status": transcript.status_path,
    "highlights": highlights_path,
    "clips_manifest": clips_manifest_path,
    "clips_dir": lambda root, live_id: processed_dir(root, live_id) / "clips",
}


def artifact_path(root: Path, live_id: str, key: str) -> Path:
    try:
        resolve = _ARTIFACT_PATHS[key]
    except KeyError:
        raise KeyError(f"unknown pipeline artifact {key!r}") from None
    return resolve(Path(root), live_id)


@dataclass
class StageContext:
    """Everything a stage needs, resolved once by the runner."""

    root: Path
    live_id: str
    selected: Tuple[str, ...]
    video: Optional[Path] = None
    force: bool = False
    refetch: bool = False
    asr_backend: str = "none"
    asr_device: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)
    llm_adapter: Any = None

    def path(self, key: str) -> Path:
        return artifact_path(self.root, self.live_id, key)

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def option(self, name: str, default: Any) -> Any:
        value = self.options.get(name)
        return default if value is None else value


@dataclass
class StagePlan:
    """The decision about a stage, before (or instead of) running it."""

    action: str                                  # run | skip | disable | block
    reason: str
    error_class: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    stale_inputs: bool = False
    device_requested: Optional[str] = None
    device_used: Optional[str] = None


@dataclass
class StageOutcome:
    """The recorded result of one stage; maps onto a ``pipeline.json`` entry."""

    status: str
    reason: Optional[str] = None
    error_class: Optional[str] = None
    warnings: Sequence[str] = ()
    stale_inputs: bool = False
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    device_requested: Optional[str] = None
    device_used: Optional[str] = None


# ---------------------------------------------------------------- predicates

def _mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime if path.exists() else None
    except OSError:
        return None


def _nonempty(path: Path) -> bool:
    try:
        return path.exists() and (path.is_dir() or path.stat().st_size > 0)
    except OSError:
        return False


def describe(ctx: StageContext, keys: Sequence[str]) -> Dict[str, Any]:
    """Fingerprint artifacts for ``pipeline.json`` (path, existence, size, mtime)."""
    out: Dict[str, Any] = {}
    for key in keys:
        p = ctx.path(key)
        entry: Dict[str, Any] = {"path": str(p), "exists": p.exists()}
        if p.exists():
            try:
                stat = p.stat()
                entry["mtime"] = stat.st_mtime
                entry["files"] = sum(1 for _ in p.glob("*")) if p.is_dir() else stat.st_size
            except OSError:
                entry["unreadable"] = True
        out[key] = entry
    return out


def is_stale(ctx: StageContext, spec: StageSpec) -> bool:
    """True when a present required input is newer than a present output.

    Reported only, never acted upon (docs/M6.md §17, decision 2).
    """
    inputs = [m for m in (_mtime(ctx.path(k)) for k in spec.requires) if m is not None]
    outputs = [m for m in (_mtime(ctx.path(k)) for k in spec.produces) if m is not None]
    if not inputs or not outputs:
        return False
    return max(inputs) > min(outputs)


def _fetch_complete(ctx: StageContext) -> bool:
    if not ctx.exists("danmaku"):
        return False
    return bool(progress.load_progress(ctx.root, ctx.live_id).get("done"))


def _range_ids(ctx: StageContext) -> list:
    return [r.id for r in transcript.read_ranges(ctx.root, ctx.live_id)]


def _audio_complete(ctx: StageContext) -> bool:
    ids = _range_ids(ctx)
    if not ids:
        return False
    status = audio.read_audio_status(ctx.root, ctx.live_id)
    for rid in ids:
        if status.get(rid, {}).get("status") != "done":
            return False
        if not _nonempty(audio.audio_path(ctx.root, ctx.live_id, rid)):
            return False
    return True


def _status_backends(ctx: StageContext) -> set:
    return {str(v.get("backend", ""))
            for v in transcript.read_status(ctx.root, ctx.live_id).values() if v}


def _transcripts_complete(ctx: StageContext) -> bool:
    """All ranges transcribed *and* produced by the backend now requested."""
    if not _nonempty(ctx.path("transcripts")):
        return False
    ids = _range_ids(ctx)
    if not ids:
        return False
    status = transcript.read_status(ctx.root, ctx.live_id)
    if any(status.get(rid, {}).get("status") != "done" for rid in ids):
        return False
    return BACKEND_STATUS_NAME.get(ctx.asr_backend) in _status_backends(ctx)


def transcript_provenance(ctx: StageContext) -> str:
    """Classify existing transcript text so no report can over-claim what it proves.

    ``absent``      -- no transcripts; M4 scores danmaku only.
    ``placeholder`` -- the dependency-free M3A ``fake`` backend (``[fake a-b]`` text).
    ``mixed``       -- placeholder text mixed with other backends.
    ``synthetic``   -- the energy/reference backend: real audio, no real model.
    ``model``       -- a model backend ran; its device needs separate evidence.
    ``unknown``     -- transcripts with no M3 status to judge them by.
    """
    if not _nonempty(ctx.path("transcripts")):
        return "absent"
    backends = _status_backends(ctx)
    if not backends:
        return "unknown"
    if backends == {"fake"}:
        return "placeholder"
    if "fake" in backends:
        return "mixed"
    if backends == {"reference-wav"}:
        return "synthetic"
    if "qwen3-asr" in backends:
        return "model"
    return "unknown"


def _clips(ctx: StageContext) -> list:
    path = ctx.path("clips_manifest")
    if not path.exists():
        return []
    try:
        return list(fsutil.read_json_dict(path).get("clips", []))
    except (ValueError, OSError):
        return []


def _highlight_count(ctx: StageContext) -> Optional[int]:
    if not ctx.exists("highlights"):
        return None
    try:
        value = fsutil.read_json_dict(ctx.path("highlights")).get("candidate_count")
    except (ValueError, OSError):
        return None
    return None if value is None else int(value)


def _clips_complete(ctx: StageContext) -> bool:
    entries = _clips(ctx)
    if not entries:
        return False
    expected = _highlight_count(ctx)
    if expected is not None and len(entries) != expected:
        return False
    for entry in entries:
        if entry.get("status") not in TERMINAL_CLIP_STATUSES:
            return False
        if entry.get("status") == "done" and not _nonempty(Path(entry.get("output") or "")):
            return False
    return any(e.get("status") == "done" for e in entries)


# ---------------------------------------------------------------- planning

def _media_gate(ctx: StageContext, spec: StageSpec) -> Optional[StagePlan]:
    if spec.needs_video:
        if ctx.video is None:
            return StagePlan("block", f"--video is required to run '{spec.name}'",
                             "video_required")
        if not Path(ctx.video).exists():
            return StagePlan("block", f"source video not found: {ctx.video}", "video_not_found")
    if spec.needs_ffmpeg:
        from ..clips.extract import ffmpeg_available

        if not ffmpeg_available():
            return StagePlan("block", "ffmpeg/ffprobe not found on PATH", "ffmpeg_missing")
    return None


def _policy_disable(ctx: StageContext, spec: StageSpec) -> Optional[StagePlan]:
    """Stages turned off by configuration rather than by artifact state."""
    if ctx.asr_backend != "none" or spec.name not in ASR_STAGES:
        return None
    warnings: Tuple[str, ...] = ()
    if spec.name == ASR_TRANSCRIBE:
        provenance = transcript_provenance(ctx)
        if provenance != "absent":
            warnings = (f"asr_backend=none disables transcription, but existing transcripts "
                        f"(provenance={provenance}) will still be consumed by "
                        f"{ANALYZE_HIGHLIGHTS}",)
    return StagePlan("disable", "asr_backend=none", warnings=warnings)


def _missing_required(ctx: StageContext, spec: StageSpec) -> Optional[StagePlan]:
    """Block only when a required artifact is absent *and* this run will not create it."""
    for key in spec.requires:
        if ctx.exists(key):
            continue
        producer = PRODUCER.get(key)
        will_produce = (producer is not None and producer in ctx.selected
                        and producer != spec.name
                        and _policy_disable(ctx, SPEC_BY_NAME[producer]) is None)
        if will_produce:
            continue
        if key == "danmaku":
            return StagePlan("block",
                             f"no danmaku data for live {ctx.live_id} and stage "
                             f"'{FETCH}' is not selected",
                             "missing_live_data")
        return StagePlan(
            "block",
            f"required artifact '{key}' is missing"
            + (f"; run stage '{producer}' (or widen --from-stage)" if producer else ""),
            "upstream_artifact_missing",
        )
    return None


def _plan_fetch(ctx: StageContext) -> StagePlan:
    if ctx.refetch:
        return StagePlan("run", "--refetch requested (danmaku.jsonl will be rewritten)")
    if _fetch_complete(ctx) and not ctx.force:
        return StagePlan("skip", "danmaku.jsonl already complete")
    if _fetch_complete(ctx) and ctx.force:
        return StagePlan("skip", "danmaku.jsonl already complete; --refetch to re-collect",
                         warnings=("--force does not re-collect danmaku: use --refetch "
                                   "(it rewrites danmaku.jsonl)",))
    return StagePlan("run", "collection incomplete; resuming append-only")


def _plan_asr_audio(ctx: StageContext, spec: StageSpec) -> StagePlan:
    if ctx.asr_backend in ("none", "fake"):
        return StagePlan("disable",
                         f"asr_backend={ctx.asr_backend} consumes no extracted audio")
    gate = _media_gate(ctx, spec)
    if gate is not None:
        return gate
    if _audio_complete(ctx) and not ctx.force:
        return StagePlan("skip", "every ASR range already has a valid WAV")
    return StagePlan("run", "--force requested" if ctx.force else "audio incomplete")


def _plan_cut_clips(ctx: StageContext, spec: StageSpec) -> StagePlan:
    gate = _media_gate(ctx, spec)
    if gate is not None:
        return gate
    if _clips_complete(ctx) and not ctx.force:
        return StagePlan("skip", "clips.json already covers every highlight candidate")
    return StagePlan("run", "--force requested" if ctx.force else "clips missing or incomplete")


def _plan_transcribe(ctx: StageContext, spec: StageSpec) -> StagePlan:
    backend = ctx.asr_backend
    device = ctx.asr_device or "cuda"

    if backend not in ASR_BACKENDS:
        return StagePlan("block", f"unsupported --asr-backend {backend!r}",
                         "asr_backend_unavailable")
    if ctx.asr_device is not None and backend != "qwen3-asr":
        return StagePlan("block",
                         f"--asr-device={ctx.asr_device} only applies to "
                         f"--asr-backend=qwen3-asr",
                         "invalid_request")

    # A hardware block is more fundamental than pending work: check it first, so a
    # requested CUDA run never turns into a CPU run behind the user's back.
    if backend == "qwen3-asr" and device == "cuda":
        available, why = cuda_available()
        if not available:
            return StagePlan(
                "block",
                f"CUDA requested for {backend} but unavailable ({why})",
                "asr_backend_unavailable" if why == "torch_unavailable" else "gpu_unavailable",
                device_requested=device,
            )

    if backend in ("reference", "qwen3-asr") and not _audio_complete(ctx):
        if ASR_AUDIO in ctx.selected:
            gate = _media_gate(ctx, SPEC_BY_NAME[ASR_AUDIO])
            if gate is not None:
                return gate
            return StagePlan("run", f"audio incomplete; '{ASR_AUDIO}' will resume it")
        return StagePlan(
            "block",
            "no extracted ASR audio: include the 'asr-audio' stage "
            "(--from-stage asr-audio) and pass --video",
            "upstream_artifact_missing",
        )

    if _transcripts_complete(ctx) and not ctx.force:
        warnings: Tuple[str, ...] = ()
        if transcript_provenance(ctx) == "placeholder":
            warnings = ("saved transcripts come from the 'fake' backend: placeholder text, "
                        "not real speech recognition",)
        return StagePlan("skip", f"all ASR ranges already transcribed by '{backend}'",
                         warnings=warnings)

    if (not ctx.force and _nonempty(ctx.path("transcripts")) and _status_backends(ctx)
            and BACKEND_STATUS_NAME.get(backend) not in _status_backends(ctx)):
        return StagePlan(
            "skip",
            f"transcripts are complete but were produced by "
            f"{sorted(_status_backends(ctx))}, not by '{backend}'",
            warnings=(f"requested asr_backend={backend} differs from the backend that wrote "
                      "the saved transcripts; pass --force to re-transcribe",),
        )

    if backend == "qwen3-asr":
        return StagePlan("run", f"transcribe with {backend} on '{device}' (explicitly requested)",
                         device_requested=device, device_used=device)
    if backend == "fake":
        return StagePlan("run", "transcribe with the dependency-free 'fake' backend "
                                "(placeholder text)")
    return StagePlan("run", f"transcribe with '{backend}'")


def plan_stage(ctx: StageContext, spec: StageSpec) -> StagePlan:
    """Decide this stage's action. ``--dry-run`` shows exactly these decisions."""
    if spec.name not in ctx.selected:
        return StagePlan("disable", "outside --from-stage/--to-stage range")

    disabled = _policy_disable(ctx, spec)
    if disabled is not None:
        return disabled

    missing = _missing_required(ctx, spec)
    if missing is not None:
        return missing

    if spec.name == FETCH:
        return _plan_fetch(ctx)
    if spec.name == ASR_AUDIO:
        return _plan_asr_audio(ctx, spec)
    if spec.name == ASR_TRANSCRIBE:
        return _plan_transcribe(ctx, spec)
    if spec.name == CUT_CLIPS:
        return _plan_cut_clips(ctx, spec)

    key = spec.produces[0]
    stale = is_stale(ctx, spec)
    warnings: Tuple[str, ...] = ()
    if stale:
        warnings = tuple(
            f"{ctx.path(k).name} is newer than {ctx.path(key).name}; reusing the cached "
            "output (pass --force to recompute)"
            for k in spec.requires
            if _mtime(ctx.path(k)) is not None and _mtime(ctx.path(key)) is not None
            and _mtime(ctx.path(k)) > _mtime(ctx.path(key))
        )
    if ctx.exists(key) and not ctx.force:
        return StagePlan("skip", f"{key} already exists", warnings=warnings, stale_inputs=stale)
    return StagePlan("run", "--force requested" if ctx.exists(key) else f"{key} missing",
                     stale_inputs=stale)


# ---------------------------------------------------------------- device probe

def cuda_available() -> Tuple[bool, str]:
    """Report CUDA truth without starting a model or inventing a device.

    ``torch`` is imported lazily so this layer stays importable -- and the pipeline
    stays testable -- on machines where it is not installed.
    """
    try:
        import torch
    except Exception:
        return False, "torch_unavailable"
    try:
        if not torch.cuda.is_available():
            return False, "cuda_not_available"
    except Exception as exc:  # pragma: no cover - defensive probe
        return False, f"cuda_probe_error:{type(exc).__name__}"
    return True, "cuda_available"


# ---------------------------------------------------------------- executors

def danmaku_client_factory(settings):
    """Seam for tests: patch ``app.pipeline.stages.danmaku_client_factory``."""
    from ..api.danmaku_client import DanmakuClient

    return DanmakuClient(settings)


def exec_fetch(ctx: StageContext) -> StageOutcome:
    """M1: collect (or resume collecting) the historical danmaku."""
    from ..danmaku.collector import Collector
    from ..storage import normalized_store

    settings = settings_mod.Settings()
    collector = Collector(
        danmaku_client_factory(settings),
        root=ctx.root,
        live_id=ctx.live_id,
        page_size=settings.page_size,
    )
    # Ordinary runs never truncate: resume=True keeps danmaku.jsonl append-only.
    stats = collector.run(resume=not ctx.refetch)
    normalized_store.write_meta(ctx.root, ctx.live_id, {"live_id": ctx.live_id, **stats.to_dict()})
    return StageOutcome(
        "ok",
        reason="--refetch (truncating)" if ctx.refetch else "resume",
        summary={
            "pages_fetched": stats.pages_fetched,
            "pages_reused": stats.pages_reused,
            "records_written": stats.records_written,
            "total": stats.total,
            "done": stats.done,
        },
    )


def exec_analyze_danmaku(ctx: StageContext) -> StageOutcome:
    """M2: burst/candidate analysis over the normalized danmaku."""
    from ..analysis import CandidateParams
    from ..analysis.runner import run_analysis

    result = run_analysis(
        root=ctx.root,
        live_id=ctx.live_id,
        window_size=float(ctx.option("window_size", 5.0)),
        params=CandidateParams(min_score=float(ctx.option("min_burst_score", 0.5))),
    )
    return StageOutcome(
        "ok",
        reason="danmaku analyzed",
        summary={
            "record_count": result.record_count,
            "text_danmaku_count": result.text_danmaku_count,
            "stream_duration": result.stream_duration,
            "burst_window_count": result.burst_window_count,
            "candidate_count": result.candidate_count,
        },
    )


def exec_asr_ranges(ctx: StageContext) -> StageOutcome:
    """M3A: candidate windows -> persisted, merged, clamped ASR ranges."""
    from ..asr import build_ranges

    payload = fsutil.read_json_dict(candidates_path(ctx.root, ctx.live_id))
    intervals = payload.get("candidates", [])
    stream_end = payload.get("stream_duration")
    stream_end = None if stream_end is None else float(stream_end)
    ranges = build_ranges(intervals, stream_end)
    # Same artifact shape as the frozen run_asr writes, so a pipeline-produced
    # asr_ranges.json is indistinguishable from a stage-CLI-produced one.
    path = transcript.write_ranges(
        ctx.root,
        ctx.live_id,
        ranges,
        meta={
            "parameters": {
                "context_before": ranges_mod.DEFAULT_CONTEXT_BEFORE,
                "context_after": ranges_mod.DEFAULT_CONTEXT_AFTER,
                "merge_gap": ranges_mod.DEFAULT_MERGE_GAP,
                "backend": BACKEND_STATUS_NAME.get(ctx.asr_backend, ctx.asr_backend),
                "audio_source": f"processed/{ctx.live_id}",
            }
        },
    )
    return StageOutcome(
        "ok",
        reason="ranges persisted",
        summary={
            "candidate_count": len(intervals),
            "range_count": len(ranges),
            "audio_seconds": round(sum(r.duration for r in ranges), 1),
            "ranges_path": str(path),
        },
    )


def exec_asr_audio(ctx: StageContext) -> StageOutcome:
    """M3B: per-range WAV extraction (the frozen stage owns per-range resume)."""
    result = audio.run_extract_audio(ctx.root, ctx.live_id, str(ctx.video), force=ctx.force)
    summary = {
        "range_count": result.range_count,
        "extracted": result.extracted,
        "skipped_done": result.skipped_done,
        "failed": result.failed,
        "audio_dir": str(result.audio_dir),
        "errors": list(result.errors)[:10],
    }
    if not result.ok:
        return StageOutcome("failed", reason="range failures",
                            error_class="asr_audio_failed", summary=summary)
    return StageOutcome("ok", reason="audio complete", summary=summary)


def exec_asr_transcribe(ctx: StageContext) -> StageOutcome:
    """M3A/M3B: run the selected backend over the persisted ranges."""
    from ..asr import FakeASRBackend, run_asr

    device = ctx.asr_device or "cuda"

    if ctx.asr_backend == "fake":
        result = run_asr(ctx.root, ctx.live_id, FakeASRBackend(), force=ctx.force)
    elif ctx.asr_backend == "reference":
        from ..asr.reference_backend import run_asr_from_wavs

        result = run_asr_from_wavs(ctx.root, ctx.live_id, force=ctx.force)
    elif ctx.asr_backend == "qwen3-asr":
        from ..asr.qwen_backend import run_asr_from_qwen

        # The device is always named explicitly: leaving it unset would let the frozen
        # backend silently prefer CPU and make a "CUDA validated" claim untrue.
        result = run_asr_from_qwen(ctx.root, ctx.live_id, force=ctx.force, device=device)
    else:  # pragma: no cover - guarded by planning
        return StageOutcome("blocked", reason=f"unsupported asr_backend {ctx.asr_backend!r}",
                            error_class="asr_backend_unavailable")

    summary = {
        "asr_backend": ctx.asr_backend,
        "range_count": result.range_count,
        "transcribed": result.transcribed,
        "skipped_done": result.skipped_done,
        "reused_raw": result.reused_raw,
        "failed": result.failed,
        "transcript_segments": result.transcript_segments,
        "errors": list(result.errors)[:10],
    }
    is_model = ctx.asr_backend == "qwen3-asr"
    if not result.ok:
        return StageOutcome("failed", reason="range failures",
                            error_class="asr_transcribe_failed", summary=summary,
                            device_requested=device if is_model else None,
                            device_used=device if is_model else None)

    if ctx.asr_backend == "fake":
        return StageOutcome("degraded", reason="placeholder transcripts",
                            error_class="placeholder_transcripts",
                            warnings=("'fake' emits '[fake <start>-<end>]' text; ranking built "
                                      "on it is not real ASR evidence",),
                            summary=summary)
    if ctx.asr_backend == "reference":
        return StageOutcome("degraded", reason="synthetic reference transcription",
                            error_class="synthetic_transcripts", summary=summary)
    return StageOutcome(
        "ok" if device == "cuda" else "degraded",
        reason=f"transcribed on '{device}'",
        error_class=None if device == "cuda" else "cpu_asr",
        warnings=() if device == "cuda" else ("ASR ran on CPU: functional, but this is NOT "
                                             "CUDA validation",),
        summary=summary,
        device_requested=device,
        device_used=device,
    )


def exec_analyze_highlights(ctx: StageContext) -> StageOutcome:
    """M4: score + rank candidates against whatever transcript text exists."""
    from ..highlights.pipeline import run_highlights

    result = run_highlights(root=ctx.root, live_id=ctx.live_id, llm_adapter=ctx.llm_adapter)
    provenance = transcript_provenance(ctx)
    summary = {
        "candidate_count": result["candidate_count"],
        "transcript_segments_found": result["transcript_segments_found"],
        "llm_adapter": result["llm_used"],
        "transcript_provenance": provenance,
    }
    if provenance == "absent":
        return StageOutcome("degraded", reason="danmaku-only scoring",
                            error_class="no_transcripts",
                            warnings=("no transcripts: ranking uses the danmaku component only",),
                            summary=summary)
    if provenance in ("placeholder", "mixed"):
        return StageOutcome("degraded", reason="ranking built on placeholder transcripts",
                            error_class="placeholder_transcripts",
                            warnings=("transcript text came from the 'fake' backend: highlight "
                                      "ranking here is plumbing evidence, not quality evidence",),
                            summary=summary)
    if provenance == "synthetic":
        return StageOutcome("degraded", reason="ranking built on synthetic reference text",
                            error_class="synthetic_transcripts", summary=summary)
    return StageOutcome("ok", reason="highlights ranked", summary=summary)


def exec_cut_clips(ctx: StageContext) -> StageOutcome:
    """M5: FFmpeg extraction from the (read-only) source recording."""
    from ..clips.pipeline import run_clips

    result = run_clips(
        root=ctx.root,
        live_id=ctx.live_id,
        video=Path(ctx.video),
        pre_roll=float(ctx.option("pre_roll", 2.0)),
        post_roll=float(ctx.option("post_roll", 2.0)),
        max_clips=int(ctx.option("max_clips", 10)),
        min_duration=float(ctx.option("min_clip_duration", 1.0)),
        duration=ctx.options.get("duration"),
        accurate=bool(ctx.option("accurate", False)),
        force=ctx.force,
    )
    summary = {k: result[k] for k in
               ("clip_count", "planned", "done", "failed", "error", "duplicate", "skipped")}
    summary["manifest_path"] = result["manifest_path"]
    if summary["clip_count"] == 0:
        return StageOutcome("failed", reason="highlights.json contains no candidates",
                            error_class="no_valid_clips", summary=summary)
    warnings = []
    if summary["error"] > summary["done"]:
        warnings.append(
            f"{summary['error']} of {summary['clip_count']} candidates were rejected before "
            "extraction: most of the stream is not inside this media file "
            "(see time_base.alignment)"
        )
    if summary["done"] == 0:
        return StageOutcome("failed", reason="no candidate produced a clip",
                            error_class="no_valid_clips", warnings=warnings, summary=summary)
    if summary["failed"]:
        return StageOutcome("degraded", reason="partial extraction",
                            error_class="clip_extraction_partial",
                            warnings=tuple(warnings) + (f"{summary['failed']} clip(s) failed; "
                                                        "a rerun resumes them",),
                            summary=summary)
    return StageOutcome("ok", reason="clips generated", warnings=tuple(warnings), summary=summary)


#: Seam used by the orchestration tests: swap these to drive the runner without ffmpeg,
#: torch, or network (the same pattern M5 uses for ``extract_clip``).
EXECUTORS: Dict[str, Callable[[StageContext], StageOutcome]] = {
    FETCH: exec_fetch,
    ANALYZE_DANMAKU: exec_analyze_danmaku,
    ASR_RANGES: exec_asr_ranges,
    ASR_AUDIO: exec_asr_audio,
    ASR_TRANSCRIBE: exec_asr_transcribe,
    ANALYZE_HIGHLIGHTS: exec_analyze_highlights,
    CUT_CLIPS: exec_cut_clips,
}


# ---------------------------------------------------------------- execution

_PLAN_ONLY_STATUS = {"skip": "skipped", "disable": "disabled", "block": "blocked"}


def _outcome_from_plan(plan: StagePlan) -> StageOutcome:
    return StageOutcome(
        _PLAN_ONLY_STATUS[plan.action],
        reason=plan.reason,
        error_class=plan.error_class,
        warnings=plan.warnings,
        stale_inputs=plan.stale_inputs,
        device_requested=plan.device_requested,
        device_used=plan.device_used,
    )


def run_stage(ctx: StageContext, spec: StageSpec) -> StageOutcome:
    """Plan, then execute only if the plan calls for work."""
    plan = plan_stage(ctx, spec)
    if plan.action != "run":
        outcome = _outcome_from_plan(plan)
    else:
        outcome = EXECUTORS[spec.name](ctx)
        outcome.stale_inputs = plan.stale_inputs
        outcome.device_requested = plan.device_requested or outcome.device_requested
        outcome.device_used = plan.device_used or outcome.device_used
        if plan.warnings:
            outcome.warnings = tuple(plan.warnings) + tuple(outcome.warnings)
    outcome.inputs = describe(ctx, spec.requires)
    outcome.outputs = describe(ctx, spec.produces)
    return outcome
