"""M5 end-to-end pipeline: load M4 highlights, plan, extract, manifest.

Input (existing artifact):
  processed/<live_id>/highlights.json    -- M4 output

Optional duration source:
  processed/<live_id>/candidates.json    -- M2 output (stream_duration field)

Output:
  processed/<live_id>/clips.json         -- clip manifest
  processed/<live_id>/clips/*.mp4        -- clip files
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analysis.runner import candidates_path
from ..highlights.pipeline import highlights_path
from ..storage import fsutil
from .extract import extract_clip, ffmpeg_available, ffprobe_duration
from .manifest import clips_manifest_path, write_manifest
from .plan import ClipPlan, clip_filename, plan_clips

logger = logging.getLogger(__name__)


def _source_duration(
    root: Path,
    live_id: str,
    video: Path,
    cli_override: Optional[float],
) -> tuple[Optional[float], str]:
    """Determine source duration and its provenance.

    The file passed as ``video`` is what gets cut, so probing it is
    authoritative. M2's ``stream_duration`` describes the whole live stream and
    can exceed a partial recording: clamping against it lets candidates past the
    end of the file through, where ffmpeg seeks beyond EOF and still exits 0 with
    a near-empty clip that gets reported as done.

    Returns (duration_or_None, source_tag).
    """
    if cli_override is not None:
        return (float(cli_override), "cli")

    probed = ffprobe_duration(video)
    if probed is not None:
        return (probed, "ffprobe")

    cpath = candidates_path(root, live_id)
    if cpath.exists():
        try:
            obj = fsutil.read_json_dict(cpath)
            sd = obj.get("stream_duration")
            if sd is not None:
                return (float(sd), "candidates.json")
        except (OSError, ValueError):
            pass

    return (None, "unknown")


def _load_highlights(root: Path, live_id: str) -> Dict[str, Any]:
    path = highlights_path(root, live_id)
    if not path.exists():
        raise FileNotFoundError(f"M4 highlights.json not found: {path}")
    return fsutil.read_json_dict(path)


def _plan_from_highlights(
    highlights: Dict[str, Any],
    source_duration: Optional[float],
    *,
    pre_roll: float,
    post_roll: float,
    max_clips: int,
    min_duration: float,
) -> List[ClipPlan]:
    candidates = highlights.get("candidates", [])
    if not candidates:
        return []
    return plan_clips(
        candidates,
        source_duration,
        pre_roll=pre_roll,
        post_roll=post_roll,
        max_clips=max_clips,
        min_duration=min_duration,
    )


def _already_done(plan: ClipPlan, out_path: Path) -> bool:
    """Check whether a valid output file already exists for this plan."""
    return plan.status == "planned" and out_path.exists() and out_path.stat().st_size > 0


def run_clips(
    root: Path,
    live_id: str,
    video: Path,
    *,
    pre_roll: float = 2.0,
    post_roll: float = 2.0,
    max_clips: int = 10,
    min_duration: float = 1.0,
    duration: Optional[float] = None,
    accurate: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run the M5 pipeline for one live.

    Args:
        root: output root (the dir containing ``processed/``).
        live_id: the live to process.
        video: path to the source video (read-only).
        pre_roll: seconds to pad before each candidate start.
        post_roll: seconds to pad after each candidate end.
        max_clips: maximum number of clips to extract.
        min_duration: minimum clip duration (seconds); shorter clips are rejected.
        duration: optional explicit source duration override (seconds).
        accurate: if True, re-encode for frame-accurate boundaries instead of stream-copy.
        force: if True, re-extract even if the output file already exists.

    Returns a summary dict with keys:
        live_id, clip_count, planned, done, failed, error, duplicate, skipped,
        manifest_path.

    ``done`` + ``error`` + ``duplicate`` + ``skipped`` always equals ``clip_count``
    (every M4 candidate is accounted for exactly once). ``error`` counts every clip
    whose final manifest status is ``error`` -- both validation rejections and
    extraction failures; ``failed`` is the extraction-failure subset of it.
    """
    root = Path(root)
    video = Path(video)

    if not video.exists():
        raise FileNotFoundError(f"source video not found: {video}")
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not found on PATH (required for clip extraction)")

    highlights = _load_highlights(root, live_id)
    source_duration, duration_source = _source_duration(root, live_id, video, duration)

    plans = _plan_from_highlights(
        highlights,
        source_duration,
        pre_roll=pre_roll,
        post_roll=post_roll,
        max_clips=max_clips,
        min_duration=min_duration,
    )

    clips_dir = root / "processed" / live_id / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    mode = "reencode" if accurate else "copy"
    manifest_clips: List[Dict[str, Any]] = []
    counts = {"planned": 0, "done": 0, "failed": 0, "duplicate": 0, "skipped": 0, "error": 0}

    for plan in plans:
        if plan.status == "planned":
            fname = clip_filename(plan.rank, plan.clip_start, plan.clip_end)
            out_path = clips_dir / fname

            if not force and _already_done(plan, out_path):
                plan.status = "done"
                plan.output = str(out_path)
                counts["done"] += 1
            else:
                counts["planned"] += 1
                try:
                    extract_clip(
                        video,
                        plan.clip_start,
                        plan.clip_end,
                        out_path,
                        mode=mode,
                    )
                    plan.status = "done"
                    plan.output = str(out_path)
                    counts["done"] += 1
                except Exception as exc:
                    plan.status = "error"
                    plan.error = str(exc)
                    counts["failed"] += 1
                    logger.warning(
                        "clip extraction failed rank=%d [%.3f-%.3f]: %s",
                        plan.rank, plan.clip_start, plan.clip_end, exc,
                    )

            if plan.status == "done":
                # Stream-copy boundaries are keyframe-aligned, so planned
                # clip_start/clip_end are not exact; record the measured length.
                plan.actual_duration = ffprobe_duration(out_path)

        # Tally non-planned final statuses for the summary.
        status = plan.status
        if status == "error":
            counts["error"] += 1
        elif status == "duplicate":
            counts["duplicate"] += 1
        elif status == "skipped":
            counts["skipped"] += 1

        entry: Dict[str, Any] = {
            "candidate_id": f"r{plan.rank:02d}",
            "rank": plan.rank,
            "score": plan.candidate.get("score", 0.0),
            "requested_start": plan.requested_start,
            "requested_end": plan.requested_end,
            "clip_start": plan.clip_start,
            "clip_end": plan.clip_end,
            "duration": plan.duration,
            "actual_duration": plan.actual_duration,
            "status": status,
            "mode": mode,
            "output": plan.output,
            "error": plan.error,
        }
        # Passthrough M4 fields without recomputing them.
        for key in ("transcript_text", "word_count", "unique_word_count", "score_breakdown", "llm_analysis"):
            if key in plan.candidate:
                entry[key] = plan.candidate[key]
        manifest_clips.append(entry)

    meta = {
        "source_video": str(video),
        "source_duration": source_duration,
        "duration_source": duration_source,
        "pre_roll": pre_roll,
        "post_roll": post_roll,
        "min_duration": min_duration,
        "max_clips": max_clips,
        "mode": mode,
        "highlights_path": str(highlights_path(root, live_id)),
    }

    manifest = {
        "live_id": live_id,
        "clip_count": len(manifest_clips),
        "meta": meta,
        "clips": manifest_clips,
    }
    mpath = clips_manifest_path(root, live_id)
    write_manifest(mpath, manifest)
    logger.info("wrote manifest %s (%d clips)", mpath, len(manifest_clips))

    return {
        "live_id": live_id,
        "clip_count": len(manifest_clips),
        "planned": counts.get("planned", 0),
        "done": counts["done"],
        "failed": counts["failed"],
        "error": counts["error"],
        "duplicate": counts["duplicate"],
        "skipped": counts["skipped"],
        "manifest_path": str(mpath),
    }
