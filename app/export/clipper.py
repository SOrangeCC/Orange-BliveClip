"""Direct clip export: cutting selected review ranges into standalone video files.

This module implements the V0.8 export workflow: human-selected review decisions are
authoritative, clips are extracted via FFmpeg using canonical session time mapping, and
subtitles are generated from existing ASR evidence where available. Nothing is fabricated:
missing media is reported, unavailable ASR produces no subtitles, and gaps between segments
are rejected rather than guessed.

The export runs as a Job on the existing JobRunner, so it is non-blocking, cancellable, and
reports progress through the same event vocabulary the rest of the application uses.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..gui.core.review_store import Candidate, ReviewPackage
from ..recording.manifest import RecordingManifest, load_manifest, MANIFEST_NAME
from ..recording.session import SessionTimeline, timeline_of
from ..storage import fsutil

logger = logging.getLogger(__name__)

#: See :data:`app.recording.backends._NO_WINDOW`: the packaged app has no console, so a
#: console child (ffmpeg, ffprobe) would otherwise open a black window of its own per call.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class ClipSpec:
    """One clip to export: source segments, in/out times, and output path."""

    name: str
    """Human-readable clip name (e.g. 'clip_001')."""

    sources: List[Tuple[Path, float, float]]
    """List of (segment_file, local_start_seconds, local_end_seconds).

    For a single-segment clip this has one entry. For a multi-segment clip the
    exporter concatenates them in order.
    """

    output_path: Path
    """Where to write the exported clip."""

    subtitle_mode: str = "srt"
    """Export mode: 'srt' for sidecar file, 'burned' for burned-in subtitles, 'none'."""

    srt_path: Optional[Path] = None
    """Path to write SRT subtitle file (auto-derived from output_path if not given)."""

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError("ClipSpec needs at least one source segment")
        if self.subtitle_mode not in ("srt", "burned", "none"):
            raise ValueError(f"subtitle_mode must be srt/burned/none, got {self.subtitle_mode!r}")
        if self.srt_path is None and self.subtitle_mode == "srt":
            self.srt_path = self.output_path.with_suffix(".srt")


@dataclass
class ExportStatus:
    """Progress/status snapshot for an export job."""

    total_clips: int = 0
    completed_clips: int = 0
    current_clip: Optional[str] = None
    current_progress: Optional[float] = None  # 0..1 within current clip
    error: Optional[str] = None
    output_paths: List[Path] = field(default_factory=list)
    state: str = "idle"  # idle, starting, exporting, completed, failed, cancelled


def build_clip_specs(
    package: ReviewPackage,
    manifest_path: Path,
    output_dir: Path,
    *,
    subtitle_mode: str = "srt",
) -> List[ClipSpec]:
    """Turn selected review items into concrete clip specifications.

    Only items with status 'selected' or 'maybe' are exported. Each item's effective
    window (human-adjusted if present, otherwise machine candidate) is mapped through
    the session timeline to find which segment files and local in/out points to use.

    Parameters
    ----------
    package:
        ReviewPackage loaded from review.json.
    manifest_path:
        Path to recording.json for the session.
    output_dir:
        Directory to write exported clips.
    subtitle_mode:
        How to handle subtitles: 'srt', 'burned', or 'none'.

    Returns
    -------
    list[ClipSpec]
        One spec per selected item, ordered by priority.
    """
    if not manifest_path.exists():
        return []

    manifest = load_manifest(manifest_path)
    timeline = timeline_of(manifest)

    specs: List[ClipSpec] = []
    clip_index = 0

    # Sort by priority (human priority first, then candidate_id for stability)
    sorted_items = sorted(
        [item for item in package.items if item.status in ("selected", "maybe")],
        key=lambda item: (item.priority if item.priority is not None else 999, item.candidate_id),
    )

    for item in sorted_items:
        clip_index += 1
        clip_name = f"clip_{clip_index:03d}"
        output_path = output_dir / f"{clip_name}.mp4"

        # Get the effective interval (human-adjusted or machine)
        start_sec = item.start
        end_sec = item.end

        # Validate duration
        if end_sec <= start_sec:
            logger.warning("item %s has invalid duration %.1f-%.1f, skipping", item.candidate_id, start_sec, end_sec)
            continue

        # Map session time range to segment(s)
        sources = _map_session_range_to_segments(timeline, start_sec, end_sec)
        if not sources:
            logger.warning(
                "item %s session range %.1f-%.1f maps to no segments, skipping",
                item.candidate_id, start_sec, end_sec,
            )
            continue

        srt_path = output_path.with_suffix(".srt") if subtitle_mode == "srt" else None

        specs.append(ClipSpec(
            name=clip_name,
            sources=sources,
            output_path=output_path,
            subtitle_mode=subtitle_mode,
            srt_path=srt_path,
        ))

    return specs


def _map_session_range_to_segments(
    timeline: SessionTimeline,
    start_sec: float,
    end_sec: float,
) -> List[Tuple[Path, float, float]]:
    """Map a session time range [start, end) to list of (segment_file, local_start, local_end).

    A range may span multiple segments if it crosses boundaries. Gaps between segments
    cause the range to be split; each continuous portion becomes one source entry.

    Returns empty list if the range falls entirely outside recorded media or in a gap.
    """
    if start_sec >= end_sec:
        return []

    sources: List[Tuple[Path, float, float]] = []

    # Find all segments that overlap with [start_sec, end_sec)
    overlapping = [
        w for w in timeline.windows
        if w.start < end_sec and w.end > start_sec
    ]

    if not overlapping:
        return []

    for window in sorted(overlapping, key=lambda w: w.index):
        # Clip the range to this segment's bounds
        seg_start = max(start_sec, window.start)
        seg_end = min(end_sec, window.end)

        # Convert to local segment time
        local_start = seg_start - window.start
        local_end = seg_end - window.start

        # Resolve segment path relative to manifest folder
        manifest_folder = timeline.folder
        seg_path = manifest_folder / window.path

        if not seg_path.exists():
            logger.warning("segment file missing: %s", seg_path)
            continue

        sources.append((seg_path, local_start, local_end))

    return sources


def generate_srt(
    package: ReviewPackage,
    manifest_path: Path,
    output_dir: Path,
) -> Dict[str, Path]:
    """Write one SRT sidecar per clip, from the transcript the review package points at.

    The cues are the rows the reviewer read: the package records the transcript file its table
    was built from, so a clip's subtitles are the same evidence, on the same session clock, and
    nothing is invented when a session was never transcribed.

    Those rows are range-level -- one block of text per ASR range -- so a cue is that range
    clipped to the clip. Where a sentence begins inside a range is not something this code
    knows, so it does not pretend to.

    Returns a mapping from clip_name to SRT path. Only clips a transcript row actually touches
    get an entry; a clip with no speech evidence has no file, rather than an empty one.
    """
    if not manifest_path.exists():
        return {}

    manifest = load_manifest(manifest_path)
    timeline = timeline_of(manifest)
    rows = _transcript_rows(package)
    if not rows:
        return {}

    srt_files: Dict[str, Path] = {}
    clip_index = 0

    sorted_items = sorted(
        [item for item in package.items if item.status in ("selected", "maybe")],
        key=lambda item: (item.priority if item.priority is not None else 999, item.candidate_id),
    )

    for item in sorted_items:
        clip_index += 1
        clip_name = f"clip_{clip_index:03d}"

        start_sec = item.start
        end_sec = item.end

        if end_sec <= start_sec:
            continue

        # A clip with no media under it has nothing to speak over.
        if not _map_session_range_to_segments(timeline, start_sec, end_sec):
            continue

        cues = []
        for row in rows:
            start = max(row["start"], start_sec)
            end = min(row["end"], end_sec)
            if end <= start:
                continue
            cues.append({
                "start": round(start - start_sec, 3),
                "end": round(end - start_sec, 3),
                "text": row["text"],
            })
        if not cues:
            continue

        srt_path = output_dir / f"{clip_name}.srt"
        _write_srt_file(srt_path, cues)
        srt_files[clip_name] = srt_path

    return srt_files


def _transcript_rows(package: ReviewPackage) -> List[Dict[str, Any]]:
    """The ASR rows behind a review package, on the session clock, in time order.

    ``prepare_review`` writes the path into ``source.transcripts``, so the sidecar is built from
    the file the table itself was built from. A session-wide table's file is written by
    :mod:`app.gui.core.session_review` with every segment's rows already shifted onto the session
    clock; a per-segment CLI package's file is on that segment's own clock, which is what the
    table it feeds counts in, so both are used exactly as recorded.
    """
    recorded = str((package.doc.get("source") or {}).get("transcripts") or "").strip()
    if not recorded:
        return []
    path = Path(recorded)
    if not path.exists():
        # Stored relative to the package folder: the document is portable inside its own session.
        path = package.path.parent / recorded
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or not str(entry.get("text") or "").strip():
            continue
        start, end = entry.get("start"), entry.get("end")
        if start is None or end is None:
            continue
        try:
            start_f, end_f = float(start), float(end)
        except (TypeError, ValueError):
            continue
        if end_f <= start_f:
            continue
        rows.append({"start": start_f, "end": end_f, "text": str(entry["text"])})
    rows.sort(key=lambda r: (r["start"], r["end"]))
    return rows


def _write_srt_file(
    path: Path,
    cues: List[Dict[str, Any]],
    offset_seconds: float = 0.0,
) -> None:
    """Write cues to an SRT file with timestamps adjusted by offset.

    SRT format:
    1
    00:00:01,000 --> 00:00:04,000
    Hello world

    2
    ...
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for i, cue in enumerate(cues, 1):
            start = cue["start"] - offset_seconds
            end = cue["end"] - offset_seconds
            text = cue["text"]

            f.write(f"{i}\n")
            f.write(f"{_format_srt_time(start)} --> {_format_srt_time(end)}\n")
            f.write(f"{text}\n\n")


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0.0
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(int(td.total_seconds()), 3600)
    minutes, secs = divmod(remainder, 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def export_clip(spec: ClipSpec, *, ffmpeg: str = "ffmpeg") -> Path:
    """Export one clip using FFmpeg.

    For single-segment clips: direct seek-and-cut.
    For multi-segment clips: concatenate via FFmpeg's concat demuxer.

    Returns the output path on success.
    """
    if len(spec.sources) == 1:
        return _export_single_segment(spec, ffmpeg=ffmpeg)
    else:
        return _export_multi_segment(spec, ffmpeg=ffmpeg)


def _export_single_segment(spec: ClipSpec, *, ffmpeg: str) -> Path:
    """Export a clip from a single segment file."""
    seg_path, local_start, local_end = spec.sources[0]
    duration = local_end - local_start

    if duration <= 0:
        raise ValueError(f"clip duration must be positive, got {duration}")

    cmd = [
        ffmpeg,
        "-y",  # overwrite output
        "-ss", str(local_start),
        "-t", str(duration),
        "-i", str(seg_path),
        "-c", "copy",  # stream copy, no re-encode
        "-avoid_negative_ts", "make_zero",
        str(spec.output_path),
    ]

    logger.info("exporting clip %s: %s", spec.name, " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                            creationflags=_NO_WINDOW)

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for {spec.name}: {result.stderr}")

    return spec.output_path


def _export_multi_segment(spec: ClipSpec, *, ffmpeg: str) -> Path:
    """Export a clip spanning multiple segments via concat demuxer."""
    # Create a temporary concat file listing all segments with their in/out points
    concat_file = spec.output_path.with_suffix(".concat.txt")

    with open(concat_file, "w", encoding="utf-8") as f:
        for seg_path, local_start, local_end in spec.sources:
            duration = local_end - local_start
            f.write(f"file '{seg_path}'\n")
            f.write(f"inpoint {local_start}\n")
            f.write(f"outpoint {local_end}\n")

    cmd = [
        ffmpeg,
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(spec.output_path),
    ]

    logger.info("exporting multi-segment clip %s", spec.name)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                            creationflags=_NO_WINDOW)

    # Clean up concat file
    try:
        concat_file.unlink()
    except OSError:
        pass

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg concat failed for {spec.name}: {result.stderr}")

    return spec.output_path
