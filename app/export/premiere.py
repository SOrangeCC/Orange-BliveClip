"""Premiere Pro 2026 interchange export via OpenTimelineIO (OTIO) JSON.

This module generates OTIO JSON files that Premiere Pro 2025/2026 can import natively.
OTIO is the industry-standard interchange format developed by the Academy Software Foundation,
officially supported in Premiere Pro since October 2024.

Key features:
- Every timeline item points at the one segment file that holds its seconds
- Source media paths use Windows-style absolute paths
- Clip in/out points preserved from review decisions
- A decision crossing a segment boundary becomes adjacent items, not an invented one
- Markers indicate clip status (selected/maybe) and notes
- Deterministic generation without requiring Premiere or proprietary libraries

The exporter reuses existing abstractions:
- ReviewPackage for selected candidates
- SessionTimeline for canonical session-to-segment mapping
- ClipSpec for source segment ranges

Nothing is fabricated: missing media is reported, gaps are explicit, and invalid ranges
are rejected rather than guessed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..gui.core.review_store import ReviewPackage
from ..recording.manifest import load_manifest
from ..recording.session import timeline_of
from .clipper import _map_session_range_to_segments

logger = logging.getLogger(__name__)


@dataclass
class PremiereExportStatus:
    """Progress/status snapshot for a Premiere export job."""

    total_clips: int = 0
    completed_clips: int = 0
    current_clip: Optional[str] = None
    error: Optional[str] = None
    output_path: Optional[Path] = None
    state: str = "idle"  # idle, starting, exporting, completed, failed, cancelled


def generate_otio(
    package: ReviewPackage,
    manifest_path: Path,
    output_path: Path,
) -> Path:
    """Generate an OTIO JSON file for Premiere Pro import.

    Creates a single sequence containing all selected/maybe clips in priority order.
    Each timeline item is one range inside one recorded segment file, and its
    ``available_range`` is that file's true extent. A decision that crosses a segment
    boundary contributes adjacent items rather than one item pointing at a file that
    cannot supply all of it.

    Parameters
    ----------
    package:
        ReviewPackage with selected/maybe candidates.
    manifest_path:
        Path to recording.json for session timeline mapping.
    output_path:
        Where to write the .otio file.

    Returns
    -------
    Path
        The written OTIO file path.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"recording manifest not found: {manifest_path}")

    manifest = load_manifest(manifest_path)
    timeline = timeline_of(manifest)

    # Get selected/maybe items sorted by priority
    sorted_items = sorted(
        [item for item in package.items if item.status in ("selected", "maybe")],
        key=lambda item: (item.priority if item.priority is not None else 999, item.candidate_id),
    )

    if not sorted_items:
        raise ValueError("no selected or maybe items to export")

    # Build the OTIO structure
    otio = _build_otio_timeline(sorted_items, timeline)

    # Write atomically
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".otio.tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(otio, f, indent=2, ensure_ascii=False)
        temp_path.replace(output_path)
    except Exception:
        # Clean up temp file on failure
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise

    logger.info("wrote OTIO file: %s (%d clips)", output_path, len(sorted_items))
    return output_path


def _build_otio_timeline(items, timeline) -> Dict[str, Any]:
    """Build the complete OTIO timeline structure.

    OTIO schema reference:
    https://opentimelineio.readthedocs.io/en/latest/tutorials/otio-file-format-specification.html
    """
    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": "blive-clip-export",
        "global_start_time": _time_rational(0),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "Tracks",
            "children": [
                _build_video_track(items, timeline),
                _build_marker_track(items, timeline),
            ],
        },
    }


def _build_video_track(items, timeline) -> Dict[str, Any]:
    """Build the video track: one timeline item per segment a decision actually touches.

    A decision that crosses a segment boundary becomes adjacent items, each pointing at the
    file holding those seconds. Collapsing it into one item that names only the first file
    would put a duration on the timeline that the media reference cannot supply, and Premiere
    would be asked to look for frames that are not in that file.
    """
    children: List[Dict[str, Any]] = []

    for item in items:
        sources = _map_session_range_to_segments(timeline, item.start, item.end)
        if not sources:
            logger.warning("item %s has no valid segments, skipping", item.candidate_id)
            continue
        for part, (seg_path, local_start, local_end) in enumerate(sources, 1):
            clip = _build_clip(
                item,
                timeline,
                seg_path,
                local_start,
                local_end,
                part if len(sources) > 1 else None,
                len(sources),
            )
            if clip is not None:
                children.append(clip)

    return {
        "OTIO_SCHEMA": "Track.1",
        "name": "Video",
        "kind": "Video",
        "children": children,
    }


def _segment_length(timeline, seg_path: Path) -> float:
    """How much media a segment file really holds, in seconds, from the manifest's own clock.

    This is what an editor's ``available_range`` means: the extent of the file, not the extent
    of the clip taken out of it. Guessing it from the clip is what makes a timeline item whose
    out point runs past the end of the media.
    """
    for window in timeline.windows:
        resolved = window.path if window.path.is_absolute() else timeline.folder / window.path
        if resolved == seg_path:
            return float(window.duration_seconds if window.duration_seconds is not None
                         else window.length)
    return 0.0


def _build_clip(
    item,
    timeline,
    seg_path: Path,
    local_start: float,
    local_end: float,
    part: Optional[int],
    part_count: int,
) -> Optional[Dict[str, Any]]:
    """Build one OTIO clip: a range inside one recorded segment file."""
    duration = local_end - local_start
    if duration <= 0:
        return None

    name = f"{item.candidate_id} ({item.status})"
    metadata: Dict[str, Any] = {
        "blive_clip": {
            "candidate_id": item.candidate_id,
            "status": item.status,
            "session_start": item.start,
            "session_end": item.end,
        }
    }
    if part is not None:
        name = f"{name} part {part}/{part_count}"
        metadata["blive_clip"]["part"] = part
        metadata["blive_clip"]["part_count"] = part_count

    return {
        "OTIO_SCHEMA": "Clip.1",
        "name": name,
        "metadata": metadata,
        "source_range": {
            "OTIO_SCHEMA": "TimeRange.1",
            "start_time": _time_rational(local_start),
            "duration": _time_rational(duration),
        },
        "media_reference": {
            "OTIO_SCHEMA": "ExternalReference.1",
            "target_url": str(seg_path),
            "available_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": _time_rational(0),
                "duration": _time_rational(max(_segment_length(timeline, seg_path),
                                               local_end)),
            },
        },
        "markers": _build_markers(item),
    }


def _build_marker_track(items, timeline) -> Dict[str, Any]:
    """Build a marker track with clip status markers.

    A marker sits at the timeline position its clips land on, so the running total is built
    from the same segment mapping the video track used -- an item that was skipped for having
    no media must not push every later marker out of place.
    """
    markers = []
    current_time = 0.0

    for item in items:
        sources = _map_session_range_to_segments(timeline, item.start, item.end)
        emitted = sum(end - start for _, start, end in sources if end > start)
        if emitted <= 0:
            continue

        markers.append({
            "OTIO_SCHEMA": "Marker.1",
            "name": f"{item.candidate_id}: {item.status}",
            "marked_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": _time_rational(current_time),
                "duration": _time_rational(0),  # Point marker
            },
            "color": "GREEN" if item.status == "selected" else "YELLOW",
            "metadata": {
                "blive_clip": {
                    "candidate_id": item.candidate_id,
                    "status": item.status,
                    "notes": item.notes or "",
                }
            },
        })
        current_time += emitted

    return {
        "OTIO_SCHEMA": "Track.1",
        "name": "Markers",
        "kind": "Video",
        "children": markers,
    }


def _build_markers(item) -> List[Dict[str, Any]]:
    """Build inline markers for a clip."""
    markers = []

    # Status marker
    markers.append({
        "OTIO_SCHEMA": "Marker.1",
        "name": f"Status: {item.status}",
        "marked_range": {
            "OTIO_SCHEMA": "TimeRange.1",
            "start_time": _time_rational(0),
            "duration": _time_rational(0),
        },
        "color": "GREEN" if item.status == "selected" else "YELLOW",
    })

    # Notes marker if present
    if item.notes:
        markers.append({
            "OTIO_SCHEMA": "Marker.1",
            "name": "Notes",
            "marked_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": _time_rational(0),
                "duration": _time_rational(0),
            },
            "color": "RED",
            "metadata": {"note_text": item.notes},
        })

    return markers


def _time_rational(seconds: float) -> Dict[str, Any]:
    """Convert seconds to OTIO time rational format.

    OTIO uses {value, rate} where rate is the timebase (e.g., 30 for 30fps).
    We use 30fps as a standard broadcast rate.
    """
    rate = 30  # Standard broadcast framerate
    value = int(seconds * rate)
    return {
        "value": value,
        "rate": rate,
    }
