"""Final Cut Pro XML (FCPXML) export for Premiere Pro compatibility.

While Premiere Pro 2026 has beta OTIO support, FCPXML has been a stable import format
for Premiere for many years. This module generates FCPXML 1.9 files that Premiere can
reliably import.

FCPXML is well-documented by Apple and widely supported across NLEs. Premiere imports
FCPXML and converts it to its native timeline representation.

Key features:
- Every item is an ``asset-clip`` naming the ``<asset>`` that holds its seconds
- Source media paths use Windows-style absolute paths
- Clip in/out points preserved from review decisions
- A decision crossing a segment boundary becomes adjacent items, not an invented one
- Markers indicate clip status (selected/maybe) and notes
- Deterministic generation without requiring Premiere or proprietary libraries

The exporter reuses existing abstractions:
- ReviewPackage for selected candidates
- SessionTimeline for canonical session-to-segment mapping
- _map_session_range_to_segments for multi-segment handling

Nothing is fabricated: missing media is reported, gaps are explicit, and invalid ranges
are rejected rather than guessed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

from ..gui.core.review_store import ReviewPackage
from ..recording.manifest import load_manifest
from ..recording.session import SessionTimeline, timeline_of
from .clipper import _map_session_range_to_segments

logger = logging.getLogger(__name__)

#: The interchange is frame-based. 30 fps is what the recorded stream is capped at, and every
#: time value below is an integer number of those frames, which is how FCPXML spells time.
FRAME_RATE = 30

#: Every ``format="..."`` attribute in the document points at this one resource.
FORMAT_ID = "r0"


def generate_fcpxml(
    package: ReviewPackage,
    manifest_path: Path,
    output_path: Path,
) -> Path:
    """Generate an FCPXML file for Premiere Pro import.

    Creates one project with one sequence holding the selected/maybe decisions in priority
    order. Each timeline item is one range inside one recorded segment file; a decision that
    crosses a segment boundary contributes adjacent items rather than one item naming a file
    that cannot supply all of it.

    Parameters
    ----------
    package:
        ReviewPackage with selected/maybe candidates.
    manifest_path:
        Path to recording.json for session timeline mapping.
    output_path:
        Where to write the .fcpxml file.

    Returns
    -------
    Path
        The written FCPXML file path.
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

    root = _build_fcpxml(sorted_items, timeline)

    # Write atomically
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".fcpxml.tmp")
    try:
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(temp_path, encoding="utf-8", xml_declaration=True)
        temp_path.replace(output_path)
    except Exception:
        # Clean up temp file on failure
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise

    logger.info("wrote FCPXML file: %s (%d decisions)", output_path, len(sorted_items))
    return output_path


def _build_fcpxml(items, timeline: SessionTimeline) -> ET.Element:
    """Build the document: resources first, then the library that holds the sequence.

    A sequence's duration is the sum of the items it actually contains, so the items are
    resolved against the recorded media before any element that depends on their length is
    written.
    """
    placed: List[Tuple[str, float, float, Any, Optional[int], int]] = []
    for item in items:
        sources = _map_session_range_to_segments(timeline, item.start, item.end)
        if not sources:
            logger.warning("item %s has no valid segments, skipping", item.candidate_id)
            continue
        parts = [entry for entry in sources if entry[2] > entry[1]]
        if len(parts) > 1:
            logger.info("item %s spans %d segments; %d timeline items",
                        item.candidate_id, len(parts), len(parts))
        for part, (seg_path, local_start, local_end) in enumerate(parts, 1):
            placed.append((str(seg_path), local_start, local_end, item,
                           part if len(parts) > 1 else None, len(parts)))

    if not placed:
        raise ValueError("no selected or maybe item maps onto recorded media")

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(resources, "format", {
        "id": FORMAT_ID,
        "name": "QuickTime Movie",
        "width": "1280",
        "height": "720",
        "frameDuration": f"1/{FRAME_RATE}s",
    })

    asset_ids: Dict[str, str] = {}
    for path_str, _, _, _, _, _ in placed:
        _add_asset(resources, asset_ids, path_str, timeline)

    sequence_length = sum(end - start for _, start, end, _, _, _ in placed)
    sequence = ET.Element("sequence", {
        "format": FORMAT_ID,
        "tcStart": "0s",
        "tcDuration": _format_time(sequence_length),
        "duration": _format_time(sequence_length),
    })
    spine = ET.SubElement(sequence, "spine")

    position = 0.0
    for path_str, local_start, local_end, item, part, part_count in placed:
        duration = local_end - local_start
        clip = ET.SubElement(spine, "asset-clip", {
            "name": _clip_name(item, part, part_count),
            "ref": asset_ids[path_str],
            "format": FORMAT_ID,
            "offset": _format_time(position),
            "start": _format_time(local_start),
            "duration": _format_time(duration),
        })
        _add_markers_xml(clip, item)
        position += duration

    event = ET.SubElement(ET.SubElement(root, "library"), "event", {"name": "blive-clip"})
    ET.SubElement(event, "project", {"name": "blive-clip-export"}).append(sequence)
    return root


def _add_asset(resources: ET.Element, asset_ids: Dict[str, str], path_str: str,
               timeline: SessionTimeline) -> str:
    """One ``<asset>`` per segment file, carrying that file's own length."""
    existing = asset_ids.get(path_str)
    if existing is not None:
        return existing
    resource_id = f"r{len(asset_ids) + 1}"
    ET.SubElement(resources, "asset", {
        "id": resource_id,
        "name": Path(path_str).name,
        "src": path_str,
        "format": FORMAT_ID,
        "duration": _format_time(_segment_length(timeline, Path(path_str))),
        "hasVideo": "1",
        "hasAudio": "1",
    })
    asset_ids[path_str] = resource_id
    return resource_id


def _segment_length(timeline: SessionTimeline, seg_path: Path) -> float:
    """How long the segment file is, taken from the manifest rather than from the clip."""
    for window in timeline.windows:
        resolved = window.path if window.path.is_absolute() else timeline.folder / window.path
        if resolved == seg_path:
            return float(window.duration_seconds if window.duration_seconds is not None
                         else window.length)
    return 0.0


def _clip_name(item, part: Optional[int], part_count: int) -> str:
    base = f"{item.candidate_id} ({item.status})"
    return base if part is None else f"{base} part {part}/{part_count}"


def _add_markers_xml(clip: ET.Element, item) -> None:
    """Add marker elements to a clip.

    Only the attributes FCPXML documents are written; the verdict is in the marker name, where
    an importer cannot misread an invented attribute as a broken reference.
    """
    ET.SubElement(clip, "marker", {
        "name": f"Status: {item.status}",
        "start": "0s",
        "duration": "0s",
    })
    if item.notes:
        ET.SubElement(clip, "marker", {
            "name": f"Notes: {item.notes}",
            "start": "0s",
            "duration": "0s",
        })


def _format_time(seconds: float) -> str:
    """Seconds as an FCPXML rational time on the interchange's frame grid."""
    frames = int(round(float(seconds) * FRAME_RATE))
    return f"{frames}/{FRAME_RATE}s" if frames else "0s"
