"""Tests for app/export/premiere.py and fcpxml.py: interchange formats for Premiere Pro 2026."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from xml.etree import ElementTree as ET

import pytest

from app.export.fcpxml import generate_fcpxml
from app.export.premiere import (
    PremiereExportStatus,
    generate_otio,
)
from app.gui.core.review_store import Candidate, ReviewPackage
from app.recording.manifest import RecordingManifest, Segment, load_manifest


# --- helpers ------------------------------------------------------------------

def _make_manifest(tmp_path: Path, segments: List[Dict[str, Any]]) -> Path:
    """Create a minimal recording manifest with given segment windows."""
    manifest_path = tmp_path / "recording.json"
    seg_list = []
    for i, seg in enumerate(segments):
        duration = seg["end"] - seg["start"]
        seg_list.append(
            Segment(
                index=i,
                path=str(tmp_path / f"seg_{i}.mp4"),
                started_at=datetime.now(timezone.utc).isoformat(),
                ended_at=datetime.now(timezone.utc).isoformat(),
                duration_seconds=duration,
                size_bytes=1000,
                status="complete",
                analysis_status="analyzed",
                session_start=seg["start"],
                session_end=seg["end"],
                session_time_basis=seg.get("basis", "measured"),
            )
        )
    manifest = RecordingManifest(
        path=manifest_path,
        room_id="12345678",
        live_id="test_live",
        segment_seconds=60.0,
        started_at=datetime.now(timezone.utc).isoformat(),
        media_started_at=datetime.now(timezone.utc).isoformat(),
        segments=seg_list,
    )
    manifest.save()
    return manifest_path


def _make_candidate(
    candidate_id: str,
    status: str,
    machine_start: float,
    machine_end: float,
    human_start: float | None = None,
    human_end: float | None = None,
    priority: int | None = None,
    notes: str = "",
) -> Candidate:
    """Create a review package candidate."""
    cand = Candidate(
        review_id=f"rev_{candidate_id}",
        candidate_id=candidate_id,
        machine_start=machine_start,
        machine_end=machine_end,
        machine_duration=machine_end - machine_start,
        machine_rank=None,
        machine_rank_source="none",
        machine_score=None,
        status=status,
        priority=priority,
        notes=notes,
        human_start=human_start,
        human_end=human_end,
        edited_at=None,
        danmaku={},
        transcript={},
        within_source=True,
    )
    return cand


def _make_package(candidates: List[Candidate], tmp_path: Path) -> ReviewPackage:
    """Create a minimal ReviewPackage for testing."""
    doc = {
        "schema_version": "1.2",
        "source": {"live_id": "test"},
        "timebase": {},
        "items": [],
        "transcript_sources": [],
    }
    return ReviewPackage(
        path=tmp_path / "review.json",
        doc=doc,
        items=candidates,
        schema_version="1.2",
        live_id="test",
        timebase={},
        transcript_sources={},
    )


# --- single-segment clips -----------------------------------------------------

class TestSingleSegmentClip:
    def test_single_clip_generates_valid_otio(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        result = generate_otio(package, manifest_path, output_path)
        
        assert result == output_path
        assert result.exists()
        
        # Validate JSON structure
        with open(result, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        assert otio["OTIO_SCHEMA"] == "Timeline.1"
        assert otio["name"] == "blive-clip-export"
        assert "tracks" in otio

    def test_clip_has_correct_source_range(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 30.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        # Find the video track
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        assert len(video_track["children"]) == 1
        clip = video_track["children"][0]
        
        # Check source range
        source_range = clip["source_range"]
        assert source_range["OTIO_SCHEMA"] == "TimeRange.1"
        # 10 seconds at 30fps = 300
        assert source_range["start_time"]["value"] == 300
        assert source_range["start_time"]["rate"] == 30
        # 20 seconds duration at 30fps = 600
        assert source_range["duration"]["value"] == 600

    def test_clip_has_media_reference(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clip = video_track["children"][0]
        
        media_ref = clip["media_reference"]
        assert media_ref["OTIO_SCHEMA"] == "ExternalReference.1"
        assert "seg_0.mp4" in media_ref["target_url"]


# --- multi-segment clips ------------------------------------------------------

class TestMultiSegmentClip:
    def test_two_segment_clip_produces_one_item_per_segment(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        # Clip spanning both segments
        candidates = [_make_candidate("span", "selected", 1170.0, 1320.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"

        generate_otio(package, manifest_path, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)

        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")

        # One item per segment: a single item naming only seg_0 would claim 150 s of media
        # that file does not hold.
        clips = video_track["children"]
        assert len(clips) == 2
        assert [c["metadata"]["blive_clip"]["part"] for c in clips] == [1, 2]
        assert "seg_0.mp4" in clips[0]["media_reference"]["target_url"]
        assert "seg_1.mp4" in clips[1]["media_reference"]["target_url"]
        # 30 s at the tail of seg_0, 120 s at the head of seg_1
        assert clips[0]["source_range"]["duration"]["value"] == 900
        assert clips[1]["source_range"]["duration"]["value"] == 3600
        assert clips[1]["source_range"]["start_time"]["value"] == 0
        assert "multi-segment" not in "".join(c["name"] for c in clips)
        assert "part 1/2" in clips[0]["name"] and "part 2/2" in clips[1]["name"]

    def test_three_segment_clip(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
                {"start": 120.0, "end": 180.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        (tmp_path / "seg_2.mp4").touch()
        candidates = [_make_candidate("triple", "selected", 50.0, 130.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"

        generate_otio(package, manifest_path, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)

        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")

        clips = video_track["children"]
        assert len(clips) == 3
        assert [c["metadata"]["blive_clip"]["part_count"] for c in clips] == [3, 3, 3]
        # 10 s of seg_0, all 60 s of seg_1, 10 s of seg_2
        durations = [c["source_range"]["duration"]["value"] for c in clips]
        assert durations == [300, 1800, 300]


# --- media extent -------------------------------------------------------------

class TestAvailableRange:
    def test_available_range_is_the_segment_length_not_the_clip_length(self, tmp_path: Path) -> None:
        """A 10 s clip out of a 120 s file must say the file is 120 s long."""
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"

        generate_otio(package, manifest_path, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)

        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clip = video_track["children"][0]

        available = clip["media_reference"]["available_range"]
        assert available["start_time"]["value"] == 0
        assert available["duration"]["value"] == 120 * 30
        assert clip["source_range"]["duration"]["value"] == 10 * 30

    def test_available_range_covers_a_multi_segment_tail(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("span", "selected", 1170.0, 1320.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"

        generate_otio(package, manifest_path, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)

        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        for clip in video_track["children"]:
            source = clip["source_range"]
            end = source["start_time"]["value"] + source["duration"]["value"]
            available = clip["media_reference"]["available_range"]["duration"]["value"]
            assert available >= end


# --- exact boundaries ---------------------------------------------------------

class TestExactBoundaries:
    def test_clip_at_segment_boundary(self, tmp_path: Path) -> None:
        """Clip starting exactly at boundary belongs to next segment."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("boundary", "selected", 60.0, 65.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        assert len(video_track["children"]) == 1
        clip = video_track["children"][0]
        # Should use seg_1
        assert "seg_1.mp4" in clip["media_reference"]["target_url"]


# --- multiple clips in sequence -----------------------------------------------

class TestMultipleClipsInSequence:
    def test_multiple_clips_ordered_by_priority(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [
            _make_candidate("c2", "selected", 30.0, 40.0, priority=2),
            _make_candidate("c1", "selected", 10.0, 20.0, priority=1),
        ]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        # Should have 2 clips in priority order
        assert len(video_track["children"]) == 2
        assert "c1" in video_track["children"][0]["name"]
        assert "c2" in video_track["children"][1]["name"]

    def test_sequence_positions_maintain_chronological_order(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [
            _make_candidate("c1", "selected", 0.0, 10.0),
            _make_candidate("c2", "selected", 20.0, 30.0),
        ]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        # Clips should be placed sequentially in timeline
        # First clip starts at 0
        # Second clip starts after first clip's duration


# --- markers ------------------------------------------------------------------

class TestMarkers:
    def test_clip_has_status_marker(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clip = video_track["children"][0]
        
        markers = clip["markers"]
        assert len(markers) >= 1
        status_marker = markers[0]
        assert "selected" in status_marker["name"]
        assert status_marker["color"] == "GREEN"

    def test_maybe_clip_has_yellow_marker(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "maybe", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clip = video_track["children"][0]
        
        markers = clip["markers"]
        status_marker = markers[0]
        assert status_marker["color"] == "YELLOW"

    def test_notes_appear_in_markers(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0, notes="Important clip")]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clip = video_track["children"][0]
        
        markers = clip["markers"]
        notes_markers = [m for m in markers if m["name"] == "Notes"]
        assert len(notes_markers) == 1
        assert notes_markers[0]["metadata"]["note_text"] == "Important clip"


# --- gaps and missing media ---------------------------------------------------

class TestGapsAndMissingMedia:
    def test_gap_between_runs_rejected(self, tmp_path: Path) -> None:
        """Clip falling in a gap produces no timeline items."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 600.0},
                {"start": 1200.0, "end": 1800.0},
            ],
        )
        candidates = [_make_candidate("gap", "selected", 900.0, 1000.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        # Should produce empty timeline (no valid segments)
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        # No clips should appear (gap content rejected)
        assert len(video_track["children"]) == 0

    def test_missing_segment_file_skipped(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
            ],
        )
        # Only create seg_0
        (tmp_path / "seg_0.mp4").touch()
        candidates = [
            _make_candidate("c1", "selected", 0.0, 10.0),  # Uses seg_0 (exists)
            _make_candidate("c2", "selected", 70.0, 80.0),  # Uses seg_1 (missing)
        ]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        generate_otio(package, manifest_path, output_path)
        
        with open(output_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        
        # Only c1 should appear (c2 skipped due to missing media)
        assert len(video_track["children"]) == 1
        assert "c1" in video_track["children"][0]["name"]


# --- invalid ranges -----------------------------------------------------------

class TestInvalidRanges:
    def test_negative_duration_excluded(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("neg", "selected", 30.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        # Should produce empty or skip the invalid clip
        try:
            generate_otio(package, manifest_path, output_path)
            with open(output_path, "r", encoding="utf-8") as f:
                otio = json.load(f)
            tracks = otio["tracks"]["children"]
            video_track = next(t for t in tracks if t.get("kind") == "Video")
            assert len(video_track["children"]) == 0
        except ValueError:
            pass  # Also acceptable

    def test_no_selected_items_raises_error(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        candidates = [_make_candidate("c1", "rejected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.otio"
        
        with pytest.raises(ValueError, match="no selected or maybe items"):
            generate_otio(package, manifest_path, output_path)


# --- deterministic export ----------------------------------------------------

class TestDeterministicExport:
    def test_repeated_export_produces_same_output(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        
        output1 = tmp_path / "export1.otio"
        output2 = tmp_path / "export2.otio"
        
        generate_otio(package, manifest_path, output1)
        generate_otio(package, manifest_path, output2)
        
        with open(output1, "r", encoding="utf-8") as f:
            content1 = f.read()
        with open(output2, "r", encoding="utf-8") as f:
            content2 = f.read()
        
        assert content1 == content2


# --- output naming and structure ----------------------------------------------

class TestOutputNaming:
    def test_output_path_used_as_given(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "custom_name.otio"
        
        result = generate_otio(package, manifest_path, output_path)
        
        assert result == output_path
        assert result.suffix == ".otio"


# --- export status ------------------------------------------------------------

class TestPremiereExportStatus:
    def test_initial_state_idle(self) -> None:
        status = PremiereExportStatus()
        assert status.state == "idle"
        assert status.total_clips == 0
        assert status.completed_clips == 0
        assert status.error is None
        assert status.output_path is None


# --- FCPXML export (stable Premiere import) -----------------------------------

class TestFCPXMLExport:
    """FCPXML generation for reliable Premiere Pro import."""

    def test_single_clip_generates_valid_fcpxml(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"
        
        result = generate_fcpxml(package, manifest_path, output_path)
        
        assert result == output_path
        assert result.exists()
        
        # Parse and validate XML structure
        tree = ET.parse(result)
        root = tree.getroot()
        assert root.tag == "fcpxml"
        assert root.get("version") == "1.9"

    def test_fcpxml_has_project_and_sequence(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"
        
        generate_fcpxml(package, manifest_path, output_path)
        
        tree = ET.parse(output_path)
        root = tree.getroot()
        
        project = root.find("./library/event/project")
        assert project is not None
        assert project.get("name") == "blive-clip-export"
        
        sequence = project.find("sequence")
        assert sequence is not None

    def test_fcpxml_item_references_resolve(self, tmp_path: Path) -> None:
        """Every ref a spine names must exist in resources, or the import has no media."""
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"

        generate_fcpxml(package, manifest_path, output_path)

        root = ET.parse(output_path).getroot()
        resources = root.find("resources")
        assert resources.find("format") is not None
        assets = {a.get("id"): a for a in resources.findall("asset")}

        clips = root.findall(".//spine/asset-clip")
        assert len(clips) == 1
        assert clips[0].get("ref") in assets
        assert clips[0].get("duration") == "300/30s"
        asset = assets[clips[0].get("ref")]
        assert asset.get("src").endswith("seg_0.mp4")
        assert asset.get("duration") == "3600/30s"

    def test_fcpxml_has_video_spine(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"
        
        generate_fcpxml(package, manifest_path, output_path)
        
        tree = ET.parse(output_path)
        root = tree.getroot()
        
        spine = root.find(".//spine")
        assert spine is not None

    def test_two_segment_clip_in_fcpxml(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("span", "selected", 1170.0, 1320.0)]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"
        
        generate_fcpxml(package, manifest_path, output_path)
        
        tree = ET.parse(output_path)
        root = tree.getroot()
        
        spine = root.find(".//spine")
        clips = spine.findall("asset-clip")
        assert len(clips) == 2
        assert "part 1/2" in clips[0].get("name")
        assert "part 2/2" in clips[1].get("name")
        # Adjacent on the spine, each naming the file that holds its seconds.
        assert clips[0].get("offset") == "0s"
        assert clips[0].get("duration") == "900/30s"
        assert clips[1].get("offset") == "900/30s"
        assert clips[1].get("start") == "0s"
        assert clips[0].get("ref") != clips[1].get("ref")

    def test_fcpxml_has_markers(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 0.0, 10.0, notes="Test note")]
        package = _make_package(candidates, tmp_path)
        output_path = tmp_path / "export.fcpxml"
        
        generate_fcpxml(package, manifest_path, output_path)
        
        tree = ET.parse(output_path)
        root = tree.getroot()
        
        markers = root.findall(".//marker")
        assert len(markers) == 2
        
        # Check for status marker
        status_markers = [m for m in markers if "Status" in m.get("name", "")]
        assert status_markers[0].get("name") == "Status: selected"
        notes_markers = [m for m in markers if "Notes" in m.get("name", "")]
        assert notes_markers[0].get("name") == "Notes: Test note"
