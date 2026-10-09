"""Tests for app/export/clipper.py: deterministic clip export and SRT generation."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.export.clipper import (
    ClipSpec,
    ExportStatus,
    build_clip_specs,
    generate_srt,
    _map_session_range_to_segments,
    _transcript_rows,
    _write_srt_file,
)
from app.gui.core.review_store import Candidate, ReviewPackage
from app.recording.manifest import RecordingManifest, Segment, load_manifest, MANIFEST_NAME
from app.recording.session import SessionTimeline, timeline_of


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
        notes="",
        human_start=human_start,
        human_end=human_end,
        edited_at=None,
        danmaku={},
        transcript={},
        within_source=True,
    )
    return cand


def _make_package(candidates: List[Candidate], tmp_path: Path,
                  transcript_path: Path | None = None) -> ReviewPackage:
    """A minimal ReviewPackage.

    ``transcript_path`` fills the same slot ``prepare_review`` fills: the file the table was
    built from. The sidecar writer reads it and nothing else, so a package that was built
    without ASR simply has no subtitles to write.
    """
    doc = {
        "schema_version": "1.2",
        "source": {"live_id": "test",
                   "transcripts": str(transcript_path) if transcript_path else None},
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


def _make_transcript(tmp_path: Path, cues: List[Dict[str, Any]], live_id: str = "test_live") -> Path:
    """One transcript file on the session clock, as a merged session table writes it."""
    out_dir = tmp_path / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = out_dir / f"{live_id}_transcripts.jsonl"
    with open(transcript_path, "w", encoding="utf-8") as f:
        for cue in cues:
            f.write(json.dumps(cue) + "\n")
    return transcript_path


# --- single-segment clip specs ------------------------------------------------

class TestBuildClipSpecsSingleSegment:
    def test_selected_item_becomes_spec(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        # Create actual segment files so they exist
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c1", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        specs = build_clip_specs(package, manifest_path, output_dir)
        assert len(specs) == 1
        spec = specs[0]
        assert spec.name == "clip_001"
        assert len(spec.sources) == 1
        seg_path, local_start, local_end = spec.sources[0]
        assert seg_path.name == "seg_0.mp4"
        assert abs(local_start - 10.0) < 0.01
        assert abs(local_end - 20.0) < 0.01
        assert spec.output_path == output_dir / "clip_001.mp4"
        assert spec.subtitle_mode == "srt"

    def test_maybe_item_included(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("c2", "maybe", 5.0, 15.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1

    def test_rejected_item_excluded(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [
            _make_candidate("c1", "selected", 0.0, 10.0),
            _make_candidate("c2", "rejected", 20.0, 30.0),
        ]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        assert specs[0].name == "clip_001"

    def test_human_adjusted_interval_used_when_present(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [
            _make_candidate(
                "c3", "selected", 10.0, 30.0, human_start=15.0, human_end=25.0
            )
        ]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        _, start, end = specs[0].sources[0]
        assert start == 15.0
        assert end == 25.0


# --- multi-segment clip specs -------------------------------------------------

class TestBuildClipSpecsMultiSegment:
    def test_clip_spanning_two_segments_splits_correctly(
        self, tmp_path: Path
    ) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("multi", "selected", 50.0, 70.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        spec = specs[0]
        assert len(spec.sources) == 2
        # First segment: 50.0 to 60.0
        seg0, s0_start, s0_end = spec.sources[0]
        assert seg0.name == "seg_0.mp4"
        assert s0_start == 50.0
        assert s0_end == 60.0
        # Second segment: 60.0 to 70.0
        seg1, s1_start, s1_end = spec.sources[1]
        assert seg1.name == "seg_1.mp4"
        assert s1_start == 0.0  # 60.0 - 60.0 = 0.0 local
        assert s1_end == 10.0   # 70.0 - 60.0 = 10.0 local

    def test_clip_at_exact_boundary_belongs_to_next_segment(
        self, tmp_path: Path
    ) -> None:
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
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        seg, start, end = specs[0].sources[0]
        assert seg.name == "seg_1.mp4"
        assert start == 0.0  # 60.0 - 60.0 = 0.0 local
        assert end == 5.0


# --- gap handling -------------------------------------------------------------

class TestGapHandling:
    def test_clip_falling_in_gap_produces_no_sources(
        self, tmp_path: Path
    ) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 100.0, "end": 160.0},
            ],
        )
        candidates = [_make_candidate("gap", "selected", 70.0, 80.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0

    def test_clip_spanning_gap_splits_into_two_parts(
        self, tmp_path: Path
    ) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 100.0, "end": 160.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("span_gap", "selected", 50.0, 110.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        spec = specs[0]
        assert len(spec.sources) == 2
        # Part 1: seg_0 from 50.0 to 60.0
        seg0, s0_start, s0_end = spec.sources[0]
        assert seg0.name == "seg_0.mp4"
        assert s0_start == 50.0
        assert s0_end == 60.0
        # Part 2: seg_1 from 100.0 to 110.0
        seg1, s1_start, s1_end = spec.sources[1]
        assert seg1.name == "seg_1.mp4"
        assert s1_start == 0.0  # 100.0 - 100.0 = 0.0 local
        assert s1_end == 10.0   # 110.0 - 100.0 = 10.0 local


# --- invalid ranges -----------------------------------------------------------

class TestInvalidRanges:
    def test_negative_duration_excluded(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        candidates = [_make_candidate("neg", "selected", 30.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0

    def test_zero_duration_excluded(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        candidates = [_make_candidate("zero", "selected", 20.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0


# --- missing media ------------------------------------------------------------

class TestMissingMedia:
    def test_missing_manifest_returns_empty(self, tmp_path: Path) -> None:
        candidates = [_make_candidate("x", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, tmp_path / "nonexistent.json", tmp_path / "out")
        assert len(specs) == 0

    def test_manifest_without_segments_returns_empty(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [])
        candidates = [_make_candidate("x", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0


# --- SRT generation -----------------------------------------------------------

class TestSRTGeneration:
    def test_srt_generated_for_item_with_asr(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        # Cues are on the session clock, as a merged table writes them.
        cues = [
            {"text": "hello", "start": 5.0, "end": 6.0},
            {"text": "world", "start": 7.0, "end": 8.0},
        ]
        transcript = _make_transcript(tmp_path, cues)
        candidates = [_make_candidate("asr_clip", "selected", 4.0, 9.0)]
        package = _make_package(candidates, tmp_path, transcript)
        srt_map = generate_srt(package, manifest_path, tmp_path / "subs")
        assert "clip_001" in srt_map
        srt_path = srt_map["clip_001"]
        assert srt_path.exists()
        content = srt_path.read_text(encoding="utf-8")
        assert "hello" in content
        assert "world" in content

    def test_no_srt_for_item_without_asr(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("no_asr", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        srt_map = generate_srt(package, manifest_path, tmp_path / "subs")
        assert "clip_001" not in srt_map

    def test_srt_timestamps_adjusted_by_clip_offset(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        cues = [{"text": "cue", "start": 10.0, "end": 11.0}]
        transcript = _make_transcript(tmp_path, cues)
        candidates = [_make_candidate("offset_clip", "selected", 5.0, 15.0)]
        package = _make_package(candidates, tmp_path, transcript)
        srt_map = generate_srt(package, manifest_path, tmp_path / "subs")
        srt_path = srt_map["clip_001"]
        content = srt_path.read_text(encoding="utf-8")
        # Cue at session time 10.0 should appear at 5.0 in clip (10.0 - 5.0 offset)
        assert "00:00:05,000 --> 00:00:06,000" in content

    def test_a_range_longer_than_the_clip_is_clipped_to_it(self, tmp_path: Path) -> None:
        """Range-level ASR hands over one block per range; the sidecar keeps it inside the clip."""
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        transcript = _make_transcript(tmp_path, [{"text": "long block", "start": 0.0,
                                                 "end": 50.0}])
        candidates = [_make_candidate("inside", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path, transcript)
        content = generate_srt(package, manifest_path, tmp_path / "subs")["clip_001"].read_text(
            encoding="utf-8")
        assert "00:00:00,000 --> 00:00:10,000" in content
        assert "long block" in content


# --- ASR reading --------------------------------------------------------------

class TestTranscriptRows:
    def test_rows_come_from_the_file_the_package_records(self, tmp_path: Path) -> None:
        transcript = _make_transcript(tmp_path, [
            {"text": "later", "start": 15.0, "end": 16.0},
            {"text": "earlier", "start": 5.0, "end": 6.0},
        ])
        package = _make_package([_make_candidate("c", "selected", 4.0, 20.0)], tmp_path,
                                transcript)
        rows = _transcript_rows(package)
        assert [r["text"] for r in rows] == ["earlier", "later"]

    def test_a_package_without_asr_has_no_rows(self, tmp_path: Path) -> None:
        package = _make_package([_make_candidate("c", "selected", 0.0, 10.0)], tmp_path)
        assert _transcript_rows(package) == []

    def test_a_recorded_file_that_is_gone_has_no_rows(self, tmp_path: Path) -> None:
        package = _make_package([_make_candidate("c", "selected", 0.0, 10.0)], tmp_path,
                                tmp_path / "moved-away.jsonl")
        assert _transcript_rows(package) == []

    def test_a_row_without_a_usable_end_is_dropped(self, tmp_path: Path) -> None:
        """No cue is invented to give a start-only row a duration it does not have."""
        out = tmp_path / "review"
        out.mkdir(parents=True, exist_ok=True)
        path = out / "t.jsonl"
        path.write_text(json.dumps({"text": "half a row", "start": 3.0}) + "\n"
                        + json.dumps({"text": "real", "start": 4.0, "end": 9.0}) + "\n",
                        encoding="utf-8")
        package = _make_package([_make_candidate("c", "selected", 0.0, 10.0)], tmp_path, path)
        assert [r["text"] for r in _transcript_rows(package)] == ["real"]


# --- SRT writing --------------------------------------------------------------

class TestSRTWriting:
    def test_writes_valid_srt_format(self, tmp_path: Path) -> None:
        cues = [
            {"text": "first", "start": 0.0, "end": 1.5},
            {"text": "second", "start": 2.0, "end": 3.5},
        ]
        srt_path = tmp_path / "test.srt"
        _write_srt_file(srt_path, cues)
        content = srt_path.read_text(encoding="utf-8")
        lines = content.strip().split("\n\n")
        assert len(lines) == 2
        assert "1" in lines[0]
        assert "00:00:00,000 --> 00:00:01,500" in lines[0]
        assert "first" in lines[0]
        assert "2" in lines[1]
        assert "00:00:02,000 --> 00:00:03,500" in lines[1]
        assert "second" in lines[1]

    def test_applies_offset(self, tmp_path: Path) -> None:
        cues = [{"text": "offset", "start": 10.0, "end": 11.0}]
        srt_path = tmp_path / "offset.srt"
        _write_srt_file(srt_path, cues, offset_seconds=5.0)
        content = srt_path.read_text(encoding="utf-8")
        assert "00:00:05,000 --> 00:00:06,000" in content


# --- session range mapping ----------------------------------------------------

class TestMapSessionRangeToSegments:
    def test_single_segment_range(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        (tmp_path / "seg_0.mp4").touch()
        manifest = load_manifest(manifest_path)
        timeline = timeline_of(manifest)
        sources = _map_session_range_to_segments(timeline, 10.0, 20.0)
        assert len(sources) == 1
        seg, start, end = sources[0]
        assert seg.name == "seg_0.mp4"
        assert start == 10.0
        assert end == 20.0

    def test_multi_segment_range(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        manifest = load_manifest(manifest_path)
        timeline = timeline_of(manifest)
        sources = _map_session_range_to_segments(timeline, 50.0, 70.0)
        assert len(sources) == 2

    def test_range_in_gap_returns_empty(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 100.0, "end": 160.0},
            ],
        )
        manifest = load_manifest(manifest_path)
        timeline = timeline_of(manifest)
        sources = _map_session_range_to_segments(timeline, 70.0, 80.0)
        assert len(sources) == 0


# --- output naming ------------------------------------------------------------

class TestOutputNaming:
    def test_output_path_uses_sequential_names(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("my_clip", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert specs[0].output_path.name == "clip_001.mp4"

    def test_subtitle_mode_stored(self, tmp_path: Path) -> None:
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 60.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("sub", "selected", 0.0, 10.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(
            package, manifest_path, tmp_path / "out", subtitle_mode="burned"
        )
        assert specs[0].subtitle_mode == "burned"


# --- export status ------------------------------------------------------------

class TestExportStatus:
    def test_initial_state_idle(self) -> None:
        status = ExportStatus()
        assert status.state == "idle"
        assert status.total_clips == 0
        assert status.completed_clips == 0
        assert status.error is None
        assert len(status.output_paths) == 0


# --- multi-segment clip export (V0.8 requirement) -----------------------------

class TestMultiSegmentClipExport:
    """V0.8: A logical final clip MUST be allowed to span multiple physical recording segments."""

    def test_two_segment_clip_produces_one_output(self, tmp_path: Path) -> None:
        """Clip spanning two segments produces ONE ClipSpec with two sources."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        # Clip from session 1170-1320 spans both segments
        candidates = [_make_candidate("span", "selected", 1170.0, 1320.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1  # ONE output
        spec = specs[0]
        assert len(spec.sources) == 2  # But TWO source segments
        # First segment: local 1170-1200 (30 seconds)
        seg0, s0_start, s0_end = spec.sources[0]
        assert seg0.name == "seg_0.mp4"
        assert abs(s0_start - 1170.0) < 0.01
        assert abs(s0_end - 1200.0) < 0.01
        # Second segment: local 0-120 (120 seconds)
        seg1, s1_start, s1_end = spec.sources[1]
        assert seg1.name == "seg_1.mp4"
        assert abs(s1_start - 0.0) < 0.01
        assert abs(s1_end - 120.0) < 0.01

    def test_clip_at_exact_boundary(self, tmp_path: Path) -> None:
        """Clip starting exactly at segment boundary belongs to next segment only."""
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
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        assert len(specs[0].sources) == 1  # Only one segment
        seg, start, end = specs[0].sources[0]
        assert seg.name == "seg_1.mp4"
        assert abs(start - 0.0) < 0.01  # Local time in seg_1
        assert abs(end - 5.0) < 0.01

    def test_three_segment_clip(self, tmp_path: Path) -> None:
        """Clip spanning 3+ segments produces ONE ClipSpec with three sources."""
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
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        spec = specs[0]
        assert len(spec.sources) == 3
        # Verify each portion
        _, s0_start, s0_end = spec.sources[0]
        assert abs(s0_start - 50.0) < 0.01
        assert abs(s0_end - 60.0) < 0.01
        _, s1_start, s1_end = spec.sources[1]
        assert abs(s1_start - 0.0) < 0.01
        assert abs(s1_end - 60.0) < 0.01
        _, s2_start, s2_end = spec.sources[2]
        assert abs(s2_start - 0.0) < 0.01
        assert abs(s2_end - 10.0) < 0.01


# --- gap handling -------------------------------------------------------------

class TestGapHandlingEdgeCases:
    """Gaps between recording runs must remain explicit; do not silently bridge."""

    def test_gap_between_runs_rejected(self, tmp_path: Path) -> None:
        """Clip falling entirely in a gap produces no sources."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 600.0},
                {"start": 1200.0, "end": 1800.0},  # 600s gap
            ],
        )
        candidates = [_make_candidate("in_gap", "selected", 900.0, 1000.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0  # No export for gap content

    def test_clip_spanning_gap_splits_correctly(self, tmp_path: Path) -> None:
        """Clip crossing a gap splits into two portions, skipping the gap."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 600.0},
                {"start": 1200.0, "end": 1800.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        candidates = [_make_candidate("across_gap", "selected", 550.0, 1250.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        spec = specs[0]
        assert len(spec.sources) == 2
        # Before gap: 550-600
        _, s0_start, s0_end = spec.sources[0]
        assert abs(s0_start - 550.0) < 0.01
        assert abs(s0_end - 600.0) < 0.01
        # After gap: 1200-1250
        _, s1_start, s1_end = spec.sources[1]
        assert abs(s1_start - 0.0) < 0.01  # Local to seg_1
        assert abs(s1_end - 50.0) < 0.01


# --- missing/incomplete segments ----------------------------------------------

class TestMissingSegments:
    """Missing segment files should be skipped, not cause crashes."""

    def test_missing_segment_file_skipped(self, tmp_path: Path) -> None:
        """If a segment file is missing, that portion is excluded but others remain."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 60.0},
                {"start": 60.0, "end": 120.0},
            ],
        )
        # Only create seg_0, not seg_1
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("partial", "selected", 50.0, 70.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        # Only the existing segment is included
        assert len(specs[0].sources) == 1
        assert specs[0].sources[0][0].name == "seg_0.mp4"

    def test_all_segments_missing_produces_no_export(self, tmp_path: Path) -> None:
        """If all segment files are missing, no clips are exported."""
        manifest_path = _make_manifest(
            tmp_path,
            [{"start": 0.0, "end": 60.0}],
        )
        # Don't create any segment files
        candidates = [_make_candidate("missing", "selected", 10.0, 20.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0


# --- subtitle timestamps across boundaries ------------------------------------

class TestSubtitleTimestampsAcrossBoundary:
    """SRT timestamps must be converted to FINAL OUTPUT CLIP time, not segment-local."""

    def test_multi_segment_srt_uses_clip_relative_time(self, tmp_path: Path) -> None:
        """Subtitles from multiple segments use clip-relative timestamps."""
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )
        (tmp_path / "seg_0.mp4").touch()
        (tmp_path / "seg_1.mp4").touch()
        # Create transcript with cues in both segments
        cues = [
            {"text": "before_boundary", "start": 1190.0, "end": 1195.0},
            {"text": "after_boundary", "start": 1210.0, "end": 1215.0},
        ]
        transcript = _make_transcript(tmp_path, cues)
        # Clip from 1170-1230 spans both segments
        candidates = [_make_candidate("multi_sub", "selected", 1170.0, 1230.0)]
        package = _make_package(candidates, tmp_path, transcript)
        srt_map = generate_srt(package, manifest_path, tmp_path / "subs")
        assert "clip_001" in srt_map
        content = srt_map["clip_001"].read_text(encoding="utf-8")
        # Both cues should be present with clip-relative timestamps
        # Cue at 1190 becomes 20 (1190 - 1170)
        assert "00:00:20,000 --> 00:00:25,000" in content
        assert "before_boundary" in content
        # Cue at 1210 becomes 40 (1210 - 1170)
        assert "00:00:40,000 --> 00:00:45,000" in content
        assert "after_boundary" in content


# --- invalid/uncovered ranges -------------------------------------------------

class TestInvalidUncoveredRanges:
    """Ranges outside recorded media or with invalid parameters must be rejected."""

    def test_before_media_start(self, tmp_path: Path) -> None:
        """Clip starting before media produces no sources."""
        manifest_path = _make_manifest(tmp_path, [{"start": 100.0, "end": 200.0}])
        candidates = [_make_candidate("early", "selected", 50.0, 80.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0

    def test_after_media_end(self, tmp_path: Path) -> None:
        """Clip ending after media produces no sources."""
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 100.0}])
        candidates = [_make_candidate("late", "selected", 150.0, 200.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 0

    def test_partially_overlapping_start(self, tmp_path: Path) -> None:
        """Clip starting before media but ending within it uses only the valid portion."""
        manifest_path = _make_manifest(tmp_path, [{"start": 100.0, "end": 200.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("partial_start", "selected", 50.0, 150.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        _, start, end = specs[0].sources[0]
        # Should be clipped to media bounds: 100-150
        assert abs(start - 0.0) < 0.01  # Local to segment (100 - 100)
        assert abs(end - 50.0) < 0.01   # Local to segment (150 - 100)

    def test_partially_overlapping_end(self, tmp_path: Path) -> None:
        """Clip starting within media but ending after it uses only the valid portion."""
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 100.0}])
        (tmp_path / "seg_0.mp4").touch()
        candidates = [_make_candidate("partial_end", "selected", 80.0, 150.0)]
        package = _make_package(candidates, tmp_path)
        specs = build_clip_specs(package, manifest_path, tmp_path / "out")
        assert len(specs) == 1
        _, start, end = specs[0].sources[0]
        # Should be clipped to media bounds: 80-100
        assert abs(start - 80.0) < 0.01
        assert abs(end - 100.0) < 0.01
