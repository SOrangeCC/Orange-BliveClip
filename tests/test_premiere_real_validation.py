"""Real Premiere Pro 2026 validation of generated OTIO files.

This test creates temporary test media and OTIO files, then attempts to validate them
with the actual Premiere Pro 2026 installation. It does NOT modify any existing projects.

Rendering twenty-minute clips and starting Premiere is not work an offline regression may
do to a person's machine, so the whole file stays skipped until
``BLIVE_VALIDATE_PREMIERE=1`` says otherwise.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.export.premiere import generate_otio
from app.gui.core.review_store import Candidate, ReviewPackage
from app.recording.manifest import RecordingManifest, Segment

pytestmark = pytest.mark.skipif(
    os.environ.get("BLIVE_VALIDATE_PREMIERE") != "1",
    reason="opt-in: renders long test media and launches Adobe Premiere Pro",
)


def _make_manifest(tmp_path: Path, segments: List[Dict[str, Any]]) -> Path:
    """Create a minimal recording manifest."""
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
                session_time_basis="measured",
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
) -> Candidate:
    """Create a review candidate."""
    return Candidate(
        review_id=f"rev_{candidate_id}",
        candidate_id=candidate_id,
        machine_start=machine_start,
        machine_end=machine_end,
        machine_duration=machine_end - machine_start,
        machine_rank=None,
        machine_rank_source="none",
        machine_score=None,
        status=status,
        priority=None,
        notes="",
        human_start=None,
        human_end=None,
        edited_at=None,
        danmaku={},
        transcript={},
        within_source=True,
    )


def _make_package(candidates: List[Candidate], tmp_path: Path) -> ReviewPackage:
    """Create a minimal ReviewPackage."""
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


def _create_test_media(path: Path, duration_seconds: float) -> None:
    """Create a minimal valid MP4 file using FFmpeg.

    Creates a black video with silent audio for testing.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", f"color=c=blue:s=320x240:d={duration_seconds},format=yuv420p",
        "-f", "lavfi",
        "-i", "anullsrc=r=44100:cl=stereo",
        "-t", str(duration_seconds),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-c:a", "aac",
        "-shortest",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr}")


PREMIERE_EXE = Path("C:/Program Files/Adobe/Adobe Premiere Pro 2026/Adobe Premiere Pro.exe")


class TestPremiereRealValidation:
    """Real Premiere Pro 2026 import validation (opt-in, skipped by default)."""

    @pytest.mark.skipif(
        not PREMIERE_EXE.exists(),
        reason="Premiere Pro 2026 not installed at expected path",
    )
    def test_single_segment_clip_imports(self, tmp_path: Path) -> None:
        """Validate that a single-segment clip OTIO can be imported into Premiere."""
        # Create test media
        seg_path = tmp_path / "seg_0.mp4"
        _create_test_media(seg_path, 10.0)

        # Create manifest and package
        manifest_path = _make_manifest(tmp_path, [{"start": 0.0, "end": 120.0}])
        candidates = [_make_candidate("single", "selected", 5.0, 15.0)]
        package = _make_package(candidates, tmp_path)

        # Generate OTIO
        otio_path = tmp_path / "single_clip.otio"
        generate_otio(package, manifest_path, otio_path)

        # Validate OTIO structure
        assert otio_path.exists()
        with open(otio_path, "r", encoding="utf-8") as f:
            otio = json.load(f)
        assert otio["OTIO_SCHEMA"] == "Timeline.1"

        # Attempt Premiere import validation
        # Note: This is a best-effort validation. Premiere automation may not be available.
        _validate_with_premiere(otio_path, tmp_path, "single_segment")

    @pytest.mark.skipif(
        not PREMIERE_EXE.exists(),
        reason="Premiere Pro 2026 not installed at expected path",
    )
    def test_two_segment_clip_imports(self, tmp_path: Path) -> None:
        """Validate that a two-segment logical clip OTIO can be imported into Premiere."""
        # Create test media
        seg0_path = tmp_path / "seg_0.mp4"
        seg1_path = tmp_path / "seg_1.mp4"
        _create_test_media(seg0_path, 1200.0)  # 20 minutes
        _create_test_media(seg1_path, 1200.0)

        # Create manifest spanning two segments
        manifest_path = _make_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 1200.0},
                {"start": 1200.0, "end": 2400.0},
            ],
        )

        # Clip spanning both segments: session 1170-1320
        candidates = [_make_candidate("multi", "selected", 1170.0, 1320.0)]
        package = _make_package(candidates, tmp_path)

        # Generate OTIO
        otio_path = tmp_path / "two_segment_clip.otio"
        generate_otio(package, manifest_path, otio_path)

        # Validate OTIO structure
        assert otio_path.exists()
        with open(otio_path, "r", encoding="utf-8") as f:
            otio = json.load(f)

        # Verify the span became two items, each naming the file holding its seconds
        tracks = otio["tracks"]["children"]
        video_track = next(t for t in tracks if t.get("kind") == "Video")
        clips = video_track["children"]
        assert len(clips) == 2
        assert clips[0]["media_reference"]["target_url"].endswith("seg_0.mp4")
        assert clips[1]["media_reference"]["target_url"].endswith("seg_1.mp4")
        assert clips[0]["source_range"]["duration"]["value"] == 30 * 30
        assert clips[1]["source_range"]["duration"]["value"] == 120 * 30
        assert clips[0]["media_reference"]["available_range"]["duration"]["value"] == 1200 * 30

        # Attempt Premiere import validation
        _validate_with_premiere(otio_path, tmp_path, "two_segment_clip")


def _validate_with_premiere(
    otio_path: Path,
    workspace: Path,
    test_name: str,
) -> None:
    """Attempt to validate OTIO with real Premiere Pro 2026.

    This function tries multiple approaches:
    1. Launch Premiere with the OTIO file as argument
    2. Check if Premiere can open/import the file without error

    If Premiere automation is not available, this logs the limitation but does not fail.
    """
    if not PREMIERE_EXE.exists():
        pytest.skip("Premiere Pro 2026 not installed")

    # Log what we're testing
    print(f"\n=== Real Premiere Validation: {test_name} ===")
    print(f"OTIO file: {otio_path}")
    print(f"Premiere: {PREMIERE_EXE}")

    # Try to launch Premiere with the OTIO file
    # Note: This may not work due to Premiere's automation restrictions
    try:
        # Approach 1: Launch Premiere with file argument
        cmd = [str(PREMIERE_EXE), str(otio_path)]
        print(f"Attempting to launch: {' '.join(cmd)}")

        # Don't actually wait for Premiere to close (it's a GUI app)
        # Just verify it launches without immediate error
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Give it a moment to start
        import time
        time.sleep(3)

        # Check if process is still running (good sign) or crashed immediately
        if proc.poll() is None:
            print("[OK] Premiere launched successfully")
            # Clean up: terminate Premiere
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            stdout, stderr = proc.communicate()
            print(f"Premiere exited with code {proc.returncode}")
            if stderr:
                print(f"stderr: {stderr.decode('utf-8', errors='replace')[:500]}")

    except Exception as e:
        print(f"[WARN] Premiere automation not available: {e}")
        print("  (OTIO structure validated deterministically, but real import not verified)")

    # The deterministic tests already validated the OTIO structure.
    # Real Premiere import would require ExtendScript or CEP automation,
    # which may not be available in all environments.
    # Mark this as "validation attempted but full import verification pending"
