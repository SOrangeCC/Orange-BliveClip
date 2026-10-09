"""V0.6 canonical mapping API tests: boundary, gap, rollover, duplicate, out-of-order, missing."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.danmaku.live import SessionDanmakuStore
from app.recording.mapping import (
    danmaku_at_session_time,
    danmaku_to_video_position,
    segment_contains_session_time,
    segment_time_to_session,
    session_time_to_segment,
    uncovered_gaps,
    video_position_to_danmaku_time,
)
from app.recording.manifest import RecordingManifest, Segment
from app.recording.session import RunWindow, SessionTimeline, timeline_of


# --- helpers -------------------------------------------------------------------

def _make_manifest(folder: Path, segments: List[Dict[str, Any]],
                   runs: List[Dict[str, Any]] = None) -> RecordingManifest:
    """Build a minimal manifest for testing the mapping layer."""
    segs = [
        Segment(
            index=s["index"],
            path=f"segments/segment_{s['index']:06d}.mkv",
            started_at=s.get("started_at"),
            ended_at=s.get("ended_at"),
            duration_seconds=s.get("duration_seconds"),
            size_bytes=s.get("size_bytes", 0),
            status=s.get("status", "complete"),
            analysis_status=s.get("analysis_status", "unanalyzed"),
            session_start=s.get("session_start"),
            session_end=s.get("session_end"),
            session_time_basis=s.get("session_time_basis", "measured"),
        )
        for s in segments
    ]
    manifest_path = folder / "recording.json"
    return RecordingManifest(
        path=manifest_path,
        room_id="90000001",
        live_id="live-abc-123",
        segment_seconds=1200.0,
        started_at=datetime.now(timezone.utc).isoformat(),
        status="stopped",
        source_url="https://example.com/stream.m3u8",
        segments=segs,
        session_id="sess-test-001",
        media_started_at=datetime.now(timezone.utc).isoformat(),
        session_time_base="session_seconds_since_media_start",
        runs=runs or [],
    )


def _make_timeline(folder: Path, segments: List[Dict[str, Any]],
                   runs: List[Dict[str, Any]] = None) -> SessionTimeline:
    manifest = _make_manifest(folder, segments, runs)
    return timeline_of(manifest)


def _make_row(seq: int, session_time: float, text: str = "hello") -> Dict[str, Any]:
    """A minimal danmaku row as stored in session.jsonl."""
    return {
        "seq": seq,
        "session_time": session_time,
        "session_id": "sess-test-001",
        "session_time_base": "session_seconds_since_media_start",
        "received_at": "2026-10-04T12:00:00+00:00",
        "run_id": "run-001",
        "timestamp": int(session_time * 1000),
        "payload_kind": "chat",
        "text": text,
    }


# --- danmaku_at_session_time ---------------------------------------------------

class TestDanmakuAtSessionTime:
    def test_exact_match(self, tmp_path):
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        rows = [
            _make_row(0, 100.0, "first"),
            _make_row(1, 200.0, "second"),
            _make_row(2, 100.0, "duplicate time"),
        ]
        store.open()
        from app.danmaku.live import LiveRecord
        from app.danmaku.models import NormalizedDanmaku
        # Write raw dicts since we're testing the read side
        store._handle.writelines(
            __import__("json").dumps(r) + "\n" for r in rows
        )
        store._handle.flush()
        store.close()

        result = danmaku_at_session_time(store, 100.0)
        assert len(result) == 2
        assert {r["text"] for r in result} == {"first", "duplicate time"}

    def test_no_match(self, tmp_path):
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        store.dir.mkdir(parents=True)
        store._path.write_text("")

        result = danmaku_at_session_time(store, 999.0)
        assert result == []

    def test_tolerance_includes_nearby(self, tmp_path):
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        rows = [
            _make_row(0, 100.0),
            _make_row(1, 102.5),
            _make_row(2, 105.0),
        ]
        store.open()
        store._handle.writelines(__import__("json").dumps(r) + "\n" for r in rows)
        store._handle.flush()
        store.close()

        # Exact match gets only one
        exact = danmaku_at_session_time(store, 100.0)
        assert len(exact) == 1

        # With tolerance, gets nearby ones
        tolerant = danmaku_at_session_time(store, 100.0, tolerance=3.0)
        assert len(tolerant) == 2  # 100.0 and 102.5
        assert {r["seq"] for r in tolerant} == {0, 1}

    def test_unmapped_rows_excluded(self, tmp_path):
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        rows = [
            _make_row(0, 100.0),
            {"seq": 1, "session_time": None, "text": "gap message"},
        ]
        store.open()
        store._handle.writelines(__import__("json").dumps(r) + "\n" for r in rows)
        store._handle.flush()
        store.close()

        result = danmaku_at_session_time(store, 100.0)
        assert len(result) == 1
        assert result[0]["seq"] == 0


# --- session_time_to_segment ---------------------------------------------------

class TestSessionTimeToSegment:
    def test_inside_segment(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        window = session_time_to_segment(timeline, 600.0)
        assert window is not None
        assert window.index == 0
        assert window.start == 0.0
        assert window.end == 1200.0

    def test_boundary_belongs_to_next_segment(self, tmp_path):
        """Half-open: a message at the exact second one segment ends belongs to the next."""
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        window = session_time_to_segment(timeline, 1200.0)
        assert window is not None
        assert window.index == 1  # Not segment 0

    def test_past_recorded_media(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        window = session_time_to_segment(timeline, 5000.0)
        assert window is None

    def test_none_session_time(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        window = session_time_to_segment(timeline, None)
        assert window is None


# --- segment_time_to_session ---------------------------------------------------

class TestSegmentTimeToSession:
    def test_normal_conversion(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 1, 60.0)
        assert session_time == 1260.0  # 1200.0 + 60.0

    def test_local_time_zero(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 100.0, "session_end": 1300.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 0, 0.0)
        assert session_time == 100.0

    def test_local_time_at_boundary_excluded(self, tmp_path):
        """local_seconds == window.length is the first second of the next segment."""
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 0, 1200.0)
        assert session_time is None

    def test_negative_local_time(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 0, -1.0)
        assert session_time is None

    def test_missing_segment(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 5, 10.0)
        assert session_time is None

    def test_none_local_time(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        session_time = segment_time_to_session(timeline, 0, None)
        assert session_time is None


# --- danmaku_to_video_position -------------------------------------------------

class TestDanmakuToVideoPosition:
    def test_normal_mapping(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])
        row = _make_row(0, 1260.0)  # 60 seconds into segment 1

        pos = danmaku_to_video_position(row, timeline)
        assert pos == (1, 60.0)

    def test_unmapped_danmaku(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])
        row = {"seq": 0, "session_time": None, "text": "gap message"}

        pos = danmaku_to_video_position(row, timeline)
        assert pos is None

    def test_past_recorded_media(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])
        row = _make_row(0, 5000.0)

        pos = danmaku_to_video_position(row, timeline)
        assert pos is None


# --- video_position_to_danmaku_time --------------------------------------------

class TestVideoPositionToDanmakuTime:
    def test_inverse_mapping(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        session_time = video_position_to_danmaku_time(timeline, 1, 60.0)
        assert session_time == 1260.0

    def test_boundary_excluded(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        session_time = video_position_to_danmaku_time(timeline, 0, 1200.0)
        assert session_time is None


# --- segment_contains_session_time ---------------------------------------------

class TestSegmentContainsSessionTime:
    def test_inside(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        assert segment_contains_session_time(timeline, 0, 600.0) is True

    def test_boundary_belongs_to_next(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        # 1200.0 is the start of segment 1, so it's not in segment 0
        assert segment_contains_session_time(timeline, 0, 1200.0) is False
        # But it is in segment 1
        assert segment_contains_session_time(timeline, 1, 1200.0) is True

    def test_missing_segment(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
        ])

        assert segment_contains_session_time(timeline, 5, 100.0) is False


# --- Gap handling --------------------------------------------------------------

class TestUncoveredGaps:
    def test_no_gaps_continuous(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ])

        gaps = uncovered_gaps(timeline)
        assert gaps == []

    def test_gap_between_segments(self, tmp_path):
        """Simulate a resumed session with a gap between runs."""
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1300.0, "session_end": 2500.0, "duration_seconds": 1200.0},
        ])

        gaps = uncovered_gaps(timeline)
        assert gaps == [(1200.0, 1300.0)]

    def test_multiple_gaps(self, tmp_path):
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 100.0, "duration_seconds": 100.0},
            {"index": 1, "session_start": 200.0, "session_end": 300.0, "duration_seconds": 100.0},
            {"index": 2, "session_start": 400.0, "session_end": 500.0, "duration_seconds": 100.0},
        ])

        gaps = uncovered_gaps(timeline)
        assert gaps == [(100.0, 200.0), (300.0, 400.0)]


# --- Multi-run scenarios -------------------------------------------------------

class TestMultiRunMapping:
    def test_second_run_maps_correctly(self, tmp_path):
        """A resumed session: second run starts at session second 2400."""
        runs = [
            {
                "run_id": "run-001",
                "started_at": datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
                "ended_at": datetime(2026, 10, 4, 12, 20, 0, tzinfo=timezone.utc).timestamp(),
                "session_start": 0.0,
                "start_index": 0,
            },
            {
                "run_id": "run-002",
                "started_at": datetime(2026, 10, 4, 12, 30, 0, tzinfo=timezone.utc).timestamp(),
                "ended_at": datetime(2026, 10, 4, 12, 50, 0, tzinfo=timezone.utc).timestamp(),
                "session_start": 2400.0,
                "start_index": 2,
            },
        ]
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
            {"index": 2, "session_start": 2400.0, "session_end": 3600.0, "duration_seconds": 1200.0},
        ], runs=runs)

        # Segment 2 is in the second run
        window = session_time_to_segment(timeline, 2500.0)
        assert window is not None
        assert window.index == 2

        # Local time in segment 2
        local = window.local_time(2500.0)
        assert local == 100.0  # 2500 - 2400

    def test_gap_message_has_no_segment(self, tmp_path):
        """A message during the gap between runs has no segment."""
        runs = [
            {
                "run_id": "run-001",
                "started_at": datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
                "ended_at": datetime(2026, 10, 4, 12, 20, 0, tzinfo=timezone.utc).timestamp(),
                "session_start": 0.0,
                "start_index": 0,
            },
            {
                "run_id": "run-002",
                "started_at": datetime(2026, 10, 4, 12, 30, 0, tzinfo=timezone.utc).timestamp(),
                "ended_at": datetime(2026, 10, 4, 12, 50, 0, tzinfo=timezone.utc).timestamp(),
                "session_start": 2400.0,
                "start_index": 2,
            },
        ]
        # Only two segments, leaving a gap at 2400-3600 where segment would be
        timeline = _make_timeline(tmp_path, [
            {"index": 0, "session_start": 0.0, "session_end": 1200.0, "duration_seconds": 1200.0},
            {"index": 1, "session_start": 1200.0, "session_end": 2400.0, "duration_seconds": 1200.0},
        ], runs=runs)

        # A message timestamped during the gap
        row = _make_row(0, 2500.0)
        pos = danmaku_to_video_position(row, timeline)
        assert pos is None  # No segment covers this time


# --- Duplicate and out-of-order handling ---------------------------------------

class TestDuplicateAndOutOfOrder:
    def test_duplicate_session_times_both_returned(self, tmp_path):
        """Two messages at the same session time are both found."""
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        rows = [
            _make_row(0, 100.0, "first"),
            _make_row(1, 100.0, "second at same time"),
        ]
        store.open()
        store._handle.writelines(__import__("json").dumps(r) + "\n" for r in rows)
        store._handle.flush()
        store.close()

        result = danmaku_at_session_time(store, 100.0)
        assert len(result) == 2

    def test_out_of_order_rows_still_mapped(self, tmp_path):
        """Rows stored out of order still map correctly by their session_time."""
        store = SessionDanmakuStore(tmp_path / "danmaku", session_id="sess-test-001")
        rows = [
            _make_row(5, 500.0, "later seq, earlier time"),
            _make_row(2, 100.0, "earlier seq, later time"),
        ]
        store.open()
        store._handle.writelines(__import__("json").dumps(r) + "\n" for r in rows)
        store._handle.flush()
        store.close()

        # Query for 100.0 should find the second row despite lower seq
        result = danmaku_at_session_time(store, 100.0)
        assert len(result) == 1
        assert result[0]["seq"] == 2
