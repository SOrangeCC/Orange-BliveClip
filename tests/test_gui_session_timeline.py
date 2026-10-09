"""V0.7 session timeline widget tests."""

from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.gui.qt.widgets import SessionTimelineWidget


@pytest.fixture(autouse=True)
def qapp():
    """Ensure a QApplication exists for all widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(autouse=True)
def _english_ui(qapp):
    """Pin the UI language: the widget's captions come from the i18n tables.

    The language is global state that survives between test modules, so without this the
    expected strings would depend on whichever module ran last.
    """
    from app.i18n import set_language
    set_language("en_US")


class TestSessionTimelineWidget:
    def test_widget_creates(self, qapp):
        widget = SessionTimelineWidget()
        assert widget is not None
        assert widget.minimumHeight() >= 180

    def test_empty_data_shows_message(self, qapp):
        widget = SessionTimelineWidget()
        widget.set_data([], [], {}, 0.0)
        assert "no session media loaded" in widget.caption.text()

    def test_segments_render(self, qapp):
        widget = SessionTimelineWidget()
        segments = [
            {"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0},
            {"index": 1, "start": 1200.0, "end": 2400.0, "duration": 1200.0},
        ]
        widget.set_data(segments, [], {}, 2400.0)
        assert "2 segment(s)" in widget.caption.text()
        assert "0 gap(s)" in widget.caption.text()

    def test_gaps_shown(self, qapp):
        widget = SessionTimelineWidget()
        segments = [
            {"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0},
            {"index": 1, "start": 1300.0, "end": 2500.0, "duration": 1200.0},
        ]
        gaps = [(1200.0, 1300.0)]
        widget.set_data(segments, gaps, {}, 2500.0)
        assert "1 gap(s)" in widget.caption.text()

    def test_danmaku_counts_displayed(self, qapp):
        widget = SessionTimelineWidget()
        segments = [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}]
        danmaku = {100.0: 5, 200.0: 10, 300.0: 3}
        widget.set_data(segments, [], danmaku, 1200.0)
        assert "18 danmaku event(s)" in widget.caption.text()

    def test_click_emits_seek_signal(self, qapp):
        widget = SessionTimelineWidget()
        segments = [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}]
        widget.set_data(segments, [], {}, 1200.0)

        received = []
        widget.seekRequested.connect(lambda t: received.append(t))

        # Simulate a click at the middle of the widget
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QPoint
        center = widget.rect().center()
        QTest.mouseClick(widget, Qt.LeftButton, pos=center)

        assert len(received) == 1
        # Should be around 600 seconds (middle of 1200s timeline)
        assert 500 < received[0] < 700

    def test_playhead_updates(self, qapp):
        widget = SessionTimelineWidget()
        segments = [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}]
        widget.set_data(segments, [], {}, 1200.0)
        widget.set_playhead(600.0)
        assert widget._playhead == 600.0

    def test_multi_segment_timeline(self, qapp):
        widget = SessionTimelineWidget()
        segments = [
            {"index": 0, "start": 0.0, "end": 600.0, "duration": 600.0},
            {"index": 1, "start": 600.0, "end": 1200.0, "duration": 600.0},
            {"index": 2, "start": 1200.0, "end": 1800.0, "duration": 600.0},
        ]
        widget.set_data(segments, [], {}, 1800.0)
        assert "3 segment(s)" in widget.caption.text()
        assert "30:00 total" in widget.caption.text()

    def test_gap_between_segments_explicit(self, qapp):
        widget = SessionTimelineWidget()
        segments = [
            {"index": 0, "start": 0.0, "end": 600.0, "duration": 600.0},
            {"index": 1, "start": 900.0, "end": 1500.0, "duration": 600.0},
        ]
        gaps = [(600.0, 900.0)]
        widget.set_data(segments, gaps, {}, 1500.0)
        assert "1 gap(s)" in widget.caption.text()
        # Verify gap is stored correctly
        assert widget._gaps == [(600.0, 900.0)]

    def test_unmapped_danmaku_not_counted(self, qapp):
        """Danmaku with no session_time should not appear in counts."""
        widget = SessionTimelineWidget()
        segments = [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}]
        # Only mapped danmaku are passed to set_data
        danmaku = {100.0: 5}
        widget.set_data(segments, [], danmaku, 1200.0)
        assert "5 danmaku event(s)" in widget.caption.text()

    def test_reload_clears_old_data(self, qapp):
        widget = SessionTimelineWidget()
        # First load with data
        segments = [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}]
        widget.set_data(segments, [], {100.0: 5}, 1200.0)
        assert "5 danmaku event(s)" in widget.caption.text()

        # Reload with empty data
        widget.set_data([], [], {}, 0.0)
        assert "no session media loaded" in widget.caption.text()


class TestSessionTimelineSeekIntegration:
    """Tests that verify seek signal integration with canonical mapping API."""

    def test_seek_to_middle_of_segment(self, qapp, tmp_path):
        """Clicking the middle of a segment should emit the correct session time."""
        from app.recording.manifest import RecordingManifest, Segment
        from app.recording.session import timeline_of
        from datetime import datetime, timezone

        # Create a minimal manifest
        manifest_path = tmp_path / "recording.json"
        seg = Segment(
            index=0,
            path="segments/segment_000000.mkv",
            started_at=datetime.now(timezone.utc).isoformat(),
            ended_at=datetime.now(timezone.utc).isoformat(),
            duration_seconds=1200.0,
            size_bytes=1000000,
            status="complete",
            analysis_status="unanalyzed",
            session_start=0.0,
            session_end=1200.0,
            session_time_basis="measured",
        )
        manifest = RecordingManifest(
            path=manifest_path,
            room_id="90000001",
            live_id="live-test",
            segment_seconds=1200.0,
            started_at=datetime.now(timezone.utc).isoformat(),
            status="stopped",
            source_url="https://example.com/stream",
            segments=[seg],
            session_id="sess-test",
            media_started_at=datetime.now(timezone.utc).isoformat(),
        )

        timeline = timeline_of(manifest)
        assert timeline.recorded_seconds == 1200.0

        # Click at 50% should map to ~600 seconds
        widget = SessionTimelineWidget()
        widget.set_data(
            [{"index": 0, "start": 0.0, "end": 1200.0, "duration": 1200.0}],
            [],
            {},
            1200.0,
        )

        received = []
        widget.seekRequested.connect(lambda t: received.append(t))

        # Simulate click at 50% width
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QPoint
        rect = widget.rect()
        click_pos = QPoint(rect.width() // 2, rect.height() // 2)
        QTest.mouseClick(widget, Qt.LeftButton, pos=click_pos)

        assert len(received) == 1
        # Should be approximately 600 seconds (with some tolerance for pixel rounding)
        assert 550 < received[0] < 650
