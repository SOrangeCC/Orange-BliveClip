"""Timeline aggregation unit tests (M2)."""

from __future__ import annotations

import helpers  # noqa: F401
from helpers import run_standalone
from app.analysis.timeline import ALL_RECORDS, TEXT_DANMAKU, build_timeline, is_counted


def test_empty_input_no_windows():
    assert build_timeline([], 5.0) == []


def test_single_event():
    # one event at t=3s with 5s windows -> 1 window [0,5) count 1
    ws = build_timeline([3.0], 5.0)
    assert len(ws) == 1
    assert ws[0].start == 0.0
    assert ws[0].end == 5.0
    assert ws[0].count == 1


def test_events_land_in_correct_windows():
    # events at 0,1,2 (win0) and 5,6 (win1)
    ws = build_timeline([0.0, 1.0, 2.0, 5.0, 6.0], 5.0)
    assert len(ws) == 2
    assert ws[0].count == 3
    assert ws[1].count == 2
    assert ws[1].start == 5.0 and ws[1].end == 10.0


def test_zero_windows_between_events_preserved():
    # events only at 0 and 15 (5s windows) -> 3 windows: 1, 0, 1
    ws = build_timeline([0.0, 15.0], 5.0)
    assert [w.count for w in ws] == [1, 0, 1]
    assert len(ws) == 3


def test_stream_end_clamps_final_window():
    # last event at 12s, 5s windows, stream_end=12 -> windows [0,5],[5,10],[10,12]
    ws = build_timeline([0.0, 12.0], 5.0, stream_end=12.0)
    assert ws[-1].end == 12.0
    assert ws[-1].count == 1


def test_window_size_must_be_positive():
    try:
        build_timeline([0.0], 0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for zero window size")


def test_policy_counts_only_text():
    assert is_counted(1, TEXT_DANMAKU) is True
    assert is_counted(2, TEXT_DANMAKU) is False
    assert is_counted(9, TEXT_DANMAKU) is False
    assert is_counted(None, TEXT_DANMAKU) is False
    # ALL_RECORDS counts everything
    assert is_counted(1, ALL_RECORDS) is True
    assert is_counted(9, ALL_RECORDS) is True
    assert is_counted(None, ALL_RECORDS) is True


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
