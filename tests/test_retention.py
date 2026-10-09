"""Tests for the retention report (``app.recording.retention``).

The report's whole job is to be trustworthy about one thing: which files it says are safe
to delete. So these tests check the classification and, just as important, that scanning a
tree changed nothing on disk -- this build has no delete path at all.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from test_recording import FakeBackend, _job

from app.recording.manifest import MANIFEST_NAME, new_manifest
from app.recording.retention import (RetentionReport, find_manifests, render, scan,
                                     summarize)

ROOM = "90000001"


def _session(tmp_path: Path, name: str, rows: Dict[int, Dict[str, Any]], *,
             live_id: Optional[str] = None):
    """A session folder with segment files and the manifest rows that describe them."""
    folder = tmp_path / "recordings" / name
    manifest = new_manifest(folder, ROOM, live_id=live_id, segment_seconds=1200.0)
    seg = folder / "segments"
    seg.mkdir(parents=True, exist_ok=True)
    for index, changes in sorted(rows.items()):
        changes = dict(changes)
        size = int(changes.pop("size", 1024))
        path = seg / f"segment_{index:06d}.mkv"
        if changes.get("status") != "vanished":
            path.write_bytes(b"x" * size)
        manifest.upsert_segment(path, index=index, **{k: v for k, v in changes.items()
                                                      if k != "vanished"})
    manifest.save()
    return manifest


def _by_index(report: RetentionReport) -> Dict[int, Any]:
    return {e.index: e for e in report.segments}


# ---------------------------------------------------------------------------
# scanning
# ---------------------------------------------------------------------------
def test_an_empty_tree_reports_nothing_and_deletes_nothing(tmp_path):
    report = scan(tmp_path)

    assert report.sessions == [] and report.total_bytes == 0
    assert report.candidates == [] and report.deleted == 0
    assert "nothing was deleted" in render(report)


def test_scan_finds_sessions_nested_under_the_root(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete"}})
    _session(tmp_path / "deeper", "two", {1: {"status": "complete"}})

    assert len(find_manifests(tmp_path)) == 2


def test_sizes_come_from_the_files_not_from_memory(tmp_path):
    manifest = _session(tmp_path, "one", {0: {"status": "complete", "size": 100}})
    path = manifest.resolve(manifest.get(0))
    path.write_bytes(b"y" * 777)

    assert scan(tmp_path).total_bytes == 777


# ---------------------------------------------------------------------------
# the safe / unsafe line
# ---------------------------------------------------------------------------
def test_only_finished_and_consumed_files_are_candidates(tmp_path):
    _session(tmp_path, "one", {
        0: {"status": "complete", "analysis_status": "analyzed"},
        1: {"status": "complete", "analysis_status": "failed"},
        2: {"status": "complete", "analysis_status": "unanalyzed"},
        3: {"status": "complete", "analysis_status": "analyzing"},
        4: {"status": "recording"},
        5: {"status": "incomplete"},
    })
    report = scan(tmp_path)
    entries = _by_index(report)

    assert [e.index for e in report.candidates] == [0, 1]
    assert [e.index for e in report.blocked] == [2, 3, 4, 5]
    assert "already through the analyzer" in entries[0].reason
    assert "never analyzed" in entries[2].reason
    assert "an analysis is running" in entries[3].reason
    assert "recorder still owns" in entries[4].reason
    assert "died while holding" in entries[5].reason


def test_a_row_whose_file_vanished_is_reported_as_missing(tmp_path):
    manifest = _session(tmp_path, "one", {
        0: {"status": "complete", "analysis_status": "analyzed", "size": 512}})
    gone = manifest.resolve(manifest.get(0))
    size_before = gone.stat().st_size
    gone.unlink()

    entry = _by_index(scan(tmp_path))[0]
    assert entry.status == "missing" and entry.safe_to_delete is False
    assert entry.path is None
    # The manifest still remembers how big it was; the report keeps that visible but does
    # not count a ghost as reclaimable space.
    assert entry.size_bytes == size_before
    assert "no file on disk" in entry.reason


def test_a_crash_leftover_is_never_a_candidate(tmp_path):
    _session(tmp_path, "one", {0: {"status": "incomplete", "analysis_status": "analyzed"}})
    report = scan(tmp_path)

    assert report.candidates == []
    assert "died while holding" in report.blocked[0].reason


# ---------------------------------------------------------------------------
# ordering and quota
# ---------------------------------------------------------------------------
def test_candidates_are_ordered_oldest_first(tmp_path):
    folder = tmp_path / "recordings" / "one"
    manifest = new_manifest(folder, ROOM)
    seg = folder / "segments"
    seg.mkdir(parents=True, exist_ok=True)
    for index, ended in [(2, "2026-10-04T03:00:00+00:00"), (0, "2026-10-04T01:00:00+00:00"),
                         (1, "2026-10-04T02:00:00+00:00")]:
        path = seg / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * 10)
        manifest.upsert_segment(path, index=index, status="complete",
                                analysis_status="analyzed", ended_at=ended)
    manifest.save()

    report = scan(tmp_path)
    assert [e.index for e in report.candidates] == [0, 1, 2]
    assert [e.index for e in report.oldest(2)] == [0, 1]


def test_a_quota_names_the_oldest_files_that_would_cover_it(tmp_path):
    _session(tmp_path, "one", {
        0: {"status": "complete", "analysis_status": "analyzed", "size": 400},
        1: {"status": "complete", "analysis_status": "analyzed", "size": 400},
        2: {"status": "complete", "analysis_status": "unanalyzed", "size": 400},
    })
    report = scan(tmp_path, quota_bytes=500)

    assert report.total_bytes == 1200 and report.over_quota_bytes == 700
    assert [e.index for e in report.recommended] == [0, 1]
    assert report.recommended_bytes == 800
    assert report.deleted == 0
    text = render(report)
    assert "proposal only" in text and "over by 700 bytes" in text


def test_a_quota_that_needs_nothing_recommends_nothing(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete", "analysis_status": "analyzed",
                                   "size": 400}})
    report = scan(tmp_path, quota_bytes=10_000)

    assert report.over_quota_bytes == 0 and report.recommended == []
    text = render(report)
    assert "within quota" in text and "over by" not in text


def test_an_over_quota_tree_with_nothing_consumed_says_so(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete", "analysis_status": "unanalyzed",
                                   "size": 400}})
    report = scan(tmp_path, quota_bytes=100)

    assert report.over_quota_bytes == 300 and report.recommended == []
    assert "nothing here is safe to delete yet" in render(report)


# ---------------------------------------------------------------------------
# robustness and honesty
# ---------------------------------------------------------------------------
def test_an_unreadable_manifest_is_reported_not_swallowed(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete"}})
    bad = tmp_path / "recordings" / "broken" / MANIFEST_NAME
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text('{"schema_version": "0.9"}', encoding="utf-8")

    report = scan(tmp_path)
    assert len(report.sessions) == 1
    assert len(report.missing_manifests) == 1 and "broken" in report.missing_manifests[0]
    assert "could not be read" in render(report)


def test_scanning_leaves_the_tree_exactly_as_it_found_it(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete", "analysis_status": "analyzed"},
                               1: {"status": "recording"}})
    before = sorted((p.as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                    for p in tmp_path.rglob("*") if p.is_file())

    render(scan(tmp_path, quota_bytes=1))

    after = sorted((p.as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                   for p in tmp_path.rglob("*") if p.is_file())
    assert before == after


def test_the_report_is_json_serialisable_for_a_gui_or_a_file(tmp_path):
    _session(tmp_path, "one", {0: {"status": "complete", "analysis_status": "analyzed"},
                               1: {"status": "recording"}})
    raw = json.dumps(scan(tmp_path, quota_bytes=10).to_dict(), ensure_ascii=False)
    decoded = json.loads(raw)

    assert decoded["deleted"] == 0
    assert decoded["candidates"][0]["reason"]
    assert summarize(scan(tmp_path))["blocked_count"] == 1


# ---------------------------------------------------------------------------
# the handoff from a real recording run
# ---------------------------------------------------------------------------
def test_a_recorded_session_feeds_the_report(tmp_path):
    folder = tmp_path / "recordings" / "live"
    _job(folder, FakeBackend(folder / "segments", steps={2: 0, 3: 1}, exit_after=4)).run(
        _ctx())
    report = scan(tmp_path)

    # Both segments are complete but nothing has analyzed them yet: all of it is kept.
    assert report.total_bytes > 0
    assert report.candidates == [] and len(report.blocked) == 2
    assert "never analyzed" in report.blocked[0].reason


def _ctx():
    import threading

    from app.gui.core.jobs import JobContext
    return JobContext(name="retention-test", _emit=lambda event: None,
                      _cancel=threading.Event())
