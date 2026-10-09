"""V0.5 session identity and session clock: what a recording says about its own time.

Two layers are tested here. The manifest side (:mod:`app.recording.manifest`) has to *write*
the session facts -- an id, the wall clock each recorder process ran at, and a session interval
per closed segment -- and the view side (:mod:`app.recording.session`) has to read them back
into one mapping that everything else (danmaku, analysis, GUI, export) is allowed to use.

The rules these tests exist to keep honest, from docs/RECORDING.md:

* a session second is seconds of *this session's media*, stacked from measured durations;
* a wall clock in the gap between two recorder runs maps to ``None``, never to a clamped value;
* no offset from session time to broadcast time is ever applied, because nothing on disk
  establishes one;
* a segment whose length was never measured is labelled ``requested``, not silently treated as
  exact.

Nothing here launches FFmpeg or reaches the network; the recorder is the same scripted fake
:mod:`tests.test_recording` uses.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from test_recording import ROOM, FakeBackend, _resolver
from app.gui.core.jobs import JobContext
from app.recording.backends import segments_dir
from app.recording.job import RecordingJob
from app.recording.manifest import (ALIGNMENT_ESTIMATED, ALIGNMENT_UNVERIFIED, MANIFEST_NAME,
                                    SESSION_TIME_BASE, new_manifest, load_manifest,
                                    new_session_id)
from app.recording.session import (OFFSET_POLICY, SEGMENT_LOCAL_BASE, SessionTimeline,
                                   map_datetime_to_session, map_session_to_wallclock,
                                   map_wallclock_to_session, run_for_epoch, timeline_of)

#: A fixed UTC wall clock so the run stamps below are data, not the machine's time.
START = datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc)
EPOCH = START.timestamp()


def _stamp(minutes: float = 0.0) -> str:
    return (START + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _session(tmp_path: Path, *, durations: Optional[List[float]] = None,
             runs: Any = ((0.0, None),), segment_seconds: float = 60.0):
    """A folder whose manifest says: these segments, closed for these lengths, in these runs.

    ``runs`` is a list of ``(start_minutes, end_minutes_or_None)``; a None end is a recorder
    still running, which is the only case in which the timeline is allowed to answer for a
    wall clock past its last closed file.
    """
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM, live_id="live-77",
                            segment_seconds=segment_seconds, source_url="https://x/flv")
    segments = segments_dir(folder)
    segments.mkdir(parents=True, exist_ok=True)
    for index, duration in enumerate(durations or []):
        path = segments / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * 64)
        manifest.upsert_segment(path, status="complete", duration_seconds=duration,
                                ended_at=_stamp(index + 1))
    for start_index, (begin, end) in enumerate(runs):
        manifest.open_run(started_at=_stamp(begin), start_index=start_index * 2)
        if end is not None:
            manifest.close_run(ended_at=_stamp(end), reason="stopped")
    manifest.assign_session_boundaries()
    manifest.save()
    return load_manifest(folder)


# --- what the manifest writes ---------------------------------------------------

def test_a_new_session_carries_an_id_and_no_alignment_claim_yet(tmp_path):
    manifest = new_manifest(tmp_path / "s", ROOM, live_id="live-1")

    assert manifest.session_id.startswith(f"r{ROOM}-")
    # Nothing has been recorded, so nothing can be mapped: the honest answer is unverified.
    assert manifest.alignment_status == ALIGNMENT_UNVERIFIED
    assert manifest.media_started_at is None
    assert manifest.runs == []
    assert manifest.session_cursor() == 0.0
    assert manifest.session_time_base == SESSION_TIME_BASE


def test_the_session_id_names_the_room_and_the_moment_it_started(tmp_path):
    assert new_session_id(ROOM, START) == f"r{ROOM}-20261004T120000"


def test_the_session_id_is_stable_across_a_reload(tmp_path):
    folder = tmp_path / "s"
    first = new_manifest(folder, ROOM)
    reloaded = load_manifest(folder)

    assert reloaded.session_id == first.session_id
    assert new_session_id(ROOM, START) != new_session_id("999", START)
    # Two sessions minted in the same second for the same room share an id, exactly as they
    # share a folder name under ``session_folder_name`` -- both are stamped to the second, and
    # a session's folder is what actually separates one recording from the next.
    assert new_manifest(tmp_path / "t", ROOM).session_id == first.session_id


def test_closed_rows_are_stacked_in_index_order_with_a_measured_basis(tmp_path):
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, 2.0),))

    assert [(s.session_start, s.session_end, s.session_time_basis)
            for s in manifest.segments] == [(0.0, 60.0, "measured"), (60.0, 120.0, "measured")]
    assert manifest.session_cursor() == 120.0
    # An origin plus a measured row is what earns the word "estimated" -- and nothing stronger.
    assert manifest.alignment_status == ALIGNMENT_ESTIMATED


def test_an_unmeasured_row_is_labelled_rather_than_left_out(tmp_path):
    """A segment ffprobe never answered still occupies time, and says which figure it used."""
    manifest = _session(tmp_path, durations=[60.0, None], runs=((0.0, 3.0),))

    second = manifest.get(1)
    assert second.duration_seconds is None
    assert (second.session_start, second.session_end) == (60.0, 120.0)
    assert second.session_time_basis == "requested"


def test_assigning_boundaries_twice_writes_the_same_number(tmp_path):
    manifest = _session(tmp_path, durations=[45.5, 30.25], runs=((0.0, 2.0),))

    again = manifest.assign_session_boundaries()

    assert again == []                      # nothing moved, so nothing was touched
    assert manifest.session_cursor() == 75.75


def test_an_open_row_gets_no_end_because_nobody_measured_it_yet(tmp_path):
    folder = tmp_path / "s"
    manifest = new_manifest(folder, ROOM, segment_seconds=60.0)
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    closed = segments / "segment_000000.mkv"
    closed.write_bytes(b"x" * 32)
    manifest.upsert_segment(closed, status="complete", duration_seconds=60.0)
    manifest.upsert_segment(segments / "segment_000001.mkv", status="recording")
    manifest.assign_session_boundaries()

    assert manifest.get(0).session_end == 60.0
    assert manifest.get(1).session_start is None
    assert manifest.get(1).session_end is None


def test_the_run_chain_remembers_each_process_and_where_it_sat(tmp_path):
    """Two runs, one gap: the resume must not slide the second run's media onto 0.0."""
    manifest = _session(tmp_path, durations=[60.0, 60.0, 60.0, 60.0],
                        runs=((0.0, 2.0), (10.0, None)))

    runs = manifest.runs
    assert len(runs) == 2
    assert runs[0]["start_index"] == 0 and runs[0]["session_start"] == 0.0
    assert runs[0]["ended_at"] == _stamp(2.0)
    assert runs[1]["start_index"] == 2 and runs[1]["session_start"] == 120.0
    assert manifest.current_run()["run_id"] == runs[1]["run_id"]

    written = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert written["runs"][1]["started_at"] == _stamp(10.0)
    assert written["alignment_status"] == ALIGNMENT_ESTIMATED
    assert written["session_id"] == manifest.session_id


def test_a_run_close_is_a_no_op_when_no_run_was_ever_opened(tmp_path):
    manifest = new_manifest(tmp_path / "s", ROOM)

    assert manifest.close_run(ended_at=_stamp(1.0), reason="stopped") is None
    assert manifest.runs == []


# --- the recorder job writes all of it ------------------------------------------

def test_a_recording_session_stamps_its_run_and_its_segments(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    job = RecordingJob(ROOM, folder, _resolver(), backend, segment_seconds=600.0,
                       poll_interval=0.01, sleeper=lambda s: None,
                       duration_probe=lambda path: 120.0,
                       clock=lambda: _stamp(0.0))
    summary = job.run(JobContext(name="recording"))

    manifest = load_manifest(folder)
    assert summary["session_id"] == manifest.session_id
    assert summary["alignment_status"] == ALIGNMENT_ESTIMATED
    assert summary["session_seconds"] == 120.0
    # The run's origin is the recorder process's own start stamp, not the polling clock: the
    # session's zero is the moment the media opened, and the handle knows that better than a
    # loop that wakes up five seconds later.
    assert [r["started_at"] for r in manifest.runs] == ["2026-10-04T00:00:00+00:00"]
    assert manifest.runs[0]["ended_at"]                          # closed on the way out
    assert manifest.get(0).session_end == 120.0
    assert manifest.session_time_base == SESSION_TIME_BASE


def test_the_recorder_never_puts_a_signed_query_in_the_session_document(tmp_path):
    """The session document is read by the GUI, a queue and a person: it carries no key.

    What the recorder *runs* with still has the query -- the subprocess argv is not persisted --
    so this checks the disk, not the process, and it uses a URL whose query looks like a real
    CDN signature rather than the plain example one.
    """
    from app.recording.backends import StreamSource

    signed = "https://example.com/live-77.flv?deadline=4102444800&sign=abcdef123456"
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    job = RecordingJob(ROOM, folder, _resolver({ROOM: StreamSource(
        url=signed, referer="https://live.bilibili.com")}), backend,
        poll_interval=0.01, sleeper=lambda s: None, duration_probe=lambda path: 60.0)
    job.run(JobContext(name="recording"))

    raw = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    text = json.dumps(raw)
    assert "abcdef123456" not in text and "4102444800" not in text
    assert raw["source_url"] == "https://example.com/live-77.flv?REDACTED"
    # The recorder itself was still handed the address it needed.
    assert backend.argv[backend.argv.index("-i") + 1] == signed


# --- the session view, and the one mapping every layer shares -------------------

def test_the_view_reports_the_windows_the_manifest_stacked(tmp_path):
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, None),))

    timeline = timeline_of(manifest)

    assert [(w.index, w.start, w.end) for w in timeline.windows] == [(0, 0.0, 60.0),
                                                                     (1, 60.0, 120.0)]
    assert timeline.recorded_seconds == 120.0
    assert timeline.estimated is True
    assert timeline.uncovered() == []
    assert timeline.offset_to_stream_seconds is None
    assert timeline.offset_policy == OFFSET_POLICY


def test_a_position_inside_a_segment_is_measured_from_that_files_own_start(tmp_path):
    """``-reset_timestamps 1`` restarts each file's clock, so a seek needs its file.

    The tuple is the whole point: a bare second would let a caller seek 90 s into a 60 s file.
    """
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, None),))
    timeline = timeline_of(manifest)

    assert timeline.session_time_to_video_position(90.0) == (1, 30.0)
    assert timeline.local_time(1, 90.0) == 30.0
    assert timeline.segment_at(90.0).index == 1
    assert timeline.segment_at(120.0) is None            # past the media that exists
    assert timeline.session_time_to_video_position(None) is None


def test_the_boundary_second_belongs_to_the_segment_that_starts_there(tmp_path):
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, None),))
    timeline = timeline_of(manifest)

    assert timeline.segment_at(60.0).index == 1
    assert [w.index for w in timeline.windows if w.contains(60.0)] == [1]


def test_a_wall_clock_in_the_gap_between_runs_maps_to_nothing(tmp_path):
    manifest = _session(tmp_path, durations=[60.0, 60.0, 60.0, 60.0],
                        runs=((0.0, 2.0), (10.0, None)))
    timeline = timeline_of(manifest)

    # 5 minutes in: the recorder was stopped and nothing was being written.
    assert map_wallclock_to_session(timeline, EPOCH + 300) is None
    assert run_for_epoch(timeline, EPOCH + 300) is None
    # Inside run 2, the answer is measured from that run's own start and session offset.
    assert map_wallclock_to_session(timeline, EPOCH + 10 * 60 + 30) == 150.0
    assert run_for_epoch(timeline, EPOCH + 10 * 60 + 30).run_id == timeline.runs[1].run_id
    # Before the session began there is no session to be in.
    assert map_wallclock_to_session(timeline, EPOCH - 1) is None


def test_a_datetime_maps_the_same_way_a_persons_log_line_does(tmp_path):
    manifest = _session(tmp_path, durations=[60.0], runs=((0.0, None),))
    timeline = timeline_of(manifest)

    assert map_datetime_to_session(timeline, START + timedelta(seconds=20)) == 20.0
    assert map_datetime_to_session(timeline, None) is None


def test_the_other_direction_proves_when_a_segments_evidence_window_closed(tmp_path):
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, 2.0),))
    timeline = timeline_of(manifest)

    assert map_session_to_wallclock(timeline, 120.0) == pytest.approx(EPOCH + 120)
    # Past the end of a closed run there is no wall clock that recorded session second 500.
    assert map_session_to_wallclock(timeline, 500.0) is None
    assert map_session_to_wallclock(timeline, None) is None


def test_a_session_with_no_run_chain_refuses_to_invent_one(tmp_path):
    """A schema 1.0 folder has segments but no wall clock, so timing questions get silence."""
    folder = tmp_path / "old"
    manifest = new_manifest(folder, ROOM, segment_seconds=60.0)
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    path = segments / "segment_000000.mkv"
    path.write_bytes(b"x" * 16)
    manifest.upsert_segment(path, status="complete", duration_seconds=60.0)
    manifest.assign_session_boundaries()
    manifest.save()

    timeline = timeline_of(load_manifest(folder))

    assert timeline.origin is None
    assert timeline.runs == ()
    assert timeline.alignment_status == ALIGNMENT_UNVERIFIED
    assert map_wallclock_to_session(timeline, EPOCH) is None


def test_the_view_carries_the_local_base_and_no_stream_offset(tmp_path):
    manifest = _session(tmp_path, durations=[60.0], runs=((0.0, None),))

    payload = timeline_of(manifest).to_dict()

    assert payload["offset_to_stream_seconds"] is None
    assert payload["session_time_base"] == SESSION_TIME_BASE
    assert payload["segments"][0]["session_time_basis"] == "measured"
    assert SEGMENT_LOCAL_BASE == "file_seconds_from_segment_start"


def test_a_reopened_view_is_the_same_view(tmp_path):
    """Everything a later process needs is on disk, not in memory."""
    manifest = _session(tmp_path, durations=[60.0, 60.0], runs=((0.0, 2.0),))

    reloaded = timeline_of(load_manifest(manifest.path))

    assert reloaded.to_dict() == timeline_of(manifest).to_dict()
    assert isinstance(reloaded, SessionTimeline)
