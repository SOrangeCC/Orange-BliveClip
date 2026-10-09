"""V0.5 live danmaku collection: the store, the tail source, the collector, and its gate.

Three promises are tested here, and each is a way the feature could quietly lie:

* **Nothing is invented.** A segment whose endpoint never answered gets *no* slice, and the
  analysis gate then says "no evidence is coming" rather than "nobody said anything". An empty
  JSONL written by a failed collector would be the first case dressed up as the second.
* **Nothing is lost at a boundary.** A message at the exact second one segment ends belongs to
  the segment that *starts* there -- the same half-open rule on both sides of the seam -- and a
  message from the wall-clock gap between two recorder runs is stored with ``session_time =
  None`` instead of being dropped or clamped.
* **Nothing blocks anything else.** The collector is a third job on its own thread: a refused
  endpoint degrades and retries, then gives up, and the recording and the queue carry on.

The frozen stages are consumed, never modified: a slice is written in M1's own record shape, so
:func:`app.analysis.runner.run_analysis` reads it exactly as it reads a historical download.

No test here opens a socket or launches FFmpeg.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from app.analysis.runner import load_record_times, run_analysis
from app.danmaku.live import (COLLECTOR_STATES, DanmakuSourceError, DanmakusApiLiveSource,
                              EVIDENCE_STATES, LiveDanmakuSource, LivePage, LiveRecord,
                              SessionDanmakuStore, TERMINAL_COLLECTOR_STATES)
from app.danmaku.models import NormalizedDanmaku
from app.danmaku.parser import parse_page
from app.gui.core.jobs import JobContext, JobRunner
from app.recording.backends import segments_dir
from app.recording.collection import (DanmakuCollectionJob, default_source_factory, evidence_gate,
                                      gate_for)
from app.recording.analysis import (EVIDENCE_SETTLED, EVIDENCE_WAIT, EVIDENCE_WORK, AnalysisJob,
                                    NO_EVIDENCE_NOTE, partition, segment_key)
from app.recording.manifest import (MANIFEST_NAME, new_manifest, load_manifest,
                                    new_session_id)
from app.recording.queue import AnalysisQueue
from app.recording.session import SegmentWindow, timeline_of
from app.storage import progress
from app.storage.normalized_store import jsonl_path, meta_path

ROOM = "90000001"
LIVE = "live-77"
URL = "https://example.com/stream.flv"
SEGMENT_SECONDS = 60.0

#: A fixed UTC wall clock so every timing assertion below is arithmetic, not the machine.
START = datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc)
BASE = START.timestamp()


def _stamp(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def _record(seq: int, at: float, *, text: str = "来了", payload_kind: int = 1):
    """One normalized danmaku, sent ``at`` session seconds into the recording."""
    moment = int((BASE + at) * 1000)
    return NormalizedDanmaku(live_id=LIVE, offset=seq, seq=seq, timestamp=moment,
                             timestamp_iso=_stamp(at), relative_time=None, actor_id=1,
                             actor=None, upload_account_id=1, type=1,
                             payload_kind=payload_kind, text=text, raw={"ts": moment})


class FakeLiveSource(LiveDanmakuSource):
    """A tail endpoint that answers from a script: one page per ``fetch_after`` call.

    ``failures`` is how many calls it refuses before it starts answering -- which is the shape
    of a real flaky mirror, and the reason the collector has a ``degraded`` state at all.
    """

    name = "fake-live"

    def __init__(self, script: Optional[List[List[NormalizedDanmaku]]] = None, *,
                 failures: int = 0, error: str = "the mirror timed out") -> None:
        self.script = list(script or [])
        self.failures = int(failures)
        self.error = error
        self.calls: List[int] = []
        self.closed = 0

    def fetch_after(self, cursor: int) -> LivePage:
        self.calls.append(cursor)
        if self.failures > 0:
            self.failures -= 1
            raise DanmakuSourceError(self.error)
        records = self.script.pop(0) if self.script else []
        highest = max([r.seq for r in records], default=cursor - 1)
        return LivePage(records=records, cursor=max(cursor, highest + 1))

    def close(self) -> None:
        self.closed += 1


class FlakyClient:
    """The :class:`DanmakuClient` seam M1 already uses, driven from a script of raw pages."""

    def __init__(self, answers: Optional[List[Dict[str, Any]]] = None,
                 error: Optional[str] = None) -> None:
        self.answers = list(answers or [])
        self.error = error
        self.requests: List[tuple] = []

    def get_page(self, live_id: str, offset: int, limit: int):
        self.requests.append((live_id, offset, limit))
        if self.error:
            raise RuntimeError(self.error)
        answer = self.answers.pop(0) if self.answers else _empty_page(offset)
        return parse_page(answer)


def _empty_page(offset: int) -> Dict[str, Any]:
    return {"code": 200, "message": "ok",
            "data": {"total": 0, "offset": offset, "limit": 200, "hasMore": False,
                     "frame": {"actors": [], "roomEmojis": [], "records": []}}}


def _session(tmp_path: Path, *, durations: Optional[List[Optional[float]]] = (60.0, 60.0),
             run: tuple = (0.0, None), live_id: str = LIVE) -> Path:
    """A recording folder with closed segments and one (or two) recorder runs stamped on it.

    ``run`` is ``(start, end)`` in wall-clock seconds after :data:`BASE`; a ``None`` end is a
    recorder still writing, which is the only state in which the timeline answers for a moment
    past its last closed file.
    """
    folder = tmp_path / "session"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = new_manifest(folder, ROOM, live_id=live_id, segment_seconds=SEGMENT_SECONDS,
                            source_url=URL)
    segments = segments_dir(folder)
    segments.mkdir(parents=True, exist_ok=True)
    for index, duration in enumerate(durations or []):
        path = segments / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * 64)
        manifest.upsert_segment(path, status="complete", duration_seconds=duration,
                                ended_at=_stamp((index + 1) * SEGMENT_SECONDS))
    manifest.save()
    runs = run if isinstance(run, list) else [run]
    for position, (begin, end) in enumerate(runs):
        manifest.open_run(started_at=_stamp(begin), start_index=int(position * 2))
        if end is not None:
            manifest.close_run(ended_at=_stamp(end), reason="stopped")
    manifest.assign_session_boundaries()
    manifest.save()
    return folder


def _job(folder: Path, root: Path, source: Any = None, **kwargs: Any) -> DanmakuCollectionJob:
    """A collector on a hand-driven clock, so 'has the grace elapsed' is a test's choice."""
    kwargs.setdefault("clock", lambda: BASE)
    kwargs.setdefault("sleeper", lambda s: None)
    kwargs.setdefault("poll_seconds", 0.01)
    kwargs.setdefault("slice_grace", 5.0)
    kwargs.setdefault("max_failures", 3)
    return DanmakuCollectionJob(folder, root=root, source=source, **kwargs)


def _ctx():
    return JobContext(name="danmaku-test")


def _rows(folder: Path) -> List[Dict[str, Any]]:
    store = SessionDanmakuStore(folder)
    rows, malformed = store.read_rows()
    assert malformed == 0
    return rows


# --- the record shape, and what M2 is allowed to read --------------------------

def test_a_stored_record_keeps_what_m2_reads_and_adds_its_own_timing():
    record = LiveRecord(record=_record(0, 10.0), session_id="r1", session_time=10.0,
                        received_at=_stamp(10.5), run_id="r1-1")

    payload = record.to_dict()

    assert payload["timestamp"] == int((BASE + 10.0) * 1000)      # M2's only time input
    assert payload["payload_kind"] == 1                            # M2's counting policy
    assert payload["session_time"] == 10.0
    assert payload["session_time_base"] == "session_seconds_since_media_start"
    assert payload["received_at"] == _stamp(10.5)
    # M1's relative_time belongs to the live's own start convention; reusing it for a second
    # meaning is what this project keeps paying to remove.
    assert payload["relative_time"] is None


def test_a_message_outside_every_run_is_stored_without_a_second():
    record = LiveRecord(record=_record(3, 10.0), session_id="r1", session_time=None,
                        received_at=_stamp(99.0), run_id="")

    assert record.to_dict()["session_time"] is None


# --- the tail source ------------------------------------------------------------

def test_the_api_source_refuses_a_session_with_no_live_id():
    with pytest.raises(DanmakuSourceError, match="guessing one"):
        DanmakusApiLiveSource(live_id="", client=FlakyClient())


def test_the_api_source_asks_from_where_it_actually_got_to():
    """At the tail the answer is shorter than the page, so the cursor follows the records.

    A cursor of ``offset + limit`` would step over everything that arrives in between, which is
    the only thing a live collector is there to catch.
    """
    answer = {"code": 200, "message": "ok",
              "data": {"total": 42, "offset": 10, "limit": 200, "hasMore": False,
                       "frame": {"actors": [], "roomEmojis": [], "records": [
                           {"ts": int(BASE * 1000), "type": 1, "actorId": 1,
                            "uploadAccountId": 1, "payloadKind": 1,
                            "payload": {"rawText": "hi"}}]}}}
    source = DanmakusApiLiveSource(live_id=LIVE, client=FlakyClient([answer]))

    page = source.fetch_after(10)

    assert page.count == 1
    assert page.cursor == 11
    assert page.records[0].text == "hi"


def test_a_transport_refusal_becomes_a_source_error_not_a_crash():
    source = DanmakusApiLiveSource(live_id=LIVE, client=FlakyClient(error="connection reset"))

    with pytest.raises(DanmakuSourceError, match="connection reset"):
        source.fetch_after(0)


def test_the_default_factory_addresses_a_session_by_its_room_id(tmp_path):
    """The live id is no longer the key, so a session without one still gets a source.

    This is the correction the whole WS source exists for: the old source asked a mirror for a
    ``liveId`` that came from ``up_session`` and never existed on that mirror, so every live
    session collected nothing. Bilibili's chat server takes the room id, which is on the
    manifest from the first write.
    """
    manifest = new_manifest(tmp_path / "s", ROOM)          # no live_id: the resolver never said

    source = default_source_factory(manifest)(manifest)

    assert source.name == "bilibili-ws"
    assert source.room_id == ROOM


def test_the_default_factory_refuses_a_session_with_no_room_id():
    """No room id means no addressable chat, and the factory says so instead of inventing one."""
    from types import SimpleNamespace

    factory = default_source_factory(SimpleNamespace(room_id=""))
    with pytest.raises(DanmakuSourceError, match="no recorded room id"):
        factory(SimpleNamespace(room_id=""))


# --- the store ------------------------------------------------------------------

def test_the_store_keeps_a_line_a_crash_left_behind_and_says_so(tmp_path):
    folder = tmp_path / "s"
    store = SessionDanmakuStore(folder, session_id="r1")
    store.append([LiveRecord(record=_record(0, 1.0), session_id="r1", session_time=1.0,
                             received_at=_stamp(1.0))])
    store.close()
    with store.jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write('{"seq": 1, "timest')                 # truncated mid-line

    rows, malformed = store.read_rows()

    assert len(rows) == 1
    assert malformed == 1


def test_a_boundary_message_belongs_to_exactly_one_window(tmp_path):
    """The store and the segment view must use the same half-open rule, or a row is lost twice."""
    folder = _session(tmp_path)
    store = SessionDanmakuStore(folder, session_id="r1")
    store.append([LiveRecord(record=_record(0, 60.0), session_id="r1", session_time=60.0,
                             received_at=_stamp(60.0))])
    store.close()
    manifest = load_manifest(folder)
    windows = {w.index: w for w in timeline_of(manifest).windows}

    assert windows[0].contains(60.0) is False
    assert windows[1].contains(60.0) is True
    assert [r["seq"] for r in store.rows_in(*_bounds(windows[1]))] == [0]
    assert [r["seq"] for r in store.rows_in(*_bounds(windows[0]))] == []


def _bounds(window: SegmentWindow):
    return window.start, window.end


def test_evidence_waits_while_the_collector_can_still_act(tmp_path):
    folder = _session(tmp_path)
    store = SessionDanmakuStore(folder, session_id="r1")

    assert store.evidence_for(0) == "waiting"
    store.write_state(state="collecting")
    assert store.evidence_for(0) == "waiting"
    store.record_slice(0, status="sliced", rows=2)
    assert store.evidence_for(0) == "sliced"
    store.write_state(state="unavailable")
    assert store.evidence_for(1) == "no_evidence"
    assert store.collector_state == "unavailable" and store.terminal
    assert set(EVIDENCE_STATES) == {"sliced", "waiting", "no_evidence"}


def test_the_state_file_is_merged_not_replaced(tmp_path):
    """A resumed collector must not erase the run that ended's record of the session."""
    folder = tmp_path / "s"
    store = SessionDanmakuStore(folder, session_id="r1")
    store.write_state(state="collecting", cursor=40, records=12)
    store.write_state(state="finished", records=15)

    state = store.state()

    assert state["cursor"] == 40                 # kept: this writer never touched it
    assert state["records"] == 15
    assert state["state"] == "finished"
    assert state["session_id"] == "r1"
    assert state["schema_version"] == "1.0"


def test_the_collector_state_vocabulary_is_closed():
    assert set(COLLECTOR_STATES) >= set(TERMINAL_COLLECTOR_STATES)
    assert "unavailable" in TERMINAL_COLLECTOR_STATES      # gave up: a collector ending
    assert "collecting" not in TERMINAL_COLLECTOR_STATES


# --- one round of collection ----------------------------------------------------

def test_a_round_stores_what_arrived_and_remembers_where_to_ask_next(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    source = FakeLiveSource([[_record(0, 10.0), _record(1, 70.0)]])
    job = _job(folder, root, source)

    job._round(_ctx())

    rows = _rows(folder)
    assert [r["seq"] for r in rows] == [0, 1]
    assert [r["session_time"] for r in rows] == [10.0, 70.0]
    assert rows[0]["session_id"] == load_manifest(folder).session_id
    assert rows[0]["run_id"]                          # mapped through a real run
    assert job.status()["cursor"] == 2
    assert SessionDanmakuStore(folder).state()["state"] == "collecting"


def test_a_fetch_that_beats_the_recorder_s_first_run_waits_rather_than_storing_unmapped(tmp_path):
    """The manifest is on disk before its first run is, and only a run can date a message.

    A row stored in that window stayed unmapped for the rest of the session -- and a row without
    a session second belongs to no segment window, so a whole fetch was written and then lost from
    every slice. Waiting costs the few milliseconds a live socket would have missed anyway.
    """
    folder = _session(tmp_path, durations=[], run=[])
    root = tmp_path / "data"
    source = FakeLiveSource([[_record(0, 10.0)]])
    job = _job(folder, root, source)

    job._round(_ctx())

    assert source.calls == [], "nothing to map onto yet, so nothing to ask for"
    assert _rows(folder) == []
    assert job.status()["state"] == "starting"
    assert "first run" in SessionDanmakuStore(folder).state()["message"]

    manifest = load_manifest(folder)
    manifest.open_run(started_at=_stamp(0.0), start_index=0)
    manifest.assign_session_boundaries()
    manifest.save()

    job._round(_ctx())

    assert [r["session_time"] for r in _rows(folder)] == [10.0]
    assert job.status()["unmapped"] == 0


def test_a_message_from_the_gap_between_runs_is_kept_not_dropped(tmp_path):
    folder = _session(tmp_path, durations=[60.0, 60.0, 60.0, 60.0],
                      run=[(0.0, 120.0), (600.0, None)])
    root = tmp_path / "data"
    # 300 s is inside the interruption: two recorder runs, one wall clock, no media in between.
    source = FakeLiveSource([[_record(0, 30.0), _record(1, 300.0), _record(2, 660.0)]])
    job = _job(folder, root, source, clock=lambda: BASE + 700)

    job._round(_ctx())

    rows = _rows(folder)
    assert [r["session_time"] for r in rows] == [30.0, None, 180.0]
    assert job.status()["unmapped"] == 1
    assert job.status()["stored"] == 3


def test_a_second_round_does_not_store_the_same_message_twice(tmp_path):
    folder = _session(tmp_path)
    source = FakeLiveSource([[_record(0, 10.0)], [_record(0, 10.0), _record(1, 20.0)]])
    job = _job(folder, tmp_path / "data", source)

    job._round(_ctx())
    job._round(_ctx())

    # The second ask starts where the first answer actually reached, and the mirror's repeat of
    # seq 0 is dropped by the collector's own seen-set: a cursor is not a dedupe.
    assert source.calls == [0, 1]
    assert [r["seq"] for r in _rows(folder)] == [0, 1]
    assert job.status()["stored"] == 2


def test_a_resumed_collector_starts_where_the_disk_says(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    first = _job(folder, root, FakeLiveSource([[_record(0, 10.0), _record(1, 20.0)]]))
    first._round(_ctx())
    first.store.close()

    source = FakeLiveSource([[_record(2, 30.0)]])
    second = _job(folder, root, source)
    second._restore_cursor()
    assert second.status()["cursor"] == 2               # recovered, not guessed from zero

    second._round(_ctx())

    assert source.calls == [2]                          # and it asked from there
    assert second.status()["cursor"] == 3
    assert [r["seq"] for r in _rows(folder)] == [0, 1, 2]


def test_a_folder_without_a_manifest_is_waited_on_not_guessed(tmp_path):
    folder = tmp_path / "nothing"
    folder.mkdir()
    source = FakeLiveSource([[_record(0, 10.0)]])
    job = _job(folder, tmp_path / "data", source)

    job._round(_ctx())

    assert source.calls == []                     # nothing was polled
    assert job.status()["state"] == "starting"
    assert job.status()["message"] == "waiting for the session manifest"
    assert _rows(folder) == []


# --- slicing, and what makes a slice trustworthy --------------------------------

def test_a_closed_segment_is_sliced_once_its_evidence_has_settled(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    source = FakeLiveSource([[_record(0, 10.0), _record(1, 59.5), _record(2, 61.0)]])
    job = _job(folder, root, source, clock=lambda: BASE + 130)

    job._round(_ctx())

    manifest = load_manifest(folder)
    written = {index: [json.loads(line)["seq"] for line in
                       jsonl_path(root, segment_key(manifest, index)
                                  ).read_text(encoding="utf-8").splitlines()]
               for index in (0, 1)}
    assert written == {0: [0, 1], 1: [2]}               # 61.0 is the next file's row
    assert job.status()["sliced_indices"] == [0, 1]     # both 60 s windows ended 70 s ago
    record = SessionDanmakuStore(folder).slice_record(0)
    assert record["rows"] == 2 and record["key"] == segment_key(manifest, 0)
    assert record["session_start"] == 0.0 and record["session_end"] == 60.0


def test_a_segment_still_being_written_is_never_sliced(tmp_path):
    """The grace is the difference between a slice and a segment with its ending missing."""
    folder = _session(tmp_path)
    root = tmp_path / "data"
    source = FakeLiveSource([[_record(0, 10.0), _record(1, 61.0)]])
    job = _job(folder, root, source, clock=lambda: BASE + 70)   # 60 s ended 10 s ago, grace 5

    job._round(_ctx())

    assert job.status()["sliced_indices"] == [0]
    assert SessionDanmakuStore(folder).evidence_for(1) == "waiting"


def test_the_slice_is_exactly_what_the_frozen_m2_stage_reads(tmp_path):
    """M2 gets the same answer from a live slice as from a historical download.

    This is the whole integration claim in one test: the record shape is M1's, so nothing in
    the analyze-danmaku stage had to change -- and nothing in it will be changed later.
    """
    folder = _session(tmp_path)
    root = tmp_path / "data"
    burst = [_record(seq, 5.0 + seq * 0.5) for seq in range(12)]
    job = _job(folder, root, FakeLiveSource([burst]), clock=lambda: BASE + 130)

    job._round(_ctx())

    key = segment_key(load_manifest(folder), 0)
    timestamps, total, counted = load_record_times(jsonl_path(root, key))
    assert (total, counted) == (12, 12)
    result = run_analysis(root, key, window_size=5.0, write_timelines=False)
    assert result.record_count == 12
    assert result.text_danmaku_count == 12
    assert result.stream_duration == pytest.approx(5.5, abs=0.01)   # segment-local, from min ts
    assert json.loads(meta_path(root, key).read_text(encoding="utf-8"))["source"] == \
        "live-session-slice"


def test_a_slice_marks_itself_finished_so_a_later_run_stays_off_the_network(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    job = _job(folder, root, FakeLiveSource([[_record(0, 10.0)]]), clock=lambda: BASE + 130)

    job._round(_ctx())

    key = segment_key(load_manifest(folder), 0)
    state = progress.load_progress(root, key)
    assert state["done"] is True
    assert state["total"] == 1


def test_an_endpoint_that_never_answered_writes_no_empty_slice(tmp_path):
    """"Nothing was said" and "nobody looked" are different claims, and only one is true."""
    folder = _session(tmp_path)
    root = tmp_path / "data"
    source = FakeLiveSource(failures=3, error="429 from the mirror")
    job = _job(folder, root, source, clock=lambda: BASE + 130)

    for _ in range(3):
        job._round(_ctx())

    status = job.status()
    assert status["state"] == "unavailable"
    assert "429 from the mirror" in status["error"]
    assert status["sliced_indices"] == []
    assert list((root / "processed").glob("*/danmaku.jsonl")) == []
    assert SessionDanmakuStore(folder).evidence_for(0) == "no_evidence"


def test_one_refusal_degrades_instead_of_giving_up(tmp_path):
    folder = _session(tmp_path)
    source = FakeLiveSource([[_record(0, 10.0)]], failures=1)
    job = _job(folder, tmp_path / "data", source, max_failures=3)

    job._round(_ctx())
    job._round(_ctx())

    status = job.status()
    assert status["state"] == "collecting"
    assert status["errors"] == 0                       # the second round answered
    assert [r["seq"] for r in _rows(folder)] == [0]


def test_a_source_that_raises_something_unexpected_still_only_degrades(tmp_path):
    class Exploding(LiveDanmakuSource):
        name = "exploding"

        def fetch_after(self, cursor: int) -> LivePage:
            raise ValueError("a bug, not a network")

    folder = _session(tmp_path)
    job = _job(folder, tmp_path / "data", Exploding(), max_failures=1)

    job._round(_ctx())                                  # must not raise into the caller

    assert job.status()["state"] == "unavailable"
    assert "ValueError" in job.status()["error"]


def test_no_source_at_all_ends_the_session_rather_than_polling_forever(tmp_path):
    """A source that cannot be built is a refusal, and refusals are finite.

    The production factory used to refuse here because the session had no ``live_id``; it now
    refuses only when there is no room id at all, so the factory below stands in for "nothing
    on this machine can address this room's chat" rather than for a key the manifest has.
    """
    folder = _session(tmp_path)
    root = tmp_path / "data"

    def refusing(_manifest: Any) -> LiveDanmakuSource:
        raise DanmakuSourceError("no source for this session")

    job = _job(folder, root, None, source_factory=refusing, max_failures=3)

    for _ in range(3):
        job._round(_ctx())

    assert job.status()["state"] == "unavailable"
    assert job._recorder_finished is True


# --- the end of a session -------------------------------------------------------

def test_the_final_pass_picks_up_a_late_message_and_rewrites_the_slices(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    # The mirror lagged: segment 0's last message arrives after its slice was written.
    source = FakeLiveSource([[_record(0, 10.0)], [_record(1, 59.0)]])
    job = _job(folder, root, source, clock=lambda: BASE + 130)
    job._round(_ctx())
    assert [json.loads(l)["seq"] for l in
            jsonl_path(root, segment_key(load_manifest(folder), 0)
                       ).read_text(encoding="utf-8").splitlines()] == [0]

    job.recording_finished()
    summary = job._loop(_ctx())

    assert summary["state"] == "finished"
    rows = [json.loads(line) for line in
            jsonl_path(root, segment_key(load_manifest(folder), 0)
                       ).read_text(encoding="utf-8").splitlines()]
    assert [r["seq"] for r in rows] == [0, 1]
    slices = SessionDanmakuStore(folder).read_slices()["slices"]
    assert slices["0"]["resliced"] is True
    assert job.status()["sliced_indices"] == [0, 1]


def test_the_final_pass_of_a_session_that_refused_stays_refused(tmp_path):
    folder = _session(tmp_path)
    source = FakeLiveSource(failures=3)
    job = _job(folder, tmp_path / "data", source)

    for _ in range(3):
        job._round(_ctx())
    job._final_pass(_ctx())

    assert job.status()["state"] == "unavailable"
    assert job.status()["sliced_indices"] == []


def test_the_collector_runs_on_a_runner_and_releases_its_file(tmp_path):
    folder = _session(tmp_path)
    source = FakeLiveSource([[_record(0, 10.0)]])
    job = _job(folder, tmp_path / "data", source, runner=JobRunner(), poll_seconds=0.01,
               sleeper=time.sleep, clock=lambda: BASE + 130)
    job.start()
    handle = job._handle
    try:
        assert handle.wait(timeout=5.0) is False                # still polling
        job.recording_finished()
        assert handle.wait(timeout=5.0) is True
    finally:
        status = job.status()
    assert status["state"] == "finished"
    assert [r["seq"] for r in _rows(folder)] == [0]
    assert source.closed == 1                    # the transport goes with the job
    assert SessionDanmakuStore(folder).state()["state"] == "finished"


def test_a_cancelled_collector_says_cancelled_and_stores_what_it_had(tmp_path):
    folder = _session(tmp_path)
    source = FakeLiveSource([[_record(0, 10.0)]])
    job = _job(folder, tmp_path / "data", source, runner=JobRunner(), poll_seconds=0.01,
               sleeper=time.sleep, clock=lambda: BASE + 130)
    job.start()
    handle = job._handle
    assert handle.wait(timeout=5.0) is False
    status = job.stop(timeout=5.0)

    assert handle.running is False
    assert status["state"] == "cancelled"
    assert SessionDanmakuStore(folder).state()["state"] == "cancelled"
    assert [r["seq"] for r in _rows(folder)] == [0]


# --- the gate, and the queue that asks it ---------------------------------------

def test_the_gate_answers_in_the_vocabulary_the_analyzer_understands(tmp_path):
    folder = _session(tmp_path)
    store = SessionDanmakuStore(folder)
    gate = evidence_gate(store)
    manifest = load_manifest(folder)

    assert gate(manifest, manifest.get(0)) == EVIDENCE_WAIT
    store.record_slice(0, status="sliced", rows=1)
    assert gate(manifest, manifest.get(0)) == EVIDENCE_WORK
    store.write_state(state="finished")
    assert gate(manifest, manifest.get(1)) == EVIDENCE_SETTLED


def test_a_folder_no_collector_ever_wrote_has_no_gate(tmp_path):
    """A pre-V0.5 session keeps its old behaviour instead of waiting for evidence forever."""
    folder = _session(tmp_path)

    assert gate_for(folder) is None
    assert (folder / "danmaku").exists() is False
    manifest = load_manifest(folder)
    assert [s.index for s in partition(manifest, None)["work"]] == [0, 1]


def test_the_queue_holds_a_segment_until_its_evidence_lands(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    store = SessionDanmakuStore(folder)
    store.write_state(state="collecting")            # alive, but nothing sliced yet
    ran: List[str] = []

    def analyzer(key, video):
        ran.append(key)
        return {"ok": True, "detail": "fake verdict"}

    queue = AnalysisQueue(folder, root=root, analyzer=analyzer, gate=gate_for(folder),
                          poll_seconds=0.01, sleeper=lambda s: None)
    result = queue.pass_once(_ctx())

    assert ran == []
    assert result["waiting"] == [0, 1]
    assert result["drained"] is False
    assert queue.status().waiting == [0, 1]

    # The collector lands one slice; the next pass sees exactly one new verdict. Segment 1 is not
    # settled yet at this clock, so the queue still has a row to wait on.
    job = _job(folder, root, FakeLiveSource([[_record(0, 10.0)]]), store=store,
               clock=lambda: BASE + 70)
    job._round(_ctx())
    again = queue.pass_once(_ctx())

    assert ran == [segment_key(load_manifest(folder), 0)]
    assert again["analyzed"] == 1
    assert again["waiting"] == [1]


def test_the_queue_drains_and_says_which_segments_never_had_evidence(tmp_path):
    folder = _session(tmp_path)
    root = tmp_path / "data"
    store = SessionDanmakuStore(folder)
    store.write_state(state="collecting")
    queue = AnalysisQueue(folder, root=root, analyzer=lambda key, video: {"ok": True},
                          gate=gate_for(folder), poll_seconds=0.01, sleeper=lambda s: None,
                          expect_recording=True)
    assert queue.pass_once(_ctx())["drained"] is False

    store.write_state(state="unavailable")           # the collector gave up
    manifest = load_manifest(folder)
    manifest.status = "stopped"
    manifest.save()

    result = queue.pass_once(_ctx())

    assert result["drained"] is True
    assert result["closed_out"] == [0, 1]
    after = load_manifest(folder)
    assert [s.analysis_status for s in after.segments] == ["unanalyzed", "unanalyzed"]
    assert NO_EVIDENCE_NOTE in after.get(0).analysis_notes


def test_a_gateless_queue_still_analyzes_everything_it_is_given(tmp_path):
    """The V0.3/V0.4 behaviour is unchanged for a caller that never asked for collection."""
    folder = _session(tmp_path)
    ran: List[str] = []
    queue = AnalysisQueue(folder, root=tmp_path / "data",
                          analyzer=lambda key, video: ran.append(key) or {"ok": True},
                          poll_seconds=0.01, sleeper=lambda s: None)

    result = queue.pass_once(_ctx())

    assert sorted(ran) == sorted([segment_key(load_manifest(folder), i) for i in (0, 1)])
    assert result["waiting"] == [] and result["closed_out"] == []
    assert result["drained"] is False                # the session is still recording

    manifest = load_manifest(folder)
    manifest.status = "stopped"
    manifest.save()

    assert queue.pass_once(_ctx())["drained"] is True


def test_an_interrupted_row_is_never_left_analyzing_by_the_gate(tmp_path):
    """A row a dead run left ``analyzing`` goes back on the table, evidence or not.

    Both answers have to be reachable: with sliced evidence the row is re-run to a real verdict,
    and without any it is closed out with the note. What neither may do is stay ``analyzing``,
    because that reads as work in flight forever.
    """
    folder = _session(tmp_path)
    manifest = load_manifest(folder)
    for index in (0, 1):
        manifest.mark_analysis(index, "analyzing", analysis_notes="left by a dead run")
    manifest.save()
    store = SessionDanmakuStore(folder)
    store.record_slice(0, status="sliced", rows=3)      # evidence for one row only
    store.write_state(state="unavailable")              # no more slices will ever be written

    result = AnalysisJob(manifest.path, root=tmp_path / "data",
                         analyzer=lambda key, video: {"ok": True, "detail": "done"},
                         gate=gate_for(folder)).run(_ctx())

    assert result["processed"] == 1 and result["requeued"] == 2
    assert result["settled"] == [1]
    after = load_manifest(folder)
    assert [s.analysis_status for s in after.segments] == ["analyzed", "unanalyzed"]
    assert NO_EVIDENCE_NOTE in after.get(1).analysis_notes
    assert after.get(0).analysis_notes.endswith("done")


def test_a_gate_that_answers_nonsense_is_an_error_not_a_default(tmp_path):
    folder = _session(tmp_path)
    manifest = load_manifest(folder)

    with pytest.raises(ValueError, match="not one of"):
        partition(manifest, lambda m, s: "maybe")


# --- the collector's own status, which the GUI reads ----------------------------

def test_the_status_reports_both_what_this_run_did_and_what_the_disk_holds(tmp_path):
    folder = _session(tmp_path)
    SessionDanmakuStore(folder).record_slice(1, status="sliced", rows=0)   # an earlier run's work
    job = _job(folder, tmp_path / "data", FakeLiveSource([[_record(0, 10.0)]]),
               clock=lambda: BASE + 70)
    job._round(_ctx())

    status = job.status()

    assert status["stored"] == 1 and status["records"] == 1     # this run, and the session
    assert status["sliced"] == 1 and status["sliced_indices"] == [0, 1]
    assert status["state"] == "collecting"
    assert status["collector_state"] == "collecting"            # what a restart would read
    assert status["terminal"] is False
    assert set(status) >= {"state", "cursor", "errors", "unmapped", "malformed_lines"}
    assert status["malformed_lines"] == 0


def test_the_collector_is_named_after_its_session_folder(tmp_path):
    folder = _session(tmp_path)

    assert _job(folder, tmp_path / "data").name == f"danmaku-collection-{folder.name}"
