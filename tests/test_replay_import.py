"""Importing an externally obtained replay as a recording session.

Four promises are tested here, because each is a way an import could quietly produce a session
that lies about itself:

* **The clock is the person's, and only theirs.** The replay's first frame is placed at a
  wall-clock moment a human named, and every danmaku is mapped through that run -- never onto
  broadcast time, and never with an invented offset. A message outside the replay's window is
  stored unmapped rather than clamped to its edges.
* **A length nobody measured stops the import.** The session timeline is stacked from ffprobe
  answers; an assumed split would place a three-hour file at twenty minutes and mis-map every
  message in it, so the import refuses instead of estimating.
* **The rows are the pipeline's, so the rest of the application needs no special case.** The same
  slice writer the live collector uses produces ``processed/<key>/danmaku.jsonl``, the evidence
  gate answers ``work`` for every closed segment, and the analysis queue drains the folder like
  any stopped session.
* **An archive's speakers stay out of the folder.** Danmakus pages index nicknames and uids
  through a per-page actor table; the live path never reads them, and neither does this one.

No test here opens a socket, and none launches FFmpeg -- the probe is injected.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from app.danmaku.live import SessionDanmakuStore, without_identity
from app.danmaku.models import DanmakuPage
from app.danmaku.normalize import normalize_page
from app.danmaku.parser import parse_page
from app.gui.core.asr_runtime import asr_targets
from app.gui.core.jobs import JobCancelled, JobContext, JobEvent, JobRunner
from app.recording.analysis import EVIDENCE_WORK, partition
from app.recording.collection import gate_for
from app.recording.import_session import (ALIGNMENT_METHOD, IMPORT_NOTE, SLICE_SOURCE,
                                          ImportReplayJob, ImportRequest, ReplayImportError,
                                          ReplayImporter, analysis_queue_for, build_session,
                                          collect_archive, import_replay, parse_alignment,
                                          utc_stamp)
from app.recording.manifest import MANIFEST_NAME, load_manifest
from app.recording.queue import AnalysisQueue
from app.recording.session import OFFSET_POLICY, timeline_of
from app.storage import progress
from app.storage.normalized_store import jsonl_path, meta_path

LIVE = "archive-live-77"
ROOM = "90000001"

#: Archive pages carry their speakers in a per-page table. These are the values a session
#: folder must never end up holding, chosen so they cannot collide with a timestamp or a seq.
NICKNAME = "阿黄"
ACTOR_UID = 987654321
UPLOAD_ACCOUNT = 555121212

#: The moment a person says the replay's first frame happened, and the epoch it must map to.
ORIGIN = dt.datetime(2026, 10, 5, 20, 0, 0, tzinfo=dt.timezone.utc)
BASE = ORIGIN.timestamp()


def _video(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"x" * 64)
    return path


def _durations(**by_name: Optional[float]):
    """A stand-in for ffprobe: the lengths a test declares, keyed by file name."""
    def probe(video: Path) -> Optional[float]:
        return by_name.get(Path(video).name)
    return probe


def _record(seconds: float, text: str) -> Dict[str, Any]:
    """One archived message, sent ``seconds`` after the live began, as the API returns it."""
    return {"ts": int((BASE + seconds) * 1000), "type": 1, "actorId": 0,
            "uploadAccountId": UPLOAD_ACCOUNT, "payloadKind": 1,
            "payload": {"rawText": text}}


def _envelope(offset: int, records: List[Dict[str, Any]], *, total: int,
              has_more: bool) -> Dict[str, Any]:
    return {"code": 200, "message": "成功",
            "data": {"total": total, "offset": offset, "limit": 2000, "hasMore": has_more,
                     "frame": {"actors": [{"uid": ACTOR_UID, "name": NICKNAME}],
                               "roomEmojis": [], "records": records}}}


class ArchiveClient:
    """The ``get_page`` seam M1 already uses, scripted with the pages an archive holds."""

    def __init__(self, answers: List[Dict[str, Any]], *, error: Optional[str] = None) -> None:
        self.answers = list(answers)
        self.error = error
        self.requests: List[tuple] = []

    def get_page(self, live_id: str, offset: int, limit: int):
        self.requests.append((live_id, offset, limit))
        if self.error:
            raise RuntimeError(self.error)
        answer = self.answers.pop(0) if self.answers else _envelope(offset, [],
                                                                    total=offset, has_more=False)
        return parse_page(answer)


def _request(tmp_path: Path, *, names: List[str] = ("a.mp4",),
             aligned_at: Optional[dt.datetime] = ORIGIN) -> ImportRequest:
    return ImportRequest(folder=tmp_path / "session",
                         videos=[_video(tmp_path, n) for n in names],
                         live_id=LIVE, room_id=ROOM, aligned_at=aligned_at)


def _collected(tmp_path: Path, *, durations: Optional[Dict[str, float]] = None,
               pages: Optional[List[Dict[str, Any]]] = None,
               names: List[str] = ("a.mp4",)) -> Dict[str, Any]:
    """One full offline import into ``tmp_path``, returning the summary the caller asserts on."""
    client = ArchiveClient(pages if pages is not None else [])
    return import_replay(_request(tmp_path, names=names), root=tmp_path / "data",
                         client=client, page_size=2000,
                         probe=_durations(**(durations or {"a.mp4": 120.0})))


# --- the session folder ---------------------------------------------------------------

def test_an_import_writes_the_session_a_recorder_would_have_written(tmp_path):
    manifest = build_session(_request(tmp_path, names=("a.mp4", "b.mp4")),
                             probe=_durations(**{"a.mp4": 60.0, "b.mp4": 90.5}))

    assert manifest.path.name == MANIFEST_NAME
    assert manifest.status == "stopped"
    assert manifest.live_id == LIVE and manifest.room_id == ROOM
    assert [s.status for s in manifest.segments] == ["complete", "complete"]
    # Two files in play order stack into one timeline, and the lengths are measured, not asked
    # for: the basis is what tells a later reader the boundary came from the media.
    assert [(s.session_start, s.session_end, s.session_time_basis)
            for s in manifest.segments] == [(0.0, 60.0, "measured"), (60.0, 150.5, "measured")]
    assert manifest.source_label == IMPORT_NOTE


def test_the_run_opens_and_closes_on_the_replay_itself(tmp_path):
    manifest = build_session(_request(tmp_path), probe=_durations(**{"a.mp4": 60.0}))

    assert len(manifest.runs) == 1
    run = manifest.runs[0]
    assert run["session_start"] == 0.0 and run["start_index"] == 0
    assert utc_stamp(ORIGIN) == run["started_at"]
    # The run ends where the media does. Past that second the replay has nothing left, so a
    # message from after it cannot be placed on this session's timeline.
    assert run["ended_at"] == utc_stamp(ORIGIN + dt.timedelta(seconds=60.0))


def test_a_file_nobody_can_measure_stops_the_import(tmp_path):
    request = _request(tmp_path, names=("a.mp4", "b.mp4"))

    with pytest.raises(ReplayImportError, match="b.mp4"):
        build_session(request, probe=_durations(**{"a.mp4": 60.0, "b.mp4": None}))

    # And the folder says so: a half-built manifest must not read as a session waiting for more.
    manifest = load_manifest(request.folder / MANIFEST_NAME)
    assert manifest.status == "failed"
    assert [s.status for s in manifest.segments] == ["complete"]


def test_an_import_never_overwrites_a_session_that_already_exists(tmp_path):
    request = _request(tmp_path)
    build_session(request, probe=_durations(**{"a.mp4": 60.0}))

    with pytest.raises(ReplayImportError, match="already holds"):
        build_session(request, probe=_durations(**{"a.mp4": 60.0}))


def test_a_request_without_its_two_facts_is_refused_before_anything_is_written(tmp_path):
    video = _video(tmp_path, "a.mp4")

    with pytest.raises(ReplayImportError, match="live id"):
        ImportRequest(folder=tmp_path / "s", videos=[video], live_id="  ", aligned_at=ORIGIN)
    with pytest.raises(ReplayImportError, match="wall clock"):
        ImportRequest(folder=tmp_path / "s", videos=[video], live_id=LIVE, aligned_at=None)
    with pytest.raises(ReplayImportError, match="no such video"):
        ImportRequest(folder=tmp_path / "s", videos=[tmp_path / "gone.mp4"],
                      live_id=LIVE, aligned_at=ORIGIN)
    with pytest.raises(ReplayImportError, match="at least one video"):
        ImportRequest(folder=tmp_path / "s", videos=[], live_id=LIVE, aligned_at=ORIGIN)
    assert not (tmp_path / "s").exists()


def test_a_room_id_is_optional_because_the_archive_is_addressed_by_live(tmp_path):
    request = ImportRequest(folder=tmp_path / "s", videos=[_video(tmp_path, "a.mp4")],
                            live_id=LIVE, aligned_at=ORIGIN)

    assert request.session_room_id == LIVE


def test_the_media_stays_where_it_is(tmp_path):
    """An import references the files; it does not copy gigabytes into the session folder."""
    summary = _collected(tmp_path, durations={"a.mp4": 120.0})
    manifest = load_manifest(Path(summary["folder"]))

    assert (Path(summary["folder"]) / "media").exists() is False
    assert manifest.resolve(manifest.segments[0]) == tmp_path / "a.mp4"


# --- the alignment ---------------------------------------------------------------------

def test_the_alignment_accepts_what_a_person_can_read():
    assert parse_alignment("2026-10-05T20:00:00+00:00") == ORIGIN
    assert parse_alignment("2026-10-05T20:00:00Z") == ORIGIN
    assert parse_alignment(str(BASE)).timestamp() == pytest.approx(BASE)

    # A stamp with no offset is the clock face the person was reading, i.e. local time: the
    # wall clock they watched, not a UTC log line.
    naive = parse_alignment("2026-10-05 20:00:00")
    assert naive.replace(tzinfo=None) == dt.datetime(2026, 10, 5, 20, 0)
    assert naive.utcoffset() == dt.datetime(2026, 10, 5, 20, 0).astimezone().utcoffset()


def test_an_unreadable_alignment_says_so():
    for text in ("", "   ", "yesterday evening", "not-a-time"):
        with pytest.raises(ReplayImportError):
            parse_alignment(text)


def test_an_import_invents_no_offset_to_the_broadcast(tmp_path):
    summary = _collected(tmp_path, durations={"a.mp4": 120.0})
    timeline = timeline_of(load_manifest(Path(summary["folder"]) / MANIFEST_NAME))

    assert timeline.offset_to_stream_seconds is None
    assert timeline.offset_policy == OFFSET_POLICY
    # A human read a clock and ffprobe measured the media: that buys ``estimated``, nothing more.
    assert timeline.alignment_status == "estimated"
    assert summary["alignment_status"] == "estimated"
    assert summary["aligned_at"] == utc_stamp(ORIGIN)


# --- the archive walk ------------------------------------------------------------------

def test_archive_messages_land_on_the_replay_clock(tmp_path):
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 60.0}))
    client = ArchiveClient([_envelope(0, [_record(-5.0, "开播前"), _record(12.0, "第一段"),
                                          _record(59.0, "贴着结尾"), _record(3600.0, "回放之后")],
                                      total=4, has_more=False)])

    collected = collect_archive(request, manifest, client=client)

    rows, malformed = SessionDanmakuStore(manifest.folder).read_rows()
    assert malformed == 0 and collected["unmapped"] == 2
    # Nothing is clamped to the window's edges and nothing is dropped: a message from before the
    # first frame or after the last one keeps its own time and simply has no session second.
    assert [row["session_time"] for row in rows] == [None, 12.0, 59.0, None]
    assert [row["text"] for row in rows] == ["开播前", "第一段", "贴着结尾", "回放之后"]
    # Every row keeps both clocks: the analysis stage reads ``timestamp`` and the session view
    # recovers its own seconds from the pair.
    assert all(row["timestamp"] and "session_time" in row for row in rows)


def test_an_imported_row_carries_no_speaker(tmp_path):
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 60.0}))
    collect_archive(request, manifest, client=ArchiveClient([
        _envelope(0, [_record(10.0, "只有这句话")], total=1, has_more=False)]))

    stored = (manifest.folder / "danmaku" / "session.jsonl").read_text(encoding="utf-8")
    assert NICKNAME not in stored
    assert str(ACTOR_UID) not in stored and str(UPLOAD_ACCOUNT) not in stored
    row = json.loads(stored)
    assert row["actor"] is None and row["actor_id"] is None
    assert row["upload_account_id"] is None
    assert "actorId" not in row["raw"] and "uploadAccountId" not in row["raw"]


def test_without_identity_removes_only_the_speakers():
    page = parse_page(_envelope(0, [_record(10.0, "你好")], total=1, has_more=False))
    original = normalize_page(page, LIVE, 0)[0]
    assert isinstance(page, DanmakuPage) and original.actor is not None   # the source has them

    kept = without_identity(original)

    assert (kept.timestamp, kept.timestamp_iso, kept.text, kept.seq, kept.offset,
            kept.payload_kind, kept.type, kept.live_id) == \
        (original.timestamp, original.timestamp_iso, original.text, original.seq,
         original.offset, original.payload_kind, original.type, original.live_id)
    assert (kept.actor, kept.actor_id, kept.upload_account_id) == (None, None, None)
    assert kept.raw["payload"] == {"rawText": "你好"} and "ts" in kept.raw
    assert "actorId" not in kept.raw and "uploadAccountId" not in kept.raw


def test_the_walk_asks_for_every_page_and_stops_at_the_end(tmp_path):
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 600.0}))
    client = ArchiveClient([
        _envelope(0, [_record(1.0, "一")], total=3, has_more=True),
        _envelope(1, [_record(2.0, "二")], total=3, has_more=True),
        _envelope(2, [_record(3.0, "三")], total=3, has_more=False)])

    collected = collect_archive(request, manifest, client=client, page_size=1)

    assert [offset for (_live, offset, _limit) in client.requests] == [0, 1, 2]
    assert {live for (live, _o, _l) in client.requests} == {LIVE}
    assert (collected["pages"], collected["records"], collected["unmapped"]) == (3, 3, 0)
    assert collected["total"] == 3


def test_an_empty_page_ends_the_walk_instead_of_looping(tmp_path):
    """``hasMore`` is the server's claim; a page that answers with nothing is the local stop."""
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 600.0}))
    client = ArchiveClient([_envelope(0, [_record(1.0, "一")], total=99, has_more=True)])

    collected = collect_archive(request, manifest, client=client, page_size=1)

    assert collected["records"] == 1
    assert len(client.requests) == 2      # the answer at offset 1 is empty, so the walk stops


def test_a_walk_that_ends_early_still_closes_its_state(tmp_path):
    """A cancelled import cannot leave the folder waiting for evidence that will never come."""
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 600.0}))
    checks: List[int] = []

    def cancel() -> None:
        # The walk asks before every page, so a 取消 pressed while page 1 was in flight lands
        # at the top of the second one.
        if checks:
            raise JobCancelled("replay-import")
        checks.append(1)

    client = ArchiveClient([_envelope(0, [_record(1.0, "一")], total=2, has_more=True),
                            _envelope(1, [_record(2.0, "二")], total=2, has_more=False)])
    with pytest.raises(JobCancelled):
        collect_archive(request, manifest, client=client, page_size=1, cancel=cancel)

    store = SessionDanmakuStore(manifest.folder)
    assert store.collector_state == "cancelled" and store.terminal is True
    assert store.state()["alignment_method"] == ALIGNMENT_METHOD
    # The rows the walk did finish writing are kept, not rolled back.
    assert store.counts()["records"] == 1 and len(client.requests) == 1


def test_a_refused_archive_reports_failed_rather_than_finished(tmp_path):
    request = _request(tmp_path)
    manifest = build_session(request, probe=_durations(**{"a.mp4": 600.0}))

    with pytest.raises(Exception, match="the mirror is down"):
        collect_archive(request, manifest, client=ArchiveClient([], error="the mirror is down"))

    store = SessionDanmakuStore(manifest.folder)
    assert store.collector_state == "failed" and store.terminal is True


# --- the artifacts the rest of the application reads ------------------------------------

def test_every_closed_segment_gets_its_own_slice(tmp_path):
    summary = _collected(tmp_path, names=("a.mp4", "b.mp4"),
                         durations={"a.mp4": 60.0, "b.mp4": 60.0},
                         pages=[_envelope(0, [_record(10.0, "第一段"), _record(70.0, "第二段")],
                                          total=2, has_more=False)])
    root = Path(tmp_path / "data")

    assert summary["sliced"] == [f"{LIVE}-seg000000", f"{LIVE}-seg000001"]
    for index, key in enumerate(summary["sliced"]):
        lines = [json.loads(line) for line in
                 jsonl_path(root, key).read_text(encoding="utf-8").splitlines()]
        assert [row["text"] for row in lines] == ["第一段" if index == 0 else "第二段"]
        assert progress.load_progress(root, key)["done"] is True
        meta = json.loads(meta_path(root, key).read_text(encoding="utf-8"))
        assert meta["source"] == SLICE_SOURCE and meta["segment_index"] == index
        assert meta["session_start"] == float(index * 60)
        assert meta["session_id"] == summary["session_id"]


def test_a_boundary_message_lands_in_exactly_one_slice(tmp_path):
    """The half-open rule is the collector's, and an import inherits it rather than redefining."""
    summary = _collected(tmp_path, names=("a.mp4", "b.mp4"),
                         durations={"a.mp4": 60.0, "b.mp4": 60.0},
                         pages=[_envelope(0, [_record(60.0, "正好在接缝上")], total=1,
                                          has_more=False)])
    root = Path(tmp_path / "data")
    seen = []
    for key in summary["sliced"]:
        seen += [json.loads(line)["text"] for line in
                 jsonl_path(root, key).read_text(encoding="utf-8").splitlines()]

    assert seen == ["正好在接缝上"]


def test_the_imported_session_is_evidence_ready_and_drains(tmp_path):
    summary = _collected(tmp_path, durations={"a.mp4": 60.0},
                         pages=[_envelope(0, [_record(10.0, "有弹幕")], total=1,
                                          has_more=False)])
    folder = Path(summary["folder"])
    gate = gate_for(folder)
    assert gate is not None

    manifest = load_manifest(folder / MANIFEST_NAME)
    assert [row.index for row in partition(manifest, gate)[EVIDENCE_WORK]] == [0]

    verdicts: List[str] = []

    def analyzer(key, video):
        verdicts.append(f"{key}:{Path(video).name}")
        return {"ok": True, "status": "done", "detail": "analyzed", "artifacts": {}}

    queue = AnalysisQueue(folder, root=tmp_path / "data", analyzer=analyzer, gate=gate,
                          expect_recording=False)
    result = queue.pass_once(JobContext(name="test"))

    assert verdicts == [f"{LIVE}-seg000000:a.mp4"]
    assert result["analyzed"] == 1 and result["drained"] is True
    assert load_manifest(folder / MANIFEST_NAME).segments[0].analysis_status == "analyzed"


def test_a_session_without_danmaku_still_gets_its_slices(tmp_path):
    """An archive with nothing in it is a fact, not a failure: empty slices, and analysis runs."""
    summary = _collected(tmp_path, durations={"a.mp4": 60.0}, pages=[])

    assert summary["records"] == 0 and summary["sliced"] == [f"{LIVE}-seg000000"]
    assert jsonl_path(Path(tmp_path / "data"), f"{LIVE}-seg000000").read_text(encoding="utf-8") \
        == ""
    # ``sliced`` rather than ``no_evidence``: the walk finished and answered, so the empty file
    # is evidence about the segment, not the absence of it. The gate must not close this folder
    # out with the "no evidence" note a dead collector earns.
    rows = partition(load_manifest(Path(summary["folder"])), gate_for(Path(summary["folder"])))

    assert [r.index for r in rows[EVIDENCE_WORK]] == [0]
    assert rows["settled"] == [] and rows["wait"] == []


def test_the_queue_an_imported_folder_is_given_waits_for_nobody(tmp_path):
    _collected(tmp_path, durations={"a.mp4": 60.0})
    folder = tmp_path / "session"
    queue = analysis_queue_for(folder, root=tmp_path / "data")

    assert queue.expect_recording is False
    assert queue.gate is not None and queue.root == tmp_path / "data"


def test_the_asr_line_finds_the_imported_files(tmp_path):
    summary = _collected(tmp_path, names=("a.mp4", "b.mp4"),
                         durations={"a.mp4": 60.0, "b.mp4": 60.0})
    targets = asr_targets(Path(summary["folder"]), tmp_path / "data")

    assert [t.video.name for t in targets] == ["a.mp4", "b.mp4"]
    assert [t.key for t in targets] == [f"{LIVE}-seg000000", f"{LIVE}-seg000001"]


def test_the_job_runs_the_import_and_reports_the_summary(tmp_path):
    client = ArchiveClient([_envelope(0, [_record(10.0, "任务")], total=1, has_more=False)])
    job = ImportReplayJob(_request(tmp_path), root=tmp_path / "data", client=client,
                          page_size=2000, probe=_durations(**{"a.mp4": 120.0}))
    lines: List[str] = []

    def emit(event):
        if event.kind == "log":
            lines.append(event.message)

    summary = job.run(JobContext(name=job.name, _emit=emit))

    assert summary["segments"] == 1 and summary["records"] == 1
    assert summary["unmapped"] == 0 and summary["malformed_lines"] == 0
    assert summary["recorded_seconds"] == 120.0
    assert any("imported" in line for line in lines)


# --- the importer: two jobs, one hand-off ------------------------------------------------

class FakeQueue:
    """The queue seam an import is handed to, drained on command instead of on a pipeline.

    ``start()`` emits the same event pair the real queue's worker thread would, through the same
    runner -- which is what lets these tests pin the hand-off ordering rather than wait for it.
    """

    def __init__(self, folder: Path, runner: JobRunner, *, drain: bool = True) -> None:
        self.folder = Path(folder)
        self.runner = runner
        self.drain = drain
        self.name = f"analysis-queue-{Path(folder).name}"
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1
        self.runner.emit(JobEvent("started", self.name))
        if self.drain:
            self.runner.emit(JobEvent("finished", self.name, message="drained", result={}))

    def stop(self, *, wait: bool = True, timeout: Optional[float] = None) -> None:
        self.stopped += 1


class GatedClient(ArchiveClient):
    """An archive that waits on an event per page, so a test can hold a walk mid-flight."""

    def __init__(self, answers: List[Dict[str, Any]], gate) -> None:
        super().__init__(answers)
        self.gate = gate

    def get_page(self, live_id: str, offset: int, limit: int):
        assert self.gate.wait(5.0), "the test never released the archive"
        return super().get_page(live_id, offset, limit)


def _importer(tmp_path: Path, client, *, runner: JobRunner,
              drain: bool = True) -> "tuple[Any, List[FakeQueue]]":
    """An importer on a real runner, with its queue replaced by a scripted one."""
    queues: List[FakeQueue] = []

    def build(folder: Path) -> FakeQueue:
        queue = FakeQueue(folder, runner, drain=drain)
        queues.append(queue)
        return queue

    importer = ReplayImporter(recordings_root=tmp_path / "recordings",
                              analysis_root=tmp_path / "data", runner=runner, client=client,
                              probe=_durations(**{"a.mp4": 120.0}),
                              clock=lambda: dt.datetime(2026, 10, 5, 20, 0, 0),
                              queue_factory=build)
    return importer, queues


def _settled(importer: ReplayImporter, timeout: float = 5.0) -> Any:
    """Poll until the import is no longer running, then hand back its snapshot."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = importer.status()
        if not status.active:
            return status
        time.sleep(0.01)
    raise AssertionError(f"the import never settled; last state {status.state!r}")


def _hand(tmp_path: Path) -> List[Path]:
    return [_video(tmp_path, "a.mp4")]


def test_the_importer_hands_the_finished_folder_to_its_queue(tmp_path):
    runner = JobRunner()
    importer, queues = _importer(tmp_path, ArchiveClient([
        _envelope(0, [_record(10.0, "导入")], total=1, has_more=False)]), runner=runner)

    started = importer.start(videos=_hand(tmp_path), live_id=LIVE, room_id=ROOM,
                             aligned_at=ORIGIN)
    assert started.state == "importing" and started.folder.name == \
        f"import-{LIVE}-20261005-200000"

    status = _settled(importer)
    assert status.state == "ready" and status.queue_state == "drained"
    assert [q.folder for q in queues] == [status.folder] and queues[0].started == 1
    # The hand-off happens after the artifacts exist, not after the job merely returned.
    assert (status.folder / MANIFEST_NAME).exists()
    assert status.summary["records"] == 1


def test_a_second_import_is_refused_while_the_first_is_still_running(tmp_path):
    gate = threading.Event()
    runner = JobRunner()
    importer, _queues = _importer(tmp_path, GatedClient([
        _envelope(0, [_record(10.0, "一")], total=1, has_more=False)], gate), runner=runner)

    importer.start(videos=_hand(tmp_path), live_id=LIVE, aligned_at=ORIGIN)
    with pytest.raises(ReplayImportError, match="already running"):
        importer.start(videos=_hand(tmp_path), live_id=LIVE, aligned_at=ORIGIN)

    gate.set()
    assert _settled(importer).state == "ready"


def test_a_walk_that_never_happened_does_not_start_a_queue(tmp_path):
    runner = JobRunner()
    importer, queues = _importer(tmp_path, ArchiveClient([], error="the mirror is down"),
                                 runner=runner)

    importer.start(videos=_hand(tmp_path), live_id=LIVE, aligned_at=ORIGIN)
    status = _settled(importer)

    assert status.state == "failed"
    # The readable sentence is what a page shows; the exception class alone is not.
    assert "the mirror is down" in (status.error or "")
    assert queues == []


def test_cancelling_an_import_stops_the_walk_before_it_hands_off(tmp_path):
    gate = threading.Event()
    runner = JobRunner()
    importer, queues = _importer(tmp_path, GatedClient([
        _envelope(0, [_record(1.0, "一")], total=2, has_more=True),
        _envelope(1, [_record(2.0, "二")], total=2, has_more=False)], gate), runner=runner)

    importer.start(videos=_hand(tmp_path), live_id=LIVE, aligned_at=ORIGIN)
    importer.cancel()          # pressed while the first page is still in flight
    gate.set()

    status = _settled(importer)
    assert status.state == "cancelled"
    assert queues == []        # a folder that was never filled is not sent to analysis


def test_the_importer_takes_the_archive_seam_like_every_other_job(tmp_path):
    """No test above opened a socket, and neither does production: the client is injected."""
    assert ReplayImporter(recordings_root=tmp_path, analysis_root=tmp_path,
                          runner=JobRunner()).client is None

