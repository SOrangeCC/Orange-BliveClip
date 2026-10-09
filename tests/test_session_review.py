"""Session-wide review table tests -- offline, two fake segments, no network and no FFmpeg.

The point of the module under test is that *everything recorded becomes reviewable*, not only
what the machine recommended, so most of these tests count cells and check where the machine's
opinion was placed rather than checking any score.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.export.clipper import build_clip_specs
from app.gui.core import review_store
from app.gui.core.review_store import open_package
from app.gui.core.session_review import (
    CANDIDATES_NAME,
    HIGHLIGHTS_NAME,
    TRANSCRIPTS_NAME,
    SessionReviewError,
    build_session_package,
    media_for,
    recorded_sessions,
    session_series,
)
from app.highlights.review import StaleReviewError
from app.recording.manifest import MANIFEST_NAME, RecordingManifest, Segment

ROOM = "90000001"
LIVE = "live-abc-123"
SESSION_ID = "sess-test-001"

#: Every session second ``s`` of these fixtures happened at epoch ``s + 1000``, so the fixtures
#: carry the same paired timestamps a collector writes and the anchor can be *measured*, not
#: handed to the code under test.
CLOCK_OFFSET = 1000.0

SEG0 = (0.0, 120.0)
SEG1 = (120.0, 300.0)

SEG0_TIMES = [10.0, 20.0, 30.0, 40.0, 50.0, 61.0, 70.0, 90.0]
SEG1_TIMES = [130.0, 150.0, 200.0]

#: M2's own windows for the two segments, in the clock M2 used: seconds from that slice's first
#: danmaku. On the session clock those are 35-75 (crossing a cell boundary) and 150-175.
SEG0_WINDOWS = [{"start": 25.0, "end": 65.0, "duration": 40.0}]
SEG1_WINDOWS = [{"start": 20.0, "end": 45.0, "duration": 25.0}]


def _epoch_ms(session_time: float) -> int:
    return int((session_time + CLOCK_OFFSET) * 1000)


def _row(seq: int, session_time: float) -> Dict[str, Any]:
    return {
        "seq": seq,
        "live_id": LIVE,
        "timestamp": _epoch_ms(session_time),
        "relative_time": session_time,
        "payload_kind": 1,
        "text": "hi",
        "actor": {"uid": 0, "name": ""},
        "session_id": SESSION_ID,
        "session_time": session_time,
        "session_time_base": "session_seconds_since_media_start",
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _segment(index: int, bounds) -> Segment:
    return Segment(index=index, path=f"segments/segment_{index:06d}.mkv",
                   duration_seconds=round(bounds[1] - bounds[0], 3), status="complete",
                   analysis_status="analyzed", session_start=bounds[0], session_end=bounds[1],
                   session_time_basis="measured")


def _manifest(folder: Path, segments: List[Segment]) -> RecordingManifest:
    return RecordingManifest(
        path=folder / MANIFEST_NAME, room_id=ROOM, live_id=LIVE, segment_seconds=1200.0,
        started_at=datetime.now(timezone.utc).isoformat(), status="stopped",
        source_url="https://example.com/stream.m3u8", segments=segments,
        session_id=SESSION_ID, media_started_at="2026-10-05T12:00:00+00:00",
        session_time_base="session_seconds_since_media_start",
    )


def _analysis_artifacts(artifact_root: Path, index: int, times: List[float],
                        windows: List[Dict[str, Any]]) -> None:
    """Write what the per-segment pipeline run left behind, in M2's own clock."""
    key = f"{LIVE}-seg{index:06d}"
    folder = artifact_root / "processed" / key
    _write_jsonl(folder / "danmaku.jsonl", [_row(seq, t) for seq, t in enumerate(times)])
    candidates = [{"start": w["start"], "end": w["end"], "duration": w["duration"],
                   "peak_count": 6, "peak_ratio": 3.0, "total_count": len(times),
                   "score": 0.72} for w in windows]
    _write_json(folder / "candidates.json",
                {"live_id": key, "window_size": 5.0, "baseline": 1.0,
                 "stream_duration": round(max(times) - min(times), 3),
                 "candidates": candidates})
    _write_json(folder / "highlights.json",
                {"schema_version": "1.0", "live_id": key,
                 "candidates": [{**c, "rank": 1,
                                 "score_breakdown": {"danmaku": 0.72, "transcript": 0.0,
                                                     "concentration": 0.0, "total": 0.72}}
                                for c in candidates]})


@pytest.fixture()
def env(tmp_path: Path) -> Dict[str, Path]:
    """A finished two-segment session with both segments analyzed."""
    folder = tmp_path / "recordings" / f"r{ROOM}-20261005T120000"
    artifact_root = tmp_path / "data"
    _manifest(folder, [_segment(0, SEG0), _segment(1, SEG1)]).save()
    (folder / "segments").mkdir(parents=True, exist_ok=True)
    for index in (0, 1):
        (folder / "segments" / f"segment_{index:06d}.mkv").write_bytes(b"mkv")
    _write_jsonl(folder / "danmaku" / "session.jsonl",
                 [_row(seq, t) for seq, t in enumerate(SEG0_TIMES + SEG1_TIMES)])
    _analysis_artifacts(artifact_root, 0, SEG0_TIMES, SEG0_WINDOWS)
    _analysis_artifacts(artifact_root, 1, SEG1_TIMES, SEG1_WINDOWS)
    return {"folder": folder, "artifacts": artifact_root, "root": tmp_path}


def _build(env: Dict[str, Path], **kwargs: Any):
    return build_session_package(env["folder"], env["artifacts"], **kwargs)


def _table(env: Dict[str, Path]) -> Dict[str, Any]:
    return json.loads((_build(env).out_dir / CANDIDATES_NAME).read_text(encoding="utf-8"))


def _by_index(env: Dict[str, Path], result, index: int) -> Dict[str, Any]:
    return [s for s in result.segments if s["index"] == index][0]


# --- the whole recording is exposed ----------------------------------------------

class TestEverythingIsExposed:
    def test_every_recorded_second_becomes_exactly_one_row(self, env):
        result = _build(env)
        assert result.cells == 5
        items = open_package(result.review_json).items
        assert sorted(i.machine_start for i in items) == [0.0, 60.0, 120.0, 180.0, 240.0]
        assert sorted(i.machine_end for i in items) == [60.0, 120.0, 180.0, 240.0, 300.0]

    def test_the_cells_tile_the_session_without_gaps(self, env):
        rows = _table(env)["candidates"]
        ordered = sorted(rows, key=lambda r: r["start"])
        assert ordered[0]["start"] == 0.0
        assert ordered[-1]["end"] == 300.0
        assert [(a["end"], b["start"]) for a, b in zip(ordered, ordered[1:])] == \
            [(60.0, 60.0), (120.0, 120.0), (180.0, 180.0), (240.0, 240.0)]

    def test_a_cell_the_machine_never_mentioned_is_still_reviewable(self, env):
        package = open_package(_build(env).review_json)
        last = package.get("240.000-300.000")
        assert last is not None
        assert last.machine_rank is None
        assert last.danmaku["total_count"] == 0

    def test_unrecommended_cells_keep_chronological_order(self, env):
        items = open_package(_build(env).review_json).items
        unranked = [i.machine_start for i in items if i.machine_rank is None]
        assert unranked == sorted(unranked)

    def test_cell_width_is_a_choice_not_a_constant(self, env):
        result = _build(env, cell_seconds=30.0)
        assert result.cells == 10
        assert result.cell_seconds == 30.0

    def test_the_session_is_its_own_package_folder(self, env):
        result = _build(env)
        assert result.out_dir == env["folder"] / "review"
        assert result.review_json.exists()


# --- the machine's opinion, relocated ---------------------------------------------

class TestMachineBadges:
    def test_a_window_straddling_two_cells_badges_both(self, env):
        result = _build(env)
        by_start = {c["start"]: c for c in _table(env)["candidates"]}
        assert result.badged_cells == 3
        assert [b["start"] for b in by_start[0.0]["machine_candidates"]] == [35.0]
        assert [b["end"] for b in by_start[60.0]["machine_candidates"]] == [75.0]

    def test_rank_is_carried_onto_the_cell_it_overlaps(self, env):
        items = open_package(_build(env).review_json).items
        ranked = {i.machine_start: i.machine_rank for i in items if i.machine_rank}
        assert ranked == {0.0: 1, 60.0: 1, 120.0: 1}
        assert items[0].machine_score == 0.72
        assert items[0].machine_rank_source == "m4_highlights"

    def test_segment_local_seconds_never_leak_into_the_table(self, env):
        # SEG1's candidate is 20-45 s *inside its own slice*; on the session clock it is 150-175.
        badged = [c for c in _table(env)["candidates"] if c["machine_candidates"]]
        assert [b["start"] for c in badged for b in c["machine_candidates"]] == \
            [35.0, 35.0, 150.0]
        assert [b["end"] for c in badged for b in c["machine_candidates"]] == \
            [75.0, 75.0, 175.0]

    def test_a_badge_names_the_segment_it_came_from(self, env):
        cells = {c["start"]: c for c in _table(env)["candidates"]}
        assert cells[120.0]["machine_candidates"][0]["segment_key"] == f"{LIVE}-seg000001"
        assert cells[0.0]["segment_index"] == 0

    def test_ranks_are_per_segment_and_the_file_says_so(self, env):
        result = _build(env)
        payload = json.loads((result.out_dir / HIGHLIGHTS_NAME).read_text(encoding="utf-8"))
        assert [c["rank"] for c in payload["candidates"]] == [1, 1, 1]
        assert "not a comparison between them" in payload["meta"]["note"]


# --- honest limits -----------------------------------------------------------------

class TestWhatCannotBePlaced:
    def test_a_segment_without_artifacts_still_contributes_cells(self, env):
        shutil.rmtree(env["artifacts"] / "processed" / f"{LIVE}-seg000001")
        result = _build(env)
        assert result.cells == 5
        entry = _by_index(env, result, 1)
        assert entry["analyzed"] is False
        assert entry["mapped"] is False
        assert "not analyzed yet" in entry["reason"]

    def test_a_slice_spanning_two_recorder_runs_is_not_placed(self, env):
        # One row's two clocks disagree by a minute: the wall timestamp kept running while the
        # session clock restarted, so no single anchor describes this slice and its recommendation
        # cannot be placed -- and must not be guessed.
        rows = [_row(seq, t) for seq, t in enumerate(SEG1_TIMES)]
        rows[-1]["session_time"] = SEG1_TIMES[-1] + 60.0
        _write_jsonl(env["artifacts"] / "processed" / f"{LIVE}-seg000001" / "danmaku.jsonl", rows)
        result = _build(env)
        entry = _by_index(env, result, 1)
        assert entry["mapped"] is False
        assert "recorder restart" in entry["reason"]
        assert result.cells == 5
        assert [i.machine_rank for i in open_package(result.review_json).items
                if i.machine_rank] == [1, 1]

    def test_a_slice_with_no_session_time_is_not_placed(self, env):
        _write_jsonl(env["artifacts"] / "processed" / f"{LIVE}-seg000000" / "danmaku.jsonl",
                     [{**_row(0, 10.0), "session_time": None}])
        result = _build(env)
        entry = _by_index(env, result, 0)
        assert entry["mapped"] is False
        assert "session_time" in entry["reason"]

    def test_a_session_without_a_danmaku_store_says_so(self, env):
        (env["folder"] / "danmaku" / "session.jsonl").unlink()
        rows = {c["start"]: c for c in _table(env)["candidates"]}
        assert all(c["danmaku_count_known"] is False for c in rows.values())
        assert all(c["score"] == 0.0 for c in rows.values())
        assert rows[0.0]["total_count"] == 0

    def test_a_session_with_no_closed_segment_is_refused(self, env):
        _manifest(env["folder"], [Segment(index=0, path="segments/segment_000000.mkv",
                                         status="recording")]).save()
        with pytest.raises(SessionReviewError, match="no closed segment"):
            build_session_package(env["folder"], env["artifacts"])


# --- counts and regeneration --------------------------------------------------------

class TestCountsAndRegeneration:
    def test_cell_counts_come_from_the_session_store(self, env):
        counts = {c["start"]: c["total_count"] for c in _table(env)["candidates"]}
        assert counts == {0.0: 5, 60.0: 3, 120.0: 2, 180.0: 1, 240.0: 0}

    def test_regenerating_the_same_table_keeps_human_decisions(self, env):
        result = _build(env)
        package = open_package(result.review_json)
        review_store.set_decision(package, "180.000-240.000", status="selected", priority=1,
                                  notes="the part I want")
        review_store.save(package)

        kept = open_package(_build(env).review_json).get("180.000-240.000")
        assert (kept.status, kept.priority, kept.notes) == ("selected", 1, "the part I want")

    def test_a_different_grid_is_refused_before_it_overwrites(self, env):
        result = _build(env)
        package = open_package(result.review_json)
        review_store.set_decision(package, "180.000-240.000", status="selected", priority=1)
        review_store.save(package)

        with pytest.raises(StaleReviewError, match="different session"):
            _build(env, cell_seconds=30.0)
        # Refusing is not discarding: neither the verdicts nor the table they were made against
        # moved.
        assert open_package(result.review_json).get("180.000-240.000").status == "selected"
        rows = _re_read(env)["candidates"]
        assert len(rows) == 5
        assert {c["duration"] for c in rows} == {60.0}
        assert list((env["folder"] / "review").glob("*.staging")) == []


def _re_read(env: Dict[str, Path]) -> Dict[str, Any]:
    return json.loads((env["folder"] / "review" / CANDIDATES_NAME).read_text(encoding="utf-8"))


# --- reading a session folder back --------------------------------------------------

class TestRecordingFoldersAreListable:
    def test_a_recording_root_and_a_session_folder_both_list(self, env):
        listed = recorded_sessions(env["root"] / "recordings")
        assert [s.folder for s in listed] == [env["folder"]]
        assert [s.folder for s in recorded_sessions(env["folder"])] == [env["folder"]]

    def test_a_listed_session_counts_what_it_holds(self, env):
        entry = recorded_sessions(env["folder"])[0]
        assert (entry.room_id, entry.live_id, entry.status) == (ROOM, LIVE, "stopped")
        assert (entry.segments, entry.analyzed, entry.recorded_seconds) == (2, 2, 300.0)
        assert entry.ready is True
        assert entry.has_table is False

    def test_a_folder_whose_table_exists_says_so(self, env):
        _build(env)
        assert recorded_sessions(env["folder"])[0].has_table is True

    def test_a_session_that_is_not_analyzed_yet_is_still_listed(self, env):
        # The manifest, not the artifact folder, is what says whether a segment has been
        # through the pipeline -- so this moves the row's own status back to unanalyzed.
        _manifest(env["folder"], [_segment(0, SEG0), Segment(
            index=1, path="segments/segment_000001.mkv", status="complete",
            duration_seconds=180.0, session_start=SEG1[0], session_end=SEG1[1],
            session_time_basis="measured")]).save()
        entry = recorded_sessions(env["folder"])[0]
        assert (entry.segments, entry.analyzed, entry.ready) == (2, 1, False)

    def test_a_folder_that_is_not_a_session_is_skipped(self, env):
        (env["root"] / "not-a-session").mkdir()
        assert recorded_sessions(env["root"]) == []
        assert recorded_sessions(env["root"] / "missing") == []


class TestTheSessionClockIsReadableBack:
    def test_a_session_second_names_its_file_and_that_files_origin(self, env):
        assert media_for(env["folder"], 65.0) == (env["folder"] / "segments" /
                                                  "segment_000000.mkv", 0.0)
        assert media_for(env["folder"], 125.0)[1] == 120.0
        assert media_for(env["folder"], 125.0)[0].name == "segment_000001.mkv"

    def test_a_second_with_no_media_gets_no_answer(self, env):
        assert media_for(env["folder"], 300.0) is None
        assert media_for(env["folder"], None) is None

    def test_the_density_series_covers_the_whole_session(self, env):
        series = session_series(env["folder"])
        assert series.window_seconds == 5.0
        # 300 session seconds of media, in 5-second bins, empty ones included.
        assert len(series.bins) == 60
        assert series.bins[0][0] == 0.0
        assert series.bins[-1][1] == 300.0
        counted = {start: count for start, _end, count in series.bins}
        assert counted[10.0] == 1 and counted[60.0] == 1 and counted[15.0] == 0

    def test_a_slice_only_counts_text_danmaku(self, env):
        rows = [json.loads(line) for line in (
            env["folder"] / "danmaku" / "session.jsonl").read_text(
            encoding="utf-8").splitlines()]
        extra = {**rows[0], "seq": 99, "session_time": 10.0, "payload_kind": 3}
        _write_jsonl(env["folder"] / "danmaku" / "session.jsonl", rows + [extra])
        series = session_series(env["folder"])
        assert [count for _s, _e, count in series.bins if count][0] == 1

    def test_a_session_that_collected_nothing_has_no_series(self, env):
        (env["folder"] / "danmaku" / "session.jsonl").unlink()
        assert session_series(env["folder"]) is None


# --- the reason one table exists: a clip that crosses the segment boundary ----------

class TestCrossSegmentHandoff:
    def test_a_human_window_spanning_two_files_maps_to_both(self, env):
        result = _build(env)
        package = open_package(result.review_json)
        review_store.set_window(package, "60.000-120.000", 60.0, 150.0)
        review_store.set_decision(package, "60.000-120.000", status="selected", priority=1)
        review_store.save(package)

        specs = build_clip_specs(package, env["folder"] / MANIFEST_NAME,
                                 env["root"] / "exports")
        assert len(specs) == 1
        assert [(s[0].name, s[1], s[2]) for s in specs[0].sources] == [
            ("segment_000000.mkv", 60.0, 120.0), ("segment_000001.mkv", 0.0, 30.0)]

    def test_the_package_loads_through_the_gui_store(self, env):
        package = open_package(_build(env).review_json)
        assert package.source_duration == 300.0
        assert package.live_id == f"{LIVE}-session"


# --- the ASR rows, moved onto the session clock --------------------------------------

def _asr_artifacts(artifact_root: Path, index: int, rows: List[Dict[str, Any]], *,
                   backend: str = "qwen3-asr") -> Path:
    """What one segment's transcription left behind: local-clock rows plus the status file.

    ``backend`` None leaves the status file off, which is the state transcripts are in when a
    person dropped them there by hand -- the classifier's ``unknown``, and the reason the verdict
    is read from disk rather than assumed.
    """
    key = f"{LIVE}-seg{index:06d}"
    folder = artifact_root / "processed" / key
    _write_jsonl(folder / "transcripts.jsonl", rows)
    if backend is not None:
        _write_json(folder / "asr_status.json",
                    {"live_id": key,
                     "ranges": {str(r["range_id"]): {"backend": backend, "status": "done"}
                                for r in rows}})
    return folder


def _session_rows(env: Dict[str, Path]) -> List[Dict[str, Any]]:
    """Build the table, then read the session transcript file it writes."""
    _build(env)
    path = env["folder"] / "review" / TRANSCRIPTS_NAME
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestTranscriptsMoveOntoTheSessionClock:
    """A transcript row counts from its own file's start; the table counts from the session's."""

    def test_each_segments_local_seconds_become_session_seconds(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 5.0, "end": 9.0, "text": "开场"}])
        _asr_artifacts(env["artifacts"], 1,
                       [{"range_id": "r0", "start": 5.0, "end": 9.0, "text": "后半"}])
        rows = _session_rows(env)
        assert [(r["start"], r["end"], r["text"]) for r in rows] == [
            (5.0, 9.0, "开场"), (125.0, 129.0, "后半")]
        assert [r["index"] for r in rows] == [0, 1]

    def test_two_segments_same_local_range_id_stay_two_sources(self, env):
        same = [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "同样的一句话"}]
        _asr_artifacts(env["artifacts"], 0, same)
        _asr_artifacts(env["artifacts"], 1, same)
        assert [r["range_id"] for r in _session_rows(env)] == [
            f"{LIVE}-seg000000:r0", f"{LIVE}-seg000001:r0"]

    def test_the_written_file_is_in_time_order(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r1", "start": 90.0, "end": 95.0, "text": "后"},
                        {"range_id": "r0", "start": 5.0, "end": 9.0, "text": "先"}])
        assert [r["text"] for r in _session_rows(env)] == ["先", "后"]

    def test_blank_or_reversed_rows_are_dropped(self, env):
        _asr_artifacts(env["artifacts"], 0, [
            {"range_id": "r0", "start": 1.0, "end": 5.0, "text": "   "},
            {"range_id": "r1", "start": 9.0, "end": 3.0, "text": "倒着走"},
            {"range_id": "r2", "start": 2.0, "end": 6.0, "text": "留下这条"}])
        rows = _session_rows(env)
        assert [(r["range_id"], r["text"]) for r in rows] == [
            (f"{LIVE}-seg000000:r2", "留下这条")]

    def test_the_transcript_reaches_the_review_package_items(self, env):
        _asr_artifacts(env["artifacts"], 1,
                       [{"range_id": "r0", "start": 5.0, "end": 9.0, "text": "这一段有人说话"}])
        result = _build(env)
        assert result.transcript_rows == 1
        assert result.transcripts_path == env["folder"] / "review" / TRANSCRIPTS_NAME
        doc = json.loads(result.review_json.read_text(encoding="utf-8"))
        sources = doc["transcript_sources"]
        assert [s["text"] for s in sources] == ["这一段有人说话"]
        assert [(r["start"], r["end"]) for r in sources[0]["source_ranges"]] == [(125.0, 129.0)]
        cell = [i for i in doc["items"] if i["candidate_id"] == "120.000-180.000"][0]
        assert cell["evidence"]["transcript"]["transcript_ref"] == sources[0]["transcript_id"]

    def test_the_verdict_is_the_segments_own_and_agrees_across_them(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "甲"}],
                       backend="fake")
        _asr_artifacts(env["artifacts"], 1,
                       [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "乙"}],
                       backend="qwen3-asr")
        assert _build(env).transcript_provenance == "mixed"

    def test_a_session_of_only_placeholder_text_never_claims_a_model(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "[fake 1.0-4.0]"}],
                       backend="fake")
        assert _build(env).transcript_provenance == "placeholder"

    def test_transcripts_with_no_status_file_are_reported_as_unknown(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "哪来的不知道"}],
                       backend=None)
        assert _build(env).transcript_provenance == "unknown"

    def test_a_session_that_was_never_transcribed_keeps_no_transcript_file(self, env):
        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 1.0, "end": 4.0, "text": "说过话"}])
        assert _build(env).transcripts_path.exists()
        for index in (0, 1):
            folder = env["artifacts"] / "processed" / f"{LIVE}-seg{index:06d}"
            (folder / "transcripts.jsonl").unlink(missing_ok=True)
            (folder / "asr_status.json").unlink(missing_ok=True)
        result = _build(env)
        assert result.transcript_rows == 0
        assert result.transcript_provenance == "absent"
        assert not (env["folder"] / "review" / TRANSCRIPTS_NAME).exists()

    def test_transcription_does_not_disturb_the_verdicts_already_made(self, env):
        """The GUI's claim: transcribe after reviewing and the human's decisions carry over.

        Transcribing adds no candidate row, so the table's fingerprint is unchanged and the
        carry-over guard stays open -- which is what makes "run ASR, then look again" a route
        rather than a reset.
        """
        first = _build(env)
        package = open_package(first.review_json)
        review_store.set_decision(package, "180.000-240.000", status="selected", priority=1)
        review_store.save(package)

        _asr_artifacts(env["artifacts"], 0,
                       [{"range_id": "r0", "start": 5.0, "end": 9.0, "text": "转录来了"}])
        second = _build(env)
        assert second.transcript_rows == 1
        reopened = open_package(second.review_json)
        assert reopened.get("180.000-240.000").status == "selected"
        assert reopened.get("180.000-240.000").priority == 1
        assert len(package.items) == 5
