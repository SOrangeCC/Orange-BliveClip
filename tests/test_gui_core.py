"""Tests for the Qt-free GUI application layer (``app.gui.core``).

Nothing here imports PySide6: the whole point of the split is that project discovery,
the review store, the danmaku adapter, interval maths, subtitle honesty, settings and
the job runner are testable -- and used -- without a display.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from app.gui.core import review_store
from app.gui.core.danmaku_series import load_timeline
from app.gui.core.intervals import clip_to_source, source_range_to_clip, source_to_clip
from app.gui.core.jobs import Job, JobCancelled, JobEvent, JobRunner, status_line
from app.gui.core.project import (
    Project,
    ProjectError,
    discover,
    load_project,
    recording_session,
    save_project,
    stage_states,
    summarize,
)
from app.gui.core.review_store import ReviewStoreError, open_package
from app.gui.core.session import Session
from app.gui.core.settings import (
    Settings,
    app_folder,
    bundled_tool,
    load_settings,
    media_command,
    save_settings,
    settings_path,
)
from app.gui.core.subtitles import (
    ForcedAlignSubtitleProvider,
    NoSubtitleProvider,
    RangeASRSubtitleProvider,
    SubtitleCue,
    build_provider,
    supported_modes,
)
from app.highlights.review import prepare_review, review_paths
from app.highlights.scorer import score_candidates
from app.pipeline.stages import artifact_path
from app.pipeline.status import pipeline_status_path
from app.recording.manifest import MANIFEST_NAME, RecordingManifest, Segment


# --- synthetic project builder ------------------------------------------------

def _cand(start: float, end: float, score: float) -> Dict[str, Any]:
    return {"start": start, "end": end, "duration": round(end - start, 3),
            "score": score, "peak_count": 12, "peak_ratio": 3.0, "total_count": 40}


def _seg(start: float, end: float, text: str, range_id: str = "r0") -> Dict[str, Any]:
    return {"range_id": range_id, "start": start, "end": end, "index": 0, "text": text}


LIVE = "gui-test-live"
CANDS = [_cand(100.0, 130.0, 0.9), _cand(0.0, 30.0, 0.6), _cand(200.0, 230.0, 0.4)]
SEGS = [_seg(0.0, 250.0, "大家晚上好今天我们来测试中文转写")]


def _project_root(tmp_path: Path, *, video: bool = False,
                  timeline: bool = True) -> Dict[str, Any]:
    """A repo-shaped project: data/processed/<live>/... plus a review package."""
    root = tmp_path / "project"
    live_dir = root / "data" / "processed" / LIVE
    live_dir.mkdir(parents=True, exist_ok=True)
    candidates = {"live_id": LIVE, "stream_duration": 1000.0, "window_size": 5.0,
                  "baseline": 4.0, "candidates": CANDS}
    candidates_path = live_dir / "candidates.json"
    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False),
                               encoding="utf-8")
    transcripts_path = live_dir / "transcripts.jsonl"
    transcripts_path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n"
                                        for s in SEGS), encoding="utf-8")
    highlights_path = live_dir / "highlights.json"
    highlights_path.write_text(json.dumps(
        {"candidate_count": len(CANDS),
         "candidates": score_candidates(CANDS, SEGS)}, ensure_ascii=False),
        encoding="utf-8")
    if timeline:
        rows = [{"start": i * 5.0, "end": i * 5.0 + 5.0, "count": (i % 4) * 3}
                for i in range(60)]
        (live_dir / "timeline_5s.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out_dir = root / ".review"
    prepare_review(candidates_path=candidates_path, out_dir=out_dir,
                   transcripts_path=transcripts_path,
                   highlights_path=highlights_path,
                   source_duration=600.0, live_id=LIVE,
                   transcript_provenance="model")
    video_path = None
    if video:
        video_path = tmp_path / "source.mp4"
        video_path.write_bytes(b"not a real video")
    return {"root": root, "live_dir": live_dir, "candidates": candidates_path,
            "transcripts": transcripts_path, "highlights": highlights_path,
            "review_json": review_paths(out_dir)["review_json"], "out": out_dir,
            "video": video_path}


# --- project discovery --------------------------------------------------------

def test_discover_reads_live_id_and_duration_from_the_review_package(tmp_path):
    built = _project_root(tmp_path)
    project = discover(built["root"])
    assert project.live_id == LIVE
    assert project.source_duration == 600.0
    assert project.review_json == built["review_json"]
    assert project.artifact_root == built["root"] / "data"
    assert project.has_video is False


def test_discover_uses_the_manifest_video_and_keeps_it_readable(tmp_path):
    built = _project_root(tmp_path, video=True)
    manifest = built["out"] / "extracted_selected"
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "manifest.json").write_text(
        json.dumps({"source_video": str(built["video"])}), encoding="utf-8")
    project = discover(built["root"])
    assert project.video == built["video"]
    assert project.has_video is True


def test_project_json_round_trip_stores_paths_relative_to_the_root(tmp_path):
    built = _project_root(tmp_path, video=True)
    video = built["root"] / "media" / "source.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    built["video"].rename(video)
    project = Project(root=built["root"], name="demo", live_id=LIVE,
                      video_path=str(video), review_dir=".review",
                      source_duration=600.0)
    path = save_project(project)
    assert path == built["root"] / "project.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["video_path"] == "media/source.mp4"
    reopened = load_project(built["root"])
    assert reopened.live_id == LIVE
    assert reopened.video == video


def test_a_video_outside_the_project_keeps_its_absolute_path(tmp_path):
    built = _project_root(tmp_path, video=True)
    project = Project(root=built["root"], live_id=LIVE, video_path=str(built["video"]))
    save_project(project)
    assert Path(load_project(built["root"]).video_path).is_absolute()


def test_discover_rejects_a_missing_folder(tmp_path):
    try:
        discover(tmp_path / "nope")
    except ProjectError as e:
        assert "not a folder" in str(e)
    else:
        raise AssertionError("a missing folder must not look like a project")


# --- analysis state -----------------------------------------------------------

def test_stage_states_report_artifacts_that_exist(tmp_path):
    built = _project_root(tmp_path)
    states = {s.key: s for s in stage_states(discover(built["root"]))}
    assert states["danmaku"].status == "partial"       # candidates yes, jsonl no
    assert states["asr"].status == "partial"
    assert states["highlights"].status == "done"
    assert states["review"].status.startswith("partial")
    assert "3 reviewable" in states["review"].detail
    assert states["export"].status == "pending"


def test_stage_states_count_review_decisions(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    review_store.set_decision(package, package.items[0].candidate_id, status="selected",
                              priority=1)
    review_store.set_decision(package, package.items[1].candidate_id, status="rejected")
    review_store.save(package)
    states = {s.key: s for s in stage_states(discover(built["root"]))}
    assert states["review"].detail.count("1 selected") == 1
    assert states["review"].detail.count("1 rejected") == 1
    assert states["review"].status == "partial"
    assert summarize([states["review"]]) == {"Review": "partial"}


def test_video_stage_is_partial_when_the_recorded_path_is_gone(tmp_path):
    built = _project_root(tmp_path, video=True)
    manifest = built["out"] / "extracted_selected"
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "manifest.json").write_text(
        json.dumps({"source_video": str(built["video"])}), encoding="utf-8")
    built["video"].unlink()
    states = {s.key: s for s in stage_states(discover(built["root"]))}
    assert states["video"].status == "partial"
    assert "missing" in states["video"].detail


# --- a recorded session read through the stage table ------------------------------

ROOM = "90000001"
SEG_LIVE = "gui-live-9"
#: Two closed segments on the session clock: 120 s then 180 s, so 300 s is recorded in total.
BOUNDS = [(0.0, 120.0), (120.0, 300.0)]
DANMAKU_KINDS = ["danmaku", "progress", "candidates"]
ASR_KINDS = ["asr_ranges", "transcripts", "asr_status"]


def _recorded_session(root: Path, *, name: str = "r1-20261001-090000") -> Path:
    """A finished two-segment recording session under ``root/recordings``, media and all."""
    folder = root / "recordings" / name
    segments = [Segment(index=index, path=f"segments/segment_{index:06d}.mkv",
                        duration_seconds=round(end - start, 3), status="complete",
                        analysis_status="analyzed", session_start=start, session_end=end,
                        session_time_basis="measured")
                for index, (start, end) in enumerate(BOUNDS)]
    RecordingManifest(
        path=folder / MANIFEST_NAME, room_id=ROOM, live_id=SEG_LIVE, segment_seconds=1200.0,
        started_at="2026-10-01T09:00:00+00:00", status="stopped", segments=segments,
        session_id="sess-gui-001", media_started_at="2026-10-01T09:00:00+00:00",
        session_time_base="session_seconds_since_media_start").save()
    for segment in segments:
        media = folder / segment.path
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"mkv")
    return folder


def _segment_key(index: int) -> str:
    return f"{SEG_LIVE}-seg{index:06d}"


def _write_artifacts(artifact_root: Path, key: str, kinds: List[str]) -> None:
    """Create the files one pipeline run leaves under ``processed/<key>``.

    The names come from the frozen stage registry rather than from literals here: what these
    tests pin is *which key* the table looks under, not where M2 puts a file.
    """
    for kind in kinds:
        path = artifact_path(artifact_root, key, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")


def test_the_stage_table_counts_a_recorded_session_by_segment(tmp_path):
    """A session folder is read as its segments -- media, analysis and all.

    The old reading could only say "no source media selected" and "no live id resolved for this
    folder" about a session with 300 s recorded and one segment fully analyzed, because a
    session's artifacts live one folder per segment under ``<live>-seg0000NN`` and the project
    names at most the session table's synthetic ``<live>-session`` key.
    """
    root = tmp_path / "project"
    folder = _recorded_session(root)
    _write_artifacts(root / "data", _segment_key(0), DANMAKU_KINDS + ["highlights"])

    states = {s.key: s for s in stage_states(Project(root=root))}

    video = states["video"]
    assert video.status == "done"
    assert video.detail_key == "stage_detail_video_segments"
    assert video.detail_args["segments"] == 2
    assert video.detail_args["duration"] == "300.0"
    assert {Path(entry["path"]) for entry in video.artifacts} == {
        folder / "segments" / f"segment_{index:06d}.mkv" for index in (0, 1)}
    assert all(entry["exists"] and entry["size"] for entry in video.artifacts)

    danmaku = states["danmaku"]
    assert danmaku.status == "partial"
    assert danmaku.detail_key == "stage_detail_artifact_segments"
    assert danmaku.detail_args == {"covered": 1, "segments": 2, "kinds": 3, "done": 3}
    assert sorted(entry["key"] for entry in danmaku.artifacts if entry["exists"]) == sorted(
        f"{kind} (seg000000)" for kind in DANMAKU_KINDS)
    assert not [s for s in states.values() if s.detail_key == "stage_detail_no_live_id"]


def test_a_session_with_every_segment_analyzed_reads_as_done(tmp_path):
    root = tmp_path / "project"
    _recorded_session(root)
    for index in (0, 1):
        _write_artifacts(root / "data", _segment_key(index),
                         DANMAKU_KINDS + ASR_KINDS + ["highlights"])

    states = {s.key: s for s in stage_states(Project(root=root))}
    assert states["danmaku"].status == "done"
    assert states["danmaku"].detail_key == "stage_detail_artifact_segments_all"
    assert states["asr"].status == "done"
    assert states["asr"].detail_args["covered"] == 2
    assert states["highlights"].status == "done"


def test_the_session_a_table_was_built_from_is_the_one_the_table_reads(tmp_path):
    """The loaded review names its own session, so the newest folder on disk does not win."""
    root = tmp_path / "project"
    older = _recorded_session(root, name="r1-20261001-090000")
    _recorded_session(root, name="r2-20261008-120000")
    package = older / "review"
    candidates = package / "session_candidates.json"
    candidates.parent.mkdir(parents=True, exist_ok=True)
    candidates.write_text("{}", encoding="utf-8")
    review_json = review_paths(package)["review_json"]
    review_json.write_text(json.dumps(
        {"schema_version": "1.2", "items": [],
         "source": {"candidates": str(candidates), "live_id": f"{SEG_LIVE}-session"}}),
        encoding="utf-8")

    project = Project(root=root, live_id=f"{SEG_LIVE}-session",
                      review_dir=str(Path("recordings") / older.name / "review"))
    assert Path(recording_session(project).folder) == older
    states = {s.key: s for s in stage_states(project)}
    assert Path(states["video"].detail_args["folder"]) == older
    assert states["review"].detail_key == "stage_detail_review_counts"


def test_a_session_label_is_not_quoted_as_an_artifact_folder(tmp_path):
    """``<live>-session`` is a table's label, not a directory anyone writes artifacts into."""
    root = tmp_path / "project"
    _recorded_session(root)
    states = {s.key: s
              for s in stage_states(Project(root=root, live_id=f"{SEG_LIVE}-session"))}

    assert all("-session" not in entry["path"]
               for state in states.values() for entry in state.artifacts)
    assert states["danmaku"].status == "pending"
    assert states["danmaku"].detail_key == "stage_detail_artifact_segments"
    assert states["export"].detail_key == "stage_detail_no_export"


def test_the_stage_table_shows_every_segment_run_verdict(tmp_path):
    """One user stage can be backed by several runs, and a failed segment is not hidden."""
    root = tmp_path / "project"
    _recorded_session(root)
    verdicts = {0: ("ok", "ok", []), 1: ("failed", "ok", ["ffmpeg exited 1"])}
    for index, (danmaku_status, highlight_status, warnings) in verdicts.items():
        key = _segment_key(index)
        doc = {"live_id": key, "stages": [
            {"name": "fetch", "status": "ok", "warnings": []},
            {"name": "analyze-danmaku", "status": danmaku_status, "warnings": warnings},
            {"name": "analyze-highlights", "status": highlight_status, "warnings": []}]}
        path = pipeline_status_path(root / "data", key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), encoding="utf-8")

    states = {s.key: s for s in stage_states(Project(root=root))}
    assert set(states["danmaku"].pipeline_status.split("/")) == {"ok", "failed"}
    assert states["danmaku"].warnings == ["ffmpeg exited 1"]
    assert states["highlights"].pipeline_status == "ok"


def test_a_whole_stream_project_keeps_the_single_key_reading(tmp_path):
    """Nothing about a folder that is not a recorded session changed its wording."""
    built = _project_root(tmp_path)
    project = discover(built["root"])
    states = {s.key: s for s in stage_states(project)}
    assert recording_session(project) is None
    assert states["highlights"].detail_key == "stage_detail_artifact_kinds"
    assert "artifact kinds present" in states["highlights"].detail


# --- review store -------------------------------------------------------------

def test_candidates_keep_machine_and_human_windows_apart(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    item = package.items[0]
    assert item.interval_source == "machine"
    assert (item.start, item.end) == (item.machine_start, item.machine_end)
    review_store.set_window(package, item.candidate_id, 105.5, 128.25)
    assert item.is_edited and item.interval_source == "human_adjusted"
    assert item.machine_start == 100.0 and item.machine_end == 130.0
    assert item.duration == 22.75
    assert package.schema_version == "1.2"


def test_saved_package_only_changes_review_blocks(tmp_path):
    built = _project_root(tmp_path)
    before = json.loads(built["review_json"].read_text(encoding="utf-8"))
    package = open_package(built["review_json"])
    item = package.items[0]
    review_store.set_decision(package, item.candidate_id, status="selected", priority=2,
                              notes="clear spike")
    review_store.set_window(package, item.candidate_id, 102.0, 125.0)
    review_store.save(package)
    after = json.loads(built["review_json"].read_text(encoding="utf-8"))

    def without_reviews(doc: Dict[str, Any]) -> Dict[str, Any]:
        clone = json.loads(json.dumps(doc))
        for entry in clone["items"]:
            entry.pop("review")
        return clone

    assert without_reviews(after) == without_reviews(before)
    assert after["schema_version"] == "1.2"
    written = after["items"][0]["review"]
    assert written["status"] == "selected" and written["priority"] == 2
    assert set(written["window"]) == {"start", "end", "edited_at"}


def test_decision_rules_are_enforced_before_any_write(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    cid = package.items[0].candidate_id
    assert review_store.set_decision(package, cid, status="selected", priority=3).priority == 3
    # A verdict other than 'selected' cannot keep a priority.
    assert review_store.set_decision(package, cid, status="maybe").priority is None
    for bad in ({"status": "chosen"}, {"unknown": 1}):
        try:
            review_store.set_decision(package, cid, **bad)
        except (ReviewStoreError, TypeError):
            pass
        else:
            raise AssertionError(f"{bad} should not be accepted")
    try:
        review_store.set_window(package, cid, 120.0, 110.0)
    except ReviewStoreError as e:
        assert "end" in str(e) or "starts" in str(e)
    try:
        review_store.set_window(package, cid, 100.0, 900.0)
    except ReviewStoreError as e:
        assert "beyond the available video" in str(e)
    assert package.dirty_ids == {cid}


def test_effective_windows_follow_the_human_priority_and_window(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    first, second = package.items[0], package.items[1]
    review_store.set_decision(package, first.candidate_id, status="selected", priority=2)
    review_store.set_decision(package, second.candidate_id, status="selected", priority=1)
    review_store.set_window(package, second.candidate_id, 5.0, 20.0)
    rows = review_store.effective_windows(package)
    assert [row["review_id"] for row in rows] == [second.review_id, first.review_id]
    assert rows[0]["interval_source"] == "human_adjusted"
    assert (rows[0]["start"], rows[0]["end"]) == (5.0, 20.0)
    assert (rows[0]["machine_start"], rows[0]["machine_end"]) == (0.0, 30.0)
    assert rows[1]["interval_source"] == "machine"


def test_reset_window_returns_to_the_machine_interval(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    item = package.items[0]
    review_store.set_window(package, item.candidate_id, 111.0, 121.0)
    review_store.reset_window(package, item.candidate_id)
    assert not item.is_edited and item.interval_source == "machine"
    assert item.human_start is None and item.edited_at is None


def test_apply_delegates_to_the_existing_review_engine(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    review_store.set_decision(package, package.items[0].candidate_id, status="selected",
                              priority=1)
    result = review_store.apply(package, candidates_path=built["candidates"])
    assert result["summary"]["selected"] == 1
    assert result["summary"]["human_adjusted_intervals"] == 0
    assert Path(result["_reviewed_path"]).exists()
    row = result["items"][0]
    assert row["interval_source"] == "machine"
    assert (row["start"], row["end"]) == (row["machine_start"], row["machine_end"])


def test_open_package_reports_structural_problems(tmp_path):
    bad = tmp_path / "review.json"
    bad.write_text(json.dumps({"schema_version": "1.2"}), encoding="utf-8")
    try:
        open_package(bad)
    except ReviewStoreError as e:
        assert "items" in str(e)
    try:
        open_package(tmp_path / "absent.json")
    except ReviewStoreError as e:
        assert "no review.json" in str(e)


def test_transcript_source_is_shared_not_copied(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    resolved = package.transcript_source(package.items[0])
    assert resolved and resolved["granularity"] == "range-level"
    assert package.transcript_source(package.items[0]) is resolved
    assert len(package.transcript_sources) == 1


# --- session ------------------------------------------------------------------

def test_session_open_refresh_and_profile(tmp_path):
    built = _project_root(tmp_path)
    session = Session()
    project = session.open_project(built["root"])
    assert project.live_id == LIVE
    assert len(session.candidates) == 3
    assert session.package_error is None
    profile = session.profile_for(session.candidates[0])
    assert profile is not None and profile.bin_seconds == 5.0
    assert profile.start < session.candidates[0].start
    assert session.candidates_path == built["candidates"]
    assert any(s.key == "review" for s in session.stages)


def test_session_survives_an_unreadable_package(tmp_path):
    root = tmp_path / "broken"
    package_dir = root / ".review"
    package_dir.mkdir(parents=True)
    (package_dir / "review.json").write_text("{not json", encoding="utf-8")
    session = Session()
    session.open_project(root)
    assert session.package is None
    assert session.package_error
    assert session.candidates == []


# --- danmaku series -----------------------------------------------------------

def test_timeline_prefers_the_window_the_candidates_were_built_with(tmp_path):
    built = _project_root(tmp_path)
    series = load_timeline(built["root"] / "data", LIVE)
    assert series is not None and series.window_seconds == 5.0
    assert series.baseline == 4.0
    profile = series.profile(100.0, 130.0, pad_seconds=10.0)
    assert profile.start == 90.0 and profile.end == 140.0
    assert len(profile.counts) == 10
    assert profile.total == sum(profile.counts)
    assert max(profile.levels()) == 1.0
    assert profile.peak_density == round(profile.peak / 5.0, 2)


def test_missing_timeline_is_reported_as_absent(tmp_path):
    assert load_timeline(tmp_path, "no-such-live") is None


# --- intervals ----------------------------------------------------------------

def test_source_and_clip_clocks_convert_both_ways():
    assert source_to_clip(4882.0, 4870.0) == 12.0
    assert clip_to_source(12.0, 4870.0) == 4882.0
    assert source_range_to_clip(4875.0, 4885.0, 4870.0) == (5.0, 15.0)
    try:
        source_to_clip(4860.0, 4870.0)
    except ValueError as e:
        assert "before" in str(e)
    else:
        raise AssertionError("a time before the clip start must raise")


# --- subtitles ----------------------------------------------------------------

def test_range_level_transcript_refuses_to_invent_cue_times(tmp_path):
    built = _project_root(tmp_path)
    package = open_package(built["review_json"])
    source = package.transcript_source(package.items[0])
    plan = RangeASRSubtitleProvider().plan(source, 100.0, 130.0)
    assert plan.available is False and plan.cues == []
    assert "range-level" in plan.reason
    assert "0.0–250.0 s" in plan.reason


def test_no_transcript_and_forced_alignment_are_also_honest():
    plan = RangeASRSubtitleProvider().plan(None, 0.0, 30.0)
    assert plan.available is False and "No transcript" in plan.reason
    forced = ForcedAlignSubtitleProvider().plan({"granularity": "timestamped"}, 0.0, 30.0)
    assert forced.available is False and "not implemented" in forced.reason
    assert NoSubtitleProvider().plan(None, 0.0, 30.0).available is False


def test_the_srt_sidecar_is_offered_and_the_two_tracks_the_writer_lacks_are_not():
    """Sidecar .srt is workable because the clipper writes it; burning and .ass are not."""
    modes = supported_modes()
    assert [m[0] for m in modes] == ["none", "burn_in", "srt", "ass"]
    assert [m[2] for m in modes] == [True, False, True, False]
    # The one workable subtitle track says what it actually times: the ASR range's own
    # boundaries, not cue times inferred from the text.
    srt = next(m for m in modes if m[0] == "srt")
    assert "range" in srt[3] and "not per-sentence" in srt[3]
    assert build_provider("asr-range").name == "asr-range"
    try:
        build_provider("whisper")
    except ValueError as e:
        assert "unknown subtitle provider" in str(e)


def test_timestamped_cues_can_move_onto_the_clip_clock():
    cue = SubtitleCue(start=4882.0, end=4886.0, text="你好", provenance="aligner")
    moved = cue.clip_relative(4870.0)
    assert (moved.start, moved.end) == (12.0, 16.0)
    assert moved.provenance == "aligner"
    try:
        SubtitleCue(start=5.0, end=5.0, text="x")
    except ValueError:
        pass
    else:
        raise AssertionError("a zero-length cue must not exist")


# --- settings -----------------------------------------------------------------

def test_settings_round_trip_and_ignore_unknown_keys(tmp_path):
    path = settings_path(tmp_path)
    settings = Settings()
    settings.set("media", "seek_step_seconds", 2.5)
    settings.set("subtitles", "mode", "none")
    save_settings(settings, path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["general"]["nonsense"] = 1
    raw["not-a-section"] = {"a": 1}
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.get("media", "seek_step_seconds") == 2.5
    assert "nonsense" not in loaded.sections["general"]
    assert "not-a-section" not in loaded.sections


def test_settings_reject_unknown_keys_and_paths_survive_corruption(tmp_path):
    settings = Settings()
    try:
        settings.set("media", "nope", 1)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown setting must not be accepted")
    path = settings_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("garbage", encoding="utf-8")
    assert load_settings(path).get("general", "recent_projects") == []


# --- the media tool a packaged build runs --------------------------------------

def test_running_from_source_has_nothing_bundled(monkeypatch):
    """The repository keeps no ffmpeg beside its interpreter, so nothing is preferred."""
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert app_folder() is None
    assert bundled_tool("ffmpeg") is None
    assert media_command(Settings(), "ffmpeg") == "ffmpeg"


def test_a_package_prefers_the_copy_it_shipped(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "OrangeBliveClip.exe"))
    (tmp_path / "ffmpeg.exe").write_bytes(b"stub")
    assert app_folder() == tmp_path.resolve()
    assert bundled_tool("ffmpeg") == str(tmp_path.resolve() / "ffmpeg.exe")
    assert media_command(Settings(), "ffmpeg") == str(tmp_path.resolve() / "ffmpeg.exe")


def test_a_package_without_the_tool_still_asks_for_it_by_name(tmp_path):
    assert bundled_tool("ffmpeg", root=tmp_path) is None
    assert media_command(Settings(), "ffmpeg", root=tmp_path) == "ffmpeg"


def test_a_path_somebody_typed_is_left_alone(tmp_path):
    (tmp_path / "ffmpeg.exe").write_bytes(b"stub")
    settings = Settings()
    settings.set("media", "ffmpeg", str(tmp_path.parent / "own" / "ffmpeg.exe"))
    assert media_command(settings, "ffmpeg", root=tmp_path) == \
        str(tmp_path.parent / "own" / "ffmpeg.exe")
    settings.set("media", "ffmpeg", "ffmpeg-8.0")     # a command, not the default word
    assert media_command(settings, "ffmpeg", root=tmp_path) == "ffmpeg-8.0"


def test_a_package_puts_its_own_folder_first_on_path(tmp_path, monkeypatch):
    """The in-process pipeline asks for ffmpeg by bare name, so the folder is what answers."""
    from app.gui.main import prefer_bundled_tools
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "OrangeBliveClip.exe"))
    monkeypatch.setenv("PATH", str(tmp_path.parent))
    (tmp_path / "ffmpeg.exe").write_bytes(b"stub")
    assert prefer_bundled_tools() == str(tmp_path.resolve())
    assert os.environ["PATH"].split(os.pathsep)[0] == str(tmp_path.resolve())
    # ``shutil.which`` hands back the PATHEXT spelling, which is uppercase on Windows.
    assert str(shutil.which("ffmpeg")).lower() == str(tmp_path.resolve() / "ffmpeg.exe").lower()


def test_a_source_run_leaves_the_environment_alone(monkeypatch):
    from app.gui.main import prefer_bundled_tools
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    before = os.environ.get("PATH", "")
    assert prefer_bundled_tools() is None
    assert os.environ.get("PATH", "") == before


def test_subtitle_mode_state_names_the_reason():
    settings = Settings()
    mode, label, workable, why = settings.subtitle_mode_state()
    assert (mode, workable) == ("none", True)
    settings.set("subtitles", "mode", "srt")
    mode, label, workable, why = settings.subtitle_mode_state()
    assert workable is True and "range" in why
    settings.set("subtitles", "mode", "burn_in")
    mode, label, workable, why = settings.subtitle_mode_state()
    assert workable is False and "sidecar" in why
    settings.set("subtitles", "mode", "nonsense")
    assert settings.subtitle_mode_state()[2] is False


# --- jobs ---------------------------------------------------------------------

class _Echo(Job):
    name = "echo"

    def __init__(self, steps: int = 3, sleep: float = 0.0,
                 fail: bool = False, cancel_at: int = 1) -> None:
        self.steps, self.sleep, self.fail, self.cancel_at = steps, sleep, fail, cancel_at

    def run(self, ctx) -> str:
        for index in range(self.steps):
            ctx.check_cancelled()
            ctx.progress(index / self.steps, f"step {index}")
            ctx.log(f"step {index}")
            if self.sleep:
                time.sleep(self.sleep)
        if self.fail:
            raise RuntimeError("boom")
        return "finished-value"


def _collect(job: Job, *, cancel_after: float = None) -> List[JobEvent]:
    events: List[JobEvent] = []
    runner = JobRunner(on_event=events.append)
    handle = runner.start(job)
    if cancel_after is not None:
        def cancel() -> None:
            time.sleep(cancel_after)
            handle.cancel()
        thread = threading.Thread(target=cancel, daemon=True)
        thread.start()
    assert handle.wait(10)
    return events


def test_job_events_cover_the_whole_lifecycle():
    events = _collect(_Echo())
    kinds = [e.kind for e in events]
    assert kinds[0] == "started" and kinds[-1] == "finished"
    assert kinds.count("progress") == 3 and kinds.count("log") == 3
    assert events[-1].result == "finished-value"
    # JobContext rounds progress to four decimals for the document.
    assert [e.progress for e in events if e.kind == "progress"] == [0.0, 0.3333, 0.6667]


def test_a_failing_job_reports_failed_without_killing_the_listener():
    seen: List[JobEvent] = []
    runner = JobRunner(on_event=lambda e: 1 / 0 if e.kind == "failed" else seen.append(e))
    assert runner.start(_Echo(fail=True)).wait(10)
    assert [e.kind for e in seen][0] == "started"       # the broken listener swallowed failed
    assert runner.active == []


def test_cancellation_ends_with_cancelled_not_finished():
    events = _collect(_Echo(steps=50, sleep=0.02), cancel_after=0.05)
    assert events[-1].kind == "cancelled"
    assert isinstance(JobCancelled("x"), RuntimeError)


def test_progress_outside_the_range_is_rejected():
    runner = JobRunner()
    handle = runner.start(_Echo(steps=1))
    assert handle.wait(10)
    try:
        handle.context.progress(1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("progress must be bounded to 0..1")


def test_status_line_renders_each_kind():
    assert status_line(JobEvent("progress", "cut", message="3 of 9",
                                progress=0.3333)) == "cut:  33.3% 3 of 9"
    assert status_line(JobEvent("failed", "cut", message="boom",
                                error="RuntimeError")) == "cut: failed -- RuntimeError"
    assert status_line(JobEvent("started", "cut")) == "cut: started"


def test_runner_tracks_active_jobs():
    runner = JobRunner()
    handle = runner.start(_Echo(steps=20, sleep=0.05))
    assert runner.active == ["echo"]
    handle.cancel()
    assert handle.wait(10)
    assert runner.active == []
