"""M4 manual-review workflow tests.

Covers the review package (review.json / review.md), the deduplicated transcript
sources a group of candidates shares, the reviewer adapters, the human-decision
model (status / priority / notes / optional adjusted window), resume and stale
detection, and the reviewed_highlights.json handoff. Everything runs on synthetic
artifacts in tmp_path -- no real video, no ASR, no M5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.highlights.review import (
    REVIEW_STATUSES,
    SCHEMA_VERSION,
    ReviewAdapter,
    ReviewError,
    ReviewResult,
    StaleReviewError,
    apply_review,
    build_review_adapter,
    candidate_id_of,
    detect_provenance,
    effective_interval,
    ManualReviewAdapter,
    prepare_review,
    render_markdown,
    review_paths,
)
from app.highlights.scorer import _transcript_in_range, score_candidates


# --- fixture helpers ---------------------------------------------------------

def _cand(start: float, end: float, score: float = 0.5,
          peak_count: int = 5, peak_ratio: float = 2.0,
          total_count: int = 10) -> Dict[str, Any]:
    return {
        "start": start, "end": end, "duration": round(end - start, 3),
        "score": score, "peak_count": peak_count,
        "peak_ratio": peak_ratio, "total_count": total_count,
    }


def _seg(start: float, end: float, text: str, range_id: str = "r0") -> Dict[str, Any]:
    return {"range_id": range_id, "start": start, "end": end, "index": 0, "text": text}


def _layout(tmp_path: Path, cands: List[dict], segs: List[dict],
            with_machine_rank: bool = True) -> Dict[str, Path]:
    """Write a standard ``processed/<live>/`` layout plus candidates/highlights."""
    live = "review-test-live"
    root = tmp_path / "processed" / live
    root.mkdir(parents=True, exist_ok=True)
    cpath = tmp_path / "candidates.json"
    cpath.write_text(json.dumps({"live_id": live, "stream_duration": 1000.0,
                                 "candidates": cands}, ensure_ascii=False),
                     encoding="utf-8")
    tpath = root / "transcripts.jsonl"
    tpath.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in segs) + "\n",
                     encoding="utf-8")
    paths = {"candidates": cpath, "transcripts": tpath, "root": tmp_path,
             "live_dir": root, "out": tmp_path / "review-package"}
    if with_machine_rank:
        hpath = tmp_path / "highlights.json"
        hpath.write_text(json.dumps(
            {"candidates": score_candidates(cands, segs)}, ensure_ascii=False),
            encoding="utf-8")
        paths["highlights"] = hpath
    return paths


def _prepare(paths: Dict[str, Path], **kw) -> Dict[str, Any]:
    return prepare_review(
        candidates_path=paths["candidates"],
        out_dir=paths["out"],
        transcripts_path=paths["transcripts"],
        highlights_path=paths.get("highlights"),
        transcript_provenance=kw.pop("transcript_provenance", "model"),
        **kw)


def _review_doc(paths: Dict[str, Path]) -> Dict[str, Any]:
    return json.loads(review_paths(paths["out"])["review_json"].read_text(encoding="utf-8"))


def _edit(paths: Dict[str, Path], decisions: Dict[str, Dict[str, Any]]) -> Dict[str, Path]:
    """Apply reviewer edits keyed by review_id, then save review.json."""
    doc = _review_doc(paths)
    by_rid = {it["review_id"]: it for it in doc["items"]}
    for rid, review in decisions.items():
        by_rid[rid]["review"] = {"status": "unreviewed", "priority": None,
                                 "notes": "", **review}
    paths["review_json"] = review_paths(paths["out"])["review_json"]
    paths["review_json"].write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    return paths


THREE = [_cand(0.0, 30.0, 0.8), _cand(100.0, 130.0, 0.6), _cand(200.0, 230.0, 0.55)]
THREE_SEGS = [_seg(0.0, 250.0, "大家晚上好今天我们来测试中文转写")]


# --- 1. package generation ---------------------------------------------------

def test_prepare_review_writes_the_three_files(tmp_path):
    """1. review.json + review.md exist and the JSON is machine-readable."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    res = _prepare(paths)
    p = review_paths(paths["out"])
    assert p["review_json"].exists() and p["review_md"].exists()
    doc = json.loads(p["review_json"].read_text(encoding="utf-8"))
    assert doc["schema_version"] == SCHEMA_VERSION
    assert doc["mode"] == "manual"
    assert res["summary"]["review_items"] == 3


def test_review_json_schema_shape(tmp_path):
    """7. every item carries the documented blocks; decisions start untouched."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    assert doc["status_values"] == list(REVIEW_STATUSES)
    assert doc["timebase"] == {
        "canonical": "stream_relative_seconds", "offset_seconds": None,
        "alignment": "unverified_partial", "source_duration": doc["timebase"]["source_duration"],
        "stream_duration": 1000.0, "coverage_ratio": doc["timebase"]["coverage_ratio"],
        "note": doc["timebase"]["note"],
    }
    for item in doc["items"]:
        assert set(item) >= {"review_id", "candidate_id", "candidate", "machine",
                             "evidence", "media", "review"}
        assert set(item["review"]) == {"status", "priority", "notes"}
        assert item["review"]["status"] == "unreviewed"
        assert item["review"]["priority"] is None
        assert set(item["evidence"]) == {"danmaku", "transcript"}


def test_items_are_ordered_by_machine_rank(tmp_path):
    """Presentation order follows machine rank, with rank kept as data."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    ranks = [it["machine"]["rank"] for it in _review_doc(paths)["items"]]
    assert ranks == sorted(ranks) == [1, 2, 3]


def test_rank_falls_back_to_burst_score_without_highlights(tmp_path):
    paths = _layout(tmp_path, THREE, THREE_SEGS, with_machine_rank=False)
    _prepare(paths)
    items = _review_doc(paths)["items"]
    assert [it["machine"]["rank"] for it in items] == [None, None, None]
    assert items[0]["machine"]["rank_source"] == "m2_burst_score"


# --- 2/3. eligibility and end-of-file ---------------------------------------

def test_only_candidates_within_the_source_are_reviewable(tmp_path):
    """2 + 3. windows past the available video are excluded, not silently kept."""
    cands = [_cand(0.0, 30.0), _cand(100.0, 130.0), _cand(500.0, 530.0)]
    paths = _layout(tmp_path, cands, [_seg(0.0, 200.0, "你好")])
    res = _prepare(paths, source_duration=400.0)
    doc = _review_doc(paths)
    assert res["summary"]["total_candidates"] == 3
    assert res["summary"]["review_items"] == 2
    assert res["summary"]["excluded_beyond_source_end"] == 1
    assert [e["candidate_id"] for e in doc["excluded"]] == ["500.000-530.000"]
    assert doc["excluded"][0]["reason"] == "beyond_source_end"
    assert all(it["media"]["within_source"] for it in doc["items"])
    assert "Not reviewable" in review_paths(paths["out"])["review_md"].read_text(
        encoding="utf-8")


def test_excluded_window_cannot_be_smuggled_into_the_handoff(tmp_path):
    """3. an end-of-file window is not reviewable, however it is edited in."""
    cands = [_cand(0.0, 30.0), _cand(500.0, 530.0)]
    paths = _layout(tmp_path, cands, [_seg(0.0, 100.0, "你好")])
    _prepare(paths, source_duration=400.0)
    p = review_paths(paths["out"])["review_json"]
    doc = _review_doc(paths)
    stolen = doc["excluded"][0]
    doc["items"].append({
        "review_id": "R099", "candidate_id": stolen["candidate_id"],
        "candidate": {"start": 500.0, "end": 530.0, "duration": 30.0},
        "machine": {"rank": None, "score": None, "rank_source": "m2_burst_score",
                    "score_breakdown": None},
        "evidence": {"danmaku": {"burst_score": 0.5, "peak_count": 1,
                                 "peak_ratio": 1.0, "total_count": 2},
                     "transcript": {"available": False}},
        "media": {"within_source": False, "source_duration": 400.0},
        "review": {"status": "selected", "priority": 1, "notes": ""},
    })
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "both as reviewable and excluded" in str(e) or "past the available video" in str(e)
    else:
        raise AssertionError("expected ReviewError on an end-of-file selection")


def test_without_a_source_duration_nothing_is_excluded(tmp_path):
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    res = prepare_review(candidates_path=paths["candidates"], out_dir=paths["out"],
                         transcripts_path=paths["transcripts"],
                         highlights_path=paths["highlights"],
                         transcript_provenance="model")
    assert res["summary"]["excluded_beyond_source_end"] == 0
    assert res["timebase"]["source_duration"] is None


# --- 4/5/6. transcript evidence ---------------------------------------------

def test_real_transcript_provenance_is_recorded(tmp_path):
    """4. provenance survives into the shared source and stays off the items."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths, transcript_provenance="model")
    doc = _review_doc(paths)
    assert doc["summary"]["transcript_provenance"] == "model"
    sources = {src["transcript_id"]: src for src in doc["transcript_sources"]}
    for item in doc["items"]:
        ref = item["evidence"]["transcript"]["transcript_ref"]
        assert sources[ref]["provenance"] == "model"


def test_missing_transcript_is_explicit(tmp_path):
    """5. no text is reported as unavailable, never as an empty real transcript."""
    paths = _layout(tmp_path, [_cand(0.0, 30.0)], [_seg(100.0, 130.0, "你好")])
    _prepare(paths)
    doc = _review_doc(paths)
    item = doc["items"][0]
    tx = item["evidence"]["transcript"]
    assert tx["available"] is False
    assert tx["provenance"] == "absent"
    assert tx["transcript_ref"] is None
    assert "text" not in tx and "source_ranges" not in tx
    # §10: an uncovered candidate must not create an empty transcript record.
    assert doc["transcript_sources"] == []
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    assert "Transcript:   unavailable" in md


def test_range_level_granularity_is_stated(tmp_path):
    """6. a 250 s ASR range backing a 30 s window must be visible as such."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    item = doc["items"][0]
    ref = item["evidence"]["transcript"]["transcript_ref"]
    source = {src["transcript_id"]: src for src in doc["transcript_sources"]}[ref]
    assert source["granularity"] == "range-level"
    assert item["candidate"]["end"] - item["candidate"]["start"] == 30.0
    assert source["source_ranges"] == [{"range_id": "r0", "start": 0.0, "end": 250.0}]
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    assert "range-level" in md
    assert "not only the candidate window" in md
    assert "not any single candidate window inside it" in md


def test_review_text_matches_the_scorers_own_text(tmp_path):
    """The reviewer sees the same string the machine scored, reached via the ref."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    segs = [json.loads(line) for line in
            paths["transcripts"].read_text(encoding="utf-8").splitlines() if line]
    doc = _review_doc(paths)
    sources = {src["transcript_id"]: src for src in doc["transcript_sources"]}
    for item in doc["items"]:
        expected = _transcript_in_range(item["candidate"]["start"],
                                        item["candidate"]["end"], segs)
        ref = item["evidence"]["transcript"]["transcript_ref"]
        assert sources[ref]["text"] == expected


def test_detect_provenance_uses_the_standard_layout(tmp_path):
    """Provenance is classified, not hard-coded, for processed/<live>/ layout."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    # Text present but no M3 status to judge it by: the classifier refuses to guess.
    assert detect_provenance(paths["transcripts"]) == "unknown"
    status = paths["live_dir"] / "asr_status.json"
    status.write_text(json.dumps(
        {"ranges": {"r0": {"status": "done", "backend": "qwen3-asr"}}}),
        encoding="utf-8")
    assert detect_provenance(paths["transcripts"]) == "model"
    # A placeholder set must be labelled as such, so the reviewer cannot mistake
    # it for real speech evidence.
    status.write_text(json.dumps(
        {"ranges": {"r0": {"status": "done", "backend": "fake"}}}),
        encoding="utf-8")
    assert detect_provenance(paths["transcripts"]) == "placeholder"
    assert detect_provenance(None) == "absent"


# --- 8/9/10. the human decision model ---------------------------------------

def test_all_human_statuses_are_accepted(tmp_path):
    """8. selected / maybe / rejected all validate; only selected reaches M5."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1},
                  "R002": {"status": "maybe", "priority": 2},
                  "R003": {"status": "rejected"}})
    res = apply_review(review_paths(paths["out"])["review_json"])
    assert res["summary"] == {"reviewed_items": 3, "selected": 1, "maybe": 1,
                              "rejected": 1, "unreviewed": 0,
                              "human_adjusted_intervals": 0}


def test_human_priority_is_independent_of_machine_rank(tmp_path):
    """9. a low-ranked window can be priority 1 and a top-ranked one rejected."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    assert [it["machine"]["rank"] for it in doc["items"]] == [1, 2, 3]
    _edit(paths, {"R001": {"status": "rejected"},
                  "R003": {"status": "selected", "priority": 1,
                           "notes": "主播突然反应，弹幕明显爆发"},
                  "R002": {"status": "selected", "priority": 2}})
    res = apply_review(review_paths(paths["out"])["review_json"])
    assert [(i["human_priority"], i["machine_rank"]) for i in res["items"]] == [(1, 3), (2, 2)]
    assert res["items"][0]["human_notes"] == "主播突然反应，弹幕明显爆发"


def test_machine_rank_and_score_survive_the_round_trip(tmp_path):
    """17. human decisions never rewrite machine evidence."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    machine_before = {it["candidate_id"]: it["machine"] for it in _review_doc(paths)["items"]}
    _edit(paths, {"R001": {"status": "rejected"},
                  "R002": {"status": "selected", "priority": 1}})
    res = apply_review(review_paths(paths["out"])["review_json"])
    doc = _review_doc(paths)
    assert {it["candidate_id"]: it["machine"] for it in doc["items"]} == machine_before
    for row in res["items"]:
        assert row["machine_rank"] == machine_before[row["candidate_id"]]["rank"]
        assert row["machine_score"] == machine_before[row["candidate_id"]]["score"]


# --- 11/12/16/18. validation and rejection ----------------------------------

def test_unknown_candidate_id_is_rejected(tmp_path):
    """11. an edit that invents a window cannot be applied."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    doc["items"][0]["candidate_id"] = "9999.000-10029.000"
    doc["items"][0]["review"] = {"status": "selected", "priority": 1, "notes": ""}
    review_paths(paths["out"])["review_json"].write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(review_paths(paths["out"])["review_json"],
                     candidates_path=paths["candidates"])
    except ReviewError as e:
        assert "not present in the candidate source" in str(e)
    else:
        raise AssertionError("expected ReviewError on an unknown candidate id")


def test_stale_review_is_detected_on_apply(tmp_path):
    """12. decisions are never applied to a changed candidate set."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1}})
    cands = THREE + [_cand(300.0, 330.0)]
    paths["candidates"].write_text(json.dumps(
        {"live_id": "review-test-live", "stream_duration": 1000.0, "candidates": cands},
        ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(review_paths(paths["out"])["review_json"],
                     candidates_path=paths["candidates"])
    except StaleReviewError:
        return
    raise AssertionError("expected StaleReviewError")


def test_duplicate_human_priority_is_rejected(tmp_path):
    """16. two items claiming the same priority conflict; nothing is auto-fixed."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1},
                  "R002": {"status": "selected", "priority": 1}})
    try:
        apply_review(review_paths(paths["out"])["review_json"])
    except ReviewError as e:
        assert "duplicate human priority" in str(e)
    else:
        raise AssertionError("expected ReviewError on duplicate priority")


def test_malformed_review_blocks_are_rejected(tmp_path):
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    p = review_paths(paths["out"])["review_json"]
    doc = _review_doc(paths)
    doc["items"][0]["review"]["status"] = "definitely"
    doc["items"][1]["review"] = {"status": "selected", "priority": 0}
    doc["items"][2]["review"] = {"status": "selected", "priority": None}
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        message = str(e)
        assert "unknown review status" in message
        assert "positive int" in message
        assert "need a human priority" in message
    else:
        raise AssertionError("expected ReviewError on malformed review blocks")


def test_bad_timing_and_schema_version_are_rejected(tmp_path):
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    p = review_paths(paths["out"])["review_json"]
    doc = _review_doc(paths)
    doc["items"][0]["candidate"]["duration"] = 999.0
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "does not match end-start" in str(e)
    else:
        raise AssertionError("expected ReviewError on inconsistent duration")

    doc = _review_doc(paths)
    doc["schema_version"] = "0.9"
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "unsupported schema_version" in str(e)
    else:
        raise AssertionError("expected ReviewError on unknown schema version")


def test_rejected_and_unreviewed_items_stay_out_of_the_handoff(tmp_path):
    """15. only selected items are handed to the future M5 step."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1},
                  "R002": {"status": "rejected"},
                  "R003": {"status": "maybe", "priority": 3}})
    res = apply_review(review_paths(paths["out"])["review_json"])
    assert [i["candidate_id"] for i in res["items"]] == [candidate_id_of(THREE[0])]
    assert all(i["human_status"] == "selected" for i in res["items"])
    out = Path(res["_reviewed_path"])
    assert out.name == "reviewed_highlights.json"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["mode"] == "manual" and saved["summary"]["selected"] == 1


# --- 13. resume --------------------------------------------------------------

def test_rerun_preserves_existing_decisions(tmp_path):
    """13. regenerating the package keeps status/priority/notes for the same windows."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R002": {"status": "selected", "priority": 1, "notes": "keep me"}})
    res = _prepare(paths)
    assert res["summary"]["review_decisions_carried_over"] == 3
    doc = _review_doc(paths)
    edited = [it for it in doc["items"] if it["candidate_id"] == candidate_id_of(THREE[1])]
    assert edited[0]["review"]["status"] == "selected"
    assert edited[0]["review"]["priority"] == 1
    assert edited[0]["review"]["notes"] == "keep me"


def test_rerun_after_candidate_change_refuses_to_reuse_decisions(tmp_path):
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1}})
    cands = THREE + [_cand(300.0, 330.0)]
    paths["candidates"].write_text(json.dumps(
        {"live_id": "review-test-live", "stream_duration": 1000.0, "candidates": cands},
        ensure_ascii=False), encoding="utf-8")
    try:
        prepare_review(candidates_path=paths["candidates"], out_dir=paths["out"],
                       transcripts_path=paths["transcripts"],
                       transcript_provenance="model")
    except StaleReviewError:
        return
    raise AssertionError("expected StaleReviewError when candidates changed")


# --- 14/18/19. adapters -------------------------------------------------------

def test_manual_review_adapter_reads_the_human_block(tmp_path):
    """18. the manual adapter only reports what the reviewer already wrote."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 4, "notes": "n"}})
    adapter = build_review_adapter("manual")
    assert isinstance(adapter, ManualReviewAdapter)
    assert isinstance(adapter, ReviewAdapter)

    doc = _review_doc(paths)
    by_rid = {it["review_id"]: it for it in doc["items"]}
    assert adapter.review(by_rid["R001"]) == ReviewResult(
        status="selected", priority=4, notes="n")
    untouched = [it for it in doc["items"] if it["review_id"] != "R001"][0]
    assert adapter.review(untouched) == ReviewResult(status="unreviewed")


def test_unreviewed_item_defaults_to_unreviewed_result():
    assert ManualReviewAdapter().review({}) == ReviewResult(status="unreviewed")
    assert ReviewResult(status="maybe", priority=2).to_dict() == {
        "status": "maybe", "priority": 2, "notes": ""}


def test_no_llm_reviewer_is_implemented():
    """19. the interface is reserved; no model-backed reviewer exists."""
    import app.highlights.review as review_mod

    assert issubclass(ManualReviewAdapter, ReviewAdapter)
    assert not any("llm" in name.lower() for name in dir(review_mod)
                   if isinstance(getattr(review_mod, name, None), type))
    for name in dir(review_mod):
        obj = getattr(review_mod, name)
        if isinstance(obj, type) and issubclass(obj, ReviewAdapter):
            assert obj.name != "llm"
    try:
        build_review_adapter("llm")
    except ValueError as e:
        assert "only 'manual' is implemented" in str(e)
    else:
        raise AssertionError("expected an unknown adapter to raise")


def test_markdown_is_readable_without_raw_json(tmp_path):
    """review.md shows timing, evidence, real text and blank decision fields."""
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    _prepare(paths)
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    for needle in ("## R001", "Machine rank:", "Machine score:", "Danmaku:",
                   "ASR source range:", "Transcript granularity:",
                   "大家晚上好今天我们来测试中文转写", "Human decision:",
                   "Human priority:", "Human notes:", "-" * 60):
        assert needle in md
    assert "00:00:00 -> 00:00:30" in md


# --- 24. transcript deduplication -------------------------------------------

SHARED_TEXT = "主播开始唱林宥嘉的《说谎》，弹幕跟着节奏刷屏"
SHARED = [_cand(100.0, 130.0, 0.8), _cand(200.0, 230.0, 0.6), _cand(300.0, 330.0, 0.4)]
SHARED_SEGS = [_seg(0.0, 800.0, SHARED_TEXT, range_id="r0013")]


def _sources_by_id(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {src["transcript_id"]: src for src in doc["transcript_sources"]}


def test_shared_transcript_is_stored_once(tmp_path):
    """1 + 2. three candidates on one range produce one source with one id."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    res = _prepare(paths)
    doc = _review_doc(paths)
    assert len(doc["transcript_sources"]) == 1
    assert [it["evidence"]["transcript"]["transcript_ref"] for it in doc["items"]] \
           == ["T001", "T001", "T001"]
    assert res["summary"]["transcript_sources"] == 1
    assert res["summary"]["transcript_backed"] == 3


def test_review_json_contains_the_text_only_once(tmp_path):
    """3. the transcript body appears exactly once in the serialized document."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    raw = review_paths(paths["out"])["review_json"].read_text(encoding="utf-8")
    assert raw.count(SHARED_TEXT) == 1
    doc = _review_doc(paths)
    for item in doc["items"]:
        assert "text" not in item["evidence"]["transcript"]


def test_distinct_source_ranges_keep_distinct_ids(tmp_path):
    """4. identity comes from the ASR range, not from the text."""
    cands = [_cand(10.0, 40.0, 0.8), _cand(100.0, 130.0, 0.6)]
    segs = [_seg(0.0, 50.0, "你好世界", range_id="r0001"),
            _seg(90.0, 140.0, "再见朋友", range_id="r0002")]
    paths = _layout(tmp_path, cands, segs)
    _prepare(paths)
    doc = _review_doc(paths)
    assert len(doc["transcript_sources"]) == 2
    refs = [it["evidence"]["transcript"]["transcript_ref"] for it in doc["items"]]
    assert refs == ["T001", "T002"]            # chronological by source range
    ids = sorted((src["source_ranges"][0]["range_id"] for src in doc["transcript_sources"]))
    assert ids == ["r0001", "r0002"]


def test_identical_text_from_different_ranges_is_not_merged(tmp_path):
    """5. equal text is not equal evidence -- the two ranges stay separate sources."""
    cands = [_cand(10.0, 40.0, 0.8), _cand(100.0, 130.0, 0.6)]
    segs = [_seg(0.0, 50.0, "哈哈哈", range_id="r0001"),
            _seg(90.0, 140.0, "哈哈哈", range_id="r0009")]
    paths = _layout(tmp_path, cands, segs)
    _prepare(paths)
    doc = _review_doc(paths)
    assert len(doc["transcript_sources"]) == 2
    assert [src["text"] for src in doc["transcript_sources"]] == ["哈哈哈", "哈哈哈"]
    assert {src["transcript_id"] for src in doc["transcript_sources"]} == {"T001", "T002"}
    refs = [it["evidence"]["transcript"]["transcript_ref"] for it in doc["items"]]
    assert refs == ["T001", "T002"]
    # Two separate sources means the text is physically stored twice, once per range.
    raw = review_paths(paths["out"])["review_json"].read_text(encoding="utf-8")
    assert raw.count("哈哈哈") == 2


def test_candidate_covering_two_ranges_is_its_own_source(tmp_path):
    """A different *set* of contributing ranges is a different source."""
    cands = [_cand(10.0, 40.0, 0.8), _cand(10.0, 130.0, 0.6)]
    segs = [_seg(0.0, 50.0, "第一段内容", range_id="r0001"),
            _seg(90.0, 140.0, "第二段内容", range_id="r0002")]
    paths = _layout(tmp_path, cands, segs)
    _prepare(paths)
    doc = _review_doc(paths)
    sources = _sources_by_id(doc)
    # One source for the window that only reaches r0001, a second for the wider
    # window that concatenates both ranges -- different contributing sets.
    assert len(doc["transcript_sources"]) == 2
    spans = {tuple(r["range_id"] for r in src["source_ranges"])
             for src in doc["transcript_sources"]}
    assert spans == {("r0001",), ("r0001", "r0002")}
    assert sources["T002"]["text"] == "第一段内容 第二段内容"
    refs = [it["evidence"]["transcript"]["transcript_ref"] for it in doc["items"]]
    assert refs == ["T001", "T002"]


def test_markdown_prints_shared_transcript_once(tmp_path):
    """6 + 7. one transcript section per source; candidates point at the id."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    assert md.count(SHARED_TEXT) == 1
    assert "## Transcript T001" in md
    assert "# Transcript sources" in md and "# Review candidates" in md
    for rid in ("## R001", "## R002", "## R003"):
        assert rid in md
    assert md.count("Transcript:   T001") == 3
    assert "shared by 3 candidates" in md
    assert "full text is in \"Transcript sources\" above" in md
    assert "Source range:   r0013 0.0-800.0s" in md
    assert "Used by:        3 candidates (R001, R002, R003)" in md
    # §11: deduplication must not imply tighter attribution.
    assert "not any single candidate window inside it" in md


def test_markdown_order_is_transcripts_then_candidates(tmp_path):
    """8. transcript sections precede the candidates that reference them."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    assert md.index("# Transcript sources") < md.index("## Transcript T001") \
           < md.index("# Review candidates") < md.index("## R001")
    ranks = [line for line in md.splitlines() if line.startswith("Machine rank:")]
    assert [r.split()[2] for r in ranks] == ["1", "2", "3"]


def test_unavailable_candidates_reference_nothing(tmp_path):
    """9 + 10. missing text stays explicit and carries no transcript record."""
    cands = [_cand(0.0, 30.0, 0.9), _cand(400.0, 430.0, 0.3)]
    paths = _layout(tmp_path, cands, [_seg(0.0, 60.0, SHARED_TEXT, range_id="r0001")])
    res = _prepare(paths)
    doc = _review_doc(paths)
    refs = [it["evidence"]["transcript"].get("transcript_ref") for it in doc["items"]]
    assert refs == ["T001", None]
    assert res["summary"]["transcript_sources"] == 1
    assert res["summary"]["transcript_unavailable"] == 1
    md = review_paths(paths["out"])["review_md"].read_text(encoding="utf-8")
    assert md.count(SHARED_TEXT) == 1
    assert "Transcript:   unavailable" in md


def test_apply_review_resolves_refs_without_copying_text(tmp_path):
    """11 + 14. the handoff keeps evidence and refs, never the transcript body."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1},
                  "R002": {"status": "rejected"},
                  "R003": {"status": "maybe", "priority": 2}})
    res = apply_review(review_paths(paths["out"])["review_json"])
    assert res["summary"] == {"reviewed_items": 3, "selected": 1, "maybe": 1,
                              "rejected": 1, "unreviewed": 0,
                              "human_adjusted_intervals": 0}
    row = res["items"][0]
    assert row["interval_source"] == "machine"
    assert (row["start"], row["end"]) == (row["machine_start"], row["machine_end"])
    tx = row["evidence"]["transcript"]
    assert tx["transcript_ref"] == "T001"
    assert tx["granularity"] == "range-level"
    assert tx["source_ranges"] == [{"range_id": "r0013", "start": 0.0, "end": 800.0}]
    assert tx["text_in"] == "review.json:transcript_sources"
    saved = Path(res["_reviewed_path"]).read_text(encoding="utf-8")
    assert SHARED_TEXT not in saved


def test_transcript_ids_are_stable_across_reruns(tmp_path):
    """12. reruns keep both the human decisions and the ids they point at."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    before = {it["review_id"]: it["evidence"]["transcript"]["transcript_ref"]
              for it in _review_doc(paths)["items"]}
    _edit(paths, {"R002": {"status": "selected", "priority": 1, "notes": "keep me"}})
    res = _prepare(paths)
    doc = _review_doc(paths)
    assert res["summary"]["review_decisions_carried_over"] == 3
    after = {it["review_id"]: it["evidence"]["transcript"]["transcript_ref"]
             for it in doc["items"]}
    assert after == before
    edited = [it for it in doc["items"] if it["review_id"] == "R002"][0]
    assert edited["review"] == {"status": "selected", "priority": 1, "notes": "keep me"}


def test_embedded_transcript_text_is_rejected(tmp_path):
    """A reviewer pasting text back into an item is told, not accommodated."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    doc["items"][0]["evidence"]["transcript"]["text"] = SHARED_TEXT
    p = review_paths(paths["out"])["review_json"]
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "transcript text is embedded" in str(e)
    else:
        raise AssertionError("expected ReviewError on embedded transcript text")


def test_unknown_or_missing_transcript_ref_is_rejected(tmp_path):
    """§12: references are validated against the source table."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    p = review_paths(paths["out"])["review_json"]

    doc = _review_doc(paths)
    doc["items"][0]["evidence"]["transcript"]["transcript_ref"] = "T099"
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "not a known transcript source" in str(e)
    else:
        raise AssertionError("expected ReviewError on an unknown transcript_ref")

    doc = _review_doc(paths)
    del doc["items"][1]["evidence"]["transcript"]["transcript_ref"]
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "no transcript_ref" in str(e)
    else:
        raise AssertionError("expected ReviewError on a missing transcript_ref")


def test_duplicated_transcript_source_is_rejected(tmp_path):
    """§12: the same ranges may not be stored twice under different ids."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    clone = json.loads(json.dumps(doc["transcript_sources"][0], ensure_ascii=False))
    clone["transcript_id"] = "T002"
    doc["transcript_sources"].append(clone)
    p = review_paths(paths["out"])["review_json"]
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "a transcript must be stored once" in str(e)
    else:
        raise AssertionError("expected ReviewError on a duplicated transcript source")


def test_legacy_1_0_package_is_not_silently_reinterpreted(tmp_path):
    """§14: 1.0 fails with an upgrade instruction; regeneration still carries over."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1, "notes": "old round"}})
    doc = _review_doc(paths)
    for item in doc["items"]:
        item["evidence"]["transcript"] = {
            "available": True, "provenance": "model", "granularity": "range-level",
            "source_ranges": [{"range_id": "r0013", "start": 0.0, "end": 800.0}],
            "text": SHARED_TEXT,
        }
    doc["schema_version"] = "1.0"
    doc.pop("transcript_sources", None)
    p = review_paths(paths["out"])["review_json"]
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    try:
        apply_review(p)
    except ReviewError as e:
        assert "schema 1.0" in str(e) and "prepare-review" in str(e)
    else:
        raise AssertionError("expected ReviewError on a 1.0 package")

    res = _prepare(paths)                       # upgrade path: carry decisions across
    assert res["schema_version"] == SCHEMA_VERSION
    assert res["summary"]["review_decisions_carried_over"] == 3
    upgraded = _review_doc(paths)
    assert upgraded["items"][0]["review"] == {"status": "selected", "priority": 1,
                                              "notes": "old round"}
    assert upgraded["items"][0]["evidence"]["transcript"]["transcript_ref"] == "T001"




# --- CLI wiring -------------------------------------------------------------

def test_cli_prepare_review_defaults():
    from app.cli.main import build_parser
    args = build_parser().parse_args(
        ["prepare-review", "--candidates", "c.json", "--out-dir", "rev"])
    assert args.command == "prepare-review"
    assert args.transcripts is None and args.highlights is None
    assert args.video is None and args.duration is None and args.provenance is None
    apply_args = build_parser().parse_args(["apply-review", "--review-file", "r.json"])
    assert apply_args.command == "apply-review"
    assert apply_args.candidates is None and apply_args.out is None


def test_cli_prepare_then_apply(tmp_path, capsys):
    from app.cli.main import main
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    rc = main(["prepare-review",
               "--candidates", str(paths["candidates"]),
               "--transcripts", str(paths["transcripts"]),
               "--highlights", str(paths["highlights"]),
               "--duration", "400",
               "--provenance", "model",
               "--out-dir", str(paths["out"])])
    assert rc == 0
    out = capsys.readouterr().out
    assert "review json:" in out and "review md:" in out
    p = review_paths(paths["out"])
    assert p["review_json"].exists() and p["review_md"].exists()

    _edit(paths, {"R002": {"status": "selected", "priority": 1, "notes": "clip it"}})
    rc = main(["apply-review", "--review-file", str(p["review_json"]),
               "--candidates", str(paths["candidates"])])
    assert rc == 0
    assert "selected: 1" in capsys.readouterr().out
    saved = json.loads((paths["out"] / "reviewed_highlights.json")
                       .read_text(encoding="utf-8"))
    assert saved["items"][0]["candidate_id"] == candidate_id_of(THREE[1])
    assert saved["items"][0]["human_notes"] == "clip it"


def test_cli_prepare_review_stale_exits_2(tmp_path, capsys):
    from app.cli.main import main
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    main(["prepare-review", "--candidates", str(paths["candidates"]),
          "--transcripts", str(paths["transcripts"]),
          "--out-dir", str(paths["out"]), "--provenance", "model"])
    paths["candidates"].write_text(json.dumps(
        {"live_id": "review-test-live", "candidates": THREE + [_cand(300.0, 330.0)]}),
        encoding="utf-8")
    rc = main(["prepare-review", "--candidates", str(paths["candidates"]),
               "--transcripts", str(paths["transcripts"]),
               "--out-dir", str(paths["out"]), "--provenance", "model"])
    assert rc == 2
    assert "different candidate file" in capsys.readouterr().err


def test_cli_apply_review_invalid_edits_exit_2(tmp_path, capsys):
    from app.cli.main import main
    paths = _layout(tmp_path, THREE, THREE_SEGS)
    main(["prepare-review", "--candidates", str(paths["candidates"]),
          "--transcripts", str(paths["transcripts"]),
          "--highlights", str(paths["highlights"]),
          "--out-dir", str(paths["out"]), "--provenance", "model"])
    _edit(paths, {"R001": {"status": "selected"}, "R002": {"status": "selected"}})
    rc = main(["apply-review", "--review-file",
               str(review_paths(paths["out"])["review_json"])])
    assert rc == 2
    assert "need a human priority" in capsys.readouterr().err


# --- 15. human-adjusted intervals (schema 1.2) --------------------------------

def test_unedited_items_report_the_machine_interval(tmp_path):
    """A package nobody re-timed keeps the plain review block and machine window."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    doc = _review_doc(paths)
    assert doc["schema_version"] == "1.2"
    assert set(doc["items"][0]["review"]) == {"status", "priority", "notes"}
    _edit(paths, {"R001": {"status": "selected", "priority": 1}})
    row = apply_review(review_paths(paths["out"])["review_json"])["items"][0]
    assert row["interval_source"] == "machine"
    assert (row["start"], row["end"], row["duration"]) == (100.0, 130.0, 30.0)
    assert (row["machine_start"], row["machine_end"]) == (100.0, 130.0)
    assert row["edited_at"] is None


def test_human_window_replaces_the_cut_but_not_the_candidate(tmp_path):
    """10. an edit is stored beside the machine window, never over it."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths, source_duration=800.0)
    _edit(paths, {"R001": {"status": "selected", "priority": 1,
                           "window": {"start": 105.5, "end": 128.25,
                                      "edited_at": "2026-10-03T00:00:00+00:00"}}})
    item = [it for it in _review_doc(paths)["items"] if it["review_id"] == "R001"][0]
    assert (item["candidate"]["start"], item["candidate"]["end"],
            item["candidate"]["duration"]) == (100.0, 130.0, 30.0)
    res = apply_review(review_paths(paths["out"])["review_json"])
    row = res["items"][0]
    assert row["interval_source"] == "human_adjusted"
    assert (row["start"], row["end"], row["duration"]) == (105.5, 128.25, 22.75)
    assert (row["machine_start"], row["machine_end"]) == (100.0, 130.0)
    assert row["edited_at"] == "2026-10-03T00:00:00+00:00"
    assert res["summary"]["human_adjusted_intervals"] == 1


def test_edited_window_survives_regeneration(tmp_path):
    """14. carry-over follows the candidate id, so a re-timed window is not lost."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths, source_duration=800.0)
    _edit(paths, {"R001": {"status": "selected", "priority": 1, "notes": "tightened",
                           "window": {"start": 105.5, "end": 128.25}}})
    res = _prepare(paths, source_duration=800.0)
    assert res["summary"]["review_decisions_carried_over"] == 3
    item = [it for it in _review_doc(paths)["items"] if it["review_id"] == "R001"][0]
    assert item["review"]["window"] == {"start": 105.5, "end": 128.25,
                                        "edited_at": None}
    assert item["review"]["notes"] == "tightened"
    handoff = apply_review(review_paths(paths["out"])["review_json"])
    assert handoff["items"][0]["start"] == 105.5


def test_invalid_human_windows_are_rejected_not_repaired(tmp_path):
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths, source_duration=800.0)
    p = review_paths(paths["out"])["review_json"]
    cases = [
        ({"start": 200.0, "end": 150.0}, "not after start"),
        ({"start": 700.0, "end": 900.0}, "beyond the available video"),
        ({"start": "abc", "end": 130.0}, "numeric"),
        ({"start": 105.0}, "numeric"),
        ("105.0-128.0", "must be an object"),
    ]
    for window, needle in cases:
        doc = _review_doc(paths)
        doc["items"][0]["review"] = {"status": "selected", "priority": 1,
                                     "window": window}
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        try:
            apply_review(p)
        except ReviewError as e:
            assert needle in str(e), f"{window!r}: {e}"
        else:
            raise AssertionError(f"expected ReviewError for window {window!r}")


def test_schema_1_1_package_still_applies(tmp_path):
    """The 1.2 bump leaves packages reviewed under 1.1 usable and unedited."""
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths)
    _edit(paths, {"R001": {"status": "selected", "priority": 1}})
    doc = _review_doc(paths)
    doc["schema_version"] = "1.1"
    p = review_paths(paths["out"])["review_json"]
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    res = apply_review(p)
    assert res["schema_version"] == "1.1"
    assert res["items"][0]["interval_source"] == "machine"


def test_markdown_and_effective_interval_show_both_windows(tmp_path):
    paths = _layout(tmp_path, SHARED, SHARED_SEGS)
    _prepare(paths, source_duration=800.0)
    _edit(paths, {"R001": {"status": "selected", "priority": 1,
                           "window": {"start": 105.5, "end": 128.25}}})
    item = [it for it in _review_doc(paths)["items"] if it["review_id"] == "R001"][0]
    interval = effective_interval(item)
    assert interval["interval_source"] == "human_adjusted"
    assert (interval["machine_start"], interval["start"]) == (100.0, 105.5)
    md = render_markdown(_review_doc(paths))
    assert "Machine window: 100.0 -> 130.0" in md
    assert "Human window: 105.500 -> 128.250" in md
    assert "this is what M5 cuts" in md
    assert len([l for l in md.splitlines() if l.startswith("Machine rank:")]) == 3


if __name__ == "__main__":
    from helpers import run_standalone
    raise SystemExit(run_standalone(__dict__))
