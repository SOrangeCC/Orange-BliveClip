"""Normalize tests: text extraction, relative_time, actor resolution, tolerances."""

from __future__ import annotations

from helpers import load_fixture, run_standalone
from app.danmaku.models import Actor
from app.danmaku.normalize import extract_text, normalize_page
from app.danmaku.parser import parse_page


def _page(name="danmaku_page_offset0.json"):
    return parse_page(load_fixture(name))


def test_text_extraction_by_payload_kind():
    page = _page()
    emoji_index = {i: e for i, e in enumerate(page.room_emojis)}

    # kind 1 -> rawText
    assert extract_text(page.records[3], emoji_index) == "11111"
    # kind 9 -> text
    assert extract_text(page.records[0], emoji_index) == "来自 tester-1"
    # kind 2 -> room emoji name
    assert extract_text(page.records[2], emoji_index) == "test-emoji_[room-hum]"
    # kind 0 (no payload) -> empty
    assert extract_text(page.records[5], emoji_index) == ""


def test_normalize_actor_resolved_from_current_page_only():
    page = _page()
    out = normalize_page(page, live_id="LIVE", page_offset=0, live_start_ms=1_786_273_700_000)
    # record[3] has actorId=1 -> actors[1] = tester-2
    rec = out[3]
    assert rec.actor is not None
    assert rec.actor.name == "tester-2"
    assert rec.actor_id == 1
    # record[0] has no actorId -> actor None
    assert out[0].actor is None
    assert out[0].actor_id is None
    # uploadAccountId preserved and distinct from actor
    assert rec.upload_account_id == 12


def test_relative_time_computed():
    page = _page()
    # live_start = 1786273788000 (ms). record[3] ts=1786273788804 -> 0.804s
    out = normalize_page(page, live_id="LIVE", page_offset=0, live_start_ms=1_786_273_788_000)
    assert abs(out[3].relative_time - 0.804) < 1e-6
    assert out[3].timestamp == 1786273788804
    assert out[3].timestamp_iso is not None


def test_relative_time_none_without_live_start():
    page = _page()
    out = normalize_page(page, live_id="LIVE", page_offset=0, live_start_ms=None)
    assert out[3].relative_time is None
    assert out[3].timestamp == 1786273788804


def test_seq_is_global_from_offset():
    page = _page()
    out = normalize_page(page, live_id="LIVE", page_offset=4000, live_start_ms=None)
    # seq_start = offset, so first record seq == 4000
    assert out[0].seq == 4000
    assert out[3].seq == 4003
    # offset recorded on each record
    assert all(r.offset == 4000 for r in out)


def test_cross_page_actor_not_reused():
    """Same actorId on two different pages must resolve to different actors."""
    p0 = _page("danmaku_page_offset0.json")
    p8 = _page("danmaku_page_offset8.json")
    # In p0, actorId 1 -> tester-2; in p8, actorId 1 -> page-two-user-b
    out0 = normalize_page(p0, live_id="L", page_offset=0)
    out8 = normalize_page(p8, live_id="L", page_offset=8)
    assert out0[3].actor.name == "tester-2"
    assert out8[0].actor.name == "page-two-user-a"
    assert out8[1].actor.name == "page-two-user-b"


def test_actorid_out_of_range_is_tolerant():
    # Fabricate a record whose actorId exceeds the page's actor table.
    page = _page()
    rec = page.records[3]
    rec.raw = dict(rec.raw)
    rec.raw["actorId"] = 999  # beyond len(page.actors)
    out = normalize_page(page, live_id="L", page_offset=0)
    assert out[3].actor is None
    assert out[3].actor_id == 999


def test_to_dict_roundtrip_fields():
    page = _page()
    out = normalize_page(page, live_id="LIVE", page_offset=0, live_start_ms=1_786_273_788_000)
    d = out[3].to_dict()
    for key in (
        "live_id", "offset", "seq", "timestamp", "timestamp_iso", "relative_time",
        "actor_id", "actor", "upload_account_id", "type", "payload_kind", "text", "raw",
    ):
        assert key in d
    assert d["live_id"] == "LIVE"
    assert d["actor"]["name"] == "tester-2"
    assert d["text"] == "11111"
    assert d["raw"]["payload"]["rawText"] == "11111"


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
