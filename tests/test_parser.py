"""Parser tests: envelope -> DanmakuPage, and the per-page actor index rule."""

from __future__ import annotations

from helpers import load_fixture, run_standalone
from app.danmaku.parser import (
    PageParseError,
    build_actor_index,
    parse_page,
)


def test_parse_page_offset0():
    env = load_fixture("danmaku_page_offset0.json")
    page = parse_page(env)
    assert page.total == 8
    assert page.offset == 0
    assert page.limit == 8
    assert page.has_more is False
    assert page.record_count == 8
    assert len(page.actors) == 6
    assert page.actors[0].uid == 900000101
    assert page.actors[0].name == "tester-1"
    assert len(page.room_emojis) == 1
    # raw envelope preserved verbatim
    assert page.raw is env


def test_parse_records_fields():
    env = load_fixture("danmaku_page_offset0.json")
    page = parse_page(env)
    r = page.records[3]  # {ts:..., type:0, actorId:1, uploadAccountId:12, payloadKind:1}
    assert r.ts == 1786273788804
    assert r.type == 0
    assert r.actor_id == 1
    assert r.upload_account_id == 12
    assert r.payload_kind == 1
    assert r.payload.get("rawText") == "11111"


def test_record_without_actorid():
    env = load_fixture("danmaku_page_offset0.json")
    page = parse_page(env)
    # The two type=11 announcement records carry no actorId.
    assert page.records[0].type == 11
    assert page.records[0].actor_id is None
    assert page.records[1].type == 11
    assert page.records[1].actor_id is None
    # A type=4 record in this fixture DOES carry an actorId -- absence is not
    # tied to type; it depends on the record. So don't assume it.
    assert page.records[5].type == 4
    assert page.records[5].actor_id == 3


def test_actor_index_is_per_page():
    """build_actor_index must map positions of THE given actors list only."""
    env = load_fixture("danmaku_page_offset0.json")
    page = parse_page(env)
    idx = build_actor_index(page.actors)
    assert list(idx.keys()) == [0, 1, 2, 3, 4, 5]
    assert idx[0].name == "tester-1"
    # A different page's actor table must not leak in.
    env2 = load_fixture("danmaku_page_offset8.json")
    page2 = parse_page(env2)
    idx2 = build_actor_index(page2.actors)
    assert idx2[0].name == "page-two-user-a"
    assert idx2[1].uid == 9990002


def test_parse_missing_frame_raises():
    try:
        parse_page({"code": 200, "message": "x", "data": {}})
    except PageParseError:
        return
    raise AssertionError("expected PageParseError")


def test_parse_non_dict_raises():
    try:
        parse_page(["not", "a", "dict"])
    except PageParseError:
        return
    raise AssertionError("expected PageParseError")


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
