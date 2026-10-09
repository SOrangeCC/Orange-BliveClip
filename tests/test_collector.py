"""Collector tests: pagination, raw dedup, and resume -- all offline.

A FakeDanmakuClient serves pages and records every call, so we can assert
exactly which pages were fetched. Pages are synthesized to model the real
API: each page at offset O returns ``page_size`` records at global index
``O + position`` (the last page is the remainder).
"""

from __future__ import annotations

import json

from helpers import FakeDanmakuClient, run_standalone
from app.danmaku.collector import Collector
from app.danmaku.normalize import normalize_page
from app.danmaku.parser import parse_page
from app.storage import normalized_store as nstore
from app.storage import progress as pstore
from app.storage import raw_store

LIVE = "test-live-id"
PAGE = 8
TOTAL = 14  # 8 (offset 0) + 6 (offset 8)


def _make_page(offset, count, has_more, total, start_ts=1_786_273_788_663):
    """Synthesize a realistic envelope for a page of ``count`` records."""
    actors = [
        {"uid": 1000 + offset * 10, "name": f"actor-{offset}-0"},
        {"uid": 1001 + offset * 10, "name": f"actor-{offset}-1"},
    ]
    records = []
    for i in range(count):
        records.append(
            {
                "ts": start_ts + (offset + i) * 100,
                "type": 0,
                "actorId": i % 2,
                "uploadAccountId": 12,
                "payloadKind": 1,
                "payload": {"rawText": f"msg-{offset}-{i}"},
            }
        )
    return {
        "code": 200,
        "message": "ok",
        "data": {
            "total": total,
            "offset": offset,
            "limit": PAGE,
            "hasMore": has_more,
            "frame": {"actors": actors, "roomEmojis": [], "records": records},
        },
    }


def _pages_fixture():
    # offset 0 -> 8 records (seq 0-7, hasMore true); offset 8 -> 6 records (seq 8-13, final)
    return {
        0: _make_page(0, 8, True, TOTAL),
        8: _make_page(8, 6, False, TOTAL),
    }


def _read_jsonl(root):
    p = nstore.jsonl_path(root, LIVE)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fetched_offsets(client):
    return [off for (_, off, _) in client.calls]


def test_fresh_run_fetches_all_pages_and_normalizes(tmp_path):
    client = FakeDanmakuClient(_pages_fixture())
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run()

    assert _fetched_offsets(client) == [0, 8]
    assert stats.pages_fetched == 2
    assert stats.pages_reused == 0
    assert stats.done is True
    assert stats.total == TOTAL

    for off in (0, 8):
        assert raw_store.raw_page_exists(tmp_path, LIVE, off)

    rows = _read_jsonl(tmp_path)
    assert len(rows) == TOTAL
    # seq is the true global index (offset + position), contiguous 0..13.
    assert [r["seq"] for r in rows] == list(range(TOTAL))
    assert nstore.meta_path(tmp_path, LIVE).exists()


def test_fresh_run_reuses_existing_raw_no_refetch(tmp_path):
    raw_store.save_raw_page(tmp_path, LIVE, 0, _pages_fixture()[0])

    client = FakeDanmakuClient(_pages_fixture())
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run()

    # offset 0 reused (no network); offset 8 fetched.
    assert _fetched_offsets(client) == [8]
    assert stats.pages_reused == 1
    assert stats.pages_fetched == 1

    rows = _read_jsonl(tmp_path)
    assert [r["seq"] for r in rows] == list(range(TOTAL))  # rebuilt from scratch


def test_resume_continues_after_interrupt(tmp_path):
    pages = _pages_fixture()
    # Simulate: first run saved + wrote offset 0, then crashed before offset 8.
    raw_store.save_raw_page(tmp_path, LIVE, 0, pages[0])
    pstore.mark_page_complete(tmp_path, LIVE, 0, TOTAL, PAGE, last_written_seq=7)
    first = normalize_page(parse_page(pages[0]), LIVE, 0, live_start_ms=None, seq_start=0)
    nstore.append_records(tmp_path, LIVE, first)

    client = FakeDanmakuClient(pages)
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run(resume=True)

    assert _fetched_offsets(client) == [8]  # offset 0 NOT re-fetched
    assert stats.done is True

    rows = _read_jsonl(tmp_path)
    seqs = [r["seq"] for r in rows]
    assert len(seqs) == len(set(seqs)) == TOTAL  # at-most-once, no duplicates
    assert seqs == list(range(TOTAL))


def test_resume_when_done_is_noop(tmp_path):
    pages = _pages_fixture()
    for off, cnt in ((0, 8), (8, 6)):
        raw_store.save_raw_page(tmp_path, LIVE, off, pages[off])
        pstore.mark_page_complete(tmp_path, LIVE, off, TOTAL, PAGE, last_written_seq=off + cnt - 1)
    pstore.mark_done(tmp_path, LIVE)

    client = FakeDanmakuClient(pages)
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run(resume=True)

    assert stats.done is True
    assert client.calls == []  # nothing fetched


def test_start_offset_pins_walk(tmp_path):
    pages = _pages_fixture()
    client = FakeDanmakuClient(pages)
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run(start_offset=8)

    # Append mode, empty progress: walk starts at 8, page 8 is final.
    assert stats.start_offset == 8
    assert _fetched_offsets(client) == [8]
    rows = _read_jsonl(tmp_path)
    assert [r["seq"] for r in rows] == [8, 9, 10, 11, 12, 13]


def test_midpage_crash_does_not_duplicate(tmp_path):
    """Crash between 'raw saved' and 'progress checkpoint': no re-fetch, no dup.

    Raw for offset 0 exists; progress and JSONL are empty. A fresh run must not
    re-download offset 0 and must end with exactly one copy of each record.
    """
    raw_store.save_raw_page(tmp_path, LIVE, 0, _pages_fixture()[0])

    client = FakeDanmakuClient(_pages_fixture())
    stats = Collector(client, root=tmp_path, live_id=LIVE, page_size=PAGE).run()  # fresh

    assert 0 not in _fetched_offsets(client)  # reused
    rows = _read_jsonl(tmp_path)
    seqs = [r["seq"] for r in rows]
    assert len(seqs) == len(set(seqs)) == TOTAL


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
