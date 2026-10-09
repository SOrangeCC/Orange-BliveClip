"""Client tests: success-code validation and model mapping (http.get_json mocked)."""

from __future__ import annotations

import helpers  # noqa: F401
from helpers import load_fixture, run_standalone
from app.api import danmaku_client, bilibili_client
from app.api.http import ApiError
from app.config.settings import Settings


def test_danmaku_client_success(monkeypatch):
    env = load_fixture("danmaku_page_offset0.json")
    monkeypatch.setattr(danmaku_client, "get_json", lambda url, params, **kw: env)
    client = danmaku_client.DanmakuClient(Settings())
    page = client.get_page("LIVE", 0, 8)
    assert page.total == 8
    assert page.record_count == 8
    assert page.raw is env


def test_danmaku_client_bad_code_raises(monkeypatch):
    env = {"code": 500, "message": "err", "data": {}}
    monkeypatch.setattr(danmaku_client, "get_json", lambda url, params, **kw: env)
    client = danmaku_client.DanmakuClient(Settings())
    try:
        client.get_page("LIVE", 0, 8)
    except ApiError as e:
        assert e.code == 500
        return
    raise AssertionError("expected ApiError")


def test_bilibili_client_maps_room_info(monkeypatch):
    env = load_fixture("room_info.json")
    monkeypatch.setattr(bilibili_client, "get_json", lambda url, params, **kw: env)
    client = bilibili_client.BilibiliClient(Settings())
    info = client.get_room_info("90000001")
    assert info.room_id == 90000001
    assert info.uid == 911000001
    assert info.title == "test room (synthetic)"
    assert info.live_status == 2


def test_bilibili_client_bad_code_raises(monkeypatch):
    env = {"code": -404, "msg": "room not found", "data": {}}
    monkeypatch.setattr(bilibili_client, "get_json", lambda url, params, **kw: env)
    client = bilibili_client.BilibiliClient(Settings())
    try:
        client.get_room_info("0")
    except ApiError as e:
        assert e.code == -404
        return
    raise AssertionError("expected ApiError")


if __name__ == "__main__":
    print("test_clients.py requires pytest (uses the monkeypatch fixture).")
    print("Run: python -m pytest tests/test_clients.py -q")
    raise SystemExit(0)
