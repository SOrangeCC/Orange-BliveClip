"""HTTP layer tests: retry/backoff/4xx -- all offline (urllib is mocked)."""

from __future__ import annotations

import urllib.error

import helpers  # noqa: F401  (fixes sys.path)
from helpers import run_standalone
from app.api import http


def _patch_urlopen(monkeypatch, responses):
    """Replace urllib.request.urlopen with a scripted sequence of outcomes.

    ``responses`` is a list; each item is either an Exception instance (raise)
    or a fake response object (returned). Consumed in order; the last one is
    reused forever.
    """
    calls = {"n": 0}

    class _Resp:
        def __init__(self, body):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self._body

    def fake_urlopen(req, timeout=None):
        i = calls["n"]
        calls["n"] += 1
        item = responses[min(i, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return _Resp(item)

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http.time, "sleep", lambda *_: None)  # no real waiting
    return calls


def test_success_returns_json(monkeypatch):
    body = b'{"code":200,"message":"ok","data":{"x":1}}'
    _patch_urlopen(monkeypatch, [body])
    out = http.get_json("https://x/api", {"a": 1}, timeout=5, max_retries=2)
    assert out["code"] == 200
    assert out["data"]["x"] == 1


def test_retries_then_succeeds(monkeypatch):
    body = b'{"ok":true}'
    calls = _patch_urlopen(
        monkeypatch,
        [urllib.error.URLError("boom"), urllib.error.URLError("boom"), body],
    )
    out = http.get_json("https://x/api", max_retries=3, backoff_base=0.01)
    assert out == {"ok": True}
    assert calls["n"] == 3  # two failures + one success


def test_429_is_retried(monkeypatch):
    body = b'{"ok":true}'
    calls = _patch_urlopen(
        monkeypatch,
        [urllib.error.HTTPError("u", 429, "rate", {}, None), body],
    )
    out = http.get_json("https://x/api", max_retries=2)
    assert out == {"ok": True}
    assert calls["n"] == 2


def test_5xx_is_retried_then_raises(monkeypatch):
    err = urllib.error.HTTPError("u", 503, "unavail", {}, None)
    _patch_urlopen(monkeypatch, [err, err, err, err])  # 4 attempts total
    try:
        http.get_json("https://x/api", max_retries=3)
    except http.HttpError as e:
        assert e.status == 503
        return
    raise AssertionError("expected HttpError after retries exhausted")


def test_4xx_not_retried(monkeypatch):
    calls = _patch_urlopen(monkeypatch, [urllib.error.HTTPError("u", 404, "nf", {}, None)])
    try:
        http.get_json("https://x/api", max_retries=3)
    except http.HttpError as e:
        assert e.status == 404
        assert calls["n"] == 1  # no retry for 404
        return
    raise AssertionError("expected HttpError")


def test_non_json_raises(monkeypatch):
    _patch_urlopen(monkeypatch, [b"<html>not json</html>"])
    try:
        http.get_json("https://x/api", max_retries=0)
    except http.HttpError:
        return
    raise AssertionError("expected HttpError for non-JSON body")


if __name__ == "__main__":
    # monkeypatch is a pytest fixture; the standalone fallback can't provide it.
    print("test_http.py requires pytest (uses the monkeypatch fixture).")
    print("Run: python -m pytest tests/test_http.py -q")
    raise SystemExit(0)
