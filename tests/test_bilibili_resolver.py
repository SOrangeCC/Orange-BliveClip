"""Tests for the Bilibili stream resolver and its playurl client.

No network: the envelopes below are the shapes captured during the 2026-10-04 probes -- room
90000001 offline and room 90000002 while broadcasting -- with the signed CDN query strings
replaced by an obvious placeholder (a real one is an access token and does not belong in a
test file). The three findings these tests have to hold:

* an offline room still answers with well-formed urls, so the liveness gate is what keeps
  a resolver that trusted playurl alone from being wrong;
* a *living* FLV stream also reports ``length: 0`` (a live stream has no finite duration),
  so length is not an availability signal -- the answer's own ``expires`` is what says
  whether it is still good;
* an answer can list a CDN pool this machine cannot even name-resolve, so the entries are
  walked in the API's order instead of the first one being trusted.
"""

from __future__ import annotations

import socket
from typing import Any, Dict, List, Optional

import pytest

from app.api.http import ApiError, HttpError
from app.api.playurl_client import (PlayUrl, PlayurlClient, PlayurlInfo, signed_expiry,
                                    stream_kind)
from app.config.settings import Settings
from app.danmaku.models import RoomInfo
from app.gui.core.jobs import JobContext
from app.recording.bilibili import (LIVE_STATUS_LABELS, LIVE_STATUS_LIVING,
                                    BilibiliStreamResolver, host_resolves)
from app.recording.backends import StreamSource
from app.recording.job import RecordingJob
from app.recording.manifest import load_manifest
from app.recording.source import ResolveError

from test_recording import FakeBackend

ROOM = "90000001"
#: A fixed, far-future expiry (2100-01-01) so fixtures never depend on the wall clock.
FAR_FUTURE = 4_102_444_800
#: What the live probe saw: a signature about an hour ahead, and ``len=0``.
FAKE_QUERY = f"cdn=fake&expires={FAR_FUTURE}&len=0&signature=placeholder-not-a-real-token"
EXPIRED_QUERY = "cdn=fake&expires=1600000000&signature=placeholder-not-a-real-token"
FLV_URL = f"https://cn-example-01.bilivideo.com/live-bvc/180035/live_abc.flv?{FAKE_QUERY}"
HLS_URL = f"https://d1--example.bilivideo.com/live-bvc/180035/live_abc.m3u8?{FAKE_QUERY}"
STALE_FLV_URL = (f"https://cn-example-01.bilivideo.com/live-bvc/180035/live_abc.flv"
                 f"?{EXPIRED_QUERY}")
#: A real answer for room 90000002 listed this pool first on 2026-10-04 -- the signed URL
#: was perfectly valid, and this machine could not resolve the host at all.
UNREACHABLE_FLV_URL = (f"https://d1--cn-gotcha07.bilivideo.com/live-bvc/797828/live_abc.flv"
                       f"?{FAKE_QUERY}")

# Captured shape: {code: 0, message: "OK", ttl: 1, data: {...}}
PLAYURL_BODY: Dict[str, Any] = {
    "code": 0,
    "message": "OK",
    "ttl": 1,
    "data": {
        "current_quality": 4,
        "accept_quality": ["4"],
        "current_qn": 10000,
        "quality_description": [{"qn": 10000, "desc": "原始"}],
        "durl": [
            {"url": FLV_URL, "length": 3600, "order": 1, "stream_type": 0, "p2p_type": 1},
            {"url": HLS_URL, "length": 0, "order": 2, "stream_type": 1, "p2p_type": 0},
        ],
    },
}

# What the offline probe actually got back for a room with live_status=2: a well-formed
# durl and length 0. A living room reports the same shape, which is why the resolver does not
# read length and gates on live_status instead.
PLAYURL_OFFLINE_BODY: Dict[str, Any] = {
    "code": 0, "message": "OK", "ttl": 1,
    "data": dict(PLAYURL_BODY["data"], durl=[
        {"url": FLV_URL, "length": 0, "order": 1, "stream_type": 0, "p2p_type": 1},
    ]),
}


def _room_info(live_status: Optional[int], room_id: int = 90000001) -> RoomInfo:
    return RoomInfo(room_id=room_id, uid=911000001, title="test room",
                    live_status=live_status, area_name="area", parent_area_name="parent",
                    raw={"room_id": room_id, "live_status": live_status})


class FakeRooms:
    """Stands in for BilibiliClient.get_room_info."""

    def __init__(self, info: Optional[RoomInfo] = None, error: Optional[Exception] = None):
        self.info = info
        self.error = error
        self.calls: List[str] = []

    def get_room_info(self, room_id: str) -> RoomInfo:
        self.calls.append(room_id)
        if self.error is not None:
            raise self.error
        assert self.info is not None
        return self.info


class FakePlayurls:
    """Stands in for PlayurlClient.get_play_urls."""

    def __init__(self, answer: Optional[PlayurlInfo] = None, error: Optional[Exception] = None):
        self.answer = answer
        self.error = error
        self.calls: List[str] = []

    def get_play_urls(self, room_id: str) -> PlayurlInfo:
        self.calls.append(room_id)
        if self.error is not None:
            raise self.error
        assert self.answer is not None
        return self.answer


def _answer(body: Dict[str, Any] = PLAYURL_BODY, room_id: str = ROOM) -> PlayurlInfo:
    data = body["data"]
    return PlayurlInfo(room_id=room_id, current_qn=data["current_qn"],
                       accept_quality=list(data["accept_quality"]),
                       urls=[PlayUrl(url=row["url"],
                                     kind="flv" if row["url"].split("?")[0].endswith(".flv")
                                     else "hls",
                                     order=row["order"],
                                     length_seconds=float(row["length"]), raw=row)
                             for row in data["durl"]],
                       raw=data)


def _resolver(rooms: FakeRooms, playurls: FakePlayurls, **kwargs) -> BilibiliStreamResolver:
    # The hosts above are placeholders, so the resolver's reachability rule is switched off
    # unless a test hands in its own ``reachable``. No test in this file touches a name server.
    kwargs.setdefault("reachable", lambda host: True)
    return BilibiliStreamResolver(settings=Settings(), rooms=rooms, playurls=playurls,
                                  **kwargs)


# ---------------------------------------------------------------------------
# playurl client
# ---------------------------------------------------------------------------
def test_client_parses_the_verified_envelope(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_get_json(url, params=None, **kw):
        seen.update({"url": url, "params": dict(params or {}), "kw": kw})
        return PLAYURL_BODY

    monkeypatch.setattr("app.api.playurl_client.get_json", fake_get_json)
    settings = Settings()
    answer = PlayurlClient(settings).get_play_urls(ROOM)

    assert isinstance(answer, PlayurlInfo)
    assert answer.room_id == ROOM
    assert answer.current_qn == 10000
    assert answer.accept_quality == ["4"]
    assert [u.kind for u in answer.urls] == ["flv", "hls"]
    assert [u.length_seconds for u in answer.urls] == [3600.0, 0.0]
    assert answer.urls[0].host == "cn-example-01.bilivideo.com"
    assert seen["url"] == settings.bilibili_playurl_url
    # request shape, as verified: cid carries the room id, platform is web. The target
    # quality goes out under both names the endpoints use -- the legacy one calls it
    # ``quality_option``, the newer ones ``qn`` -- because an unknown parameter is ignored.
    assert seen["params"] == {"cid": ROOM, "platform": "web",
                             "quality_option": settings.bilibili_playurl_quality_option,
                             "qn": settings.bilibili_playurl_quality_option}
    assert seen["kw"]["user_agent"] == settings.user_agent
    # Above 720p the CDN only answers for a logged-in request, so the cookie rides along;
    # the default Settings carry none, so a bare install sends none.
    assert seen["kw"]["cookie"] == ""


def test_the_pasted_cookie_is_the_only_credential_the_playurl_call_sends(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_get_json(url, params=None, **kw):
        seen.update({"params": dict(params or {}), "kw": kw})
        return PLAYURL_BODY

    monkeypatch.setattr("app.api.playurl_client.get_json", fake_get_json)
    settings = Settings(bilibili_cookie="SESSDATA=not-a-real-value")
    PlayurlClient(settings).get_play_urls(ROOM)

    assert seen["kw"]["cookie"] == "SESSDATA=not-a-real-value"
    assert not [v for v in seen["params"].values() if "super-secret" in str(v)]


def test_client_reports_a_business_failure(monkeypatch):
    monkeypatch.setattr("app.api.playurl_client.get_json",
                        lambda *a, **kw: {"code": -404, "message": "啥都木有", "data": {}})
    with pytest.raises(ApiError, match="non-success code=-404"):
        PlayurlClient(Settings()).get_play_urls(ROOM)


def test_client_refuses_a_malformed_data_block(monkeypatch):
    monkeypatch.setattr("app.api.playurl_client.get_json",
                        lambda *a, **kw: {"code": 0, "data": "not an object"})
    with pytest.raises(ApiError, match="not an object"):
        PlayurlClient(Settings()).get_play_urls(ROOM)

    monkeypatch.setattr("app.api.playurl_client.get_json",
                        lambda *a, **kw: {"code": 0, "data": {"durl": "nope"}})
    with pytest.raises(ApiError, match="not a list"):
        PlayurlClient(Settings()).get_play_urls(ROOM)


def test_client_skips_rows_without_a_url(monkeypatch):
    monkeypatch.setattr("app.api.playurl_client.get_json", lambda *a, **kw: {
        "code": 0, "data": {"current_qn": 10000, "accept_quality": [],
                            "durl": [{"length": 1}, {"url": FLV_URL, "length": 2}, None]},
    })
    answer = PlayurlClient(Settings()).get_play_urls(ROOM)
    assert len(answer.urls) == 1
    assert answer.urls[0].url == FLV_URL


def test_kind_comes_from_the_path_not_the_query():
    assert [stream_kind(u) for u in ("https://x/b.flv?a=1", "https://x/b.m3u8?a=1",
                                     "https://x/b.flv.m3u8", "https://x/b")] == \
        ["flv", "hls", "hls", "unknown"]


# ---------------------------------------------------------------------------
# resolver
# ---------------------------------------------------------------------------
def test_a_living_room_resolves_to_a_source_with_a_referer():
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    playurls = FakePlayurls(_answer())
    source = _resolver(rooms, playurls).resolve(ROOM)

    assert isinstance(source, StreamSource)
    assert source.url == FLV_URL                     # the first option is the one asked for
    assert source.referer == f"https://live.bilibili.com/{ROOM}"
    # Proven against a live CDN node: without an explicit agent ffmpeg is refused (403).
    assert source.user_agent == Settings().user_agent
    assert "flv" in source.label and "10000" in source.label
    assert rooms.calls == [ROOM] and playurls.calls == [ROOM]


def test_an_option_this_machine_cannot_resolve_yields_to_the_one_behind_it():
    """2026-10-04, second real attempt: FFmpeg died on "Failed to resolve hostname".

    The listed pool ``d1--cn-gotchaNN`` does not resolve from here, while the next entry in
    the same answer did. Trusting ``durl[0]`` therefore turned a live room into a failed
    session, so the candidates are walked in the API's own order.
    """
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    answer = PlayurlInfo(room_id=ROOM, current_qn=250, accept_quality=[], urls=[
        PlayUrl(url=UNREACHABLE_FLV_URL, kind="flv", order=1, raw={}),
        PlayUrl(url=FLV_URL, kind="flv", order=2, raw={}),
    ], raw={})
    resolver = _resolver(rooms, FakePlayurls(answer),
                         reachable=lambda host: host != "d1--cn-gotcha07.bilivideo.com")

    source = resolver.resolve(ROOM)

    assert source.url == FLV_URL
    assert "cn-example-01.bilivideo.com" in source.label
    assert "gotcha07" not in source.label


def test_a_room_whose_only_option_is_unreachable_here_is_refused_rather_than_recorded():
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    answer = PlayurlInfo(room_id=ROOM, current_qn=250, accept_quality=[], urls=[
        PlayUrl(url=UNREACHABLE_FLV_URL, kind="flv", order=1, raw={})], raw={})
    resolver = _resolver(rooms, FakePlayurls(answer), reachable=lambda host: False)

    with pytest.raises(ResolveError, match="cannot resolve the name") as exc:
        resolver.resolve(ROOM)

    assert "d1--cn-gotcha07.bilivideo.com" in str(exc.value)


def test_reachability_asks_the_name_service_and_sends_nothing(monkeypatch):
    """The check is a local lookup: no request, no signed token spent on a probe."""
    looked_up: List[str] = []

    class FakeSocket:
        @staticmethod
        def getaddrinfo(host, port):
            looked_up.append(host)
            if host == "nope.invalid":
                raise socket.gaierror("Temporary failure in name resolution")
            return [(2, 1, 6, "", ("127.0.0.1", 0))]

    monkeypatch.setattr("app.recording.bilibili.socket", FakeSocket)

    assert host_resolves("cn-example-01.bilivideo.com") is True
    assert host_resolves("nope.invalid") is False
    assert host_resolves("") is False            # refused locally, without a lookup
    assert looked_up == ["cn-example-01.bilivideo.com", "nope.invalid"]

    assert looked_up == ["cn-example-01.bilivideo.com", "nope.invalid"]


def test_an_offline_room_is_refused_before_the_playurl_call():
    """The probe's central finding: playurl would still hand out a dead url."""
    rooms = FakeRooms(_room_info(2))
    playurls = FakePlayurls(_answer(PLAYURL_OFFLINE_BODY))

    with pytest.raises(ResolveError, match="not broadcasting") as exc:
        _resolver(rooms, playurls).resolve(ROOM)

    assert "replay/offline" in str(exc.value)
    assert playurls.calls == []


def test_a_not_started_room_is_also_refused():
    rooms = FakeRooms(_room_info(0))
    with pytest.raises(ResolveError, match="not started"):
        _resolver(rooms, FakePlayurls(_answer())).resolve(ROOM)


def test_liveness_can_be_overridden_only_as_an_experiment():
    rooms = FakeRooms(_room_info(2))
    playurls = FakePlayurls(_answer(PLAYURL_OFFLINE_BODY))
    resolver = _resolver(rooms, playurls, require_live=False)
    source = resolver.resolve(ROOM)
    assert source.url == FLV_URL
    assert playurls.calls == [ROOM]


def test_a_zero_length_flv_answer_still_resolves_when_the_room_is_living():
    """2026-10-04 live probe: a broadcasting room reports ``length: 0`` too.

    Refusing it was a real defect -- it blocked the only recordable answer. Availability is
    the room-info gate's job; length carries no information either way.
    """
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    playurls = FakePlayurls(_answer(PLAYURL_OFFLINE_BODY))

    source = _resolver(rooms, playurls).resolve(ROOM)

    assert source.url == FLV_URL
    assert playurls.answer.urls[0].length_seconds == 0.0   # what a living FLV really reports


def test_a_stream_url_whose_signature_already_expired_is_refused_as_stale():
    """The replacement for the length guess: the answer says when it stops working."""
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    stale = PlayurlInfo(room_id=ROOM, current_qn=250, accept_quality=[], urls=[
        PlayUrl(url=STALE_FLV_URL, kind="flv", order=1, length_seconds=0.0, raw={}),
    ], raw={})

    with pytest.raises(ResolveError, match="signature expired") as exc:
        _resolver(rooms, FakePlayurls(stale)).resolve(ROOM)

    assert "cn-example-01.bilivideo.com" in str(exc.value)
    assert rooms.calls == [ROOM]


def test_an_expiry_right_at_the_boundary_counts_as_expired():
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    row = PlayUrl(url=f"https://x.bilivideo.com/live-bvc/a.flv?expires={FAR_FUTURE}",
                  kind="flv", order=1, raw={})
    answer = PlayurlInfo(room_id=ROOM, current_qn=250, accept_quality=[], urls=[row], raw={})
    resolver = _resolver(rooms, FakePlayurls(answer), clock=lambda: float(FAR_FUTURE))
    with pytest.raises(ResolveError, match="signature expired"):
        resolver.resolve(ROOM)


def test_an_answer_that_does_not_declare_an_expiry_is_not_judged_on_one():
    """No ``expires`` parameter is unknown, not a zero -- and not an invented deadline."""
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    bare = PlayUrl(url="https://x.bilivideo.com/live-bvc/a.flv?cdn=fake", kind="flv",
                   order=1, raw={})
    answer = PlayurlInfo(room_id=ROOM, current_qn=250, accept_quality=[], urls=[bare], raw={})

    assert _resolver(rooms, FakePlayurls(answer)).resolve(ROOM).url == bare.url


def test_signed_expiry_reads_the_parameters_it_was_written_for():
    assert signed_expiry(FLV_URL) == FAR_FUTURE
    # ``expires`` is the canonical key; ``deadline`` is only the fallback.
    assert signed_expiry("https://x.b.flv?deadline=1700000000&expires=1800000000") == 1800000000
    assert signed_expiry("https://x.b.flv?deadline=1700000000") == 1700000000
    assert signed_expiry("https://x.b.flv?expires=not-a-number") is None
    assert signed_expiry("https://x.b.flv") is None
    assert signed_expiry("") is None
    assert PlayUrl(url=STALE_FLV_URL, kind="flv").expires_at == 1600000000


def test_no_stream_options_is_a_resolution_failure():
    rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
    empty = PlayurlInfo(room_id=ROOM, current_qn=0, accept_quality=[], urls=[], raw={})
    with pytest.raises(ResolveError, match="no stream url"):
        _resolver(rooms, FakePlayurls(empty)).resolve(ROOM)


def test_transport_failures_surface_as_resolve_errors():
    for error in (HttpError("HTTP 412", 412, "https://api.live.bilibili.com"),
                  ApiError("risk control", -100, "https://api.live.bilibili.com")):
        rooms = FakeRooms(error=error)
        with pytest.raises(ResolveError, match="could not check room"):
            _resolver(rooms, FakePlayurls(_answer())).resolve(ROOM)

        rooms = FakeRooms(_room_info(LIVE_STATUS_LIVING))
        playurls = FakePlayurls(error=error)
        with pytest.raises(ResolveError, match="returned no playable stream"):
            _resolver(rooms, playurls).resolve(ROOM)


def test_a_blank_room_id_is_refused():
    resolver = _resolver(FakeRooms(_room_info(1)), FakePlayurls(_answer()))
    with pytest.raises(ResolveError, match="no room id given"):
        resolver.resolve("   ")


def test_the_live_session_uuid_becomes_the_streams_live_id():
    """``up_session`` is the only live id this layer can honestly read while living."""
    info = _room_info(LIVE_STATUS_LIVING)
    info.raw = dict(info.raw, up_session="2f4a1b8c9d0e1f20")
    source = _resolver(FakeRooms(info), FakePlayurls(_answer())).resolve(ROOM)

    assert source.live_id == "2f4a1b8c9d0e1f20"


def test_a_missing_session_uuid_is_left_unknown_rather_than_inferred():
    source = _resolver(FakeRooms(_room_info(LIVE_STATUS_LIVING)),
                       FakePlayurls(_answer())).resolve(ROOM)

    assert source.live_id is None


def test_resolver_feeds_recordingjob_and_the_manifest_keeps_the_provenance(tmp_path):
    info = _room_info(LIVE_STATUS_LIVING)
    info.raw = dict(info.raw, up_session="2f4a1b8c9d0e1f20")
    rooms = FakeRooms(info)
    playurls = FakePlayurls(_answer())
    folder = tmp_path / "session"
    backend = FakeBackend(folder / "segments", steps={1: 0}, exit_after=2)
    job = RecordingJob(ROOM, folder, _resolver(rooms, playurls), backend,
                       poll_interval=0.01, sleeper=lambda s: None,
                       duration_probe=lambda p: 1200.0)
    summary = job.run(JobContext(name="recording"))

    assert summary["to_analyze"] == [0]
    manifest = load_manifest(folder)
    assert manifest.room_id == ROOM
    # The live id is what AnalysisJob namespaces this session's segments with.
    assert manifest.live_id == "2f4a1b8c9d0e1f20"
    # The manifest keeps the source *without its query*: the path says which CDN and file the
    # session used, and the query is what only that session was allowed to read. The recorder
    # itself still gets the whole url, because that is the only form the CDN accepts.
    assert manifest.source_url == FLV_URL.split("?", 1)[0] + "?REDACTED"
    text = (folder / "recording.json").read_text(encoding="utf-8")
    for value in ("signature=placeholder-not-a-real-token", "expires=4102444800", "len=0"):
        assert value not in text, f"the manifest kept {value!r} from the query"
    assert manifest.source_resolver == "bilibili-playurl"
    assert f"room {ROOM}" in manifest.source_label
    assert backend.argv[backend.argv.index("-i") + 1] == FLV_URL   # what the recorder read
    # The header the live CDN demands travels all the way down to the backend.
    assert backend.source.user_agent == Settings().user_agent


def test_status_labels_cover_the_codes_the_probe_saw():
    assert LIVE_STATUS_LIVING == 1
    assert set(LIVE_STATUS_LABELS) == {0, 1, 2}
    assert isinstance(BilibiliStreamResolver(settings=Settings()), BilibiliStreamResolver)
