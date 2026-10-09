"""The live chat socket: framing, timestamps, the drain cursor, and where a token comes from.

No test here opens a socket. The transport is a fake that replays the byte sequences the probes
recorded from a live room (its id is replaced by this repository's synthetic stand-in below), and
each of the five protocol facts those probes settled is pinned by
a test of its own -- because every one of them was a wrong guess first:

* a token is mandatory (an Auth without one gets the socket closed with zero data frames);
* the Auth packet is the modern flat JSON form, not ``{"cmd":"Join"}``;
* ``protover`` 3 is protobuf while 0/1/2 are JSON;
* an ``op=5`` body is a bundle that has to be split again -- but a JSON body is not framing;
* ``info[0][4]`` is the clock in ms and ``info[4][0]`` is not a clock at all.

The other thing tested here is the failure accounting, which is what decided whether a real session
got any danmaku at all: a chat server that closes an old socket is behaving normally and must not
burn the collector's refusal budget, while a token it refuses *has* to reach that budget rather than
leave the session polling a dead connection for hours.
"""

from __future__ import annotations

import json
import ssl
import struct
from typing import Any, Dict, List, Optional, Tuple

import pytest

from app.api.danmaku_conn_client import (BROWSER_USER_AGENT, OFFICIAL, WORKER, ConnInfo,
                                          ConnInfoClient, ConnInfoError)
from app.config.settings import Settings
from app.danmaku.live import DanmakuSourceError
from app.danmaku.ws import (OP_AUTH_REPLY, OP_HEARTBEAT, OP_HEARTBEAT_REPLY, OP_JOIN, OP_MESSAGE,
                            BilibiliWsLiveSource, danmaku_message, encode_frame, packet,
                            take_frames, take_packets, timestamp_ms)

#: This repository's synthetic room stand-in; the probes were run against a real room.
ROOM = "90000002"
#: The real epoch-milliseconds scale the server stamps (measured 2.1 s ahead of this machine).
NOW_MS = 1_791_193_389_318


def server_frame(payload: bytes, opcode: int = 0x2, fin: bool = True) -> bytes:
    """One unmasked WebSocket frame, which is all the server's side of the protocol sends."""
    first = (0x80 if fin else 0x00) | opcode
    length = len(payload)
    if length < 126:
        head = bytes([first, length])
    elif length < (1 << 16):
        head = bytes([first, 126]) + struct.pack(">H", length)
    else:
        head = bytes([first, 127]) + struct.pack(">Q", length)
    return head + payload


def bundle(*events: Dict[str, Any], version: int = 2) -> bytes:
    """Several chat events as they actually arrive: op=5 sub-packets inside one op=5 bundle."""
    body = b"".join(packet(json.dumps(e).encode("utf-8"), OP_MESSAGE, version=0) for e in events)
    return packet(body, OP_MESSAGE, version=version)


def event_json(event: Dict[str, Any]) -> bytes:
    """One chat event as a single uncompressed packet, the way a sub-packet looks."""
    return packet(json.dumps(event).encode("utf-8"), OP_MESSAGE, version=1)


def danmu_event(text: str, ms: int, *, uid: int = 424242, name: str = "观众") -> Dict[str, Any]:
    """One real ``DANMU_MSG`` shape, with the misleading fields left exactly where they were seen."""
    return {"cmd": "DANMU_MSG", "info": [
        [0, 1, 25, 16777215, ms, -958196773, 0, "hash", 0, "", {"extra": "{}"}, False],
        text,
        [uid, name, 0, 0, 0, 0, 0, "", 0],
        [0, "", "", "", "", 0, "", ""],
        [20, 0, 6406234, ">50000", 0],
        [], {}, {"mode": 0}, "",
        {"ct": "0", "ts": ms // 1000},
    ]}


def other_event(cmd: str = "INTERACT_WORD_V2") -> Dict[str, Any]:
    return {"cmd": cmd, "data": {"uname": "k***"}}


#: The packet that proves a token was accepted: op=8 with an empty body.
AUTH_REPLY = server_frame(packet(b"", OP_AUTH_REPLY))


def refusal_frame(code: int = -101) -> bytes:
    return server_frame(packet(json.dumps({"code": code}).encode("utf-8"), OP_AUTH_REPLY))


class FakeSocket:
    """A socket that replays a script of chunks, then behaves like a quiet one."""

    #: What an exhausted script answers the next read with. A plain non-blocking socket says
    #: BlockingIOError; a TLS one says SSLWantReadError -- see :class:`TlsFakeSocket`.
    silence = BlockingIOError

    def __init__(self, chunks: Optional[List[bytes]] = None) -> None:
        self.chunks: List[bytes] = list(chunks or [])
        self.sent: List[bytes] = []
        self.closes = 0

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def settimeout(self, value: float) -> None:
        pass

    def setblocking(self, flag: bool) -> None:
        pass

    def recv(self, _size: int) -> bytes:
        if not self.chunks:
            raise self.silence                          # the room is quiet, not dead
        return self.chunks.pop(0)

    def close(self) -> None:
        self.closes += 1


class TlsFakeSocket(FakeSocket):
    """``ssl.SSLSocket`` in non-blocking mode: silence is an SSLWantReadError, an OSError."""

    silence = ssl.SSLWantReadError


class FakeConnector:
    """The ``connector`` seam: one scripted socket per connection attempt."""

    def __init__(self, *scripts: List[bytes], fail: bool = False,
                 socket_cls: type = FakeSocket) -> None:
        self.scripts = [list(s) for s in scripts]
        self.fail = fail
        self.socket_cls = socket_cls
        self.calls: List[Tuple[str, int, str, float]] = []
        self.sockets: List[FakeSocket] = []

    def __call__(self, host: str, port: int, path: str,
                 timeout: float) -> Tuple[FakeSocket, bytes]:
        self.calls.append((host, port, path, timeout))
        if self.fail:
            raise OSError("connection refused")
        sock = self.socket_cls(self.scripts.pop(0) if self.scripts else [])
        self.sockets.append(sock)
        return sock, b""

    @property
    def last(self) -> FakeSocket:
        return self.sockets[-1]


class FakeConnInfo:
    """A :class:`ConnInfoClient` stand-in: one token, and a count of how often it was asked."""

    def __init__(self, info: Optional[ConnInfo] = None, error: Optional[str] = None) -> None:
        self.info = info or ConnInfo(token="t" * 64, hosts=[], origin=WORKER)
        self.error = error
        self.asks: List[str] = []

    def get(self, room_id: str) -> ConnInfo:
        self.asks.append(room_id)
        if self.error:
            raise ConnInfoError(self.error)
        return self.info

    def buvid(self) -> str:
        return "BUVID3VALUE"


class Clock:
    """A monotonic clock that moves when a test says so, never when the machine does."""

    def __init__(self, now: float = 1000.0, step: float = 0.5) -> None:
        self.now = now
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _source(scripts: List[List[bytes]], *, settings: Optional[Settings] = None,
            conn: Optional[FakeConnInfo] = None, clock: Optional[Clock] = None,
            fail: bool = False,
            socket_cls: type = FakeSocket) -> Tuple[BilibiliWsLiveSource, FakeConnector]:
    connector = FakeConnector(*scripts, fail=fail, socket_cls=socket_cls)
    source = BilibiliWsLiveSource(room_id=ROOM, settings=settings or Settings(),
                                  conn=conn or FakeConnInfo(), connector=connector,
                                  clock=clock or Clock())
    return source, connector


def _client_packets(sock: FakeSocket) -> List[Tuple[int, int, bytes]]:
    """Decode every frame this source sent, back into the packets they carried."""
    out: List[Tuple[int, int, bytes]] = []
    for frame in sock.sent:
        opcode, payload = _decode_client_frame(frame)
        assert opcode == 0x2, "client frames are binary here"
        total, _header, version, op, _seq = struct.unpack(">IHHII", payload[:16])
        assert total == len(payload)
        out.append((version, op, payload[16:]))
    return out


def _decode_client_frame(frame: bytes) -> Tuple[int, bytes]:
    length = frame[1] & 0x7F
    offset = 2 + (2 if length == 126 else 8 if length == 127 else 0)
    mask = frame[offset:offset + 4]
    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(frame[offset + 4:]))
    return frame[0] & 0x0F, payload


def _auth_body(sock: FakeSocket) -> Dict[str, Any]:
    version, op, body = _client_packets(sock)[0]
    assert (version, op) == (1, OP_JOIN), "the Auth packet is sent uncompressed"
    return json.loads(body.decode("utf-8"))


# --- the wire format ---------------------------------------------------------------

def test_a_packet_is_self_describing_and_a_bundle_splits_back_into_events():
    events = [danmu_event("来了", NOW_MS), other_event(), danmu_event("好看", NOW_MS + 1)]

    packets, remainder = take_packets(bundle(*events))

    assert remainder == b""
    assert [op for _v, op, _b in packets] == [OP_MESSAGE] * 3, "the bundle was flattened"
    assert [json.loads(b)["cmd"] for _v, _o, b in packets] == [
        "DANMU_MSG", "INTERACT_WORD_V2", "DANMU_MSG"]


def test_a_json_body_is_the_payload_and_is_not_re_split_as_framing():
    """The bug this fallback exists for: 61 frames read, zero danmaku counted.

    Sub-packets keep ``op=5`` with a JSON body, so splitting an ``op=5`` body "as another bundle"
    reads the first sixteen bytes of ``{"cmd": ...`` as a header and throws the event away.
    """
    packets, remainder = take_packets(event_json(danmu_event("一条", NOW_MS)))

    assert remainder == b"" and len(packets) == 1
    assert json.loads(packets[0][2])["cmd"] == "DANMU_MSG"


def test_a_partial_packet_is_handed_back_not_eaten():
    whole = event_json(danmu_event("半条", NOW_MS))
    half, tail = whole[:len(whole) // 2], whole[len(whole) // 2:]

    packets, remainder = take_packets(half)
    assert packets == [] and remainder == half

    packets, remainder = take_packets(remainder + tail)
    assert len(packets) == 1 and remainder == b""


def test_a_zlib_body_that_will_not_inflate_survives_as_bytes_instead_of_vanishing():
    buf = struct.pack(">IHHII", 16 + 6, 16, 2, OP_MESSAGE, 1) + b"garbag"

    packets, remainder = take_packets(buf)

    assert remainder == b"" and packets[0][2] == b"garbag"


def test_frames_are_only_returned_once_their_fin_bit_arrived():
    body = event_json(danmu_event("分片", NOW_MS))
    first = server_frame(body[:10], opcode=0x2, fin=False)
    second = server_frame(body[10:], opcode=0x0)

    frames, frag, rest = take_frames(first)
    assert frames == [] and frag is not None and rest == b""

    frames, frag, rest = take_frames(second, frag)
    assert frag is None and rest == b"" and len(frames) == 1
    assert frames[0] == (0x2, body), "the two halves joined back into the whole packet"
    packets, leftover = take_packets(frames[0][1])
    assert leftover == b"" and json.loads(packets[0][2])["cmd"] == "DANMU_MSG"


def test_a_masked_frame_is_unmasked_on_the_way_out():
    frames, frag, rest = take_frames(encode_frame(b"ping", opcode=0x9))
    assert frag is None and rest == b"" and frames == [(0x9, b"ping")]


# --- the clock ---------------------------------------------------------------------

def test_the_timestamp_is_info_zero_four_and_never_the_plausible_looking_one():
    info = danmu_event("x", NOW_MS)["info"]

    assert timestamp_ms(info) == NOW_MS
    assert info[0][5] == -958196773, "the second-scale field that goes negative, kept on purpose"
    assert info[4][0] == 20, "not a clock, whatever it looks like beside a genuine epoch"


def test_the_seconds_fallback_is_used_when_the_millisecond_field_is_absent():
    info = danmu_event("x", NOW_MS)["info"]
    info[0][4] = 0

    assert timestamp_ms(info) == (NOW_MS // 1000) * 1000


def test_a_message_with_no_plausible_time_is_dropped_rather_than_stored():
    """A row no window can find is worse than no row: it counts as evidence and maps to nothing."""
    info = danmu_event("x", NOW_MS)["info"]
    info[0][4] = 25
    info[9] = {"ct": "0"}

    assert timestamp_ms(info) is None
    assert danmaku_message({"cmd": "DANMU_MSG", "info": info}) is None


def test_only_a_typed_message_becomes_a_record():
    assert danmaku_message(other_event()) is None
    assert danmaku_message({"cmd": "DANMU_MSG", "info": ["短"]}) is None
    assert danmaku_message(danmu_event("   ", NOW_MS)) is None

    record = danmaku_message(danmu_event("好看", NOW_MS))
    assert record["ts"] == NOW_MS
    assert record["payloadKind"] == 1
    assert record["payload"] == {"rawText": "好看"}
    assert record["_speaker"] is True, "the slot M1's shape expects is kept"
    assert "_uid" not in record and "_name" not in record


# --- the source, end to end ----------------------------------------------------------

def test_the_auth_packet_is_the_modern_flat_form_and_carries_the_token():
    source, connector = _source([[AUTH_REPLY]])
    source.fetch_after(0)

    assert _auth_body(connector.last) == {
        "uid": 0, "roomid": int(ROOM), "protover": 2, "platform": "web",
        "type": 2, "key": "t" * 64, "buvid": "BUVID3VALUE"}


def test_a_quiet_first_answer_keeps_the_connection_instead_of_calling_it_a_refusal():
    """Silence after Auth is not evidence of a dead room; zero frames and a close is."""
    source, connector = _source([[AUTH_REPLY]])

    page = source.fetch_after(0)

    assert page.records == [] and page.cursor == 0
    assert connector.last.closes == 0
    assert source.stats["connected"] is True


def test_silence_on_a_tls_socket_is_a_quiet_room_and_not_a_dead_connection():
    """Measured on a live room: an ssl socket in non-blocking mode answers an empty read with
    SSLWantReadError. It inherits OSError, so a read loop that treats OSError as failure drops
    and reopens the connection on every poll and stores nothing."""
    source, connector = _source([[AUTH_REPLY]], socket_cls=TlsFakeSocket)

    for _poll in range(4):
        assert source.fetch_after(0).records == []

    assert source.stats["connected"] is True
    assert source.stats["reconnects"] == 0
    assert len(connector.sockets) == 1, "one connection served all four polls"
    assert connector.sockets[0].closes == 0
    assert source.stats["last_error"] == ""


def test_a_refused_token_costs_a_counted_failure_not_a_silent_forever_poll():
    conn = FakeConnInfo(ConnInfo(token="t", hosts=["a.chat", "b.chat"], origin=WORKER))
    source, connector = _source([[refusal_frame()], [refusal_frame(-101)]], conn=conn)

    with pytest.raises(DanmakuSourceError, match="no usable chat server"):
        source.fetch_after(0)

    assert [call[0] for call in connector.calls] == ["a.chat", "b.chat"], "every host was tried"
    assert "refused this token (code -101)" in source.stats["last_error"]
    assert source.stats["connected"] is False


def test_a_bundle_of_events_becomes_rows_in_m1s_own_shape():
    inbound = [AUTH_REPLY, server_frame(bundle(danmu_event("来了", NOW_MS), other_event(),
                                               danmu_event("好看", NOW_MS + 5000)))]
    source, _connector = _source([inbound])

    page = source.fetch_after(0)

    assert [r.text for r in page.records] == ["来了", "好看"]
    assert [r.seq for r in page.records] == [0, 1]
    assert [r.live_id for r in page.records] == [ROOM, ROOM], "addressed by room, as mapped"
    assert [r.timestamp for r in page.records] == [NOW_MS, NOW_MS + 5000]
    assert page.cursor == 2 and page.has_more is False
    assert source.stats["skipped_events"] == 1, "the entry event was counted, not stored"
    assert page.records[0].actor is not None, "the row shape keeps its actor slot"
    assert page.records[0].actor.uid == 0 and page.records[0].actor.name == ""


def test_no_identity_from_the_packet_reaches_a_stored_row():
    """A session folder outlives the broadcast, so who typed must never be in it.

    The fixture's event carries a real uid and nickname; the assertion is that neither
    survives into the row a session writes.
    """
    inbound = [AUTH_REPLY, server_frame(event_json(danmu_event("好看", NOW_MS)))]
    source, _connector = _source([inbound])

    stored = json.dumps([row.to_dict() for row in source.fetch_after(0).records],
                        ensure_ascii=False)

    assert "观众" not in stored and "424242" not in stored
    assert "好看" in stored, "the message itself still lands"


def test_a_resumed_cursor_numbers_from_the_rows_already_on_disk():
    """A live socket has no history to replay, so seq numbering is the only resume there is."""
    inbound = [AUTH_REPLY, server_frame(event_json(danmu_event("新", NOW_MS)))]
    source, _connector = _source([inbound])

    page = source.fetch_after(17)

    assert [r.seq for r in page.records] == [17]
    assert page.cursor == 18
    assert source.fetch_after(17).records == []
    assert source.fetch_after(3).cursor == 18, "a cursor that went backwards is ignored"


def test_a_server_close_is_a_reconnect_not_a_refusal():
    """An hour-old socket ending is normal life; counting it as a failure would end a session."""
    first = [AUTH_REPLY, server_frame(event_json(danmu_event("第一条", NOW_MS)))]
    second = [AUTH_REPLY, server_frame(event_json(danmu_event("第二条", NOW_MS + 60_000)))]
    source, connector = _source([first, second])

    assert [r.text for r in source.fetch_after(0).records] == ["第一条"]
    assert source._pump() == []                        # the room went quiet
    connector.last.chunks.append(server_frame(b"", opcode=0x8))
    source._pump()
    assert source.stats["connected"] is False

    page = source.fetch_after(1)

    assert [r.text for r in page.records] == ["第二条"]
    assert [r.seq for r in page.records] == [1], "numbering continued, never restarted"
    assert len(connector.sockets) == 2, "it reconnected rather than gave up"
    assert connector.sockets[0].closes == 1


def test_a_stale_connection_is_rotated_before_the_server_ends_it():
    settings = Settings(danmaku_ws_max_age_seconds=5.0)
    source, connector = _source([[AUTH_REPLY] for _ in range(20)], settings=settings)

    for poll in range(20):
        source.fetch_after(0)

    assert len(connector.sockets) >= 2, "the connection rotated on its stated age"
    assert source.stats["reconnects"] >= 1
    assert connector.calls[0][1] == 443 and connector.calls[0][2] == "/sub"


def test_a_heartbeat_goes_out_on_the_settings_interval_not_on_every_poll():
    settings = Settings(danmaku_ws_heartbeat_seconds=1.0)
    source, connector = _source([[AUTH_REPLY]], settings=settings, clock=Clock(step=0.4))

    source.fetch_after(0)
    packets = _client_packets(connector.last)
    assert [op for _v, op, _b in packets][0] == OP_JOIN, "Auth is the first thing on the wire"
    assert [op for _v, op, _b in packets][1:] == [OP_HEARTBEAT], "one beat during the handshake"

    source._pump()                          # 0.4 s: the interval is not due
    assert len(_client_packets(connector.last)) == 2
    for _ in range(3):                      # 1.2 s more: exactly one more beat
        source._pump()

    beats = [body for _v, op, body in _client_packets(connector.last) if op == OP_HEARTBEAT]
    assert len(beats) == 2, "the heartbeat follows the interval, not the poll count"
    assert all(body == b"" for body in beats), "the heartbeat body is empty"


def test_a_ping_becomes_a_pong_and_a_heartbeat_reply_is_not_an_event():
    inbound = [AUTH_REPLY,
               server_frame(b"\x00\x00\x00\x05", opcode=0x9),
               server_frame(packet(struct.pack(">I", 1234), OP_HEARTBEAT_REPLY, version=1))]
    source, connector = _source([inbound])

    page = source.fetch_after(0)

    assert page.records == []
    opcode, payload = _decode_client_frame(connector.last.sent[-1])
    assert opcode == 0xA and payload == b"\x00\x00\x00\x05"


def test_a_transport_that_refuses_to_open_reports_a_source_error_with_why():
    source, _connector = _source([], fail=True)

    with pytest.raises(DanmakuSourceError, match="no usable chat server"):
        source.fetch_after(0)


def test_no_token_means_a_source_error_rather_than_an_anonymous_attempt():
    source, _connector = _source([], conn=FakeConnInfo(error="code -352 risk control"))

    with pytest.raises(DanmakuSourceError, match="-352"):
        source.fetch_after(0)


def test_a_non_numeric_room_is_refused_before_anything_is_asked():
    with pytest.raises(DanmakuSourceError, match="must be numeric"):
        BilibiliWsLiveSource(room_id="abc", settings=Settings(), conn=FakeConnInfo())


def test_hosts_from_conn_info_are_used_and_the_settings_ones_are_the_fallback():
    conn = FakeConnInfo(ConnInfo(token="t", hosts=["only.chat"], origin=WORKER))
    source, connector = _source([[AUTH_REPLY]], conn=conn)
    source.fetch_after(0)
    assert connector.calls[0][0] == "only.chat"

    source, connector = _source([[AUTH_REPLY]])
    source.fetch_after(0)
    assert connector.calls[0][0] == Settings().danmaku_ws_hosts[0]


def test_close_releases_the_socket_so_a_stopped_session_leaves_nothing_open():
    source, connector = _source([[AUTH_REPLY]])
    source.fetch_after(0)

    source.close()

    assert connector.last.closes == 1
    assert source.stats["connected"] is False


# --- where a token comes from ---------------------------------------------------------

def test_a_cookie_is_preferred_and_a_worker_is_the_fallback():
    calls: List[Tuple[str, Optional[Dict[str, Any]]]] = []

    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        calls.append((url, body))
        if "getDanmuInfo" in url:
            return {"code": -352, "message": "风控", "data": {}}
        return {"code": 0, "data": {"token": "worker-token",
                                    "host_list": [{"host": "w.chat", "wss_port": 443}],
                                    "fetchMode": "anonymous", "ackMode": "guest"}}

    client = ConnInfoClient(Settings(bilibili_cookie="SESSDATA=x; buvid3=B"), fetcher=fetcher,
                            buvid_provider=lambda: "minted")
    info = client.get(ROOM)

    assert info.origin == WORKER and info.token == "worker-token"
    assert info.hosts == ["w.chat"]
    assert [body is None for _u, body in calls] == [True, False], "the official GET then a POST"
    assert calls[1][0].endswith("/room-conn-info-v2/" + ROOM)


def test_an_official_answer_wins_when_the_cookie_actually_works():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {"code": 0, "data": {"token": "official-token", "host_list": [{"host": "o.chat"}]}}

    client = ConnInfoClient(Settings(bilibili_cookie="SESSDATA=x"), fetcher=fetcher,
                            buvid_provider=lambda: "minted")

    assert client.get(ROOM).origin == OFFICIAL


def test_the_cookie_never_appears_in_an_error_or_a_repr():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {"code": -352, "message": "risk control", "data": {}}

    client = ConnInfoClient(Settings(bilibili_cookie="SESSDATA=not-a-real-value; buvid3=B",
                                     danmaku_conn_worker_allowed=False), fetcher=fetcher,
                            buvid_provider=lambda: "minted")
    with pytest.raises(ConnInfoError) as raised:
        client.get(ROOM)

    assert "not-a-real-value" not in str(raised.value)
    assert "-352" in str(raised.value)

    info = ConnInfo(token="a-token-value", hosts=["h"], origin=OFFICIAL)
    assert "a-token-value" not in repr(info) and "token=***" in repr(info)


def test_the_worker_can_be_switched_off_and_both_refusals_are_said():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raise AssertionError("no provider is allowed to be called")

    client = ConnInfoClient(Settings(danmaku_conn_worker_allowed=False), fetcher=fetcher,
                            buvid_provider=lambda: "minted")
    with pytest.raises(ConnInfoError) as raised:
        client.get(ROOM)

    assert "no Bilibili cookie is configured" in str(raised.value)
    assert "switched off" in str(raised.value)


def test_a_worker_answer_without_hosts_gets_the_verified_ones():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {"code": 0, "data": {"token": "t", "host_list": []}}

    client = ConnInfoClient(Settings(), fetcher=fetcher, buvid_provider=lambda: "minted")

    assert client.get(ROOM).hosts == list(Settings().danmaku_ws_hosts)


def test_a_buvid_comes_from_the_cookie_when_it_carries_one():
    assert ConnInfoClient.buvid_from_cookie("SESSDATA=x; BUVID3= ABCD ; bili_ct=y") == "ABCD"
    assert ConnInfoClient.buvid_from_cookie("SESSDATA=x") == ""

    minted: List[str] = []

    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        minted.append(url)
        return {"code": 0, "data": {"b_3": "fresh-mint"}}

    assert ConnInfoClient(Settings(), fetcher=fetcher).buvid() == "fresh-mint"
    assert any("finger/spi" in url for url in minted)

    cookie_client = ConnInfoClient(Settings(bilibili_cookie="buvid3=IN-THE-COOKIE"),
                                   fetcher=fetcher, buvid_provider=lambda: "never")
    assert cookie_client.buvid() == "IN-THE-COOKIE"


def test_a_minting_that_fails_is_not_a_reason_to_stop_collecting():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raise OSError("dns failed")

    assert ConnInfoClient(Settings(), fetcher=fetcher).buvid() == ""


def test_a_non_numeric_room_is_refused_before_the_network():
    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raise AssertionError("must not be reached")

    client = ConnInfoClient(Settings(), fetcher=fetcher, buvid_provider=lambda: "b")
    with pytest.raises(ConnInfoError, match="numeric room id"):
        client.get("not-a-room")


def test_the_official_call_carries_the_cookie_and_the_rooms_referer():
    seen: List[Tuple[str, Dict[str, str], Optional[Dict[str, Any]]]] = []

    def fetcher(url: str, headers: Dict[str, str],
                body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        seen.append((url, headers, body))
        return {"code": 0, "data": {"token": "t", "host_list": []}}

    ConnInfoClient(Settings(bilibili_cookie="SESSDATA=x"), fetcher=fetcher,
                   buvid_provider=lambda: "b").get(ROOM)

    assert f"id={ROOM}" in seen[0][0] and "getDanmuInfo" in seen[0][0]
    assert seen[0][1]["Cookie"] == "SESSDATA=x"
    assert seen[0][1]["Referer"].endswith(ROOM)
    assert seen[0][2] is None, "the official call is a GET"
    assert len(seen) == 1, "an answer from the first provider stops the asking"


def test_the_outbound_calls_look_like_a_browser_not_a_collector(monkeypatch):
    """The transport the real client uses, checked on the Request it would put on the wire."""
    import urllib.request

    from app.api import danmaku_conn_client as module

    captured: List[Any] = []

    class Response:
        def read(self) -> bytes:
            return b'{"code": 0, "data": {}}'

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    def fake_urlopen(request, timeout=None):
        captured.append(request)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    module._get_json("https://example.test/a", {"Cookie": "SESSDATA=x"}, 5.0)
    module._post_json("https://example.test/b", {"q": 1}, {}, 5.0)

    assert [r.get_header("User-agent") for r in captured] == [BROWSER_USER_AGENT] * 2
    assert captured[0].get_method() == "GET" and captured[1].get_method() == "POST"
    assert captured[1].data == b'{"q": 1}'


def test_the_default_settings_describe_the_measured_protocol():
    settings = Settings()
    assert settings.danmaku_ws_port == 443
    assert settings.danmaku_ws_path == "/sub"
    assert settings.danmaku_ws_protover == 2
    assert settings.danmaku_conn_worker_allowed is True
    assert settings.bilibili_cookie == ""
