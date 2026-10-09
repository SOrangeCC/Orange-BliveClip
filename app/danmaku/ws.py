"""Live danmaku from Bilibili's own chat WebSocket, for the session that is recording now.

M1's collector and :class:`~app.danmaku.live.DanmakusApiLiveSource` both walk a *mirror's* list of
a finished live, keyed by that mirror's own ``liveId``. Measured on 2026-10-05 against a room that
was broadcasting: the mirror's correct ``liveId`` still reported ``danmakusCount 0``, ``/delta``
and ``/full`` decoded to an empty ``frame.records``, and ``/danmakus/after`` answered "no visible
finished live". Its realtime content depends on whether a third-party capture core happens to cover
the room, which is not something this project can ask for. That is why a recording ended with no
danmaku evidence at all.

This source asks Bilibili instead, over the connection a browser's own chat panel uses. Five things
the probes established and the code has to honour:

* **A token is required, and nothing else is.** An Auth packet without ``key`` -- in either the
  flat modern form or the legacy ``{"cmd":"Join"}`` form -- gets the socket closed with zero data
  frames on every host tried. The token comes from :mod:`app.api.danmaku_conn_client`.
* **The Auth packet is the modern flat one.** ``{"uid":0,"roomid":<int>,"protover":<n>,
  "platform":"web","type":2,"key":<token>,"buvid":<buvid3>}``, sent in an **uncompressed** packet
  (header version 1). The ``{"cmd":"Auth","args":[...]}`` form still circulating in tutorials is
  refused instantly.
* **``protover`` decides the payload.** 3 -- what the web client now asks for -- makes the server
  push protobuf, which this build does not decode. 2 asks for zlib-wrapped JSON and 1 for plain
  JSON; both were measured answering with real ``DANMU_MSG`` frames.
* **An ``op=5`` body is a bundle.** It concatenates further packets, each with its own 16-byte
  header, so it has to be split again. Reading that bundle as one JSON document is how a probe
  counted 61 frames and zero danmaku.
* **The sub-packets keep ``op=5`` and drop to version 0.** So splitting has to stop on "this body
  is not framing", not on "this body is another bundle", or a JSON payload gets parsed as a header.

Timestamps: ``info[0][4]`` is epoch **milliseconds** (measured 2.1 s ahead of this machine's clock,
inside the collector's slice grace) and ``info[9]["ts"]`` is the same moment in seconds. The
``info[4][0]`` field a probe originally read is not a clock at all -- it reported 4/16/18/20/24
beside a genuine epoch in the same array -- so nothing here reads it.

Only ``DANMU_MSG`` becomes a row: it is the message a viewer typed, which is what the heat signal
counts. Entries, gifts and rank changes are counted and dropped. M1's row shape has an ``actor``
field, so a speaker slot is kept to hold that shape, but **no identity is read out of the packet
and nothing identifying is stored** -- the heat signal needs who-typed-nothing, and a session
folder that outlives the broadcast should not carry a room's nicknames.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import socket
import ssl
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..api.danmaku_conn_client import ConnInfo, ConnInfoClient
from ..config.settings import Settings
from .live import DanmakuSourceError, LiveDanmakuSource, LivePage
from .models import Actor, DanmakuPage, RawRecord
from .normalize import normalize_page

logger = logging.getLogger(__name__)

#: What :mod:`app.danmaku.normalize` reads as "a real typed danmaku" (``payload.rawText``).
PAYLOAD_KIND_CHAT = 1

OP_HEARTBEAT = 2          #: client -> server, empty body
OP_HEARTBEAT_REPLY = 3    #: server -> client, a four-byte online count
OP_MESSAGE = 5            #: server -> client, one event or a bundle of them
OP_JOIN = 7               #: client -> server, the Auth packet
OP_AUTH_REPLY = 8         #: client -> server, the handshake acknowledgement

#: How long to wait for the first answer after an Auth. A refused token costs *zero* frames and an
#: immediate close, so silence really does mean refusal -- and finding that out here is what lets
#: the next host be tried instead of reporting a dead room.
DEFAULT_READ_BUDGET_SECONDS = 2.0

#: Below this an epoch-milliseconds field is not a clock. ``info[0][5]`` is a second-scale number
#: in the same array that the probes saw go negative, so plausibility is checked, not assumed.
PLAUSIBLE_EPOCH_MS = 10 ** 12


def encode_frame(payload: bytes, opcode: int = 0x2) -> bytes:
    """One client->server WebSocket frame: FIN set, masked, unfragmented."""
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < (1 << 16):
        header.append(0x80 | 126)
        header += struct.pack(">H", length)
    else:
        header.append(0x80 | 127)
        header += struct.pack(">Q", length)
    mask = os.urandom(4)
    header += mask
    return bytes(header) + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def packet(body: bytes, op: int, version: int = 1) -> bytes:
    """One Bilibili packet: ``>IHHII`` of (total, 16, version, op, seq=1), then the body."""
    payload = zlib.compress(body) if version == 2 else body
    return struct.pack(">IHHII", 16 + len(payload), 16, version, op, 1) + payload


def decode_packet_header(buf: bytes) -> Tuple[int, int, int, int, int]:
    return struct.unpack(">IHHII", buf[:16])


def take_packets(buf: bytes) -> Tuple[List[Tuple[int, int, bytes]], bytes]:
    """Split complete packets off the front of ``buf``; ``buf`` may hold any whole number of them.

    The leftover is returned rather than dropped, because a packet can straddle two WebSocket
    frames and the next round has to see its first bytes again.

    An ``op=5`` body is a bundle of further packets, so it is split again -- but a body that yields
    no sub-packets **is** the payload. That fallback is not cosmetic: the sub-packets keep ``op=5``
    with a JSON body, and re-splitting a JSON body reads its first sixteen bytes as a header.
    """
    out: List[Tuple[int, int, bytes]] = []
    while len(buf) >= 16:
        total, _header, version, op, _seq = decode_packet_header(buf)
        if total < 16 or total > len(buf):
            break
        body, buf = buf[16:total], buf[total:]
        if version in (2, 3):
            try:
                body = zlib.decompress(body)
            except zlib.error as e:
                logger.debug("op=%d body would not inflate (version %d): %s", op, version, e)
                out.append((version, op, body))
                continue
        if op != OP_MESSAGE:
            out.append((version, op, body))
            continue
        nested, remainder = take_packets(body)
        out.extend(nested or [(version, op, body)])
        if nested and remainder.strip(b"\x00"):
            logger.debug("an op=5 bundle left %d unparseable byte(s)", len(remainder))
    return out, buf


def take_frames(buf: bytes,
                frag: Optional[Tuple[int, bytes]] = None
                ) -> Tuple[List[Tuple[int, bytes]], Optional[Tuple[int, bytes]], bytes]:
    """Decode complete WebSocket frames, joining any that the server fragmented.

    Returns ``(frames, fragment, rest)``. ``fragment`` is the half-read frame to carry into the
    next call and ``rest`` the bytes that do not yet hold a whole frame; a frame counted as
    complete only when its own FIN bit arrived, so a payload split across two reads cannot be
    parsed as JSON early and lost.
    """
    frames: List[Tuple[int, bytes]] = []
    pos = 0
    while len(buf) - pos >= 2:
        first, second = buf[pos], buf[pos + 1]
        fin = bool(first & 0x80)
        opcode = first & 0x0F
        length = second & 0x7F
        head = pos + 2
        if length == 126:
            if len(buf) - head < 2:
                break
            length = struct.unpack(">H", buf[head:head + 2])[0]
            head += 2
        elif length == 127:
            if len(buf) - head < 8:
                break
            length = struct.unpack(">Q", buf[head:head + 8])[0]
            head += 8
        masked = bool(second & 0x80)             # not in the server's side of the protocol
        if masked:
            if len(buf) - head < 4:
                break
            head += 4
        if len(buf) - head < length:
            break
        payload = buf[head:head + length]
        if masked:
            mask = buf[head - 4:head]
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        pos = head + length
        if opcode == 0x0 and frag is not None:   # continuation
            opcode = frag[0]
            payload = frag[1] + payload
            frag = None
        elif frag is not None:
            # A new primary frame while a fragment is still open: the stream lost its way.
            logger.debug("discarding %d byte(s) of an unfinished frame", len(frag[1]))
            frag = None
        if not fin:
            frag = (opcode, payload)
            continue
        frames.append((opcode, payload))
    return frames, frag, buf[pos:]


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)
    return value if isinstance(value, int) else None


def timestamp_ms(info: List[Any]) -> Optional[int]:
    """Epoch milliseconds for one message: ``info[0][4]``, else ``info[9]["ts"]`` seconds."""
    if isinstance(info[0], list) and len(info[0]) > 4:
        candidate = _as_int(info[0][4])
        if candidate is not None and candidate >= PLAUSIBLE_EPOCH_MS:
            return candidate
    if len(info) > 9 and isinstance(info[9], dict):
        seconds = _as_int(info[9].get("ts"))
        if seconds is not None and seconds >= PLAUSIBLE_EPOCH_MS // 1000:
            return seconds * 1000
    return None


def danmaku_message(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One ``DANMU_MSG`` as the mirror's record shape, or None when it is not a usable one.

    Shaped like ``frame.records[]`` on purpose. :func:`app.danmaku.normalize.normalize_page` is
    M1's own normalizer, and handing it a mirror-shaped record is what makes a live row and a
    historical row the same document -- which is what lets the frozen analysis stage read a
    session slice without knowing the slice came off a socket.
    """
    if payload.get("cmd") != "DANMU_MSG":
        return None
    info = payload.get("info")
    if not isinstance(info, list) or len(info) < 2:
        return None
    text = info[1] if isinstance(info[1], str) else ""
    if not text.strip():
        return None

    moment = timestamp_ms(info)
    if moment is None:
        # A message with no time belongs to no segment. Storing it would count as a record while
        # being invisible to every window, which is a worse shape than dropping it.
        logger.debug("a DANMU_MSG with no usable timestamp was dropped")
        return None

    # Who typed it is deliberately not read out of the packet: the uid and nickname at
    # info[2] are the only identifying material a DANMU_MSG carries, and nothing
    # downstream counts them. ``_speaker`` keeps just the fact that there was one, so
    # the batch can still fill the actor slot M1's row shape expects.
    record: Dict[str, Any] = {
        "ts": moment,
        "type": _as_int(info[0][1]) if isinstance(info[0], list) and len(info[0]) > 1 else None,
        "payloadKind": PAYLOAD_KIND_CHAT,
        "payload": {"rawText": text},
    }
    if len(info) > 2 and isinstance(info[2], list) and info[2]:
        record["_speaker"] = True
    return record


def open_socket(host: str, port: int, path: str,
                timeout: float) -> Tuple[Any, bytes]:
    """TLS, the upgrade request, and whatever bytes arrived with the response headers."""
    context = ssl.create_default_context()
    raw = socket.create_connection((host, port), timeout=timeout)
    sock = context.wrap_socket(raw, server_hostname=host)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               f"Sec-WebSocket-Version: 13\r\nOrigin: https://live.bilibili.com\r\n\r\n")
    sock.sendall(request.encode("ascii"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    head, _, rest = buf.partition(b"\r\n\r\n")
    status = head.split(b"\r\n", 1)[0].decode("latin1", "replace")
    if "101" not in status:
        sock.close()
        raise OSError(f"upgrade refused: {status.strip() or 'no response'}")
    return sock, rest


@dataclass
class BilibiliWsLiveSource(LiveDanmakuSource):
    """Everything said in one room from the moment this source connects.

    ``fetch_after`` is a **drain**, not a request: the socket stays open between the collector's
    polls and each call returns what arrived since the last one. A cursor is still carried,
    because the collector keeps one and resumes from it -- but a live socket has no history to
    replay, so its only job here is to keep ``seq`` numbering consistent with the rows a resumed
    session already wrote to disk.
    """

    room_id: str
    settings: Settings = field(default_factory=Settings)
    conn: Optional[ConnInfoClient] = None
    #: ``connector(host, port, path, timeout) -> (socket, pending bytes)``. Injectable so the
    #: framing above is testable without a network and without a room that happens to be live.
    connector: Callable[[str, int, str, float], Tuple[Any, bytes]] = field(
        default=open_socket, repr=False)
    clock: Callable[[], float] = time.monotonic
    read_budget: float = DEFAULT_READ_BUDGET_SECONDS

    name = "bilibili-ws"

    def __post_init__(self) -> None:
        key = str(self.room_id or "").strip()
        if not key.isdigit():
            raise DanmakuSourceError(f"a chat room id must be numeric, got {key!r}")
        self.room_id = key
        if self.conn is None:
            self.conn = ConnInfoClient(self.settings)
        self._sock: Optional[Any] = None
        self._rx = b""
        self._frag: Optional[Tuple[int, bytes]] = None
        self._next_seq = 0
        self._opened_at: Optional[float] = None
        self._beat_at = 0.0
        self._skipped = 0
        self._reconnects = 0
        self._last_error = ""

    # --- the seam ----------------------------------------------------------------------

    def fetch_after(self, cursor: int) -> LivePage:
        # A resumed session's rows are already on disk with their own seq numbers. Never reuse
        # one: a duplicate seq is a row the collector's ``_seen`` set would silently swallow.
        self._next_seq = max(self._next_seq, max(0, int(cursor)))
        self._reconnect_if_stale()
        packets = self._connect() if self._sock is None else []
        packets = packets + self._pump()
        records = self._records(packets)
        if not records:
            return LivePage(records=[], cursor=self._next_seq, total=None, has_more=False)
        page = self._as_page(records)
        normalized = normalize_page(page, live_id=self.room_id, page_offset=self._next_seq,
                                    seq_start=self._next_seq)
        self._next_seq += len(normalized)
        return LivePage(records=normalized, cursor=self._next_seq, total=None, has_more=False)

    def close(self) -> None:
        self._disconnect()

    @property
    def stats(self) -> Dict[str, Any]:
        """This source's own account of the run, for a status line or a test."""
        return {"connected": self._sock is not None, "reconnects": self._reconnects,
                "skipped_events": self._skipped, "next_seq": self._next_seq,
                "last_error": self._last_error}

    # --- parsing -------------------------------------------------------------------------

    def _records(self, packets: List[Tuple[int, int, bytes]]) -> List[Dict[str, Any]]:
        found: List[Dict[str, Any]] = []
        for _version, op, body in packets:
            if op == OP_AUTH_REPLY:
                self._note_refusal(body)
                continue
            if op == OP_HEARTBEAT_REPLY:
                continue                        # a four-byte online count, not an event
            if op != OP_MESSAGE:
                continue
            for payload in self._json_items(body):
                record = danmaku_message(payload)
                if record is not None:
                    found.append(record)
                elif payload.get("cmd"):
                    self._skipped += 1          # an entry, a gift, a rank count -- not chat
        return found

    def _json_items(self, body: bytes) -> List[Dict[str, Any]]:
        try:
            payload = json.loads(body.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError) as e:
            logger.debug("a chat body was not JSON (%s); %d byte(s) skipped", e, len(body))
            self._skipped += 1
            return []
        items = payload if isinstance(payload, list) else [payload]
        return [item for item in items if isinstance(item, dict)]

    def _as_page(self, records: List[Dict[str, Any]]) -> DanmakuPage:
        """Give every speaker its own anonymous slot in this batch's actor table.

        ``actorId`` is a position in *this* batch's actor list, which is the rule
        :func:`normalize_page` documents. The slot is blank on purpose: identity never
        leaves :func:`_danmaku_record`, so there is nothing to index here.
        """
        actors: List[Actor] = []
        for record in records:
            if record.pop("_speaker", False):
                record["actorId"] = len(actors)
                actors.append(Actor(uid=0, name=""))
            else:
                record["actorId"] = None
        return DanmakuPage(
            total=len(records), offset=self._next_seq, limit=len(records), has_more=False,
            actors=actors,
            room_emojis=[],
            records=[RawRecord(raw=record) for record in records],
            raw={"source": self.name, "room_id": self.room_id})

    # --- transport -----------------------------------------------------------------------

    def _connect(self) -> List[Tuple[int, int, bytes]]:
        """Open on whichever host answers, and return the packets that proved it worked."""
        try:
            info = self.conn.get(self.room_id)
        except Exception as e:
            raise DanmakuSourceError(f"no chat token for room {self.room_id}: {e}") from e
        failures: List[str] = []
        for host in (info.hosts or list(self.settings.danmaku_ws_hosts)):
            try:
                packets = self._open(host, info)
            except Exception as e:
                self._disconnect()
                failures.append(f"{host}: {type(e).__name__}: {e}")
                continue
            self._opened_at = self.clock()
            self._beat_at = self._opened_at
            logger.info("chat socket open on %s via %s", host, info.origin)
            return packets
        raise DanmakuSourceError(
            f"room {self.room_id} offered no usable chat server ({'; '.join(failures)})")

    def _open(self, host: str, info: ConnInfo) -> List[Tuple[int, int, bytes]]:
        sock, pending = self.connector(host, int(self.settings.danmaku_ws_port),
                                       self.settings.danmaku_ws_path, self.settings.timeout)
        self._sock, self._rx, self._frag = sock, pending, None
        auth = {"uid": 0, "roomid": int(self.room_id),
                "protover": int(self.settings.danmaku_ws_protover), "platform": "web",
                "type": 2, "key": info.token, "buvid": self.conn.buvid()}
        self._send(json.dumps(auth, separators=(",", ":")).encode("utf-8"), OP_JOIN, version=1)
        self._beat_at = self.clock()
        deadline = self.clock() + self.read_budget
        seen: List[Tuple[int, int, bytes]] = []
        while self.clock() < deadline:
            seen.extend(self._pump(wait=max(0.0, deadline - self.clock())))
            if seen:
                # An answer that says "this token is refused" is not a connection. Handing it
                # back as one would leave the collector polling a socket that carries nothing
                # for the rest of the session, and a refusal that never reaches the collector's
                # failure budget is a silent dead room rather than a reported one.
                refusal = self._refusal_in(seen)
                if refusal:
                    self._drop(refusal)
                    raise OSError(refusal)
                return seen
            if self._sock is None:
                raise OSError("the chat server closed the connection without answering")
        logger.debug("the chat server sent nothing for %.1fs after Auth; keeping the connection",
                     self.read_budget)
        return seen

    def _send(self, body: bytes, op: int, version: int = 1) -> None:
        if self._sock is None:
            raise DanmakuSourceError("the chat socket is not open")
        self._sock.sendall(encode_frame(packet(body, op, version=version)))

    def _pump(self, wait: float = 0.0) -> List[Tuple[int, int, bytes]]:
        """Read what is available and return the packets it completed.

        ``wait=0`` means "do not block": a round must not sit on a quiet room, because the same
        thread is the one that decides whether this session's closed segments get sliced. A
        positive wait is only used while authenticating, where an answer is the evidence.
        """
        out: List[Tuple[int, int, bytes]] = []
        if self._sock is None:
            return out
        try:
            if wait > 0:
                self._sock.settimeout(wait)
            else:
                self._sock.setblocking(False)
        except (OSError, ValueError):
            return out
        while True:
            try:
                chunk = self._sock.recv(65536)
            except (BlockingIOError, ssl.SSLWantReadError):
                # A TLS socket answers "nothing has arrived yet" with SSLWantReadError, which
                # inherits from OSError rather than from BlockingIOError. Caught as a failure it
                # drops a healthy connection on the first quiet poll, and a collector that
                # reconnects every second collects nothing.
                break
            except (socket.timeout, TimeoutError):
                break
            except (ConnectionError, OSError) as e:
                self._drop(f"read failed: {type(e).__name__}: {e}")
                break
            if not chunk:
                self._drop("the chat server closed the connection")
                break
            self._rx += chunk
            frames, self._frag, self._rx = take_frames(self._rx, self._frag)
            for opcode, payload in frames:
                if opcode == 0x9:                       # ping -> pong, the same bytes back
                    try:
                        self._sock.sendall(encode_frame(payload, opcode=0xA))
                    except (OSError, AttributeError) as e:
                        self._drop(f"pong failed: {type(e).__name__}: {e}")
                    continue
                if opcode == 0x8:
                    self._drop("the chat server sent a close frame")
                    continue
                if opcode in (0x1, 0x2):
                    packets, leftover = take_packets(payload)
                    if leftover.strip(b"\x00"):
                        logger.debug("a chat frame left %d partial byte(s)", len(leftover))
                    out.extend(packets)
            if wait > 0 and out:
                break
            if self._sock is None:
                break               # a close frame or a failed pong ended this connection
        self._beat()
        return out

    def _beat(self) -> None:
        """Keep the connection alive. The collector polls faster than this fires by default."""
        if self._sock is None:
            return
        interval = float(self.settings.danmaku_ws_heartbeat_seconds)
        if interval <= 0 or self.clock() - self._beat_at < interval:
            return
        try:
            self._send(b"", OP_HEARTBEAT, version=1)
        except (DanmakuSourceError, OSError) as e:
            self._drop(f"heartbeat failed: {e}")
            return
        self._beat_at = self.clock()

    def _note_refusal(self, body: bytes) -> None:
        """An ``op=8`` that carries a non-zero code is the server refusing this token."""
        reason = self._refusal_in([(1, OP_AUTH_REPLY, body)])
        if reason:
            self._drop(reason)

    def _refusal_in(self, packets: List[Tuple[int, int, bytes]]) -> str:
        """The reason these packets say the token was refused, or "" when they do not.

        Silence is not a refusal and is read as one: an ``op=8`` with an empty body is the
        success reply, so only a non-zero ``code`` in a JSON body counts.
        """
        for _version, op, body in packets:
            if op != OP_AUTH_REPLY:
                continue
            try:
                payload = json.loads(body.decode("utf-8", "replace"))
            except (ValueError, UnicodeDecodeError):
                continue
            code = payload.get("code") if isinstance(payload, dict) else None
            if code not in (None, 0):
                return f"the chat server refused this token (code {code})"
        return ""

    def _drop(self, reason: str) -> None:
        """Lose the socket and say why. The next round reconnects.

        Not an error to report upward: a chat server that ends an hour-old connection is behaving
        normally, and a collector that counted every one of them as a refusal would give up on a
        session's danmaku over the ordinary life of a socket.
        """
        self._last_error = reason
        logger.debug("dropping the chat socket: %s", reason)
        self._disconnect()

    def _disconnect(self) -> None:
        if self._sock is None:
            return
        try:
            self._sock.close()
        except OSError:
            pass
        self._sock, self._rx, self._frag = None, b"", None
        self._opened_at = None

    def _reconnect_if_stale(self) -> None:
        """Replace a connection this source has held for too long, before it fails on its own.

        The conn-info answer carries a ``refresh_rate`` whose unit was never established, so this
        rotates on a stated age rather than on a guessed one -- and a rotation costs one poll's
        worth of messages at most, not a session.
        """
        max_age = float(self.settings.danmaku_ws_max_age_seconds)
        if self._sock is None or max_age <= 0 or self._opened_at is None:
            return
        if self.clock() - self._opened_at >= max_age:
            self._reconnects += 1
            self._drop(f"this connection is older than {max_age:.0f}s")
