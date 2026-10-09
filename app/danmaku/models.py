"""Data models for the M1 danmaku collector.

Shapes mirror the *verified* API responses (no guessed fields):

Danmakus envelope::

    {"code": 200, "message": "成功",
     "data": {"total": N, "offset": O, "limit": L, "hasMore": bool,
              "frame": {"actors": [...], "roomEmojis": [...], "records": [...]}}}

A ``frame.records`` item::

    {"ts": <ms>, "type": <int>, "actorId": <int|absent>,
     "uploadAccountId": <int>, "payloadKind": <int>, "payload": {...}}

Room info envelope::

    {"code": 0, "msg": "ok", "data": {"uid":..., "room_id":..., "title":..., ...}}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _as_int(value: Any) -> Optional[int]:
    """Best-effort int coercion; returns None for missing/non-int values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class Actor:
    """One entry of a page's ``frame.actors`` lookup table."""

    uid: int
    name: str

    def to_dict(self) -> Dict[str, Any]:
        return {"uid": self.uid, "name": self.name}


@dataclass
class RoomEmoji:
    """One entry of a page's ``frame.roomEmojis`` lookup table."""

    name: str
    resource: str

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "resource": self.resource}


@dataclass
class RawRecord:
    """A single ``frame.records`` item.

    ``raw`` is the source of truth (kept verbatim); the properties are
    convenience accessors into it. ``actorId`` / ``uploadAccountId`` are
    distinct concepts -- do not conflate them.
    """

    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def ts(self) -> Optional[int]:
        return _as_int(self.raw.get("ts"))

    @property
    def type(self) -> Optional[int]:
        return _as_int(self.raw.get("type"))

    @property
    def actor_id(self) -> Optional[int]:
        # Present on chat/emoji events; absent on some system events (e.g. type 11).
        return _as_int(self.raw.get("actorId"))

    @property
    def upload_account_id(self) -> Optional[int]:
        return _as_int(self.raw.get("uploadAccountId"))

    @property
    def payload_kind(self) -> Optional[int]:
        return _as_int(self.raw.get("payloadKind"))

    @property
    def payload(self) -> Dict[str, Any]:
        p = self.raw.get("payload")
        return p if isinstance(p, dict) else {}


@dataclass
class DanmakuPage:
    """A parsed Danmakus API page. ``raw`` holds the full envelope so the
    collector can persist it verbatim for later re-parsing."""

    total: int
    offset: int
    limit: int
    has_more: bool
    actors: List[Actor]
    room_emojis: List[RoomEmoji]
    records: List[RawRecord]
    raw: Dict[str, Any]

    @property
    def record_count(self) -> int:
        return len(self.records)


@dataclass
class NormalizedDanmaku:
    """The unified record layout handed to downstream heat analysis.

    ``actor`` is resolved ONLY from the page that carried the record (see
    ``actor_id`` note). ``relative_time`` is computed only when the caller
    supplies a live start time.
    """

    live_id: str
    offset: int
    seq: int
    timestamp: Optional[int]
    timestamp_iso: Optional[str]
    relative_time: Optional[float]
    actor_id: Optional[int]
    actor: Optional[Actor]
    upload_account_id: Optional[int]
    type: Optional[int]
    payload_kind: Optional[int]
    text: str
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "live_id": self.live_id,
            "offset": self.offset,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "timestamp_iso": self.timestamp_iso,
            "relative_time": self.relative_time,
            "actor_id": self.actor_id,
            "actor": self.actor.to_dict() if self.actor is not None else None,
            "upload_account_id": self.upload_account_id,
            "type": self.type,
            "payload_kind": self.payload_kind,
            "text": self.text,
            "raw": self.raw,
        }


@dataclass
class RoomInfo:
    """Bilibili room/channel info (roomId <-> uid mapping)."""

    room_id: Optional[int]
    uid: Optional[int]
    title: Optional[str]
    live_status: Optional[int]
    area_name: Optional[str]
    parent_area_name: Optional[str]
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "uid": self.uid,
            "title": self.title,
            "live_status": self.live_status,
            "area_name": self.area_name,
            "parent_area_name": self.parent_area_name,
        }
