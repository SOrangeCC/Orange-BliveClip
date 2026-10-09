"""Parsing of a raw Danmakus envelope into a :class:`DanmakuPage`.

The one subtle, verified rule that must be preserved: ``frame.actors`` is a
*per-page* lookup table and a record's ``actorId`` is an index into *that
page's* actors only. We build the index from the page itself and never reuse
an index across pages.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from .models import Actor, DanmakuPage, RawRecord, RoomEmoji


class PageParseError(ValueError):
    """Raised when an envelope is structurally unusable."""


def _coerce_index(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _parse_actors(frame: Mapping[str, Any]) -> List[Actor]:
    out: List[Actor] = []
    for a in frame.get("actors") or []:
        if not isinstance(a, Mapping):
            continue
        out.append(Actor(uid=_coerce_index(a.get("uid")), name=str(a.get("name") or "")))
    return out


def _parse_room_emojis(frame: Mapping[str, Any]) -> List[RoomEmoji]:
    out: List[RoomEmoji] = []
    for e in frame.get("roomEmojis") or []:
        if not isinstance(e, Mapping):
            continue
        out.append(
            RoomEmoji(name=str(e.get("name") or ""), resource=str(e.get("resource") or ""))
        )
    return out


def _parse_records(frame: Mapping[str, Any]) -> List[RawRecord]:
    return [RawRecord(raw=r) for r in (frame.get("records") or []) if isinstance(r, Mapping)]


def build_actor_index(actors: List[Actor]) -> Dict[int, Actor]:
    """Position -> Actor map for a single page. Keys are *this page's* positions."""
    return {i: a for i, a in enumerate(actors)}


def parse_page(envelope: Dict[str, Any]) -> DanmakuPage:
    """Parse a full Danmakus envelope (``{code,message,data}``).

    Only structural validity is checked here (presence of ``data.frame``); the
    ``code`` success check is the client's job so this function stays focused on
    shape.
    """
    if not isinstance(envelope, dict):
        raise PageParseError("envelope is not a JSON object")
    data = envelope.get("data")
    if not isinstance(data, dict):
        raise PageParseError("missing/invalid 'data' object")
    frame = data.get("frame")
    if not isinstance(frame, dict):
        raise PageParseError("missing/invalid 'data.frame' object")

    return DanmakuPage(
        total=_coerce_index(data.get("total")),
        offset=_coerce_index(data.get("offset")),
        limit=_coerce_index(data.get("limit")),
        has_more=bool(data.get("hasMore", False)),
        actors=_parse_actors(frame),
        room_emojis=_parse_room_emojis(frame),
        records=_parse_records(frame),
        raw=envelope,
    )
