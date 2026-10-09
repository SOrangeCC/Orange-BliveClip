"""Normalize a parsed page into the unified :class:`NormalizedDanmaku` layout.

Two deliberate rules:

* ``actor`` is resolved from the *current page's* actor index only -- the index
  passed in must be built from the same page's ``frame.actors``.
* ``relative_time`` is computed only when a live start time (ms) is provided;
  otherwise it stays ``None`` so we never fabricate a timestamp we don't have.
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Any, Dict, List, Mapping, Optional

from .models import DanmakuPage, NormalizedDanmaku, RawRecord

logger = logging.getLogger(__name__)

# payloadKind -> which payload field carries the human text.
_CHAT_TEXT = 1      # payload.rawText  (real chat danmaku)
_ANNOUNCE_TEXT = 9  # payload.text     (announcements / notices)
_ROOM_EMOJI = 2     # payload.roomEmojiId -> index into this page's roomEmojis


def _iso_from_ms(ts: Optional[int]) -> Optional[str]:
    if ts is None:
        return None
    try:
        return _dt.datetime.fromtimestamp(ts / 1000.0).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def extract_text(
    record: RawRecord, room_emojis: Mapping[int, Any]
) -> str:
    """Pull the display text for a record based on its ``payloadKind``."""
    kind = record.payload_kind
    payload = record.payload
    if kind == _CHAT_TEXT:
        return str(payload.get("rawText") or "")
    if kind == _ANNOUNCE_TEXT:
        return str(payload.get("text") or "")
    if kind == _ROOM_EMOJI:
        emoji_id = payload.get("roomEmojiId")
        emoji = room_emojis.get(_coerce_int(emoji_id)) if emoji_id is not None else None
        if emoji is None:
            logger.warning(
                "roomEmojiId %r out of range for this page's roomEmojis; using empty text",
                emoji_id,
            )
            return ""
        return getattr(emoji, "name", str(emoji)) or ""
    # kind 0 and anything unrecognized: no text.
    return ""


def _coerce_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def normalize_page(
    page: DanmakuPage,
    live_id: str,
    page_offset: int,
    live_start_ms: Optional[int] = None,
    seq_start: Optional[int] = None,
) -> List[NormalizedDanmaku]:
    """Normalize every record of ``page``.

    Args:
        page: parsed page.
        live_id: the live this page belongs to.
        page_offset: offset this page was requested at (recorded per record).
        live_start_ms: live start (ms epoch); required for ``relative_time``.
        seq_start: starting global sequence number for this page's first record.
            Defaults to ``page_offset`` -- the API's offset is the 0-based index of
            the page's first record, so that is the true global sequence start.
    """
    if seq_start is None:
        seq_start = page_offset
    # Per-page index only: record.actorId is only valid against THIS page.
    actor_index: Dict[int, "object"] = {i: a for i, a in enumerate(page.actors)}
    emoji_index: Dict[int, "object"] = {i: e for i, e in enumerate(page.room_emojis)}

    out: List[NormalizedDanmaku] = []
    for pos, record in enumerate(page.records):
        actor_id = record.actor_id
        actor = None
        if actor_id is not None:
            found = actor_index.get(actor_id)
            if found is None:
                logger.warning(
                    "actorId %s out of range for this page (page offset=%s); leaving actor=None",
                    actor_id,
                    page_offset,
                )
            else:
                actor = found

        ts = record.ts
        relative_time: Optional[float] = None
        if ts is not None and live_start_ms is not None:
            relative_time = round((ts - live_start_ms) / 1000.0, 3)

        out.append(
            NormalizedDanmaku(
                live_id=live_id,
                offset=page_offset,
                seq=seq_start + pos,
                timestamp=ts,
                timestamp_iso=_iso_from_ms(ts),
                relative_time=relative_time,
                actor_id=actor_id,
                actor=actor,
                upload_account_id=record.upload_account_id,
                type=record.type,
                payload_kind=record.payload_kind,
                text=extract_text(record, emoji_index),
                raw=record.raw,
            )
        )
    return out
