"""Client for the Bilibili official room-info endpoint.

Endpoint (verified): GET {url}?room_id=  ->  {code: 0, msg:"ok", data:{...}}

Note: ``room_id`` (channel) and ``liveId`` (a specific live's uuid) are
*distinct* concepts. This client maps a room_id to its channel/anchor info only.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from ..config.settings import Settings
from ..danmaku.models import RoomInfo
from .http import ApiError, get_json
from ..danmaku.models import _as_int

logger = logging.getLogger(__name__)


class BilibiliClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def get_room_info(self, room_id: str) -> RoomInfo:
        url = self.settings.bilibili_room_info_url
        envelope: Dict[str, Any] = get_json(
            url,
            {"room_id": room_id},
            timeout=self.settings.timeout,
            max_retries=self.settings.max_retries,
            backoff_base=self.settings.backoff_base,
            user_agent=self.settings.user_agent,
        )
        code = envelope.get("code")
        if code != self.settings.bilibili_success_code:
            raise ApiError(
                f"bilibili room info returned non-success code={code!r} "
                f"msg={envelope.get('msg')!r} for room_id={room_id}",
                code,
                url,
            )
        data = envelope.get("data") or {}
        if not isinstance(data, dict):
            raise ApiError(f"bilibili room info 'data' not an object for room_id={room_id}", code, url)
        return RoomInfo(
            room_id=_as_int(data.get("room_id")),
            uid=_as_int(data.get("uid")),
            title=data.get("title"),
            live_status=_as_int(data.get("live_status")),
            area_name=data.get("area_name"),
            parent_area_name=data.get("parent_area_name"),
            raw=data,
        )
