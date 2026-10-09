"""Client for the Danmakus mirror API.

Endpoint (verified): GET {base}/lives/{liveId}/danmakus?offset=&limit=

The envelope uses ``code: 200`` for success. This client validates that and
hands the collector a parsed :class:`DanmakuPage` plus the raw envelope.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from ..config.settings import Settings
from ..danmaku.models import DanmakuPage
from ..danmaku.parser import PageParseError, parse_page
from .http import ApiError, HttpError, get_json

logger = logging.getLogger(__name__)


class DanmakuClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def get_page(self, live_id: str, offset: int, limit: int) -> DanmakuPage:
        """Fetch one page and return (parsed page). The raw envelope is on
        ``page.raw`` for persistence."""
        url = self.settings.danmakus_url(live_id)
        envelope: Dict[str, Any] = get_json(
            url,
            {"offset": offset, "limit": limit},
            timeout=self.settings.timeout,
            max_retries=self.settings.max_retries,
            backoff_base=self.settings.backoff_base,
            user_agent=self.settings.user_agent,
        )

        code = envelope.get("code")
        if code != self.settings.danmaku_success_code:
            raise ApiError(
                f"danmakus API returned non-success code={code!r} "
                f"message={envelope.get('message')!r} for live_id={live_id} offset={offset}",
                code,
                url,
            )

        try:
            page = parse_page(envelope)
        except PageParseError as e:
            raise ApiError(f"failed to parse danmakus page: {e}", code, url) from e
        return page
