"""Runtime configuration.

Design rule (from M1 spec): business values -- liveId, roomId, API base URL --
must NOT be hardcoded inside business logic. They flow in through these settings
(or CLI arguments) so the collector is reusable across rooms/lives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
from urllib.parse import quote


@dataclass
class Settings:
    """Configuration for the danmaku collector.

    Defaults match the endpoints that were verified during exploration, but
    every one of them is overridable so nothing is welded into the logic.
    """

    # --- Danmakus mirror API -------------------------------------------------
    # GET {danmaku_base_url}/lives/{liveId}/danmakus?offset=&limit=
    danmaku_base_url: str = "https://ukamnads.icu/api/v3"
    # The Danmakus envelope reports success via ``code: 200`` (NOT 0).
    danmaku_success_code: int = 200

    # --- Bilibili official room-info API -------------------------------------
    # GET {bilibili_room_info_url}?room_id=  ->  {code: 0, data:{...}}
    bilibili_room_info_url: str = (
        "https://api.live.bilibili.com/room/v1/Room/get_info"
    )
    bilibili_success_code: int = 0

    # --- Bilibili live playurl API -------------------------------------------
    # Verified 2026-10-04 against a real room (id withheld; 90000001 below is the synthetic
    # stand-in this repository uses, and the probe output stayed on the developer machine):
    #   GET {bilibili_playurl_url}?cid=<room_id>&platform=web&quality_option=0
    #     -> {code: 0, data: {current_qn, accept_quality[], durl[]: {url, length, ...}}}
    # 0 means "let the API pick". What actually lands is measured, not asked for: a
    # cookie-less recording of that room on 2026-10-05 came out 1280x720 at 1.17 Mbps, and
    # the same room answered current_qn 250 to quality_option 0, 400 and 10000 alike -- the
    # anonymous ceiling is the ceiling whatever is requested.
    # So this asks for 原画 and sends the login cookie below when there is one; asking
    # harder changes nothing for a cookie-less caller, and it does not break the call.
    bilibili_playurl_url: str = "https://api.live.bilibili.com/room/v1/Room/playUrl"
    bilibili_playurl_quality_option: int = 10000
    # The CDN refuses a request that does not present a live.bilibili.com Referer, so
    # the recorder has to send it. Only the base is stored; the room id is appended.
    bilibili_live_referer_base: str = "https://live.bilibili.com/"

    # --- Bilibili chat WebSocket (live danmaku during a recording) -------------
    # Verified 2026-10-05 against a real room (recorded here as the synthetic stand-in
    # 90000002): the chat
    # server only answers after an Auth packet carrying a token, and the token comes from
    # this endpoint. Anonymous calls return code -352 -- measured with eight header and
    # cookie combinations, including a freshly minted buvid3/buvid4, and from a real
    # browser too -- so the call needs a login cookie.
    bilibili_danmuinfo_url: str = (
        "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo"
    )
    #: A pasted Bilibili cookie header ("SESSDATA=...; buvid3=..."). Empty means the
    #: official conn-info call will be refused with -352 and the worker below is used.
    #: It is a login credential: never logged, never written to a session artifact.
    bilibili_cookie: str = ""
    #: The anonymous fallback, and the reason it is opt-out rather than opt-in: this is
    #: an undocumented third-party endpoint with no contract, so it can answer today and
    #: refuse tomorrow, and a session must degrade quietly instead of failing loudly.
    danmaku_conn_worker_url: str = "https://workers.laplace.cn/bilibili/room-conn-info-v2/"
    danmaku_conn_worker_allowed: bool = True
    #: The chat hosts, used when conn-info answers but lists none. ``/sub`` is the only
    #: path that upgrades; ``/`` returns 403.
    danmaku_ws_hosts: Tuple[str, ...] = ("broadcastlv.chat.bilibili.com",
                                         "broadcastlv-mixed.chat.bilibili.com")
    danmaku_ws_port: int = 443
    danmaku_ws_path: str = "/sub"
    #: The server closes an idle connection; the web client beats about every 30 s.
    danmaku_ws_heartbeat_seconds: float = 25.0
    #: Reconnect -- and re-resolve conn-info -- this often. The token carries a
    #: ``refresh_rate`` whose unit was never established, so a session that records for
    #: hours rotates the connection instead of assuming the token lasts.
    danmaku_ws_max_age_seconds: float = 1800.0
    #: 2 asks the server for zlib-wrapped JSON. 3 is the protobuf default the web client
    #: now uses, which this build does not decode; 0/1 also work but cost more bytes.
    danmaku_ws_protover: int = 2

    # --- HTTP behaviour ------------------------------------------------------
    timeout: float = 30.0
    max_retries: int = 3
    # Exponential backoff base (seconds): delay ~= base * 2**attempt + jitter.
    backoff_base: float = 1.0
    user_agent: str = "blive-clip/0.1 (M1 danmaku collector)"

    # --- Pagination ----------------------------------------------------------
    # The API echoes the requested limit; 2000 was observed to work.
    page_size: int = 2000

    def danmakus_url(self, live_id: str) -> str:
        """Build the danmakus endpoint for a live (liveId is URL-quoted)."""
        return "{}/lives/{}/danmakus".format(
            self.danmaku_base_url.rstrip("/"), quote(live_id, safe="")
        )
