"""Client for the Bilibili live playurl endpoint.

Verified on 2026-10-04 against one room that was offline and one that was actually
broadcasting. Their real ids are not in this repository: every room number and live id
here is a synthetic stand-in (90000001 = the offline probe room, 90000002 = the live one),
so the sentences below describe measurements, not addresses to try.

    GET {bilibili_playurl_url}?cid=<room_id>&platform=web&quality_option=0
      -> {code: 0, data: {current_qn, current_quality, accept_quality[],
                          quality_description[], durl[]: {url, length, order,
                          stream_type, p2p_type}}}

What the probes proved, and what they did not:

* The call itself needs **no cookie and no SESSDATA**; both a browser User-Agent and the
  project's own User-Agent got ``code: 0``.
* An offline room still gets a *structurally valid* answer: two signed ``.flv`` urls. The
  CDN then answered 403/404 for those urls. **A successful playurl response is not proof
  that anything can be recorded** -- liveness has to be checked against the room-info
  endpoint first.
* 2026-10-04, the live room above (``live_status=1``): the same
  endpoint returns ``current_qn=250``, two ``.flv`` options, and **``length: 0`` for both**.
  A live FLV stream has no finite duration, so ``length`` says nothing about availability --
  it is 0 for offline rooms *and* for living ones. What does differ is the signed query: a
  live answer carries ``expires``/``deadline`` about an hour into the future, and
  :func:`signed_expiry` reads that so a stale answer can be refused on its own terms.
* ``ffprobe -referer https://live.bilibili.com/<room>`` opened that url directly:
  ``flv`` container, h264 1280x720 at 60 fps plus aac 48 kHz stereo, ``duration=N/A``.
* The modern ``xlive/web-room/v2/index/getRoomPlayInfo`` endpoint reported
  ``playurl_info: null`` while a room was offline. On 2026-10-04, for a live room, it
  returned the nested ``playurl.stream`` structure with ``protocol_name=http_stream``,
  ``format_name=flv``, ``accept_qn=[10000, 400, 250]`` and split ``host``/``base_url``/
  ``extra`` fields. Its shape is therefore now observed but still **not parsed**: the
  legacy endpoint already yields a recordable stream, and adding a second answer model
  without a need for it would be speculative. Quality selection and HLS stay unimplemented.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from ..config.settings import Settings
from ..danmaku.models import _as_int
from .http import ApiError, get_json

logger = logging.getLogger(__name__)

#: The signed live urls carry their own death date under one of these query keys (the
#: 2026-10-04 probe of a broadcasting room saw both, equal, about one hour apart).
EXPIRY_KEYS = ("expires", "deadline")


def signed_expiry(url: str) -> Optional[int]:
    """Return the epoch second this signed url stops working, or None if it does not say.

    Only reads the non-secret timing parameters; the signature parameters are never parsed.
    """
    query = parse_qs(urlparse(url).query)
    for key in EXPIRY_KEYS:
        for value in query.get(key) or ():
            if value.lstrip("-").isdigit():
                return int(value)
    return None


@dataclass(frozen=True)
class PlayUrl:
    """One stream option the CDN was asked to serve, as returned by the endpoint."""

    url: str
    kind: str                      # "flv" / "hls" / "unknown", read off the url
    order: int = 0
    length_seconds: float = 0.0    # FLV live answers report 0 -- not an availability signal
    raw: Dict[str, Any] = None     # type: ignore[assignment]

    @property
    def host(self) -> str:
        return urlparse(self.url).hostname or ""

    @property
    def expires_at(self) -> Optional[int]:
        return signed_expiry(self.url)


@dataclass(frozen=True)
class PlayurlInfo:
    """The whole playurl answer: the options plus the quality the API picked."""

    room_id: str
    current_qn: int
    accept_quality: List[str]
    urls: List[PlayUrl]
    raw: Dict[str, Any] = None     # type: ignore[assignment]


class PlayurlClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def get_play_urls(self, room_id: str) -> PlayurlInfo:
        """Return the stream options for ``room_id``.

        Raises :class:`~app.api.http.ApiError` when the API reports a non-zero code and
        :class:`~app.api.http.HttpError` on transport failure. Note the documented caveat:
        an offline room is a *success* here, with unusable urls.
        """
        url = self.settings.bilibili_playurl_url
        quality = self.settings.bilibili_playurl_quality_option
        envelope: Dict[str, Any] = get_json(
            url,
            {"cid": str(room_id), "platform": "web",
             # The legacy endpoint calls the target quality ``quality_option`` and the newer
             # ones ``qn``; an unknown parameter is ignored, so both go out.
             "quality_option": quality, "qn": quality},
            timeout=self.settings.timeout,
            max_retries=self.settings.max_retries,
            backoff_base=self.settings.backoff_base,
            user_agent=self.settings.user_agent,
            # The same login the chat token is asked for. Without it the CDN serves at most
            # 720p no matter how the answer describes its own quality, so 1080P is only
            # reachable with a cookie -- and a cookie is only sent because the user pasted it.
            cookie=self.settings.bilibili_cookie,
        )
        code = envelope.get("code")
        if code != self.settings.bilibili_success_code:
            raise ApiError(
                f"bilibili playurl returned non-success code={code!r} "
                f"msg={envelope.get('message') or envelope.get('msg')!r} "
                f"for room_id={room_id}",
                code,
                url,
            )
        data = envelope.get("data") or {}
        if not isinstance(data, dict):
            raise ApiError(f"bilibili playurl 'data' not an object for room_id={room_id}",
                           code, url)
        rows = data.get("durl") or []
        if not isinstance(rows, list):
            raise ApiError(f"bilibili playurl 'durl' not a list for room_id={room_id}",
                           code, url)
        urls = [PlayUrl(url=str(row["url"]), kind=stream_kind(str(row.get("url") or "")),
                        order=_as_int(row.get("order")) or 0,
                        length_seconds=float(_as_int(row.get("length")) or 0),
                        raw=row)
                for row in rows if isinstance(row, dict) and row.get("url")]
        return PlayurlInfo(
            room_id=str(room_id),
            current_qn=_as_int(data.get("current_qn")) or 0,
            accept_quality=[str(q) for q in (data.get("accept_quality") or [])],
            urls=urls,
            raw=data,
        )


def stream_kind(url: str) -> str:
    """Name the stream kind from the path, since the API does not label it."""
    path = urlparse(url).path.lower()
    if path.endswith(".flv"):
        return "flv"
    if path.endswith(".m3u8"):
        return "hls"
    return "unknown"
