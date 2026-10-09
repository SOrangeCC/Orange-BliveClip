"""Room id -> a stream URL FFmpeg can read, using only verified endpoints.

The resolver is the only place that knows Bilibili responds the way it does; the
recording job and the backend see a :class:`~app.recording.backends.StreamSource`. That
keeps :class:`~app.recording.job.RecordingJob` free of API details, which is what
``StreamResolver`` in :mod:`app.recording.source` exists for.

One rule comes straight out of the 2026-10-04 endpoint probes (evidence:
``.probe-playurl/``): **an offline room still returns signed FLV URLs, and the CDN refuses
them**, while ``durl[].length`` is 0 for both offline rooms *and* a room that is genuinely
broadcasting -- a live FLV has no finite duration. So ``length`` is not an availability
signal and the resolver does not read it. Liveness comes from the room-info endpoint, which
is checked before the playurl answer is trusted. The answer can list several CDN entries and
they are not equally usable: an entry whose signed ``expires``/``deadline`` is already in the
past is stale, and an entry whose host this machine cannot name-resolve is unreachable, so
both are skipped in favour of the next one and the resolution only fails when nothing is
left. A resolution failure says which step refused, per candidate.

Quality selection and HLS are not implemented: the modern ``getRoomPlayInfo`` endpoint does
answer for a live room, but the legacy endpoint already yields a stream FFmpeg opens, so no
second answer model is parsed until something needs it.
"""

from __future__ import annotations

import socket
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..api.bilibili_client import BilibiliClient
from ..api.http import ApiError, HttpError
from ..api.playurl_client import PlayUrl, PlayurlClient
from ..config.settings import Settings
from .backends import StreamSource
from .source import ResolveError, StreamResolver

#: ``room/v1/Room/get_info`` -> ``data.live_status``. Only 1 means "broadcasting now";
#: 0 is "not started yet" and 2 is what the probe room reported while offline.
LIVE_STATUS_LIVING = 1
LIVE_STATUS_LABELS = {0: "not started", 1: "living", 2: "replay/offline"}


def host_resolves(host: str) -> bool:
    """Can this machine name-resolve ``host`` at all?

    A real recording died on exactly this on 2026-10-04: playUrl listed a
    ``d1--cn-gotchaNN.bilivideo.com`` entry first and that pool does not resolve from
    outside China, so FFmpeg exited on "Failed to resolve hostname" while the very next
    entry in the same answer was reachable. This asks the resolver, not the CDN -- it
    touches no stream and spends no signed token.
    """
    if not host:
        return False
    try:
        socket.getaddrinfo(host, None)
    except OSError:                       # ``socket.gaierror`` is one
        return False
    return True



@dataclass
class BilibiliStreamResolver(StreamResolver):
    """Resolve a room id to one FLV stream source.

    ``rooms`` and ``playurls`` are injectable so tests can drive the whole path without
    network access; the deterministic fixtures in ``tests/test_bilibili_resolver.py`` use
    exactly the response shapes captured during the probe.
    """

    settings: Settings = field(default_factory=Settings)
    rooms: Optional[BilibiliClient] = None
    playurls: Optional[PlayurlClient] = None
    #: Set False only for a controlled experiment: without it an offline room resolves to
    #: a URL the CDN will refuse.
    require_live: bool = True
    #: Injectable clock so the staleness rule is testable without waiting for a real hour.
    clock: Callable[[], float] = time.time
    #: Injectable name check, so the candidate rule is testable without a DNS stack.
    reachable: Callable[[str], bool] = host_resolves

    name = "bilibili-playurl"

    def __post_init__(self) -> None:
        if self.rooms is None:
            self.rooms = BilibiliClient(self.settings)
        if self.playurls is None:
            self.playurls = PlayurlClient(self.settings)

    def resolve(self, room_id: str) -> StreamSource:
        key = str(room_id).strip()
        if not key:
            raise ResolveError("no room id given")

        info = self._call(lambda: self.rooms.get_room_info(key),
                          f"could not check room {key}")
        status = info.live_status
        if self.require_live and status != LIVE_STATUS_LIVING:
            label = LIVE_STATUS_LABELS.get(status if status is not None else -1,
                                           f"code {status}")
            raise ResolveError(
                f"room {key} is not broadcasting ({label}); a playurl answer would be "
                f"refused by the CDN")

        answer = self._call(lambda: self.playurls.get_play_urls(key),
                            f"room {key} returned no playable stream")
        if not answer.urls:
            raise ResolveError(f"room {key} reported no stream url")
        best: Optional[PlayUrl] = None
        refused: List[str] = []
        for entry in answer.urls:
            expires_at = entry.expires_at
            if expires_at is not None and expires_at <= self.clock():
                # A live answer is signed about an hour ahead; a past date means this entry is
                # left over from an earlier session, and the CDN will refuse it.
                refused.append(f"{entry.host}: signature expired at {expires_at}")
                continue
            if not self.reachable(entry.host):
                refused.append(f"{entry.host}: this machine cannot resolve the name")
                continue
            best = entry
            break
        if best is None:
            raise ResolveError(f"room {key} offered no stream this machine can use "
                               f"({'; '.join(refused)})")
        return StreamSource(
            url=best.url,
            referer=self.settings.bilibili_live_referer_base + key,
            # The CDN answered 403 to ffmpeg's own Lavf agent and 200 to this same url with
            # an explicit agent, so the header has to travel with the source.
            user_agent=self.settings.user_agent,
            label=f"room {key} / {best.kind} / qn{answer.current_qn} / {best.host}",
            # ``up_session`` is what get_info reports for the current broadcast (empty while
            # offline). Its shape matches the live uuid the danmaku API keys on, but that
            # match is an observation, not a verified equivalence -- see docs/RECORDING.md.
            live_id=str((info.raw or {}).get("up_session") or "").strip() or None,
        )

    @staticmethod
    def _call(action, failure: str):
        """Turn transport/API failures into ResolveError: the job's only failure contract."""
        try:
            return action()
        except (ApiError, HttpError) as e:
            raise ResolveError(f"{failure}: {e}") from e
