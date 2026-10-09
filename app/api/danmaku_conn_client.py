"""Where a chat-WebSocket token comes from: the room's conn-info.

Bilibili's chat server refuses every packet until the client presents a token, and the only
endpoint that hands one out is ``getDanmuInfo`` -- which answers **code -352** for an anonymous
caller. Measured 2026-10-05 against a real room (its id is replaced by this repository's
synthetic stand-in 90000002) across eight header and cookie combinations
(bare, buvid3, buvid3+buvid4+b_nut, with/without Referer and Origin, with the ``type`` parameter
dropped) and from inside a real browser: every one returned -352 with an empty ``host_list``. So
a token needs either a login cookie or somebody else's server.

Two providers, in this order:

* the official call with a pasted cookie -- no third party, and the user's own credential;
* an anonymous worker that a chat-overlay site runs, which answers with
  ``fetchMode: "anonymous", ackMode: "guest"`` and needs nothing.

The second is opt-out rather than opt-in, and it is worth saying why in the code rather than in a
commit message: it is undocumented, it has no contract, and it can start refusing on any day. A
session that cannot collect danmaku still records -- :mod:`app.recording.collection` reports a
refused collector as ``unavailable``, not as a failed recording -- so the cost of that endpoint
disappearing is a session's chat, not the session.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..config.settings import Settings

logger = logging.getLogger(__name__)

#: Bilibili's risk control reads the agent as part of the fingerprint, so these calls do not go
#: out under the collector's own tag.
BROWSER_USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

OFFICIAL = "bilibili (cookie)"
WORKER = "anonymous worker"

#: The device id the Auth packet sends alongside the token. minted anonymously, and read back out
#: of a pasted cookie when it carries one.
SPI_URL = "https://api.bilibili.com/x/frontend/finger/spi"


class ConnInfoError(RuntimeError):
    """No provider would hand out a token, with each refusal said."""


def _post_json(url: str, body: Dict[str, Any], headers: Dict[str, str],
               timeout: float) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"User-Agent": BROWSER_USER_AGENT,
                                          "Content-Type": "application/json",
                                          "Accept": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def _get_json(url: str, headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_USER_AGENT,
                                               "Accept": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


@dataclass(frozen=True)
class ConnInfo:
    """One chat server to reach and the token it expects, plus where they came from."""

    token: str
    hosts: List[str]
    origin: str
    #: Which platform the token came from, kept for the session's own record. Never the token.
    raw: Dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def __repr__(self) -> str:
        return f"ConnInfo(origin={self.origin!r}, hosts={self.hosts!r}, token=***)"


@dataclass
class ConnInfoClient:
    """Ask for a room's chat token, cookie first and the anonymous worker second."""

    settings: Settings
    #: Injectable transport so no test has to touch a socket.
    fetcher: Optional[Callable[[str, Dict[str, str], Optional[Dict[str, Any]]], Dict[str, Any]]] = None
    buvid_provider: Optional[Callable[[], str]] = None

    def __post_init__(self) -> None:
        if self.fetcher is None:
            self.fetcher = self._transport
        if self.buvid_provider is None:
            self.buvid_provider = self._mint_buvid

    def _transport(self, url: str, headers: Dict[str, str],
                   body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if body is None:
            return _get_json(url, headers, self.settings.timeout)
        return _post_json(url, body, headers, self.settings.timeout)

    # --- buvid ----------------------------------------------------------------

    @staticmethod
    def buvid_from_cookie(cookie: str) -> str:
        """The ``buvid3`` a pasted cookie already carries, or ""."""
        for part in str(cookie or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name.lower() == "buvid3":
                return value.strip()
        return ""

    def _mint_buvid(self) -> str:
        """A device id for an anonymous session, which the Auth packet sends as ``buvid``.

        The endpoint hands one out to anybody; it is not a login and grants nothing on its own.
        """
        try:
            envelope = self.fetcher(SPI_URL, {"Referer": "https://live.bilibili.com/"}, None)
        except Exception as e:                    # an id we cannot mint is not a session to lose
            logger.debug("buvid minting failed: %s", e)
            return ""
        data = envelope.get("data") or {}
        return str(data.get("b_3") or "") if isinstance(data, dict) else ""

    def buvid(self) -> str:
        cookie = str(self.settings.bilibili_cookie or "").strip()
        return self.buvid_from_cookie(cookie) if cookie else (self.buvid_provider() or "")

    # --- providers -------------------------------------------------------------

    def official(self, room_id: str) -> Optional[ConnInfo]:
        """The verified answer shape, or None -- the cookie is the caller's to supply."""
        cookie = str(self.settings.bilibili_cookie or "").strip()
        if not cookie:
            return None
        url = ("{}?{}".format(self.settings.bilibili_danmuinfo_url,
                              urllib.parse.urlencode({"id": room_id, "type": 0})))
        try:
            envelope = self.fetcher(url, {"Cookie": cookie,
                                          "Referer": self.settings.bilibili_live_referer_base
                                          + room_id}, None)
        except Exception as e:
            raise ConnInfoError(f"the official conn-info call failed: {type(e).__name__}: {e}")
        data = envelope.get("data") or {}
        if envelope.get("code") != self.settings.bilibili_success_code or not data.get("token"):
            # -352 lands here too. The code is quoted and the cookie never is.
            raise ConnInfoError(
                f"the official conn-info call returned code {envelope.get('code')!r} "
                f"({str(envelope.get('message') or envelope.get('msg') or '')[:40]!r}); "
                f"the configured cookie did not satisfy it")
        hosts = [str(entry.get("host") or "") for entry in (data.get("host_list") or [])
                 if isinstance(entry, dict) and entry.get("host")]
        return ConnInfo(token=str(data["token"]), hosts=hosts, origin=OFFICIAL,
                        raw={"fetchMode": data.get("fetchMode"),
                             "ackMode": data.get("ackMode")})

    def worker(self, room_id: str) -> Optional[ConnInfo]:
        """The anonymous third-party route, or None when it is switched off."""
        if not self.settings.danmaku_conn_worker_allowed:
            return None
        base = self.settings.danmaku_conn_worker_url
        url = base + urllib.parse.quote(str(room_id), safe="")
        try:
            envelope = self.fetcher(url, {"Origin": "https://chat.laplace.live",
                                          "Referer": "https://chat.laplace.live/"}, {})
        except Exception as e:
            raise ConnInfoError(f"the anonymous conn-info worker failed: "
                                f"{type(e).__name__}: {e}")
        data = envelope.get("data") or {}
        if envelope.get("code") != 0 or not data.get("token"):
            raise ConnInfoError(
                f"the anonymous conn-info worker returned code {envelope.get('code')!r} "
                f"({str(envelope.get('message') or '')[:40]!r})")
        hosts = [str(entry.get("host") or "") for entry in (data.get("host_list") or [])
                 if isinstance(entry, dict) and entry.get("host")]
        return ConnInfo(token=str(data["token"]), hosts=hosts, origin=WORKER,
                        raw={"fetchMode": data.get("fetchMode"),
                             "ackMode": data.get("ackMode")})

    # --- the answer ------------------------------------------------------------

    def get(self, room_id: str) -> ConnInfo:
        key = str(room_id or "").strip()
        if not key.isdigit():
            raise ConnInfoError(f"a chat token needs a numeric room id, got {key!r}")
        refused: List[str] = []
        providers = ((self.official, "no Bilibili cookie is configured, so the official "
                                    "conn-info call was not attempted"),
                     (self.worker, "the anonymous conn-info worker is switched off"))
        for provider, missing in providers:
            try:
                info = provider(key)
            except ConnInfoError as e:
                refused.append(str(e))
                continue
            if info is None:
                refused.append(missing)
                continue
            if not info.hosts:
                info = ConnInfo(token=info.token, hosts=list(self.settings.danmaku_ws_hosts),
                                origin=info.origin, raw=info.raw)
            logger.info("danmaku chat token from %s for room %s", info.origin, key)
            return info
        raise ConnInfoError("; ".join(refused) or "no conn-info provider answered")

