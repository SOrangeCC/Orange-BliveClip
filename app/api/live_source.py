"""Live-list discovery interface (M1: interface only, not implemented).

The real live-list endpoint has NOT been verified, so per the M1 spec we define
the seam the next milestone will implement rather than guess at it.

roomId and liveId are distinct:
  * roomId -> a channel/anchor (e.g. 90000001 -- the synthetic stand-in used in tests)
  * liveId -> one specific live on that channel (a uuid)

A concrete adapter will resolve roomId -> the list of past lives (liveIds +
start times) and let the caller pick one to feed into the collector.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Live:
    """A single past live as reported by a LiveSource adapter."""

    live_id: str
    room_id: Optional[str] = None
    title: Optional[str] = None
    # Live start time as epoch milliseconds, if the source provides it.
    start_ms: Optional[int] = None
    # Raw source record, preserved for inspection.
    raw: Optional[dict] = None


class LiveSource(ABC):
    """Discover past lives for a room, and fetch a single live's metadata."""

    @abstractmethod
    def list_lives(self, room_id: str) -> List[Live]:
        """Return the list of past lives for ``room_id``.

        Not implemented in M1 -- the underlying endpoint is unverified.
        """
        raise NotImplementedError("LiveSource.list_lives is not implemented in M1")

    @abstractmethod
    def get_live(self, live_id: str) -> Live:
        """Return metadata for a single live.

        Not implemented in M1 -- the underlying endpoint is unverified.
        """
        raise NotImplementedError("LiveSource.get_live is not implemented in M1")
