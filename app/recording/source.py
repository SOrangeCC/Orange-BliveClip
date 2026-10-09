"""Turning a room id into something FFmpeg can read.

Same policy as :class:`app.api.live_source.LiveSource`: this module owns the *seam* and no
network code, so the recording path can be built and tested without a live endpoint. The
adapter that does speak to Bilibili is
:class:`app.recording.bilibili.BilibiliStreamResolver`, written against the playurl
response shape that was verified by hand (see ``docs/RECORDING.md``) rather than guessed.

Keeping the two apart is what lets :class:`~app.recording.job.RecordingJob` stay testable:
it only ever asks a resolver for a :class:`~app.recording.backends.StreamSource`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict

from .backends import StreamSource


class StreamResolver(ABC):
    """Resolve a room id to one playable stream source."""

    #: Human-readable name, shown by the GUI and recorded in the manifest.
    name = "resolver"

    @abstractmethod
    def resolve(self, room_id: str) -> StreamSource:
        """Return the source to record for ``room_id``, or raise :class:`ResolveError`."""


class ResolveError(RuntimeError):
    """The room cannot be recorded: unknown, offline, or no playable stream found."""


@dataclass
class StaticStreamResolver(StreamResolver):
    """A fixed room -> source table. Used by tests and by manual FFmpeg trials."""

    sources: Dict[str, StreamSource] = field(default_factory=dict)

    name = "static"

    def resolve(self, room_id: str) -> StreamSource:
        key = str(room_id).strip()
        if not key:
            raise ResolveError("no room id given")
        source = self.sources.get(key)
        if source is None:
            raise ResolveError(f"no stream source is configured for room {key!r}")
        return source
