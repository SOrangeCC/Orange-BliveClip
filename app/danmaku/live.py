"""Live danmaku collection: keeping a running record of what is said while a session records.

M1's :class:`~app.danmaku.collector.Collector` is a batch pagination walker -- it drains a
finished live from offset 0 to the end and stops. That shape is useless during a recording,
where the interesting end of the list keeps growing, so this module is the tail-polling half of
the same job over the same verified endpoint
(``GET {base}/lives/{liveId}/danmakus?offset=&limit=``, seen by
:class:`~app.api.danmaku_client.DanmakuClient` and parsed by :mod:`app.danmaku.parser`). Normal-
ization is *reused*, not reimplemented: :func:`app.danmaku.normalize.normalize_page` produces
the very :class:`~app.danmaku.models.NormalizedDanmaku` rows M1 writes, so a session slice and a
historical download are the same record shape and M2 reads either without knowing the difference.

Three pieces, and they are deliberately separate:

* :class:`LiveDanmakuSource` -- the seam that knows how to ask for "everything after seq N".
  :class:`DanmakusApiLiveSource` is the implementation that speaks HTTP. Nothing else in this
  module does, which is what makes the collector testable with a scripted fake.
* :class:`SessionDanmakuStore` -- append-only persistence under the recording folder
  (``danmaku/session.jsonl`` plus a ``danmaku/state.json`` written by one writer only), and the
  place that answers "is there evidence for segment *i*".
* :class:`LiveRecord` -- a normalized danmaku plus *how it was timed*: the send timestamp the API
  reported, the wall clock this machine received it at, and the session second that maps to --
  or ``None``, because a message said during a gap between two recorder runs belongs to no file.

Timing here follows :mod:`app.recording.session`: session seconds, never broadcast seconds, and
an unmappable message is kept with ``session_time = None`` rather than forced onto the timeline.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..danmaku.models import NormalizedDanmaku
from ..danmaku.normalize import normalize_page
from ..storage import fsutil

logger = logging.getLogger(__name__)

#: Bumped only when a reader would misinterpret the old shape, never when a field is added.
LIVE_SCHEMA_VERSION = "1.0"

#: Where a session keeps its live danmaku, inside the recording folder. A folder a person can
#: copy is a folder whose danmaku travels with it.
DANMAKU_SUBDIR = "danmaku"
SESSION_JSONL_NAME = "session.jsonl"
STATE_NAME = "state.json"
SLICES_NAME = "slices.json"

#: ``idle`` never started; ``starting`` opened the source; ``collecting`` is polling and
#: answering; ``degraded`` is polling and being refused (still alive, still retrying);
#: ``finished`` the recording ended and the tail was collected; ``unavailable`` gave up after
#: ``max_failures`` refusals -- which is a *collector* ending, not a recording one; ``cancelled``
#: and ``failed`` are the job's own endings.
COLLECTOR_STATES = ("idle", "starting", "collecting", "degraded", "finished",
                    "unavailable", "cancelled", "failed")

#: The collector states that mean it will not produce any more evidence.
TERMINAL_COLLECTOR_STATES = ("finished", "unavailable", "cancelled", "failed")

#: What the store answers when asked whether segment *i* has danmaku evidence. ``sliced`` means
#: the artifact is written and M2 may read it; ``waiting`` means the collector is still running
#: and a slice may still appear; ``no_evidence`` means the collector ended without ever writing
#: one, so waiting any longer would only delay a verdict that never comes.
EVIDENCE_STATES = ("sliced", "waiting", "no_evidence")


class DanmakuSourceError(RuntimeError):
    """The live source could not be used: no live id, a refused request, or a bad answer."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


#: The fields of a Danmakus record that say *who* spoke rather than *what* was said.
IDENTIFYING_FIELDS = ("actorId", "uploadAccountId")


def without_identity(record: NormalizedDanmaku) -> NormalizedDanmaku:
    """The same message with the speaker taken out, in the shape a session folder keeps.

    The live collector never reads an identity out of a chat packet (see
    :func:`app.danmaku.ws._danmaku_record`), so a session folder that outlives a broadcast holds
    no nicknames. An archive page is the opposite: ``frame.actors`` is a table of names and uids
    that every record indexes into. Reusing M1's normalization therefore brings the identity back
    with the text, and this is the one place it comes off -- the message, its time and its kind
    stay, the speaker does not.

    What cannot be promised: ``payload`` is kept because the text *is* the payload, and a mirror
    may put other fields in it. The two identifying columns this endpoint is known to use are
    removed from ``raw`` as well as from the record.
    """
    raw = {key: value for key, value in (record.raw or {}).items()
           if key not in IDENTIFYING_FIELDS}
    return replace(record, actor_id=None, actor=None, upload_account_id=None, raw=raw)


@dataclass(frozen=True)
class LiveRecord:
    """One normalized danmaku plus the timing evidence this collector has about it.

    ``session_time`` is the field everything downstream maps on, and it is ``None`` whenever the
    message's own timestamp falls outside a recorder run's window. ``relative_time`` from the
    normalized record is *not* reused for that -- it belongs to M1's live-start convention, and
    a second meaning for the same number is exactly the kind of ambiguity this project has been
    paying to remove.
    """

    record: NormalizedDanmaku
    session_id: str
    session_time: Optional[float]
    received_at: str
    run_id: str = ""

    @property
    def seq(self) -> int:
        return self.record.seq

    def to_dict(self) -> Dict[str, Any]:
        """The M1 record shape, with the session timing appended under its own names.

        The keys M2 reads (``timestamp``, ``payload_kind``) come through untouched, which is
        what lets a slice file be handed to the frozen analysis stage unmodified.
        """
        payload = self.record.to_dict()
        payload["session_id"] = self.session_id
        payload["session_time"] = self.session_time
        payload["session_time_base"] = "session_seconds_since_media_start"
        payload["received_at"] = self.received_at
        payload["run_id"] = self.run_id
        return payload


@dataclass
class LivePage:
    """One tail answer: the records it carried and where to ask next."""

    records: List[NormalizedDanmaku] = field(default_factory=list)
    cursor: int = 0
    total: Optional[int] = None
    has_more: bool = False

    @property
    def count(self) -> int:
        return len(self.records)


class LiveDanmakuSource(ABC):
    """Ask one live's danmaku list for everything after a sequence number.

    A cursor, not a timestamp: the endpoint is indexed by position in the live's list, and a
    collector that asked by time would have to trust the server's clock and its ordering. The
    caller owns the cursor; this only answers for what comes after it.
    """

    name = "live-source"

    @abstractmethod
    def fetch_after(self, cursor: int) -> LivePage:
        """Records with ``seq >= cursor``, and the cursor to ask with next.

        Raises :class:`DanmakuSourceError` for anything the caller cannot learn from -- a
        refused request, an unparsable answer, a cursor the API disagrees with.
        """

    def close(self) -> None:
        """Release whatever the transport holds. Nothing to do for a stateless client."""


@dataclass
class DanmakusApiLiveSource(LiveDanmakuSource):
    """The live tail of the verified Danmakus mirror endpoint, through :class:`DanmakuClient`.

    ``client`` is injectable and only needs ``get_page(live_id, offset, limit)`` -- the same
    seam M1's collector uses -- so the whole live path is testable without a socket.
    """

    live_id: str
    client: Any
    limit: int = 200

    name = "danmakus-api"

    def __post_init__(self) -> None:
        if not str(self.live_id or "").strip():
            raise DanmakuSourceError(
                "live danmaku collection needs the session's live id; the resolver reported "
                "none, and guessing one would collect another broadcast's messages")
        if int(self.limit) <= 0:
            raise DanmakuSourceError(f"limit must be positive, got {self.limit}")

    def fetch_after(self, cursor: int) -> LivePage:
        offset = max(0, int(cursor))
        try:
            page = self.client.get_page(self.live_id, offset, int(self.limit))
        except DanmakuSourceError:
            raise
        except Exception as e:                      # transport, API code, parse shape
            raise DanmakuSourceError(
                f"the danmaku api refused live offset {offset}: "
                f"{type(e).__name__}: {e}") from e
        records = normalize_page(page, self.live_id, offset)
        # Ask from the highest position actually seen, not from offset + limit: at the tail of a
        # live the answer is usually shorter than requested, and a cursor that ran ahead of the
        # records would step straight over the messages that arrive in between.
        highest = max([r.seq for r in records], default=offset - 1)
        return LivePage(records=records, cursor=max(offset, highest + 1),
                        total=page.total, has_more=bool(page.has_more))


class SessionDanmakuStore:
    """Append-only persistence for one recording session's live danmaku.

    One writer (the collection job) and several readers (the GUI poll, the analysis queue, a
    person), so the append is a plain line write and only ``state.json``/``slices.json`` are
    replaced -- through :func:`app.storage.fsutil.write_json`, which is atomic. A JSONL that a
    crash truncated mid-line therefore costs one skipped line, not a session:
    :meth:`read_rows` counts it instead of failing the reader.
    """

    def __init__(self, folder: Path, *, session_id: str = "",
                 stamp: Any = _now_iso) -> None:
        self.folder = Path(folder)
        self.dir = self.folder / DANMAKU_SUBDIR
        self.session_id = str(session_id or "")
        #: Injectable clock so a test can prove the tail rules without waiting for a second.
        self._stamp = stamp
        self._handle: Optional[Any] = None
        self._path = self.dir / SESSION_JSONL_NAME

    # --- layout -------------------------------------------------------------

    @property
    def jsonl_path(self) -> Path:
        return self._path

    @property
    def state_path(self) -> Path:
        return self.dir / STATE_NAME

    @property
    def slices_path(self) -> Path:
        return self.dir / SLICES_NAME

    # --- writing --------------------------------------------------------------

    def open(self) -> None:
        """Hold the JSONL open for append.

        Held rather than reopened per batch: a session collects for hours, and one handle whose
        position only ever moves forward is what makes an append cheap and a crash lose at most
        the line being written.
        """
        if self._handle is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("a", encoding="utf-8")

    def append(self, rows: Iterable[LiveRecord]) -> int:
        """Write rows as JSONL, one line each, flushed. Returns how many were written."""
        written = 0
        for row in rows:
            self.open()
            self._handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
            written += 1
        if written:
            self._handle.flush()
        return written

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None

    def write_state(self, **changes: Any) -> Dict[str, Any]:
        """Replace ``state.json`` with the collector's latest word, merged over what is there.

        Merging rather than writing a fresh document is what lets a resumed session keep the
        counts and the first-collection stamp from the run that ended: the state is about the
        *session*, and a run is only part of it.
        """
        current: Dict[str, Any] = {}
        if self.state_path.exists():
            try:
                current = fsutil.read_json_dict(self.state_path)
            except (ValueError, OSError):
                current = {}
        current.setdefault("schema_version", LIVE_SCHEMA_VERSION)
        current.setdefault("session_id", self.session_id)
        current.setdefault("started_at", self._stamp())
        current.update(changes)
        current["updated_at"] = self._stamp()
        if self.session_id:
            current["session_id"] = self.session_id
        fsutil.write_json(self.state_path, current)
        return current

    def record_slice(self, index: int, **facts: Any) -> Dict[str, Any]:
        """Say in ``slices.json`` what was written for segment ``index``.

        The file is the answer to "has this segment's evidence settled", and it is written only
        by the collector, so a per-segment record is a real completion marker rather than a
        guess from file mtimes.
        """
        raw = self.read_slices()
        slices = raw.get("slices") or {}
        entry = dict(slices.get(str(index)) or {})
        entry.update(facts)
        entry.setdefault("session_id", self.session_id)
        entry["updated_at"] = self._stamp()
        slices[str(index)] = entry
        raw.setdefault("schema_version", LIVE_SCHEMA_VERSION)
        raw["session_id"] = self.session_id or raw.get("session_id") or ""
        raw["slices"] = slices
        raw["updated_at"] = self._stamp()
        fsutil.write_json(self.slices_path, raw)
        return entry

    # --- reading --------------------------------------------------------------

    def state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            return fsutil.read_json_dict(self.state_path)
        except (ValueError, OSError) as e:
            logger.warning("unreadable collector state at %s: %s", self.state_path, e)
            return {}

    def read_slices(self) -> Dict[str, Any]:
        if not self.slices_path.exists():
            return {}
        try:
            return fsutil.read_json_dict(self.slices_path)
        except (ValueError, OSError) as e:
            logger.warning("unreadable slice record at %s: %s", self.slices_path, e)
            return {}

    def sliced_indices(self) -> List[int]:
        """Segments whose evidence is already written."""
        slices = self.read_slices().get("slices") or {}
        return sorted(int(key) for key in slices if str(key).lstrip("-").isdigit())

    def slice_record(self, index: int) -> Optional[Dict[str, Any]]:
        return (self.read_slices().get("slices") or {}).get(str(index))

    def state_value(self, name: str, default: Any = None) -> Any:
        value = self.state().get(name, default)
        return default if value is None else value

    @property
    def collector_state(self) -> str:
        value = str(self.state_value("state", "idle"))
        return value if value in COLLECTOR_STATES else "idle"

    @property
    def terminal(self) -> bool:
        """True when no further evidence can arrive for this session."""
        return self.collector_state in TERMINAL_COLLECTOR_STATES

    def read_rows(self) -> Tuple[List[Dict[str, Any]], int]:
        """Stream the session JSONL: (rows, lines that could not be read).

        The second figure matters. A line a crash left half-written is a fact about this
        session that a report should carry, and silently dropping it would make a session look
        shorter than it was without saying so.
        """
        rows: List[Dict[str, Any]] = []
        malformed = 0
        if not self._path.exists():
            return rows, malformed
        with self._path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if isinstance(row, dict):
                    rows.append(row)
                else:
                    malformed += 1
        return rows, malformed

    def rows_in(self, start: float, end: float) -> List[Dict[str, Any]]:
        """Rows whose session second falls in ``[start, end)`` -- boundary rows included.

        Half-open on purpose, and matching :meth:`app.recording.session.SegmentWindow.contains`:
        a message at the exact second one segment ends and the next begins belongs to the file
        that starts there. Two rules that disagree here would put a boundary message in both
        slices or in neither, and a danmaku is exactly the kind of evidence a person checks.
        """
        rows, _ = self.read_rows()
        return [row for row in rows
                if row.get("session_time") is not None
                and start <= float(row["session_time"]) < end]

    def evidence_for(self, index: int) -> str:
        """``sliced`` / ``waiting`` / ``no_evidence`` for one closed segment.

        Derived from the store's own two facts -- was a slice written, and can the collector
        still write one -- so an analysis pass reading this after a crash gets the same answer
        as the collector that wrote it. ``waiting`` cannot last forever: a job that died without
        closing its state is read as ``unavailable`` by whoever restarts the session, and a
        recorder that ended tells the collector to close it.
        """
        if self.slice_record(index) is not None:
            return "sliced"
        return "no_evidence" if self.terminal else "waiting"

    def counts(self) -> Dict[str, int]:
        rows, malformed = self.read_rows()
        return {"records": len(rows), "unmapped": sum(1 for r in rows
                                                      if r.get("session_time") is None),
                "malformed_lines": malformed}
