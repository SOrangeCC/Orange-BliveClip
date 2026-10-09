"""The collection loop: paginate, persist per page, normalize, resume.

Written against a *client interface* (``get_page``) so tests can inject a fake
and run the whole loop offline.

Storage model
-------------
* **Raw pages** (``data/raw/<liveId>/page_*.json``) are the *source of truth*
  -- the verbatim API envelopes. They are deduped so we never re-download.
* **The JSONL** (``data/processed/<liveId>/danmaku.jsonl``) is a *derived*
  artifact. It is rebuilt on a fresh run and appended on a resume, and it is
  made *at-most-once* by the ``last_written_seq`` checkpoint.

Per-page pipeline (crash-safe between pages):
    fetch page (or reuse an existing raw page -- no network)
      -> save raw
      -> normalize
      -> append JSONL (skipping any record whose global seq was already written)
      -> checkpoint progress

Global sequence
--------------
The API's ``offset`` is the 0-based index of a page's *first* record, so a
record's global seq is simply ``offset + position_in_page``. This gives a stable
``seq`` across resumes with no extra bookkeeping.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from .models import DanmakuPage
from .normalize import normalize_page
from .parser import parse_page
from ..storage import normalized_store, progress as progress_store, raw_store

logger = logging.getLogger(__name__)


class PageClient(Protocol):
    """Anything that can fetch one danmaku page by (live_id, offset, limit)."""

    def get_page(self, live_id: str, offset: int, limit: int) -> DanmakuPage:
        ...


@dataclass
class CollectStats:
    """Summary of a collector run (returned to the caller / written to meta)."""

    live_id: str
    total: Optional[int] = None
    page_size: int = 0
    start_offset: int = 0
    pages_fetched: int = 0
    pages_reused: int = 0
    records_written: int = 0
    records_skipped_dup: int = 0
    first_offset: Optional[int] = None
    last_offset: Optional[int] = None
    done: bool = False
    elapsed_seconds: float = 0.0
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "live_id": self.live_id,
            "total": self.total,
            "page_size": self.page_size,
            "start_offset": self.start_offset,
            "pages_fetched": self.pages_fetched,
            "pages_reused": self.pages_reused,
            "records_written": self.records_written,
            "records_skipped_dup": self.records_skipped_dup,
            "first_offset": self.first_offset,
            "last_offset": self.last_offset,
            "done": self.done,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }
        d.update(self.extras)
        return d


class Collector:
    """Fetch all danmaku for a live, persisting incrementally and resumably."""

    def __init__(
        self,
        client: PageClient,
        root: Path,
        live_id: str,
        page_size: int = 2000,
        live_start_ms: Optional[int] = None,
    ):
        self.client = client
        self.root = Path(root)
        self.live_id = live_id
        self.page_size = page_size
        self.live_start_ms = live_start_ms

    # ------------------------------------------------------------------ helpers
    def _resolve_page(self, offset: int, stats: CollectStats) -> DanmakuPage:
        """Return the page for ``offset``, reusing raw when present (no network)."""
        if raw_store.raw_page_exists(self.root, self.live_id, offset):
            envelope = raw_store.load_raw_page(self.root, self.live_id, offset)
            if envelope is None:
                raise RuntimeError(
                    f"raw page for offset={offset} reported existing but could not be read"
                )
            stats.pages_reused += 1
            logger.debug("reusing existing raw page offset=%d", offset)
            return parse_page(envelope)

        page = self.client.get_page(self.live_id, offset, self.page_size)
        raw_store.save_raw_page(self.root, self.live_id, offset, page.raw)
        stats.pages_fetched += 1
        if stats.first_offset is None:
            stats.first_offset = offset
        return page

    # ------------------------------------------------------------------ public
    def run(
        self,
        *,
        resume: bool = False,
        start_offset: Optional[int] = None,
        log_every_pages: int = 10,
    ) -> CollectStats:
        """Run the collection loop. Returns a :class:`CollectStats`."""
        t0 = time.monotonic()
        state = progress_store.load_progress(self.root, self.live_id)
        stats = CollectStats(live_id=self.live_id, page_size=self.page_size)

        # Decide the mode:
        #   * fresh  (default)     -> rebuild JSONL from scratch, fetch from 0
        #   * append (resume)      -> continue from saved progress
        #   * append (start_offset)-> continue from an explicit offset
        # Append modes never truncate the JSONL and never reset progress; the
        # last_written_seq checkpoint keeps the JSONL at-most-once either way.
        append_mode = bool(resume or start_offset is not None)

        if not append_mode:
            normalized_store.truncate_jsonl(self.root, self.live_id)
            progress_store.reset_progress(self.root, self.live_id)
            last_written_seq = -1
            offset = 0
        else:
            last_written_seq = int(state.get("last_written_seq", -1))  # type: ignore[arg-type]
            if start_offset is not None:
                offset = int(start_offset)
            else:
                if state.get("done"):
                    logger.info("already done (resume); nothing to do for %s", self.live_id)
                    stats.done = True
                    stats.elapsed_seconds = time.monotonic() - t0
                    return stats
                offset = progress_store.next_offset(state, self.page_size)

        stats.start_offset = offset
        logger.info(
            "starting collection live_id=%s offset=%d page_size=%d mode=%s",
            self.live_id, offset, self.page_size, "append" if append_mode else "fresh",
        )

        done = False
        while not done:
            page = self._resolve_page(offset, stats)
            stats.total = page.total
            stats.last_offset = offset

            # seq is the true global index: offset is the page's first record index.
            records = normalize_page(
                page,
                live_id=self.live_id,
                page_offset=offset,
                live_start_ms=self.live_start_ms,
                seq_start=offset,
            )

            # Idempotent append: skip any record already present in the JSONL.
            fresh = [r for r in records if r.seq > last_written_seq]
            skipped = len(records) - len(fresh)
            if skipped:
                logger.info(
                    "offset=%d: skipping %d already-written records (last_written_seq=%d)",
                    offset, skipped, last_written_seq,
                )
            stats.records_skipped_dup += skipped
            written = normalized_store.append_records(self.root, self.live_id, fresh)
            stats.records_written += written
            last_written_seq = max(last_written_seq, records[-1].seq) if records else last_written_seq

            # Checkpoint progress (safe to crash here and resume).
            progress_store.mark_page_complete(
                self.root,
                self.live_id,
                offset,
                page.total,
                self.page_size,
                last_written_seq,
            )

            # Decide whether to continue.
            if not page.has_more:
                done = True
            elif page.total is not None and (offset + self.page_size) >= page.total:
                done = True
            else:
                offset += self.page_size

            if log_every_pages and stats.pages_fetched and (stats.pages_fetched % log_every_pages == 0):
                logger.info(
                    "progress live_id=%s last_offset=%s total=%s fetched=%d reused=%d records=%d",
                    self.live_id, stats.last_offset, stats.total,
                    stats.pages_fetched, stats.pages_reused, stats.records_written,
                )

        progress_store.mark_done(self.root, self.live_id)
        stats.done = True
        stats.elapsed_seconds = time.monotonic() - t0
        # Persist a run summary next to the JSONL (reuses meta_path/write_meta).
        normalized_store.write_meta(
            self.root, self.live_id, {"live_id": self.live_id, **stats.to_dict()}
        )
        logger.info(
            "collection complete live_id=%s fetched=%d reused=%d records=%d elapsed=%.1fs",
            self.live_id, stats.pages_fetched, stats.pages_reused,
            stats.records_written, stats.elapsed_seconds,
        )
        return stats
