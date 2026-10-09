"""Per-page raw JSON persistence.

Layout: ``<root>/raw/<liveId>/page_<offset:07d>.json``

Each file is the *verbatim* API envelope, so the page can be re-parsed later
even if the parser changes or the API adds fields.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from .fsutil import atomic_write_text, read_json_dict, write_json

logger = logging.getLogger(__name__)


def _page_path(root: Path, live_id: str, offset: int) -> Path:
    return Path(root) / "raw" / live_id / f"page_{offset:07d}.json"


def page_path(root: Path, live_id: str, offset: int) -> Path:
    """Public path builder (used by tests and the collector)."""
    return _page_path(Path(root), live_id, offset)


def raw_page_exists(root: Path, live_id: str, offset: int) -> bool:
    """True if a *valid* raw page already exists for ``offset``.

    "Valid" means the file parses as JSON and its echoed ``data.offset`` matches
    the requested offset -- this is the dedup signal that prevents re-downloading
    a page we already have.
    """
    p = _page_path(Path(root), live_id, offset)
    if not p.exists():
        return False
    try:
        data = read_json_dict(p).get("data", {})
    except (json.JSONDecodeError, ValueError, OSError):
        logger.warning("raw page at %s is unreadable/invalid; will re-fetch", p)
        return False
    echoed = data.get("offset")
    if echoed is None:
        return False
    try:
        return int(echoed) == int(offset)
    except (TypeError, ValueError):
        return False


def save_raw_page(root: Path, live_id: str, offset: int, envelope: Dict[str, Any]) -> Path:
    """Atomically persist a raw envelope. Returns the path written."""
    p = _page_path(Path(root), live_id, offset)
    # Re-verify the echoed offset before trusting a client's claim about offset.
    echoed = envelope.get("data", {}).get("offset")
    if echoed is not None:
        try:
            if int(echoed) != int(offset):
                logger.warning(
                    "API echoed offset %s but we requested %s; saving under requested offset",
                    echoed,
                    offset,
                )
        except (TypeError, ValueError):
            pass
    atomic_write_text(p, json.dumps(envelope, ensure_ascii=False, indent=2))
    logger.debug("saved raw page offset=%s -> %s", offset, p)
    return p


def load_raw_page(root: Path, live_id: str, offset: int) -> Optional[Dict[str, Any]]:
    p = _page_path(Path(root), live_id, offset)
    if not p.exists():
        return None
    try:
        return read_json_dict(p)
    except (json.JSONDecodeError, ValueError, OSError):
        return None
