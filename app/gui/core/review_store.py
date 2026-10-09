"""Review store: the GUI's controller over ``review.json``.

The document on disk stays the single source of truth. This layer reads it into
compact view models for the widget side, writes only the human ``review`` block
back, and reuses :mod:`app.highlights.review` for validation and the M5 handoff,
so the CLI and the GUI cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...highlights.review import (
    REVIEW_STATUSES,
    SELECTED,
    ReviewError,
    ReviewResult,
    apply_review,
    effective_interval,
    normalize_window,
    review_paths,
)
from ...storage import fsutil

UNREVIEWED = "unreviewed"


class ReviewStoreError(ValueError):
    """The package could not be read or written."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Candidate:
    """One reviewable candidate, with the machine window and the human edit kept apart."""

    review_id: str
    candidate_id: str
    machine_start: float
    machine_end: float
    machine_duration: float
    machine_rank: Optional[int]
    machine_rank_source: str
    machine_score: Optional[float]
    status: str = UNREVIEWED
    priority: Optional[int] = None
    notes: str = ""
    human_start: Optional[float] = None
    human_end: Optional[float] = None
    edited_at: Optional[str] = None
    danmaku: Dict[str, Any] = field(default_factory=dict)
    transcript: Dict[str, Any] = field(default_factory=dict)
    within_source: bool = True

    # --- interval ------------------------------------------------------------

    @property
    def is_edited(self) -> bool:
        return self.human_start is not None and self.human_end is not None

    @property
    def start(self) -> float:
        return self.machine_start if self.human_start is None else self.human_start

    @property
    def end(self) -> float:
        return self.machine_end if self.human_end is None else self.human_end

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    @property
    def interval_source(self) -> str:
        return "human_adjusted" if self.is_edited else "machine"

    def to_item(self) -> Dict[str, Any]:
        """The review block this candidate would write back."""
        window = (None if not self.is_edited else
                  {"start": self.human_start, "end": self.human_end,
                   "edited_at": self.edited_at})
        return ReviewResult(status=self.status, priority=self.priority,
                            notes=self.notes, window=window).to_dict()


@dataclass
class ReviewPackage:
    """A loaded review package: items, the shared transcript sources, and the file."""

    path: Path
    doc: Dict[str, Any]
    items: List[Candidate]
    schema_version: str
    live_id: str
    timebase: Dict[str, Any]
    transcript_sources: Dict[str, Dict[str, Any]]
    dirty_ids: set = field(default_factory=set)

    @property
    def source_duration(self) -> Optional[float]:
        value = (self.timebase or {}).get("source_duration")
        return None if value is None else float(value)

    @property
    def reviewed_json_path(self) -> Path:
        return review_paths(self.path.parent)["reviewed_json"]

    def get(self, candidate_id: str) -> Optional[Candidate]:
        for item in self.items:
            if item.candidate_id == candidate_id:
                return item
        return None

    def by_review_id(self, review_id: str) -> Optional[Candidate]:
        for item in self.items:
            if item.review_id == review_id:
                return item
        return None

    def transcript_source(self, candidate: Candidate) -> Optional[Dict[str, Any]]:
        """The shared transcript this candidate references -- resolved, never copied."""
        ref = candidate.transcript.get("transcript_ref")
        if not ref:
            return None
        return self.transcript_sources.get(ref)

    def counts(self) -> Dict[str, int]:
        counts = {status: 0 for status in REVIEW_STATUSES}
        for item in self.items:
            counts[item.status] += 1
        return counts

    def selected(self) -> List[Candidate]:
        """Human-selected candidates in human priority order."""
        chosen = [i for i in self.items if i.status == SELECTED]
        return sorted(chosen, key=lambda i: (i.priority if i.priority is not None
                                             else 10 ** 6, i.candidate_id))


def _candidate_from_item(item: Dict[str, Any]) -> Candidate:
    cand = item.get("candidate") or {}
    review = item.get("review") or {}
    window = review.get("window") or {}
    machine = item.get("machine") or {}
    evidence = item.get("evidence") or {}
    return Candidate(
        review_id=str(item.get("review_id") or ""),
        candidate_id=str(item.get("candidate_id") or ""),
        machine_start=float(cand["start"]),
        machine_end=float(cand["end"]),
        machine_duration=float(cand.get("duration") or (float(cand["end"])
                                                        - float(cand["start"]))),
        machine_rank=machine.get("rank"),
        machine_rank_source=str(machine.get("rank_source") or "none"),
        machine_score=machine.get("score"),
        status=str(review.get("status") or UNREVIEWED),
        priority=review.get("priority"),
        notes=review.get("notes") or "",
        human_start=window.get("start"),
        human_end=window.get("end"),
        edited_at=window.get("edited_at"),
        danmaku=dict(evidence.get("danmaku") or {}),
        transcript=dict(evidence.get("transcript") or {}),
        within_source=bool((item.get("media") or {}).get("within_source", True)),
    )


def open_package(review_json_path: Path) -> ReviewPackage:
    """Read a review package for display. Structural problems raise ReviewStoreError."""
    path = Path(review_json_path)
    if not path.exists():
        raise ReviewStoreError(f"no review.json at {path}")
    try:
        doc = fsutil.read_json_dict(path)
    except (ValueError, OSError) as e:
        raise ReviewStoreError(f"{path} could not be read: {e}") from e
    if not isinstance(doc.get("items"), list):
        raise ReviewStoreError(f"{path} has no items list -- it is not a review package")
    sources = {src.get("transcript_id"): src
               for src in doc.get("transcript_sources") or [] if isinstance(src, dict)}
    try:
        items = [_candidate_from_item(it) for it in doc["items"] if isinstance(it, dict)]
    except (KeyError, TypeError, ValueError) as e:
        raise ReviewStoreError(f"{path} has a malformed item: {e}") from e
    return ReviewPackage(
        path=path, doc=doc, items=items,
        schema_version=str(doc.get("schema_version") or ""),
        live_id=str((doc.get("source") or {}).get("live_id") or ""),
        timebase=dict(doc.get("timebase") or {}),
        transcript_sources=sources,
    )


# --- edits -------------------------------------------------------------------

def set_decision(package: ReviewPackage, candidate_id: str, *, status: Optional[str] = None,
                 priority: Optional[int] = None, notes: Optional[str] = None,
                 clear_priority: bool = False) -> Candidate:
    """Change human verdict fields only; machine evidence is never touched here."""
    item = package.get(candidate_id) or _missing(candidate_id)
    if status is not None:
        if status not in REVIEW_STATUSES:
            raise ReviewStoreError(f"unknown review status: {status!r}")
        item.status = status
        if status != SELECTED:
            item.priority = None
    if priority is not None:
        item.priority = int(priority)
    if clear_priority:
        item.priority = None
    if notes is not None:
        item.notes = notes
    package.dirty_ids.add(candidate_id)
    return item


def set_window(package: ReviewPackage, candidate_id: str, start: float, end: float,
               edited_at: Optional[str] = None) -> Candidate:
    """Record a human-adjusted interval beside the machine window.

    Validated by ``normalize_window`` -- the same rule ``apply-review`` enforces -- and
    checked against the available video, because a window that ends past the media can
    never be cut.
    """
    item = package.get(candidate_id) or _missing(candidate_id)
    try:
        window = normalize_window({"start": start, "end": end,
                                   "edited_at": edited_at or _now_iso()})
    except ReviewError as e:
        raise ReviewStoreError(str(e)) from e
    source_duration = package.source_duration
    if source_duration is not None and window["end"] > source_duration:
        raise ReviewStoreError(
            f'window ends at {window["end"]}, beyond the available video '
            f'({source_duration} s)')
    item.human_start = window["start"]
    item.human_end = window["end"]
    item.edited_at = window["edited_at"]
    package.dirty_ids.add(candidate_id)
    # An interval edit is a 1.2 feature; say so in the document instead of leaving a
    # 1.1 file carrying a field 1.1 never defined.
    if package.schema_version < "1.2":
        package.doc["schema_version"] = package.schema_version = "1.2"
    return item


def reset_window(package: ReviewPackage, candidate_id: str) -> Candidate:
    """Drop the human adjustment; the machine window is what remains."""
    item = package.get(candidate_id) or _missing(candidate_id)
    item.human_start = None
    item.human_end = None
    item.edited_at = None
    package.dirty_ids.add(candidate_id)
    return item


def _missing(candidate_id: str) -> Candidate:
    raise ReviewStoreError(f"unknown candidate id: {candidate_id!r}")


# --- persistence -------------------------------------------------------------

def save(package: ReviewPackage) -> Path:
    """Write the human blocks back into review.json, leaving every other field alone."""
    by_cid = {it["candidate_id"]: it for it in package.doc.get("items") or []}
    for item in package.items:
        target = by_cid.get(item.candidate_id)
        if target is None:
            raise ReviewStoreError(
                f"{item.candidate_id} is not in the document on disk; reload the package")
        target["review"] = item.to_item()
    package.doc["schema_version"] = package.schema_version
    package.dirty_ids.clear()
    fsutil.write_json(package.path, package.doc)
    return package.path


def apply(package: ReviewPackage, candidates_path: Optional[Path] = None) -> Dict[str, Any]:
    """Validate and produce the M5 handoff through the existing review engine.

    Saves first so what is validated is what is on disk. ``ReviewError`` and
    ``StaleReviewError`` are re-raised unchanged: the GUI reports them, it does not
    repair them.
    """
    save(package)
    return apply_review(package.path, candidates_path=candidates_path)


def effective_windows(package: ReviewPackage) -> List[Dict[str, Any]]:
    """Selected candidates with the interval M5 would cut, machine values kept beside it."""
    rows = []
    for item in package.selected():
        interval = effective_interval({"candidate": {
            "start": item.machine_start, "end": item.machine_end,
            "duration": item.machine_duration},
            "review": item.to_item()})
        rows.append({
            "review_id": item.review_id,
            "candidate_id": item.candidate_id,
            "priority": item.priority,
            "start": interval["start"],
            "end": interval["end"],
            "duration": interval["duration"],
            "interval_source": interval["interval_source"],
            "machine_start": interval["machine_start"],
            "machine_end": interval["machine_end"],
            "notes": item.notes,
        })
    return rows
