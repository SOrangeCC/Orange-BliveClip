"""Retention report: what a recording tree costs, and what would be safe to delete.

This module **measures and explains; it never deletes**. Deciding that a recording is no
longer needed is a human judgement about whether the analysis is finished with it, and a
v1 report should be reviewable before anything acts on it. So the output is a structured
report -- usable by a GUI page or a CLI ``--report`` -- whose safe/unsafe split is derived
from the manifest state the recorder and analyzer already maintain.

The rule it applies:

* a segment that is still being written, was left incomplete by a crash, has no file, or
  has never been analyzed is **not** safe to delete -- it is either unreadable or the only
  copy of something the pipeline has not consumed;
* a ``complete`` segment whose analysis reached a terminal state (``analyzed``, or
  ``failed`` with the reason on record) is a candidate, oldest first.

Scope: segment files under the recordings tree. Pipeline artifacts under
``data/processed/`` are not measured here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .manifest import MANIFEST_NAME, RecordingManifest, load_manifest

#: Analysis states that mean "the analyzer is done with this file", for better or worse.
TERMINAL_ANALYSIS = ("analyzed", "failed")


@dataclass(frozen=True)
class SegmentEntry:
    """One segment as the report sees it: where, how big, and whether it is a candidate."""

    session: str
    index: int
    path: Optional[Path]
    size_bytes: int
    started_at: Optional[str]
    ended_at: Optional[str]
    status: str
    analysis_status: str
    safe_to_delete: bool
    reason: str

    def sort_key(self) -> Tuple[str, int]:
        return (self.ended_at or self.started_at or "", self.index)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session": self.session,
            "index": self.index,
            "path": None if self.path is None else str(self.path),
            "size_bytes": self.size_bytes,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "status": self.status,
            "analysis_status": self.analysis_status,
            "safe_to_delete": self.safe_to_delete,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SessionEntry:
    """One recording session's share of the tree."""

    folder: Path
    room_id: str
    live_id: Optional[str]
    session_status: str
    segments: int
    bytes: int
    candidates: int
    blocked: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "folder": str(self.folder), "room_id": self.room_id, "live_id": self.live_id,
            "session_status": self.session_status, "segments": self.segments,
            "bytes": self.bytes, "candidates": self.candidates, "blocked": self.blocked,
        }


@dataclass(frozen=True)
class RetentionReport:
    """The whole picture: usage, candidates, and what a quota would need."""

    root: Path
    sessions: List[SessionEntry]
    segments: List[SegmentEntry]
    missing_manifests: List[str] = field(default_factory=list)
    quota_bytes: Optional[int] = None
    scope: str = ("segment files under the recordings tree; pipeline artifacts under "
                  "data/processed/ are not measured")
    deleted: int = 0            # this build never deletes; the field keeps that explicit

    @property
    def total_bytes(self) -> int:
        return sum(s.bytes for s in self.sessions)

    @property
    def candidates(self) -> List[SegmentEntry]:
        """Deletion candidates, oldest first."""
        return sorted([s for s in self.segments if s.safe_to_delete], key=lambda s: s.sort_key())

    @property
    def blocked(self) -> List[SegmentEntry]:
        return sorted([s for s in self.segments if not s.safe_to_delete],
                      key=lambda s: s.sort_key())

    @property
    def candidate_bytes(self) -> int:
        return sum(s.size_bytes for s in self.candidates)

    @property
    def over_quota_bytes(self) -> Optional[int]:
        if self.quota_bytes is None:
            return None
        return max(0, self.total_bytes - int(self.quota_bytes))

    @property
    def recommended(self) -> List[SegmentEntry]:
        """The oldest candidates that would cover the overrun -- a plan, not an action."""
        overrun = self.over_quota_bytes
        if not overrun:
            return []
        picked: List[SegmentEntry] = []
        freed = 0
        for entry in self.candidates:
            picked.append(entry)
            freed += entry.size_bytes
            if freed >= overrun:
                break
        return picked

    @property
    def recommended_bytes(self) -> int:
        return sum(e.size_bytes for e in self.recommended)

    def oldest(self, count: int = 5) -> List[SegmentEntry]:
        complete = [s for s in self.segments if s.status == "complete"]
        return sorted(complete, key=lambda s: s.sort_key())[:count]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root": str(self.root),
            "scope": self.scope,
            "deleted": self.deleted,
            "total_bytes": self.total_bytes,
            "candidate_bytes": self.candidate_bytes,
            "quota_bytes": self.quota_bytes,
            "over_quota_bytes": self.over_quota_bytes,
            "sessions": [s.to_dict() for s in self.sessions],
            "segments": [s.to_dict() for s in self.segments],
            "candidates": [s.to_dict() for s in self.candidates],
            "recommended": [s.to_dict() for s in self.recommended],
            "blocked": [s.to_dict() for s in self.blocked],
            "missing_manifests": list(self.missing_manifests),
        }


def find_manifests(root: Path) -> List[Path]:
    """Every ``recording.json`` under ``root``, including ``root`` itself."""
    root = Path(root)
    found: List[Path] = []
    if (root / MANIFEST_NAME).exists():
        found.append(root / MANIFEST_NAME)
    if root.is_dir():
        found.extend(p for p in root.rglob(MANIFEST_NAME) if p.is_file()
                     and p not in found)
    return sorted(found)


def _measured(path: Optional[Path], recorded_size: Optional[int]) -> int:
    if path is not None and path.is_file():
        return path.stat().st_size
    return int(recorded_size or 0)


def _reason(status: str, analysis_status: str, *, safe: bool) -> str:
    """Why this file is, or is not, a deletion candidate -- in the report's words."""
    if safe:
        return f"complete and already through the analyzer ({analysis_status})"
    if status == "missing":
        return "the manifest row has no file on disk"
    if status == "recording":
        return "the recorder still owns this file"
    if status == "incomplete":
        return "the recorder died while holding this file"
    if analysis_status == "unanalyzed":
        return "never analyzed: this file may be the only copy of that window"
    if analysis_status == "analyzing":
        return "an analysis is running against it right now"
    return f'analysis is "{analysis_status}"'


def _entries(manifest: RecordingManifest) -> List[SegmentEntry]:
    folder = manifest.folder
    entries: List[SegmentEntry] = []
    for segment in sorted(manifest.segments, key=lambda s: s.index):
        path = manifest.resolve(segment)
        present = path if path.is_file() else None
        # A row the manifest calls complete but the disk no longer has is reported as it
        # now is, not as the manifest remembers it.
        status = (segment.status if present is not None or segment.status == "missing"
                  else "missing")
        safe = status == "complete" and segment.analysis_status in TERMINAL_ANALYSIS
        entries.append(SegmentEntry(
            session=folder.name, index=segment.index, path=present,
            size_bytes=_measured(present, segment.size_bytes),
            started_at=segment.started_at, ended_at=segment.ended_at, status=status,
            analysis_status=segment.analysis_status, safe_to_delete=safe,
            reason=_reason(status, segment.analysis_status, safe=safe)))
    return entries


def scan(root: Path, *, quota_bytes: Optional[int] = None) -> RetentionReport:
    """Read every manifest under ``root`` and describe the storage without touching it."""
    root = Path(root)
    sessions: List[SessionEntry] = []
    segments: List[SegmentEntry] = []
    unreadable: List[str] = []
    for manifest_path in find_manifests(root):
        try:
            manifest = load_manifest(manifest_path)
        except (ValueError, OSError) as e:
            unreadable.append(f"{manifest_path}: {e}")
            continue
        entries = _entries(manifest)
        segments.extend(entries)
        sessions.append(SessionEntry(
            folder=manifest.folder, room_id=manifest.room_id, live_id=manifest.live_id,
            session_status=manifest.status, segments=len(entries),
            bytes=sum(e.size_bytes for e in entries),
            candidates=sum(1 for e in entries if e.safe_to_delete),
            blocked=sum(1 for e in entries if not e.safe_to_delete)))
    return RetentionReport(root=root, sessions=sessions, segments=segments,
                           missing_manifests=unreadable,
                           quota_bytes=None if quota_bytes is None else int(quota_bytes))


def render(report: RetentionReport) -> str:
    """A human-readable form of the report, one section per question it answers."""
    lines: List[str] = [
        f"Retention report for {report.root}",
        f"scope: {report.scope}",
        "",
        f"sessions: {len(report.sessions)}, segments: {len(report.segments)}, "
        f"storage: {report.total_bytes} bytes",
    ]
    for session in report.sessions:
        lines.append(f"  {session.folder.name}: room {session.room_id} "
                     f"({session.session_status}), {session.segments} segment(s), "
                     f"{session.bytes} bytes, {session.candidates} candidate(s), "
                     f"{session.blocked} kept")
    lines += ["", f"deletion candidates ({len(report.candidates)}, "
                  f"{report.candidate_bytes} bytes), oldest first:"]
    for entry in report.candidates:
        lines.append(f"  {entry.session} segment {entry.index}: {entry.size_bytes} bytes "
                     f"[{entry.status}/{entry.analysis_status}] {entry.reason}")
    lines += ["", f"not safe to delete ({len(report.blocked)}):"]
    for entry in report.blocked:
        lines.append(f"  {entry.session} segment {entry.index}: [{entry.status}/"
                     f"{entry.analysis_status}] {entry.reason}")
    overrun = report.over_quota_bytes
    if overrun is not None:
        lines += ["", f"quota: {report.quota_bytes} bytes, used {report.total_bytes} bytes"]
        if not overrun:
            lines.append("  within quota: no cleanup needed")
        else:
            lines.append(f"  over by {overrun} bytes")
            if report.recommended:
                lines.append(f"  oldest candidates would free "
                             f"{report.recommended_bytes} bytes "
                             f"({len(report.recommended)} file(s)) -- proposal only")
            else:
                lines.append("  no candidates available: nothing here is safe to delete yet")
    if report.missing_manifests:
        lines += ["", "manifests that could not be read:"]
        lines.extend(f"  {line}" for line in report.missing_manifests)
    lines += ["", "nothing was deleted: this build reports only."]
    return "\n".join(lines)


def summarize(report: RetentionReport) -> Dict[str, Any]:
    """Compact numbers for a GUI page header."""
    return {
        "sessions": len(report.sessions),
        "segments": len(report.segments),
        "total_bytes": report.total_bytes,
        "candidate_count": len(report.candidates),
        "candidate_bytes": report.candidate_bytes,
        "blocked_count": len(report.blocked),
        "over_quota_bytes": report.over_quota_bytes,
        "unreadable_manifests": len(report.missing_manifests),
        "deleted": report.deleted,
    }
