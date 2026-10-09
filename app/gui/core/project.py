"""Project model: the folder a review session points at, and how it is found.

A project is deliberately small -- a root folder plus the handful of pointers the
other pages need. Everything else (candidates, transcripts, review decisions) is
read from the artifacts the M1-M6 pipeline already writes, so the GUI never
becomes a second source of truth.

A recorded session is read back the same way, through its own manifest. Its artifacts sit one
folder per segment under ``<live_id>-seg0000NN``, while the id the session table records is the
synthetic ``<live_id>-session`` -- a key no folder is written under. :func:`recording_session`
locates the session and hands :func:`stage_states` the keys to look under, because without that
a folder holding an hour of recording reports "no source media selected" and "no live id
resolved" about work that is plainly on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...highlights.review import REVIEW_JSON_NAME, review_paths
from ...pipeline import stages as stage_registry
from ...pipeline.status import pipeline_status_path, read_state
from ...recording.analysis import segment_key
from ...recording.manifest import load_manifest
from ...recording.session import timeline_of
from ...storage import fsutil
from . import session_review

PROJECT_FILENAME = "project.json"
DEFAULT_REVIEW_DIR = ".m6-manual-review"
#: The extraction manifest the review round may have written carries the source
#: video it was cut from -- the only artifact that names the media file.
_MANIFEST_HINT = ("extracted_selected", "manifest.json")
#: Where the recorder puts session folders when the settings name no other root. The Qt layer
#: reads the setting and falls back to this, so the stage table shares its spelling.
RECORDINGS_DIRNAME = "recordings"


class ProjectError(ValueError):
    """A project folder could not be read or written."""


def _resolve(root: Path, value: Optional[str]) -> Optional[Path]:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else Path(root) / p


def _relativize(root: Path, value: Optional[Path]) -> Optional[str]:
    """Store paths relative to the project root when that is honest to do."""
    if value is None:
        return None
    p = Path(value)
    try:
        rel = p.resolve().relative_to(Path(root).resolve())
    except (ValueError, OSError):
        return str(p)
    return rel.as_posix()


@dataclass
class Project:
    """One review session: a repo/artifact root plus the media and output pointers."""

    root: Path
    name: str = "Untitled project"
    live_id: Optional[str] = None
    video_path: Optional[str] = None
    review_dir: str = DEFAULT_REVIEW_DIR
    output_dir: str = "exports"
    data_dir: str = "data"
    source_duration: Optional[float] = None
    created_at: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    # --- paths ---------------------------------------------------------------

    @property
    def project_file(self) -> Path:
        return Path(self.root) / PROJECT_FILENAME

    @property
    def artifact_root(self) -> Path:
        """Where M1-M5 write artifacts -- ``<root>/data`` here, else the root itself."""
        candidate = _resolve(self.root, self.data_dir)
        if candidate is not None and candidate.exists():
            return candidate
        return Path(self.root)

    @property
    def video(self) -> Optional[Path]:
        return _resolve(self.root, self.video_path)

    @property
    def review_package_dir(self) -> Path:
        return _resolve(self.root, self.review_dir) or Path(self.root)

    @property
    def review_json(self) -> Path:
        return review_paths(self.review_package_dir)["review_json"]

    @property
    def output_path(self) -> Path:
        return _resolve(self.root, self.output_dir) or Path(self.root) / "exports"

    @property
    def has_video(self) -> bool:
        video = self.video
        return bool(video and video.exists())

    def point_at_review(self, package_dir: Path) -> None:
        """Make ``package_dir`` this project's review package directory.

        Relative whenever the package sits inside the project, so the folder stays portable,
        and absolute when it genuinely lives elsewhere -- a recording root the person configured
        outside the project is a real arrangement, and pointing at it is still honest.
        """
        relative = _relativize(self.root, Path(package_dir))
        self.review_dir = relative if relative is not None else str(package_dir)

    # --- round-tripping ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "name": self.name,
            "root": str(self.root),
            "live_id": self.live_id,
            # Relative whenever the media sits inside the project, so the folder stays
            # portable; absolute when it genuinely lives elsewhere.
            "video_path": _relativize(self.root, self.video),
            "review_dir": self.review_dir,
            "output_dir": self.output_dir,
            "data_dir": self.data_dir,
            "source_duration": self.source_duration,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], root: Optional[Path] = None) -> "Project":
        base = Path(root) if root is not None else Path(raw.get("root") or ".")
        return cls(
            root=base,
            name=str(raw.get("name") or base.name or "Untitled project"),
            live_id=raw.get("live_id"),
            video_path=_relativize(base, _resolve(base, raw.get("video_path"))),
            review_dir=str(raw.get("review_dir") or DEFAULT_REVIEW_DIR),
            output_dir=str(raw.get("output_dir") or "exports"),
            data_dir=str(raw.get("data_dir") or "data"),
            source_duration=raw.get("source_duration"),
            created_at=raw.get("created_at"),
        )


# --- discovery ---------------------------------------------------------------

def _review_docs(root: Path) -> List[Path]:
    """Review packages under ``root``, nearest first, that really are review docs."""
    found: List[Path] = []
    for candidate in sorted(Path(root).glob(f"*/{REVIEW_JSON_NAME}")):
        try:
            doc = fsutil.read_json_dict(candidate)
        except (ValueError, OSError):
            continue
        if isinstance(doc.get("items"), list) and doc.get("schema_version"):
            found.append(candidate)
    return found


def _video_from_manifest(package_dir: Path) -> Optional[str]:
    manifest = package_dir.joinpath(*_MANIFEST_HINT)
    if not manifest.exists():
        return None
    try:
        doc = fsutil.read_json_dict(manifest)
    except (ValueError, OSError):
        return None
    value = doc.get("source_video")
    return str(value) if value else None


def discover(root: Path) -> Project:
    """Build a project from whatever is on disk, with project.json winning if present.

    No paths are baked into the application: the live id, source duration and (when a
    review round recorded one) the source video all come from the artifacts.
    """
    root = Path(root)
    if not root.exists():
        raise ProjectError(f"not a folder: {root}")
    project_file = root / PROJECT_FILENAME
    if project_file.exists():
        project = Project.from_dict(fsutil.read_json_dict(project_file), root=root)
    else:
        project = Project(root=root, name=root.name or str(root))

    if project.review_json.exists():
        package_dir = project.review_package_dir
    else:
        docs = _review_docs(root)
        package_dir = docs[0].parent if docs else None  # type: ignore[assignment]
    if package_dir is not None:
        project.review_dir = _relativize(root, Path(package_dir)) or project.review_dir
        doc = fsutil.read_json_dict(review_paths(Path(package_dir))["review_json"])
        source = doc.get("source") or {}
        project.live_id = project.live_id or source.get("live_id")
        project.source_duration = (
            project.source_duration
            if project.source_duration is not None
            else (doc.get("timebase") or {}).get("source_duration")
        )
        if not project.video_path:
            project.video_path = _video_from_manifest(Path(package_dir))
    return project


def save_project(project: Project) -> Path:
    """Write ``<root>/project.json``; relative paths keep the folder portable."""
    if not Path(project.root).exists():
        raise ProjectError(f"not a folder: {project.root}")
    path = Path(project.root) / PROJECT_FILENAME
    fsutil.write_json(path, project.to_dict())
    return path


def load_project(path: Path) -> Project:
    """Open a project from its folder or from a ``project.json`` inside it."""
    p = Path(path)
    root = p if p.is_dir() else p.parent
    if not (root / PROJECT_FILENAME).exists():
        raise ProjectError(f"no {PROJECT_FILENAME} in {root}")
    return discover(root)


# --- the recorded session behind a project folder ------------------------------

@dataclass(frozen=True)
class RecordingSession:
    """One recorded session, in the shape the stage table reads it."""

    folder: Path
    live_id: Optional[str]
    room_id: str
    session_id: str
    #: ``(label, artifact key, media file)`` for every closed segment, oldest first. The row the
    #: recorder is still writing has no verified end, so it is absent and nothing has been
    #: analyzed under it yet.
    segments: List[Tuple[str, str, Path]]
    recorded_seconds: float

    @property
    def display_id(self) -> str:
        """The one id to quote for this session: the live's when it has one, else the room's."""
        return str(self.live_id or self.room_id)

    @property
    def session_key(self) -> str:
        """The key a session-wide table records -- a label, not a folder anyone writes under."""
        return f"{self.display_id}-{session_review.SESSION_KEY_SUFFIX}"

    @property
    def media(self) -> List[Path]:
        return [path for _label, _key, path in self.segments]


def _session_folder(project: Project,
                    review_doc: Optional[Dict[str, Any]]) -> Optional[Path]:
    """The session folder this project's files point at, or None when none of them do.

    In the order the sources actually tell something: the candidates file a review was built
    from sits inside the session it describes, a folder holding its own manifest *is* a session,
    and failing both the newest session under ``recordings/`` -- which is what someone who has
    just recorded, and not yet built a table, is looking at.
    """
    recorded = ((review_doc or {}).get("source") or {}).get("candidates")
    if recorded:
        path = _resolve(project.root, recorded)
        # ``<session>/review/session_candidates.json``: two levels up is the session itself.
        if path is not None and path.name == session_review.CANDIDATES_NAME:
            folder = path.parent.parent
            if folder.is_dir():
                return folder
    for where in (Path(project.root), Path(project.root) / RECORDINGS_DIRNAME):
        found = session_review.recorded_sessions(where)
        if found:
            return found[0].folder
    return None


def recording_session(project: Project,
                      review_doc: Optional[Dict[str, Any]] = None
                      ) -> Optional[RecordingSession]:
    """The recorded session a project folder describes, read from disk.

    ``review_doc`` is the review package the caller already has; without it the project's own
    package is read. ``None`` is a real answer: a folder that holds no readable session -- a
    single stream file someone ran the CLI over, or an empty project -- has nothing per segment
    to report, and keeps the single-key reading it always had.
    """
    if review_doc is None and project.review_json.exists():
        try:
            review_doc = fsutil.read_json_dict(project.review_json)
        except (ValueError, OSError):
            review_doc = None
    folder = _session_folder(project, review_doc)
    if folder is None:
        return None
    try:
        manifest = load_manifest(folder)
    except (ValueError, OSError):
        return None
    timeline = timeline_of(manifest)
    segments = [(f"seg{window.index:06d}", segment_key(manifest, window.index), window.path)
                for window in sorted(timeline.windows, key=lambda w: w.index)]
    if not segments:
        return None
    return RecordingSession(folder=folder, live_id=manifest.live_id, room_id=manifest.room_id,
                            session_id=manifest.session_id, segments=segments,
                            recorded_seconds=timeline.recorded_seconds)


# --- pipeline state ----------------------------------------------------------

#: The user-facing workflow. M1-M6 stay internal detail shown underneath.
USER_STAGES: List[Dict[str, Any]] = [
    {"key": "video", "label": "Video", "internal": "source media (input to M1-M6)",
     "artifacts": [], "pipeline_stages": []},
    {"key": "danmaku", "label": "Danmaku", "internal": "M1 fetch + M2 analyze-danmaku",
     "artifacts": ["danmaku", "progress", "candidates"],
     "pipeline_stages": ["fetch", "analyze-danmaku"]},
    {"key": "asr", "label": "ASR", "internal": "M3 asr-ranges / asr-audio / asr-transcribe",
     "artifacts": ["asr_ranges", "transcripts", "asr_status"],
     "pipeline_stages": ["asr-ranges", "asr-audio", "asr-transcribe"]},
    {"key": "highlights", "label": "Highlight Analysis",
     "internal": "M4 analyze-highlights", "artifacts": ["highlights"],
     "pipeline_stages": ["analyze-highlights"]},
    {"key": "review", "label": "Review", "internal": "M4 manual review package",
     "artifacts": [], "pipeline_stages": []},
    {"key": "export", "label": "Export", "internal": "M5 cut-clips",
     "artifacts": ["clips_manifest", "clips_dir"], "pipeline_stages": ["cut-clips"]},
]


#: The stages the analysis queue runs once per recorded segment. Export is absent on purpose:
#: the GUI writes clips where the reviewer asked for them, not under a segment key.
_SEGMENT_SCOPED_STAGES = ("danmaku", "asr", "highlights")


def _stage_keys(session: Optional[RecordingSession], live_id: Optional[str],
                spec: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The artifact keys one user stage is looked up under, as ``(label, key)`` pairs.

    A recorded session answers per segment, because that is how the queue wrote the artifacts.
    The project's own key is kept alongside it when it is a real one -- a folder that also holds
    a whole-stream CLI run should report that too -- and dropped when it is only the session
    table's synthetic label, which no artifact folder answers to. An unlabelled pair keeps the
    old spelling of every artifact line.
    """
    if session is not None and spec["key"] in _SEGMENT_SCOPED_STAGES:
        keys = [(label, key) for label, key, _path in session.segments]
        taken = {key for _label, key in keys}
        if live_id and live_id != session.session_key and live_id not in taken:
            keys.append(("", live_id))
        return keys
    if session is not None and live_id == session.session_key:
        # The label a session table records, not a folder anyone writes under: listing paths
        # beneath it would point the person at a directory that will never exist.
        return []
    return [("", live_id)] if live_id else []


def _recorded_stages(state: Dict[str, Any], names: List[str]) -> List[Dict[str, Any]]:
    by_name = {r.get("name"): r for r in (state.get("stages") or []) if isinstance(r, dict)}
    return [by_name[name] for name in names if name in by_name]


def _pipeline_report(documents: List[Dict[str, Any]],
                     names: List[str]) -> Tuple[Optional[str], List[str]]:
    """What the run documents say about the last named stage, over every key consulted.

    One user stage can be backed by several runs now, one per recorded segment. When they agree
    the word is shown as it always was; when they do not, every answer is shown instead of the
    newest one, so a segment that failed is not hidden behind a healthy sibling.
    """
    statuses: List[str] = []
    warnings: set = set()
    for state in documents:
        records = _recorded_stages(state, names)
        for record in records:
            warnings.update(record.get("warnings") or [])
        if records and records[-1].get("status"):
            statuses.append(str(records[-1].get("status")))
    if not statuses:
        return None, []
    distinct = sorted(set(statuses))
    return ("/".join(distinct) if len(distinct) > 1 else distinct[0]), sorted(warnings)


#: Which review.json ``source`` field names the artifact each user stage consumed.
#: A validation run may have written it somewhere other than the canonical location,
#: and the review package records exactly which file the reviewer worked against.
_REVIEW_SOURCE_KEYS = {"danmaku": "candidates", "asr": "transcripts",
                       "highlights": "highlights"}


def _artifact_entry(path: Path) -> Dict[str, Any]:
    exists = path.exists()
    return {"key": path.name, "path": str(path), "exists": exists,
            "size": path.stat().st_size if exists and path.is_file() else None}


def _base_key(key: str) -> str:
    return key.split(" (")[0]


def _keys_present(artifacts: List[Dict[str, Any]]) -> int:
    """Count artifact kinds where at least one recorded location exists."""
    seen: Dict[str, bool] = {}
    for entry in artifacts:
        seen[_base_key(entry["key"])] = (seen.get(_base_key(entry["key"]), False)
                                        or entry["exists"])
    return sum(1 for value in seen.values() if value)


@dataclass
class StageState:
    """One row of the Analysis page: what the user sees, plus the artifacts behind it."""

    key: str
    label: str
    internal: str
    status: str                       # done | partial | pending
    detail: str
    #: Translation key and arguments for ``detail``; the text stays English so a
    #: non-GUI consumer (or a log) reads the same sentence it always did.
    detail_key: Optional[str] = None
    detail_args: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    pipeline_status: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key, "label": self.label, "internal": self.internal,
            "status": self.status, "detail": self.detail, "artifacts": self.artifacts,
            "pipeline_status": self.pipeline_status, "warnings": self.warnings,
        }


def stage_states(project: Project) -> List[StageState]:
    """Describe pipeline progress from artifacts on disk -- nothing is executed here.

    A recorded session is described per segment, because that is where its artifacts are. The
    sentence a row gets therefore counts segments, not just kinds: "3 of 3 artifact kinds
    present" while two of three segments were never analyzed would be the table claiming work
    nobody did.
    """
    live_id = project.live_id
    root = project.artifact_root
    out: List[StageState] = []
    review_doc = None
    if project.review_json.exists():
        try:
            review_doc = fsutil.read_json_dict(project.review_json)
        except (ValueError, OSError):
            review_doc = None
    session = recording_session(project, review_doc)
    keys_by_stage = {spec["key"]: _stage_keys(session, live_id, spec) for spec in USER_STAGES}
    run_docs: Dict[str, Dict[str, Any]] = {}
    for stage_keys in keys_by_stage.values():
        for _label, key in stage_keys:
            if key not in run_docs:
                run_docs[key] = read_state(pipeline_status_path(root, key))

    for spec in USER_STAGES:
        keys = keys_by_stage[spec["key"]]
        artifacts: List[Dict[str, Any]] = []
        present: Dict[str, set] = {}
        for label, key in keys:
            for artifact_key in spec["artifacts"]:
                entry = _artifact_entry(stage_registry.artifact_path(root, key, artifact_key))
                entry["key"] = f"{artifact_key} ({label})" if label else artifact_key
                artifacts.append(entry)
                if entry["exists"]:
                    present.setdefault(label, set()).add(artifact_key)
        source_key = _REVIEW_SOURCE_KEYS.get(spec["key"])
        if review_doc is not None and source_key:
            recorded = (review_doc.get("source") or {}).get(source_key)
            if recorded:
                path = _resolve(project.root, recorded)
                if path is not None:
                    entry = _artifact_entry(path)
                    entry["key"] = f"{source_key} (as reviewed)"
                    artifacts.append(entry)
        stage = StageState(key=spec["key"], label=spec["label"], internal=spec["internal"],
                           status="pending", detail="no artifacts found",
                           detail_key="stage_detail_none", artifacts=artifacts)

        if spec["key"] == "video":
            if project.has_video:
                stage.status = "done"
                duration = project.source_duration
                if duration:
                    stage.detail = (f'{project.video} ({duration:.1f} s of stream time '
                                    f'recorded)')
                    stage.detail_key = "stage_detail_video_with_duration"
                    stage.detail_args = {"path": str(project.video),
                                         "duration": f"{duration:.1f}"}
                else:
                    stage.detail = str(project.video)
                    stage.detail_key = "stage_detail_video_path"
                    stage.detail_args = {"path": str(project.video)}
            elif session is not None:
                # The session's own files are the media: one row each, with the length the
                # recorder measured. "no source media selected" here would send a person off to
                # look for a video file they have already recorded.
                stage.status = "done"
                stage.artifacts = [_artifact_entry(path) for path in session.media]
                stage.detail = (f'{len(session.segments)} recorded segments '
                                f'({session.recorded_seconds:.1f} s) in {session.folder}')
                stage.detail_key = "stage_detail_video_segments"
                stage.detail_args = {"segments": len(session.segments),
                                     "duration": f"{session.recorded_seconds:.1f}",
                                     "folder": str(session.folder)}
            elif project.video_path:
                stage.status = "partial"
                stage.detail = f"recorded path is missing: {project.video_path}"
                stage.detail_key = "stage_detail_video_missing"
                stage.detail_args = {"path": str(project.video_path)}
            else:
                stage.detail = "no source media selected"
                stage.detail_key = "stage_detail_no_source"
        elif spec["key"] == "review":
            if review_doc is not None:
                counts = {s: 0 for s in ("unreviewed", "selected", "maybe", "rejected")}
                for item in review_doc.get("items") or []:
                    counts[(item.get("review") or {}).get("status", "unreviewed")] += 1
                stage.status = ("done" if counts["unreviewed"] == 0
                                else "partial" if sum(counts.values()) else "pending")
                stage.detail = (f'{len(review_doc.get("items") or [])} reviewable '
                                f'candidates -- {counts["selected"]} selected, '
                                f'{counts["maybe"]} maybe, {counts["rejected"]} rejected, '
                                f'{counts["unreviewed"]} unreviewed')
                stage.detail_key = "stage_detail_review_counts"
                stage.detail_args = {"items": len(review_doc.get("items") or []),
                                     "selected": counts["selected"],
                                     "maybe": counts["maybe"],
                                     "rejected": counts["rejected"],
                                     "unreviewed": counts["unreviewed"]}
                stage.artifacts = [_artifact_entry(project.review_json)]
            else:
                stage.detail = "no review package in this folder yet"
                stage.detail_key = "stage_detail_no_review"
        elif spec["key"] == "export":
            reviewed = review_paths(project.review_package_dir)["reviewed_json"]
            if reviewed.exists():
                stage.artifacts.append(_artifact_entry(reviewed))
                stage.status = "partial"
                stage.detail = ("reviewed_highlights.json is ready; clip export is not "
                                "wired in Phase 1")
                stage.detail_key = "stage_detail_export_ready"
            elif artifacts or review_doc is not None:
                stage.detail = "no reviewed_highlights.json yet"
                stage.detail_key = "stage_detail_no_reviewed"
            else:
                stage.detail = "no export artifacts"
                stage.detail_key = "stage_detail_no_export"
        elif artifacts:
            kinds = len({_base_key(a["key"]) for a in artifacts})
            done = _keys_present(artifacts)
            labels = [label for label, _key in keys if label]
            expected = set(spec["artifacts"])
            if labels and expected:
                covered = sum(1 for label in labels if expected <= present.get(label, set()))
                stage.detail_args = {"covered": covered, "segments": len(labels),
                                     "kinds": kinds, "done": done}
                if covered == len(labels):
                    stage.status = "done"
                    stage.detail = (f'all {len(labels)} recorded segments complete '
                                    f'({done} of {kinds} artifact kinds present)')
                    stage.detail_key = "stage_detail_artifact_segments_all"
                else:
                    stage.status = "partial" if (done or covered) else "pending"
                    stage.detail = (f'{covered} of {len(labels)} recorded segments complete '
                                    f'({done} of {kinds} artifact kinds present)')
                    stage.detail_key = "stage_detail_artifact_segments"
            else:
                stage.status = ("done" if done == kinds else
                                "partial" if any(a["exists"] for a in artifacts) else "pending")
                stage.detail = f"{done} of {kinds} artifact kinds present"
                stage.detail_key = "stage_detail_artifact_kinds"
                stage.detail_args = {"done": done, "kinds": kinds}
        else:
            stage.detail = "no live id resolved for this folder"
            stage.detail_key = "stage_detail_no_live_id"

        stage.pipeline_status, stage.warnings = _pipeline_report(
            [run_docs[key] for _label, key in keys], spec["pipeline_stages"])
        out.append(stage)
    return out


def summarize(states: List[StageState]) -> Dict[str, str]:
    """Compact progress line for the Project page."""
    return {state.label: state.status for state in states}
