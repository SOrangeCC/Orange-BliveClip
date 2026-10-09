"""Session: the application object the pages share.

One place owns the project, its settings, the loaded review package and the M2
timeline, so pages read state through this instead of each opening files. All of
it is Qt-free: the widgets render a Session, they do not implement behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ...highlights.review import review_paths
from . import session_review
from .danmaku_series import DanmakuProfile, TimelineSeries, load_timeline
from .project import Project, StageState, discover, save_project, stage_states
from .review_store import Candidate, ReviewPackage, open_package
from .settings import Settings, load_settings, save_settings, settings_path


class Session:
    """Current project plus everything the GUI reads from it."""

    def __init__(self, project: Optional[Project] = None,
                 settings: Optional[Settings] = None) -> None:
        self.project = project
        self.settings = settings if settings is not None else Settings()
        self.package: Optional[ReviewPackage] = None
        self.package_error: Optional[str] = None
        self.timeline: Optional[TimelineSeries] = None
        self.stages: List[StageState] = []

    # --- opening -------------------------------------------------------------

    def open_project(self, root: Path) -> Project:
        """Point the session at a folder and load everything readable from it."""
        self.project = discover(Path(root))
        self.settings = load_settings(self.gui_settings_file)
        self.refresh()
        return self.project

    @property
    def gui_settings_file(self) -> Path:
        root = Path(self.project.root) if self.project else Path.cwd()
        return settings_path(root)

    def refresh(self) -> None:
        """Re-read review.json, the timeline and the artifact state from disk."""
        self.package, self.package_error = None, None
        self.timeline = None
        self.stages = []
        if self.project is None:
            return
        if self.project.review_json.exists():
            try:
                self.package = open_package(self.project.review_json)
            except ValueError as e:
                self.package_error = str(e)
        else:
            self.package_error = (f"no review package in this project yet "
                                  f"(expected {self.project.review_json})")
        if self.project.live_id:
            self.timeline = load_timeline(self.project.artifact_root, self.project.live_id)
        self.stages = stage_states(self.project)

    def save_project(self) -> Path:
        if self.project is None:
            raise RuntimeError("no project open")
        save_settings(self.settings, self.gui_settings_file)
        return save_project(self.project)

    # --- review access -------------------------------------------------------

    @property
    def candidates(self) -> List[Candidate]:
        return self.package.items if self.package else []

    def candidate(self, candidate_id: str) -> Optional[Candidate]:
        return self.package.get(candidate_id) if self.package else None

    def transcript_for(self, candidate: Candidate) -> Optional[Dict[str, Any]]:
        return self.package.transcript_source(candidate) if self.package else None

    def profile_for(self, candidate: Candidate,
                    pad_seconds: float = 30.0) -> Optional[DanmakuProfile]:
        """Audience response around one candidate, from whatever evidence is on disk.

        Two sources and one rule: read the one the table was built from. A per-segment M4
        package has M2's own timeline files; a session table spans several segments and mixes
        their clocks, so its cells are counted from the session's danmaku store instead, which
        already speaks session seconds.
        """
        folder = self.recording_folder
        if folder is not None:
            series = session_review.session_series(folder)
            if series is None:
                return None
            return series.profile(candidate.start, candidate.end, pad_seconds=pad_seconds)
        if self.timeline is None:
            return None
        return self.timeline.profile(candidate.start, candidate.end,
                                     pad_seconds=pad_seconds)

    @property
    def candidates_path(self) -> Optional[Path]:
        """The candidate file this review package was built from, if recorded."""
        if self.project is None or self.package is None:
            return None
        recorded = (self.package.doc.get("source") or {}).get("candidates")
        if not recorded:
            return None
        path = Path(recorded)
        return path if path.is_absolute() else Path(self.project.root) / path

    @property
    def recording_folder(self) -> Optional[Path]:
        """The recording session folder the loaded table was built from, if it is one.

        Derived rather than remembered: a session table is always written inside the session it
        describes (``<session>/review/``), so the candidates file the package names locates the
        media, the manifest and the danmaku store without any page having to hold on to a path
        that a project switch would invalidate.
        """
        path = self.candidates_path
        if path is None or path.name != session_review.CANDIDATES_NAME:
            return None
        return path.parent.parent

    @property
    def reviewed_json_path(self) -> Path:
        assert self.project is not None
        return review_paths(self.project.review_package_dir)["reviewed_json"]

    # --- persistence ---------------------------------------------------------

    def use_review_package(self, package_dir: Path) -> Path:
        """Point this project at the review package in ``package_dir`` and load it.

        Writing ``project.json`` is the point: the next time this folder is opened the same
        table is the one on screen. Without it a session that already has a finished round of
        decisions would look empty, and rebuilding its table would be refused as stale --
        a person reopening their project and being told their own review is out of date is
        worse than no convenience at all.
        """
        if self.project is None:
            raise RuntimeError("no project open")
        self.project.point_at_review(Path(package_dir))
        self.refresh()
        save_project(self.project)
        return self.project.review_json

    def save_review(self) -> Path:
        from . import review_store

        if self.package is None:
            raise RuntimeError("no review package loaded")
        path = review_store.save(self.package)
        self.package_error = None
        return path

    def apply(self) -> Dict[str, Any]:
        """Run the existing review engine over what was just saved."""
        from . import review_store

        if self.package is None:
            raise RuntimeError("no review package loaded")
        return review_store.apply(self.package, candidates_path=self.candidates_path)
