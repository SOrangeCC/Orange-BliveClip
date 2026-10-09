"""The Review page -- the part of the GUI a human actually works in.

It composes the widgets and reads/writes ``review.json`` exclusively through
:mod:`app.gui.core.review_store`, keeping three things visibly apart: what the machine
proposed (rank, score, window), what the human decided (status, priority, notes) and
what the human re-timed (a window stored *beside* the machine's). No scoring, ranking
or cutting happens here.

The table on screen is built by :mod:`app.gui.core.session_review`: one row per recorded
minute of the session, so a person reviews the whole recording rather than the stretches a
score happened to like. Building it is a background job on the shared runner, and the page
loads whatever that job reports instead of guessing where its output went.

The page is laid out as a small editing workstation: candidates on the left, the player
and its evidence in the middle, verdicts on the right, and the session timeline as a
band across the bottom.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from qfluentwidgets import (
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    IconWidget,
    PrimaryPushButton,
    PushButton,
    SmoothScrollArea,
    StrongBodyLabel,
    SubtitleLabel,
)

from ...i18n import tr
from ..core import review_store, session_review
from ..core.jobs import JobEvent
from ..core.review_store import Candidate, ReviewStoreError
from ..core.session import Session
from ..core.session_review import RecordedSession, SessionTableJob, recorded_sessions
from ...recording.manifest import MANIFEST_NAME, load_manifest
from ...recording.session import SessionTimeline, timeline_of
from .jobs_qt import JobBridge
from .player import clock
from .recording_page import analysis_root, recordings_root
from .widgets import (
    CandidateList,
    DanmakuTimeline,
    EvidencePanel,
    ReviewControls,
    SessionTimelineWidget,
    VideoPlayerPanel,
    muted_color,
)


def _group_card(title_key: str, icon: Any, body: QWidget,
                page: Optional[QWidget] = None) -> CardWidget:
    """A card with a header row and one body widget.

    ``title_key`` is a translation key, and the label is registered on ``page`` so a
    later language switch can re-label it.
    """
    card = CardWidget(page)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 10, 14, 10)
    layout.setSpacing(6)
    header = QHBoxLayout()
    header.setSpacing(8)
    header.addWidget(IconWidget(icon, card))
    label = StrongBodyLabel(tr(title_key), card)
    registry = getattr(page, "_relabel", None)
    if registry is not None:
        registry.append((label, title_key, "text"))
    header.addWidget(label)
    header.addStretch(1)
    layout.addLayout(header)
    layout.addWidget(body, 1)
    return card


class ReviewPage(QWidget):
    """Video + candidate list + evidence + verdicts, wired to one review package."""

    #: Distinguishes "not loaded yet" from "the project has no video".
    _UNKNOWN_MEDIA = object()

    def __init__(self, session: Session, bridge: JobBridge,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self.bridge = bridge
        self._loading = False
        self._current_id: Optional[str] = None
        self._loaded_video: Any = self._UNKNOWN_MEDIA
        #: The session folder a table job is building for, if one is running.
        self._building: Optional[Path] = None
        #: Where the media now in the player starts on the session clock, so a playhead in
        #: segment-local seconds can be shown as a session second on the band below it.
        self._media_origin: float = 0.0
        #: The recording folders the picker is showing, in the order it shows them.
        self._choices: List[RecordedSession] = []
        #: A finished recording asked for this table but there was no project to write it
        #: into yet; see :meth:`_retry_deferred_build`.
        self._pending_auto: Optional[str] = None
        #: (widget, key, "text" | "tooltip") for everything a language switch re-words.
        self._relabel: List[Tuple[Any, str, str]] = []

        self.player = VideoPlayerPanel(self)
        self.candidates = CandidateList(self)
        self.timeline = DanmakuTimeline(self)
        self.session_timeline = SessionTimelineWidget(self)
        self.evidence = EvidencePanel(self)
        self.controls = ReviewControls(self)

        # --- header ----------------------------------------------------------
        title = SubtitleLabel(tr("nav_review"), self)
        self.summary = StrongBodyLabel(tr("no_review_package"), self)
        self.subtitle = CaptionLabel("", self)
        self.subtitle.setTextColor(muted_color(), muted_color())
        self.subtitle.setWordWrap(True)
        header_text = QVBoxLayout()
        header_text.setSpacing(2)
        header_text.addWidget(title)
        header_text.addWidget(self.summary)
        header_text.addWidget(self.subtitle)

        self.prev_button = PushButton(FluentIcon.LEFT_ARROW, tr("previous_button"), self)
        self.prev_button.setToolTip(tr("step_prev_tooltip"))
        self.prev_button.clicked.connect(self.step_previous)
        self.next_button = PushButton(FluentIcon.RIGHT_ARROW, tr("next_button"), self)
        self.next_button.setToolTip(tr("step_next_tooltip"))
        self.next_button.clicked.connect(self.step_next)
        self.reload_button = PushButton(FluentIcon.SYNC, tr("reload_button"), self)
        self.reload_button.setToolTip(tr("reload_tooltip"))
        self.reload_button.clicked.connect(self._reload_from_disk)
        self._relabel.extend([
            (self.prev_button, "previous_button", "text"),
            (self.prev_button, "step_prev_tooltip", "tooltip"),
            (self.next_button, "next_button", "text"),
            (self.next_button, "step_next_tooltip", "tooltip"),
            (self.reload_button, "reload_button", "text"),
            (self.reload_button, "reload_tooltip", "tooltip"),
            (title, "nav_review", "text"),
        ])

        header = QHBoxLayout()
        header.setSpacing(8)
        header.addLayout(header_text, 1)
        header.addWidget(self.prev_button, 0, Qt.AlignBottom)
        header.addWidget(self.next_button, 0, Qt.AlignBottom)
        header.addWidget(self.reload_button, 0, Qt.AlignBottom)

        # --- the session table bar: pick a recording, build the whole-session table ----
        self.table_bar_label = StrongBodyLabel(tr("review_session_group"), self)
        self.session_choice = ComboBox(self)
        self.session_choice.setMinimumWidth(300)
        self.session_choice.currentIndexChanged.connect(self._on_session_choice)
        self.build_button = PrimaryPushButton(FluentIcon.DOCUMENT,
                                              tr("review_build_table"), self)
        self.build_button.clicked.connect(self.build_requested)
        self.table_note = CaptionLabel("", self)
        self.table_note.setTextColor(muted_color(), muted_color())
        self.table_note.setWordWrap(True)
        self._relabel.append((self.table_bar_label, "review_session_group", "text"))
        self._relabel.append((self.build_button, "review_build_table", "text"))
        table_bar = QHBoxLayout()
        table_bar.setSpacing(8)
        table_bar.addWidget(self.table_bar_label)
        table_bar.addWidget(self.session_choice)
        table_bar.addWidget(self.build_button)
        table_bar.addWidget(self.table_note, 1)

        # --- left: the candidate queue ---------------------------------------
        candidates_card = _group_card("review_candidates_group",
                                      FluentIcon.CLIPPING_TOOL, self.candidates, self)
        candidates_card.setMinimumWidth(240)

        # --- centre: the player -------------------------------------------------
        player_card = _group_card("review_player_group", FluentIcon.VIDEO,
                                  self.player, self)
        centre = QWidget(self)
        centre_layout = QVBoxLayout(centre)
        centre_layout.setContentsMargins(0, 0, 0, 0)
        centre_layout.setSpacing(0)
        centre_layout.addWidget(player_card, 1)
        centre.setMinimumWidth(360)

        # --- right: the verdicts, then the evidence behind them ---------------
        controls_card = _group_card("review_group", FluentIcon.EDIT,
                                    self.controls, self)
        evidence_card = _group_card("evidence_group", FluentIcon.DICTIONARY,
                                    self.evidence, self)
        decisions = QWidget(self)
        decisions_layout = QVBoxLayout(decisions)
        decisions_layout.setContentsMargins(0, 0, 0, 0)
        decisions_layout.setSpacing(12)
        decisions_layout.addWidget(controls_card)
        decisions_layout.addWidget(evidence_card, 1)

        scroll = SmoothScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(decisions)
        # Only effective once the viewport child exists.
        scroll.enableTransparentBackground()
        scroll.setMinimumWidth(320)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(candidates_card)
        self.splitter.addWidget(centre)
        self.splitter.addWidget(scroll)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setStretchFactor(2, 4)
        self.splitter.setSizes([320, 420, 380])
        self.splitter.setChildrenCollapsible(False)

        # --- bottom: the whole session, beside this window's response ---------
        self.session_card = _group_card("session_timeline_group",
                                        FluentIcon.STOP_WATCH, self.session_timeline,
                                        self)
        danmaku_card = _group_card("danmaku_window_group", FluentIcon.CHAT,
                                   self.timeline, self)
        bottom = QWidget(self)
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(12)
        bottom_layout.addWidget(self.session_card, 3)
        bottom_layout.addWidget(danmaku_card, 2)
        bottom.setMaximumHeight(240)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addLayout(table_bar)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(bottom)

        self.candidates.candidateSelected.connect(self.show_candidate)
        self.controls.saveRequested.connect(self.save)
        self.controls.windowApplied.connect(self.apply_window)
        self.controls.windowReset.connect(self.reset_window)
        self.controls.statusChanged.connect(self._on_status)
        self.controls.priorityChanged.connect(self._on_priority)
        self.controls.notesChanged.connect(self._on_notes)
        self.player.positionSecondsChanged.connect(self._on_player_position)
        self.session_timeline.seekRequested.connect(self._seek_to_session_time)
        bridge.eventReceived.connect(self._on_job_event)

        for sequence, handler in (("Alt+Right", self.step_next),
                                  ("Alt+Left", self.step_previous),
                                  ("Alt+S", lambda: self.decide("selected")),
                                  ("Alt+M", lambda: self.decide("maybe")),
                                  ("Alt+X", lambda: self.decide("rejected")),
                                  ("Ctrl+S", self.save)):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.activated.connect(handler)

    # --- language ------------------------------------------------------------

    def retranslate(self) -> None:
        """Re-word every static label, then re-render the state-driven ones."""
        for widget, key, kind in self._relabel:
            if kind == "tooltip":
                widget.setToolTip(tr(key))
            else:
                widget.setText(tr(key))
        for child in (self.candidates, self.controls, self.evidence, self.player,
                      self.timeline, self.session_timeline):
            relabel = getattr(child, "retranslate", None)
            if callable(relabel):
                relabel()
        self.refresh()

    # --- loading -------------------------------------------------------------

    def refresh(self) -> None:
        """Re-render from the session, keeping the selected candidate."""
        package = self.session.package
        self._loading = True
        try:
            self._load_session_choices()
            self.load_video()
            self._load_session_timeline()
            if package is None:
                self.summary.setText(tr("no_review_package"))
                self.subtitle.setText(self.session.package_error
                                      or tr("open_project_folder_first"))
                self.candidates.set_candidates([])
                self.evidence.set_item(None, None, None)
                self.controls.set_candidate(None)
                self.timeline.set_data(None, None)
                return
            self.summary.setText(tr("candidates_summary_header",
                                    count=len(package.items),
                                    text=_counts_text(package.counts())))
            self.subtitle.setText(
                f'{tr("status_live_id", live_id=package.live_id or tr("live_unknown"))} | '
                f'{tr("schema_version")} {package.schema_version} | {package.path}')
            self.candidates.set_candidates(package.items, self.selected_id)
            self._show(self.selected_id)
        finally:
            self._loading = False
        self._retry_deferred_build()

    def _retry_deferred_build(self) -> None:
        """Build the table a finished recording asked for, once there is somewhere to put it.

        The handoff arrives while the recording page still owns the screen, and a table needs a
        project folder to be written into. Dropping that request in silence is how "it recorded
        but nothing happened" gets reported as a crash, so it is parked here and retried on the
        next refresh -- which is what opening a project triggers.
        """
        pending, self._pending_auto = self._pending_auto, None
        if not pending or self.session.project is None:
            return
        folder = Path(pending)
        if self.bridge.is_running(SessionTableJob.name):
            self._pending_auto = pending
            return
        self.build_table(folder, auto=True)

    def load_video(self) -> None:
        """Hand the media for the current selection to the player when it changed."""
        media = self.current_media
        if media == self._loaded_video:
            return
        self._loaded_video = media
        self._media_origin = media[1] if media is not None else 0.0
        self.player.load_media(None if media is None else media[0])

    @property
    def current_media(self) -> Optional[Tuple[Path, float]]:
        """The file the player should hold, and where it starts on the session clock.

        A session table spans segments, so a cell's media is the file covering its first
        second rather than one project video, and the origin is what turns the player's
        in-file seconds back into session seconds. A cell that sits in a gap has no file: the
        player goes empty rather than showing a neighbouring minute the person did not pick.
        """
        folder = self.session_folder
        candidate = self._current()
        if folder is not None:
            return session_review.media_for(folder, candidate.start) if candidate else None
        project = self.session.project
        video = project.video if project is not None else None
        return (video, 0.0) if video is not None else None

    @property
    def session_folder(self) -> Optional[Path]:
        """The recording folder on screen: the loaded table's, else the picker's."""
        folder = self.session.recording_folder
        if folder is not None:
            return folder
        data = self.session_choice.currentData()
        return Path(data) if data else None

    def _timeline(self, folder: Path) -> Optional[SessionTimeline]:
        """The session clock of one recording folder, or None when it cannot be read."""
        try:
            return timeline_of(load_manifest(Path(folder) / MANIFEST_NAME))
        except (OSError, ValueError):
            return None

    def _load_session_timeline(self) -> None:
        """The whole recording as one band: closed segments, the gaps, danmaku per bin.

        Every bin the media covers is drawn, empty ones included, so a quiet minute reads as
        quiet instead of vanishing -- and the counts come from the session's own store, which
        is the only place that already speaks session seconds.
        """
        folder = self.session_folder
        if folder is None:
            self.session_timeline.set_data([], [], {}, 0.0)
            return
        timeline = self._timeline(folder)
        if timeline is None:
            self.session_timeline.set_data([], [], {}, 0.0)
            return
        series = session_review.session_series(folder)
        counts: Dict[float, int] = ({} if series is None
                                    else {start: count for start, _end, count in series.bins})
        self.session_timeline.set_data(
            [{"index": window.index, "start": window.start, "end": window.end,
              "duration": window.length} for window in timeline.windows],
            timeline.uncovered(), counts, timeline.recorded_seconds)

    # --- the session table ---------------------------------------------------

    def _session_choices(self) -> List[RecordedSession]:
        """The recordings a table can be built from, newest session first.

        Two roots, because a person opens both shapes as a project: the workspace holding
        ``recordings/``, and the session folder itself when that is what they opened.
        """
        project = self.session.project
        if project is None:
            return []
        found: Dict[Path, RecordedSession] = {}
        for where in (recordings_root(self.session), project.root):
            for entry in recorded_sessions(Path(where)):
                found.setdefault(entry.folder, entry)
        return sorted(found.values(),
                      key=lambda e: (e.started_at or "", e.folder.name), reverse=True)

    def _load_session_choices(self) -> None:
        """Rebuild the picker, keeping whatever the page is already showing."""
        choices = self._session_choices()
        keep = self._building or self.session.recording_folder
        if keep is None:
            data = self.session_choice.currentData()
            keep = Path(data) if data else None
        self._choices = choices
        self.session_choice.blockSignals(True)
        self.session_choice.clear()
        for entry in choices:
            # `ComboBox` is a QPushButton subclass whose second positional argument is an icon,
            # so the folder has to travel as userData by name or it is silently dropped.
            self.session_choice.addItem(_session_label(entry),
                                        userData=str(entry.folder))
        if choices:
            self.session_choice.setCurrentIndex(_choice_index(choices, keep))
        self.session_choice.blockSignals(False)
        self.build_button.setEnabled(
            bool(choices) and not self.bridge.is_running(SessionTableJob.name))
        self._render_table_note(self._current_choice())

    def _current_choice(self) -> Optional[RecordedSession]:
        data = self.session_choice.currentData()
        if not data:
            return None
        for entry in self._choices:
            if entry.folder == Path(data):
                return entry
        return None

    def _on_session_choice(self, _index: int) -> None:
        self._render_table_note(self._current_choice())

    def _render_table_note(self, entry: Optional[RecordedSession]) -> None:
        """One quiet line on what the picker points at: table yet? analysis done?"""
        if entry is None:
            self.table_note.setText(tr("review_table_note"))
            return
        note = tr("review_table_exists") if entry.has_table else tr("review_no_table")
        if entry.segments == 0:
            self.table_note.setText(f"{note} | {tr('review_no_segments')}")
        elif not entry.ready:
            partial = tr("review_analysis_partial", done=entry.analyzed,
                         total=entry.segments)
            self.table_note.setText(f"{note} | {partial}")
        else:
            self.table_note.setText(note)

    def build_requested(self) -> None:
        """The button: build the whole-session table for the recording that is selected."""
        entry = self._current_choice()
        if entry is None:
            self.controls.say(tr("msg_no_session_folder"), "#c33")
            return
        self.build_table(entry.folder)

    def build_table(self, folder: Path, *, auto: bool = False) -> None:
        """Post the table job and let its event put the result on screen.

        ``auto`` is the handoff from a recording that just ended: the same work, but no message
        when something already owns the job -- nobody asked for that one by hand.
        """
        folder = Path(folder)
        if self.session.project is None:
            if auto:
                self._pending_auto = str(folder)
                self.controls.say(tr("msg_table_needs_project", folder=folder.name), "#a60")
            else:
                self.controls.say(tr("msg_please_open_project_first"), "#c33")
            return
        if self.bridge.is_running(SessionTableJob.name):
            if not auto:
                self.controls.say(tr("msg_table_running"), "#a60")
            return
        try:
            cell_seconds = float(self.session.settings.get("review", "cell_seconds"))
        except (KeyError, TypeError, ValueError):
            if not auto:
                self.controls.say(tr("msg_cell_seconds_bad"), "#c33")
            return
        self._building = folder
        if not auto:
            self.controls.say(tr("msg_table_building", folder=folder.name))
        if not self.bridge.start(SessionTableJob(folder, analysis_root(self.session),
                                                 cell_seconds=cell_seconds)):
            self._building = None
            if not auto:
                self.controls.say(tr("msg_table_running"), "#a60")

    def recording_finished(self, folder: str) -> None:
        """Called when a recording and its analysis are done: give a session a table once.

        Only when it has none. Someone who already worked through the rows must not come back to
        find their own decisions discarded because a recorder happened to stop.
        """
        target = Path(folder)
        for entry in self._session_choices():
            if entry.folder == target and not entry.has_table:
                self.build_table(entry.folder, auto=True)
                return

    def _on_job_event(self, event: JobEvent) -> None:
        if event.job != SessionTableJob.name:
            return
        folder = self._building
        self._building = None
        if event.kind == "finished":
            self._table_built(event.result, folder)
        elif event.kind in ("failed", "cancelled"):
            self.refresh()
            self.controls.say(self._table_failure(event, folder), "#c33")

    def _table_built(self, result: Any, folder: Optional[Path]) -> None:
        """Point the project at the table the job just wrote and load it."""
        if result is None:
            self.refresh()
            return
        try:
            self.session.use_review_package(result.out_dir)
        except (ReviewStoreError, OSError, ValueError) as e:
            self.refresh()
            self.controls.say(tr("msg_table_unreadable", error=e), "#c33")
            return
        self._current_id = None
        self.refresh()
        self.controls.say(tr("msg_table_built", cells=result.cells,
                             badged=result.badged_cells,
                             folder=(folder.name if folder is not None else ""),
                             clock=clock(result.recorded_seconds)), "#2a7")

    def _table_failure(self, event: JobEvent, folder: Optional[Path]) -> str:
        """Why no table appeared, in words that say what to do next."""
        if event.kind == "cancelled":
            return tr("msg_table_cancelled")
        if event.error == "StaleReviewError" and folder is not None:
            return tr("msg_table_stale",
                      path=str(folder / session_review.REVIEW_DIRNAME
                               / session_review.REVIEW_JSON_NAME))
        return tr("msg_table_failed", error=event.message or event.error or "")

    def _reload_from_disk(self) -> None:
        self.session.refresh()
        self._current_id = None
        self.refresh()
        self.controls.say(tr("msg_reload_from_disk"), "#2a7")

    # --- selection -----------------------------------------------------------

    @property
    def selected_id(self) -> Optional[str]:
        if self._current_id is None and self.session.package:
            return _first_id(self.session.package.items)
        return self._current_id

    def _current(self) -> Optional[Candidate]:
        package = self.session.package
        if package is None:
            return None
        return package.get(self.selected_id) if self.selected_id else None

    def show_candidate(self, candidate_id: str) -> None:
        if self._loading:
            return
        self._show(candidate_id)

    def _show(self, candidate_id: Optional[str]) -> None:
        package = self.session.package
        if package is None or candidate_id is None:
            return
        candidate = package.get(candidate_id)
        if candidate is None:
            return
        self._current_id = candidate_id
        self._loading = True
        try:
            self.evidence.set_item(candidate, self.session.transcript_for(candidate),
                                   _raw_item(package.doc, candidate_id))
            self.controls.set_candidate(candidate, package.source_duration)
            self.timeline.set_data(self.session.profile_for(candidate), candidate)
            self.load_video()
            if self.current_media is not None:
                self.player.show_window(candidate, offset=self._media_origin)
        finally:
            self._loading = False

    def step(self, direction: int) -> None:
        ids = [item.candidate_id for item in self.session.candidates]
        if not ids:
            return
        try:
            index = ids.index(self.selected_id)
        except ValueError:
            index = 0
        target = max(0, min(len(ids) - 1, index + direction))
        self.candidates.select(ids[target])
        self._show(ids[target])

    def step_next(self) -> None:
        self.step(1)

    def step_previous(self) -> None:
        self.step(-1)

    def _on_player_position(self, seconds: float) -> None:
        """Move both playheads, from the player's in-file seconds to session seconds."""
        moment = seconds + self._media_origin
        self.timeline.set_playhead(moment)
        self.session_timeline.set_playhead(moment)

    def _seek_to_session_time(self, session_time: float) -> None:
        """Jump to a session second: load the segment that holds it, then seek inside it.

        Each segment file restarts its own clock at zero, so the number to seek to is
        ``session_time`` minus that segment's origin -- which is why the mapping is read from
        the manifest rather than subtracted here by hand.
        """
        folder = self.session_folder
        timeline = self._timeline(folder) if folder is not None else None
        if timeline is None:
            self.controls.say(tr("no_recording_manifest"), "#c33")
            return
        try:
            result = timeline.session_time_to_video_position(session_time)
            if result is None:
                self.controls.say(
                    tr("msg_session_time_outside", seconds=session_time), "#c33")
                return
            seg_index, local_seconds = result
            window = timeline.window(seg_index)
            if window is None:
                return
            self.player.seek_to_segment(window.path, local_seconds)
            self._loaded_video = (window.path, window.start)
            self._media_origin = window.start
            self.controls.say(tr("msg_seeking_to_segment", index=seg_index,
                                 seconds=local_seconds))
        except Exception as e:
            self.controls.say(tr("msg_mapping_error", error=e), "#c33")

    # --- edits ---------------------------------------------------------------

    def _write(self, repaint_list: bool = True, **fields: Any) -> None:
        package = self.session.package
        candidate = self._current()
        if package is None or candidate is None or self._loading:
            return
        try:
            review_store.set_decision(package, candidate.candidate_id, **fields)
        except ReviewStoreError as e:
            self.controls.say(str(e), "#c33")
            return
        if repaint_list:
            # Notes change on every keystroke; only verdicts restain the rows.
            self.candidates.set_candidates(package.items, candidate.candidate_id)
        self.controls.say(tr("msg_unsaved_change"), "#a60")

    def decide(self, status: str) -> None:
        """Keyboard path: apply a verdict to the selected candidate."""
        if self._current() is None:
            self.controls.say(tr("msg_select_candidate_first"), "#c33")
            return
        self.controls.set_status(status)

    def _on_status(self, status: str) -> None:
        self._write(status=status)
        if status == "selected" and self.controls.current_priority() is None:
            # An unranked selection is not a judgment the engine can order: 应用审核 rejects
            # the whole package over it. Warn while the fix is one click away.
            self.controls.say(tr("msg_selected_needs_priority"), "#a60")

    def _on_priority(self, value: int) -> None:
        self._write(priority=None if value == 0 else value, clear_priority=value == 0)

    def _on_notes(self, text: str) -> None:
        self._write(repaint_list=False, notes=text.strip())

    def apply_window(self, start: float, end: float) -> None:
        """Store a human-adjusted interval beside the machine one."""
        package = self.session.package
        candidate = self._current()
        if package is None or candidate is None:
            self.controls.say(tr("msg_select_candidate_first"), "#c33")
            return
        try:
            review_store.set_window(package, candidate.candidate_id, start, end)
        except ReviewStoreError as e:
            self.controls.say(tr("msg_window_rejected", error=e), "#c33")
            return
        self._repaint(candidate)
        self.controls.say(tr("msg_human_window_stored"), "#2a7")

    def reset_window(self) -> None:
        package = self.session.package
        candidate = self._current()
        if package is None or candidate is None:
            return
        review_store.reset_window(package, candidate.candidate_id)
        self._repaint(candidate)
        self.controls.say(tr("msg_back_to_machine"), "#2a7")

    def _repaint(self, candidate: Candidate) -> None:
        package = self.session.package
        assert package is not None
        self._loading = True
        try:
            self.candidates.set_candidates(package.items, candidate.candidate_id)
            self.evidence.set_item(candidate, self.session.transcript_for(candidate),
                                   _raw_item(package.doc, candidate.candidate_id))
            self.controls.set_candidate(candidate, package.source_duration)
            self.timeline.set_data(self.session.profile_for(candidate), candidate)
            self.load_video()
            if self.current_media is not None:
                self.player.show_window(candidate, offset=self._media_origin)
        finally:
            self._loading = False

    # --- persistence ---------------------------------------------------------

    def save(self) -> None:
        package = self.session.package
        if package is None:
            self.controls.say(tr("msg_no_review_package_loaded"), "#c33")
            return
        try:
            path = self.session.save_review()
        except (ReviewStoreError, OSError, ValueError) as e:
            self.controls.say(tr("msg_cannot_save_review", error=e), "#c33")
            return
        self.refresh()
        self.controls.say(tr("msg_saved_to_review", name=path.name), "#2a7")

    def unsaved_count(self) -> int:
        package = self.session.package
        return len(package.dirty_ids) if package else 0


def _first_id(items: List[Candidate]) -> Optional[str]:
    return items[0].candidate_id if items else None


def _session_label(entry: RecordedSession) -> str:
    """One picker row: the room, how much media, how far analysis got, table or not."""
    return tr("review_session_option", room=entry.room_id, segments=entry.segments,
              clock=clock(entry.recorded_seconds), analyzed=entry.analyzed,
              total=entry.segments,
              table=tr("review_table_exists") if entry.has_table
              else tr("review_no_table"))


def _choice_index(choices: List[RecordedSession], folder: Optional[Path]) -> int:
    if folder is not None:
        for index, entry in enumerate(choices):
            if entry.folder == folder:
                return index
    return 0


def _raw_item(doc: Dict[str, Any], candidate_id: str) -> Optional[Dict[str, Any]]:
    for item in doc.get("items") or []:
        if isinstance(item, dict) and item.get("candidate_id") == candidate_id:
            return item
    return None


def _counts_text(counts: Dict[str, int]) -> str:
    return tr("candidates_counts", selected=counts["selected"], maybe=counts["maybe"],
              rejected=counts["rejected"], unreviewed=counts["unreviewed"])
