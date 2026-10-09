"""The four supporting pages: Project, Analysis, Export, Settings.

They are deliberately thin. Project resolves folders and media; Analysis reports the
pipeline state the artifacts already record; Export shows what the review says to cut;
Settings stores preferences. Pipeline execution, clip cutting and subtitle rendering
stay in the CLI for Phase 1, and each page says so on screen instead of pretending.

Each page is a Fluent card stack on the shared 24/16/12/8 spacing scale, every colour
comes from the theme (no fixed light-mode hex), and every string comes from :func:`tr`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    FluentIcon,
    IconWidget,
    LineEdit,
    ListWidget,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SmoothScrollArea,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
    isDarkTheme,
    qconfig,
)

from ..core import review_store
from ..core.asr_runtime import (AsrRuntimeError, SessionAsrJob, resolve_for_session,
                                resolve_model, resolve_runtime)
from ..core.jobs import Job, JobContext, JobEvent
from ..core.project import ProjectError, StageState, USER_STAGES, recording_session
from ..core.session import Session
from ..core.session_review import CELL_SECONDS, SessionTableJob
from ..core.settings import SettingsError, save_settings
from ..core.subtitles import (BURN_IN, NOT_REQUIRED, SIDECAR_ASS, SIDECAR_SRT,
                              supported_modes)
from ... import __version__
from ...i18n import tr, load_language_from_settings, save_language, set_language
from ...recording.presets import PRESETS, SegmentPreset
from .jobs_qt import JobBridge

#: The real CLI shape, spelled with the flags that actually exist.
PIPELINE_HINT = ("python -m app.cli.main run-pipeline --live-id {live_id} "
                 "--out-dir {out_dir} --from-stage fetch --to-stage analyze-highlights "
                 "--video {video}")
CUT_HINT = ("python -m app.cli.main cut-clips --live-id {live_id} "
            "--out-dir {out_dir} --video {video}")

#: Message tone -> (light, dark) colour pair. Labels hold both, so a theme switch
#: repaints them without this module listening for it.
TONE_COLORS: Dict[str, Tuple[str, str]] = {
    "muted": ("#605e5c", "#a0a0a0"),
    "ok": ("#107c10", "#6ccb5f"),
    "warn": ("#9d5d00", "#ffd766"),
    "error": ("#c42b1c", "#ff99a4"),
}


def _tone(label: Any, name: str) -> None:
    light, dark = TONE_COLORS.get(name, TONE_COLORS["muted"])
    label.setTextColor(QColor(light), QColor(dark))


def muted_color() -> str:
    """One colour for the widgets that cannot hold a light/dark pair (table items)."""
    return TONE_COLORS["muted"][1 if isDarkTheme() else 0]


#: Stage state -> message tone.
_STATE_TONES = {"done": "ok", "partial": "warn", "pending": "muted"}


def _state_color(status: str) -> str:
    light, dark = TONE_COLORS[_STATE_TONES.get(status, "muted")]
    return dark if isDarkTheme() else light


class _SectionCard(CardWidget):
    """A card with an icon + title header and one body widget.

    The Fluent replacement for the old ``QGroupBox``: no engraved frame, a 16 px
    inset, a title that can be re-translated in place.
    """

    def __init__(self, title: str, icon: Any, body: QWidget,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)
        head = QHBoxLayout()
        head.setSpacing(8)
        badge = IconWidget(icon, self)
        badge.setFixedSize(16, 16)
        head.addWidget(badge)
        self.title = StrongBodyLabel(title, self)
        head.addWidget(self.title, 1)
        layout.addLayout(head)
        layout.addWidget(body, 1)

    def set_title(self, text: str) -> None:
        self.title.setText(text)


def _page_header(title: str, description: str, parent: QWidget) -> Tuple[QVBoxLayout,
                                                                        SubtitleLabel,
                                                                        BodyLabel]:
    """Subtitle + muted one-liner: the same header every page opens with."""
    column = QVBoxLayout()
    column.setSpacing(4)
    heading = SubtitleLabel(title, parent)
    column.addWidget(heading)
    note = BodyLabel(description, parent)
    note.setWordWrap(True)
    _tone(note, "muted")
    column.addWidget(note)
    return column, heading, note


def _scrollable(content: QWidget, parent: QWidget) -> SmoothScrollArea:
    """Put a page body in a transparent scroll area so it survives 768 px of height."""
    scroll = SmoothScrollArea(parent)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(SmoothScrollArea.Shape.NoFrame)
    scroll.setWidget(content)
    scroll.enableTransparentBackground()
    return scroll


class ApplyReviewJob(Job):
    """Validate the saved review and write ``reviewed_highlights.json`` via M4."""

    name = "apply-review"

    def __init__(self, session: Session) -> None:
        self.session = session

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        ctx.progress(0.0, "validating the saved review")
        result = self.session.apply()
        ctx.check_cancelled()
        ctx.progress(1.0, "reviewed_highlights.json written")
        return result


# --- project ------------------------------------------------------------------

class ProjectPage(QWidget):
    """Open a project folder, point it at the source video, keep the recent list."""

    projectChanged = Signal()

    def __init__(self, session: Session, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self._message_tone = "muted"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(16)

        header, self.header_title, self.header_note = _page_header(
            tr("nav_project"), tr("choose_folder_hint"), self)
        outer.addLayout(header)

        body = QWidget(self)
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(16)

        content.addWidget(self._build_project_card())
        content.addWidget(self._build_overview_card())
        content.addWidget(self._build_media_card())
        content.addWidget(self._build_recent_card())

        save_row = QHBoxLayout()
        save_row.setSpacing(12)
        self.save_button = PrimaryPushButton(FluentIcon.SAVE, tr("save_project_json"), self)
        self.save_button.clicked.connect(self._save_project)
        save_row.addWidget(self.save_button)
        self.message = BodyLabel("", self)
        self.message.setWordWrap(True)
        _tone(self.message, "muted")
        save_row.addWidget(self.message, 1)
        content.addLayout(save_row)
        content.addStretch(1)

        outer.addWidget(_scrollable(body, self), 1)

    # --- construction --------------------------------------------------------

    def _build_project_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        self.project_title_label = StrongBodyLabel(tr("no_project_open"), holder)
        column.addWidget(self.project_title_label)
        self.project_path_label = CaptionLabel("", holder)
        self.project_path_label.setWordWrap(True)
        _tone(self.project_path_label, "muted")
        column.addWidget(self.project_path_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.open_button = PrimaryPushButton(FluentIcon.FOLDER_ADD,
                                             tr("open_project_folder"), holder)
        self.open_button.clicked.connect(self._choose_folder)
        buttons.addWidget(self.open_button)
        self.refresh_button = PushButton(FluentIcon.SYNC, tr("reread_folder"), holder)
        self.refresh_button.clicked.connect(self._reopened)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        column.addLayout(buttons)

        self.project_card = _SectionCard(tr("field_project_folder"), FluentIcon.FOLDER,
                                         holder, self)
        return self.project_card

    def _build_overview_card(self) -> _SectionCard:
        holder = QWidget(self)
        grid = QFormLayout(holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        grid.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.status_recording = BodyLabel("-", holder)
        self.status_analysis = BodyLabel("-", holder)
        self.status_candidates = BodyLabel("-", holder)
        self.status_video = BodyLabel("-", holder)
        self._overview_keys = (
            ("state_recording", self.status_recording),
            ("analysis_status_label", self.status_analysis),
            ("status_candidates", self.status_candidates),
            ("field_source_video", self.status_video),
        )
        self._overview_labels: List[CaptionLabel] = []
        for key, value in self._overview_keys:
            caption = CaptionLabel(tr(key, count="") + ":", holder)
            caption.setMinimumWidth(120)
            _tone(caption, "muted")
            self._overview_labels.append(caption)
            grid.addRow(caption, value)

        self.overview_card = _SectionCard(tr("overview_title"), FluentIcon.INFO,
                                          holder, self)
        self.overview_card.setVisible(False)
        return self.overview_card

    def _build_media_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.video_edit = LineEdit(holder)
        self.video_edit.setPlaceholderText(tr("video_placeholder"))
        self.video_edit.setClearButtonEnabled(True)
        row.addWidget(self.video_edit, 1)
        self.video_browse = PushButton(FluentIcon.FOLDER, tr("browse_button"), holder)
        self.video_browse.clicked.connect(self._choose_video)
        row.addWidget(self.video_browse)
        self.video_apply = PrimaryPushButton(tr("use_this_video"), holder)
        self.video_apply.clicked.connect(self._set_video)
        row.addWidget(self.video_apply)
        column.addLayout(row)

        self.media_note = CaptionLabel(tr("source_media_note"), holder)
        self.media_note.setWordWrap(True)
        _tone(self.media_note, "muted")
        column.addWidget(self.media_note)

        self.media_card = _SectionCard(tr("source_media_group"), FluentIcon.VIDEO,
                                       holder, self)
        return self.media_card

    def _build_recent_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        self.recent = ListWidget(holder)
        self.recent.setMaximumHeight(150)
        self.recent.itemDoubleClicked.connect(
            lambda item: self.open_folder(Path(item.text())))
        column.addWidget(self.recent)
        # An unopened list is an empty box otherwise; one quiet line says why.
        self.recent_empty = CaptionLabel(tr("recent_projects_empty"), holder)
        _tone(self.recent_empty, "muted")
        column.addWidget(self.recent_empty)
        self.recent_card = _SectionCard(tr("recent_projects_label"), FluentIcon.HISTORY,
                                        holder, self)
        return self.recent_card

    # --- retranslation -------------------------------------------------------

    def retranslate(self) -> None:
        self.header_title.setText(tr("nav_project"))
        self.header_note.setText(tr("choose_folder_hint"))
        self.project_card.set_title(tr("field_project_folder"))
        self.overview_card.set_title(tr("overview_title"))
        self.media_card.set_title(tr("source_media_group"))
        self.recent_card.set_title(tr("recent_projects_label"))
        self.open_button.setText(tr("open_project_folder"))
        self.refresh_button.setText(tr("reread_folder"))
        self.video_browse.setText(tr("browse_button"))
        self.video_apply.setText(tr("use_this_video"))
        self.save_button.setText(tr("save_project_json"))
        self.video_edit.setPlaceholderText(tr("video_placeholder"))
        self.media_note.setText(tr("source_media_note"))
        self.recent_empty.setText(tr("recent_projects_empty"))
        for (key, _value), caption in zip(self._overview_keys, self._overview_labels):
            caption.setText(tr(key, count="") + ":")
        if self.session.project is None:
            self.project_title_label.setText(tr("no_project_open"))
            self.status_video.setText("-")
        self._say(self.message.text(), self._message_tone)
        self.refresh()

    # --- state ---------------------------------------------------------------

    def refresh(self) -> None:
        project = self.session.project
        self.recent.clear()
        for path in self.session.settings.get("general", "recent_projects") or []:
            self.recent.addItem(str(path))
        self.recent_empty.setVisible(self.recent.count() == 0)

        if project is None:
            self.project_title_label.setText(tr("no_project_open"))
            self.project_path_label.setText("")
            self.overview_card.setVisible(False)
            self.video_edit.setText("")
            self._say("", "muted")
            return

        self.project_title_label.setText(project.name)
        self.project_path_label.setText(str(project.root))
        self.overview_card.setVisible(True)

        recording_state = next((s for s in self.session.stages
                                if s.label == "Recording"), None)
        analysis_state = next((s for s in self.session.stages
                               if s.label == "Analysis"), None)
        # The stage words go through the same mapping the Analysis table uses: a raw
        # "pending"/"done" is not a word this page shows in either language.
        self.status_recording.setText(_state_text(recording_state.status)
                                      if recording_state else "-")
        self.status_analysis.setText(_state_text(analysis_state.status)
                                     if analysis_state else "-")
        self.status_candidates.setText(str(len(self.session.candidates)))
        self.status_video.setText(tr("status_video_ready") if project.has_video
                                  else tr("status_no_video"))
        self.video_edit.setText(str(project.video) if project.video else "")

    # --- actions -------------------------------------------------------------

    def _choose_folder(self) -> None:
        start = str(self.session.project.root) if self.session.project else str(Path.cwd())
        chosen = QFileDialog.getExistingDirectory(self, tr("dialog_open_project"), start)
        if chosen:
            self.open_folder(Path(chosen))

    def open_folder(self, root: Path) -> None:
        """Load a folder, remember it, and tell the window everything changed.

        Settings live inside the project folder, so the recent list is carried across
        from the settings file that was open before this one.
        """
        before: List[str] = [str(p) for p in
                             (self.session.settings.get("general", "recent_projects")
                              or [])]
        try:
            self.session.open_project(root)
        except (ProjectError, OSError, ValueError) as e:
            self._say(tr("msg_cannot_open", path=root, error=e), "error")
            return
        merged = [str(root)] + [p for p in before
                                if str(Path(p).resolve()) != str(root.resolve())][:7]
        self.session.settings.set("general", "recent_projects", merged)
        try:
            save_settings(self.session.settings, self.session.gui_settings_file)
        except (OSError, SettingsError) as e:
            self._say(tr("msg_opened_but_settings_error", error=e), "warn")
        self._say(tr("msg_opened_project", name=self.session.project.name), "ok")
        self.projectChanged.emit()

    def _reopened(self) -> None:
        if self.session.project is not None:
            self.open_folder(self.session.project.root)

    def _choose_video(self) -> None:
        text = self.video_edit.text().strip()
        start = str(Path(text).parent) if text else str(Path.cwd())
        chosen, _ = QFileDialog.getOpenFileName(
            self, tr("dialog_select_video"), start,
            tr("file_filter_video"))
        if chosen:
            self.video_edit.setText(chosen)

    def _set_video(self) -> None:
        project = self.session.project
        if project is None:
            self._say(tr("msg_please_open_project_first"), "error")
            return
        raw = self.video_edit.text().strip()
        if not raw:
            project.video_path = None
            self._save_project(quiet=True)
            self.projectChanged.emit()
            self._say(tr("msg_source_media_cleared"), "ok")
            return
        path = Path(raw)
        if not path.is_absolute():
            path = Path(project.root) / path
        if not path.is_file():
            self._say(tr("msg_file_not_exist", path=path), "error")
            return
        project.video_path = _as_project_relative(project.root, path)
        self._save_project(quiet=True)
        self.projectChanged.emit()
        self._say(tr("msg_source_media_set", path=path), "ok")

    def _save_project(self, quiet: bool = False) -> None:
        try:
            path = self.session.save_project()
        except (ProjectError, OSError, RuntimeError) as e:
            self._say(tr("msg_cannot_save_project", error=e), "error")
            return
        if not quiet:
            self._say(tr("msg_wrote_path", path=path), "ok")
        self.refresh()

    def _say(self, text: str, tone_name: str = "muted") -> None:
        self._message_tone = tone_name
        self.message.setText(text)
        _tone(self.message, tone_name)


def _as_project_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


# --- analysis -----------------------------------------------------------------

#: The pipeline in the user's own words, in the order artifacts appear on disk.
_STAGE_ICONS = {
    "video": FluentIcon.VIDEO,
    "danmaku": FluentIcon.CHAT,
    "asr": FluentIcon.MICROPHONE,
    "highlights": FluentIcon.ZOOM,
    "review": FluentIcon.EDIT,
    "export": FluentIcon.SAVE_COPY,
}

_STATE_KEY_BY_STATUS = {"done": "stage_state_done", "partial": "stage_state_partial",
                        "pending": "stage_state_pending"}


def _stage_name(key: str, fallback: str) -> str:
    """Translated stage name; falls back to the project's own label if untranslated."""
    text = tr(f"stage_{key}")
    return fallback if text.startswith("«") else text


def _state_text(status: str) -> str:
    return tr(_STATE_KEY_BY_STATUS.get(status, "stage_state_pending"))


#: Where a candidate window's numbers came from -- the frozen review-store words mapped
#: onto display words. A source with no key is shown as it came.
_INTERVAL_SOURCE_KEYS = {"machine": "interval_machine", "human_adjusted": "interval_human"}


def interval_word(source: str) -> str:
    """The display word for a window's ``interval_source``."""
    key = _INTERVAL_SOURCE_KEYS.get(str(source))
    return tr(key) if key is not None else str(source)


def _kind_word(kind: str) -> str:
    """The display word for a terminal job event; an unknown kind shows as it came."""
    word = tr(f"job_state_{kind}")
    return str(kind) if word.startswith("«") else word


def preset_label(preset: SegmentPreset) -> str:
    """The preset's name in the interface language; its key stays the data currency."""
    if preset.minutes is None:
        return tr("segment_preset_custom")
    return tr("segment_preset_minutes", n=f"{preset.minutes:g}")


#: The Qt-free core describes the subtitle modes in English; these keys say the same
#: thing in the interface language. A mode missing a key keeps the core's English word.
_MODE_NAME_KEYS = {NOT_REQUIRED: "subtitle_mode_name_none",
                   BURN_IN: "subtitle_mode_name_burn_in",
                   SIDECAR_SRT: "subtitle_mode_name_srt",
                   SIDECAR_ASS: "subtitle_mode_name_ass"}
_MODE_WHY_KEYS = {NOT_REQUIRED: "subtitle_why_none",
                  BURN_IN: "subtitle_why_burn_in",
                  SIDECAR_SRT: "subtitle_why_srt",
                  SIDECAR_ASS: "subtitle_why_ass"}

#: The Qt-free ASR runtime names its own skip reasons; these are the display words for them.
_ASR_SKIP_KEYS = {
    "the segment file is not on disk": "asr_skip_no_media",
    "the danmaku analysis has not run for it yet": "asr_skip_not_analyzed",
    "already transcribed": "asr_skip_transcribed",
}


def _mode_words(mode: str, label: str, why: str) -> Tuple[str, str]:
    """One subtitle mode's name and its "why", in the interface language."""
    name = tr(_MODE_NAME_KEYS[mode]) if mode in _MODE_NAME_KEYS else label
    reason = tr(_MODE_WHY_KEYS[mode]) if mode in _MODE_WHY_KEYS else why
    return (label if name.startswith("«") else name, why if reason.startswith("«") else reason)


class AnalysisPage(QWidget):
    """What the pipeline has produced so far, plus the one stage this window can run itself.

    The strip up top is the whole workflow in the user's words (Video -> Danmaku -> ASR
    -> Highlights -> Review -> Export); the table underneath is the same state with the
    internal M1-M6 stage names available on request, and the detail pane lists the files
    each stage left behind.

    Transcription is the one card here that starts work rather than reading disk. It runs
    out-of-process in the ASR runtime (see :mod:`app.gui.core.asr_runtime`), because the
    executable this page belongs to deliberately does not hold torch.
    """

    def __init__(self, session: Session, bridge: JobBridge,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self.bridge = bridge
        self._states: List[StageState] = []
        self._stage_values: Dict[str, StrongBodyLabel] = {}
        self._stage_names: Dict[str, CaptionLabel] = {}
        self._asr_job: Optional[SessionAsrJob] = None
        self._asr_folder: Optional[Path] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(16)

        header, self.header_title, self.subtitle = _page_header(
            tr("nav_analysis"), tr("analysis_header_desc"), self)
        outer.addLayout(header)

        body = QWidget(self)
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(16)

        content.addWidget(self._toolbar())
        self.flow_card = self._flow_card()
        content.addWidget(self.flow_card)
        self.stages_card = self._stages_card()
        content.addWidget(self.stages_card, 1)
        self.cli_card = self._cli_card()
        content.addWidget(self.cli_card)
        self.asr_card = self._asr_card()
        content.addWidget(self.asr_card)
        self.empty_card = self._empty_card()
        content.addWidget(self.empty_card, 1)

        outer.addWidget(_scrollable(body, self), 1)
        self._show_content(session.project is not None)

        bridge.eventReceived.connect(self._on_asr_event)
        qconfig.themeChanged.connect(self._on_theme_changed)

    # --- construction --------------------------------------------------------

    def _toolbar(self) -> CardWidget:
        card = CardWidget(self)
        row = QHBoxLayout(card)
        row.setContentsMargins(16, 10, 16, 10)
        row.setSpacing(12)
        self.summary = StrongBodyLabel(tr("no_project_open"), card)
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        self.show_internal = CheckBox(tr("show_internal_stages"), card)
        self.show_internal.toggled.connect(self._toggle_internal_column)
        row.addWidget(self.show_internal)
        self.refresh_button = PushButton(FluentIcon.SYNC, tr("reread_artifacts"), card)
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        return card

    def _flow_card(self) -> _SectionCard:
        holder = QWidget(self)
        chips = QHBoxLayout(holder)
        chips.setContentsMargins(0, 0, 0, 0)
        chips.setSpacing(12)
        for spec in USER_STAGES:
            chips.addWidget(self._stage_chip(spec, holder), 1)
        return _SectionCard(tr("stage_flow_group"), FluentIcon.ALIGNMENT, holder, self)

    def _stage_chip(self, spec: Dict[str, Any], parent: QWidget) -> QWidget:
        chip = QWidget(parent)
        chip.setMinimumWidth(96)
        column = QVBoxLayout(chip)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(6)
        icon = IconWidget(_STAGE_ICONS.get(spec["key"], FluentIcon.INFO), chip)
        icon.setFixedSize(16, 16)
        head.addWidget(icon)
        name = CaptionLabel(_stage_name(spec["key"], spec["label"]), chip)
        name.setWordWrap(True)
        self._stage_names[spec["key"]] = name
        head.addWidget(name, 1)
        column.addLayout(head)

        value = StrongBodyLabel(tr("stage_state_pending"), chip)
        _tone(value, "muted")
        column.addWidget(value)
        self._stage_values[spec["key"]] = value
        return chip

    def _stages_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        self.table = TableWidget(holder)
        self.table.setColumnCount(4)
        self.table.setRowCount(0)
        self.table.setHorizontalHeaderLabels(self._table_headers())
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(False)
        table_header = self.table.horizontalHeader()
        table_header.setMinimumSectionSize(56)
        for column_index, width in ((0, 150), (1, 96), (2, 180)):
            table_header.setSectionResizeMode(column_index,
                                              QHeaderView.ResizeMode.Interactive)
            table_header.resizeSection(column_index, width)
        table_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(170)
        self.table.itemSelectionChanged.connect(self._show_details)

        self.detail = PlainTextEdit(holder)
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText(tr("detail_placeholder"))
        self.detail.setFont(QFont("Consolas", 9))
        self.detail.setMinimumHeight(110)

        self.splitter = QSplitter(Qt.Orientation.Vertical, holder)
        self.splitter.addWidget(self.table)
        self.splitter.addWidget(self.detail)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([240, 150])
        self.splitter.setChildrenCollapsible(False)
        column.addWidget(self.splitter, 1)

        return _SectionCard(tr("table_stage"), FluentIcon.LIBRARY, holder, self)

    def _cli_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        self.explanation = BodyLabel(tr("cli_explanation"), holder)
        self.explanation.setWordWrap(True)
        _tone(self.explanation, "muted")
        column.addWidget(self.explanation)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.command = LineEdit(holder)
        self.command.setReadOnly(True)
        self.command.setFont(QFont("Consolas", 9))
        row.addWidget(self.command, 1)
        self.copy_button = PushButton(FluentIcon.COPY, tr("copy_button"), holder)
        self.copy_button.clicked.connect(self._copy_command)
        row.addWidget(self.copy_button)
        column.addLayout(row)

        self.ffmpeg_label = CaptionLabel("", holder)
        self.ffmpeg_label.setWordWrap(True)
        _tone(self.ffmpeg_label, "muted")
        column.addWidget(self.ffmpeg_label)

        return _SectionCard(tr("cli_group_box"), FluentIcon.COMMAND_PROMPT, holder, self)

    def _asr_card(self) -> _SectionCard:
        """The one card on this page that starts work: transcribe what was recorded."""
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        self.asr_explanation = BodyLabel(tr("asr_fill_explanation"), holder)
        self.asr_explanation.setWordWrap(True)
        _tone(self.asr_explanation, "muted")
        column.addWidget(self.asr_explanation)

        self.asr_plan = BodyLabel("", holder)
        self.asr_plan.setWordWrap(True)
        column.addWidget(self.asr_plan)

        self.asr_result = CaptionLabel("", holder)
        self.asr_result.setWordWrap(True)
        _tone(self.asr_result, "muted")
        column.addWidget(self.asr_result)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.asr_force = CheckBox(tr("asr_force_label"), holder)
        self.asr_force.toggled.connect(lambda _: self._describe_asr())
        row.addWidget(self.asr_force)
        self.asr_run_button = PrimaryPushButton(FluentIcon.PLAY, tr("asr_run_button"), holder)
        self.asr_run_button.clicked.connect(self._run_asr)
        row.addWidget(self.asr_run_button)
        self.asr_rescan = PushButton(FluentIcon.SYNC, tr("asr_rescan_button"), holder)
        self.asr_rescan.clicked.connect(self._describe_asr)
        row.addWidget(self.asr_rescan)
        row.addStretch(1)
        column.addLayout(row)

        return _SectionCard(tr("asr_fill_group"), FluentIcon.MICROPHONE, holder, self)

    def _empty_card(self) -> CardWidget:
        """What an unopened project looks like: one calm card instead of empty tables."""
        card = CardWidget(self)
        card.setMinimumHeight(180)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)
        layout.addStretch(1)

        icon = IconWidget(FluentIcon.INFO, card)
        icon.setFixedSize(28, 28)
        layout.addWidget(icon, 0, Qt.AlignmentFlag.AlignHCenter)
        title = StrongBodyLabel(tr("no_project_open"), card)
        layout.addWidget(title, 0, Qt.AlignmentFlag.AlignHCenter)
        self.empty_hint = CaptionLabel(tr("analysis_empty_hint"), card)
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        _tone(self.empty_hint, "muted")
        # Added without an alignment flag on purpose: a centered wrapping label gets its
        # sizeHint width (one line), so the wrapped second line is laid out at half height
        # and clipped. Stretching it to the card and centering the text inside keeps the
        # full height for however many lines the width needs.
        layout.addWidget(self.empty_hint)
        layout.addStretch(1)
        return card

    def _table_headers(self) -> List[str]:
        return [tr("table_stage"), tr("table_state"), tr("table_pipeline_stage"),
                tr("table_disk_content")]

    # --- retranslation -------------------------------------------------------

    def retranslate(self) -> None:
        self.header_title.setText(tr("nav_analysis"))
        self.subtitle.setText(tr("analysis_header_desc"))
        self.flow_card.set_title(tr("stage_flow_group"))
        self.stages_card.set_title(tr("table_stage"))
        self.cli_card.set_title(tr("cli_group_box"))
        self.asr_card.set_title(tr("asr_fill_group"))
        self.asr_explanation.setText(tr("asr_fill_explanation"))
        self.asr_force.setText(tr("asr_force_label"))
        self.asr_run_button.setText(tr("asr_run_button"))
        self.asr_rescan.setText(tr("asr_rescan_button"))
        self.show_internal.setText(tr("show_internal_stages"))
        self.refresh_button.setText(tr("reread_artifacts"))
        self.copy_button.setText(tr("copy_button"))
        self.explanation.setText(tr("cli_explanation"))
        self.detail.setPlaceholderText(tr("detail_placeholder"))
        self.empty_hint.setText(tr("analysis_empty_hint"))
        self.table.setHorizontalHeaderLabels(self._table_headers())
        for spec in USER_STAGES:
            label = self._stage_names.get(spec["key"])
            if label is not None:
                label.setText(_stage_name(spec["key"], spec["label"]))
        self.refresh()

    # --- state ---------------------------------------------------------------

    def refresh(self) -> None:
        project = self.session.project
        self._states = list(self.session.stages)
        checked = bool(self.session.settings.get("general", "show_internal_stages"))
        self.show_internal.blockSignals(True)
        self.show_internal.setChecked(checked)
        self.show_internal.blockSignals(False)
        self._toggle_internal_column(checked)

        self.table.setRowCount(len(self._states))
        for row, state in enumerate(self._states):
            values = (_stage_name(state.key, state.label), _state_text(state.status),
                      state.pipeline_status or "-", self._detail_text(state))
            for column, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if column == 1:
                    item.setForeground(QBrush(QColor(_state_color(state.status))))
                self.table.setItem(row, column, item)

        self._paint_states()

        if project is None:
            # The empty card owns the message; a second copy in the header would just
            # repeat it.
            self.summary.setText("")
            self.command.setText("")
        else:
            # A recorded session writes its artifacts per segment, so project.json has no
            # whole-stream key to name -- quoting "unresolved" over a folder that plainly
            # holds one tells the person their own recording is not there.
            shown_id = project.live_id
            if not shown_id:
                record = recording_session(project)
                shown_id = record.display_id if record is not None else None
            self.summary.setText(
                f'{project.name} | {tr("field_live_id")} '
                f'{shown_id or tr("not_resolved_marker")} | '
                f'{tr("field_artifact_root")} {project.artifact_root}')
            self.command.setText(PIPELINE_HINT.format(
                live_id=project.live_id or "<live-id>",
                out_dir=project.artifact_root,
                video=project.video or "<video>"))
        self._show_content(project is not None)
        self._set_ffmpeg_line()
        self._describe_asr()
        if self._states:
            self.table.setCurrentCell(0, 0)

    def _show_content(self, has_project: bool) -> None:
        self.empty_card.setVisible(not has_project)
        self.stages_card.setVisible(has_project)
        self.asr_card.setVisible(has_project)

    def _paint_states(self) -> None:
        """Write each stage's state next to its name, coloured by how complete it is."""
        for state in self._states:
            label = self._stage_values.get(state.key)
            if label is not None:
                label.setText(_state_text(state.status))
                _tone(label, _STATE_TONES.get(state.status, "muted"))

    def _set_ffmpeg_line(self) -> None:
        ffmpeg = str(self.session.settings.get("media", "ffmpeg"))
        found = shutil.which(ffmpeg)
        if found:
            self.ffmpeg_label.setText(tr("ffmpeg_line_found", path=found))
        else:
            self.ffmpeg_label.setText(tr("ffmpeg_line_not_found", cmd=ffmpeg))

    def _toggle_internal_column(self, shown: bool) -> None:
        self.table.setColumnHidden(2, not shown)
        self.session.settings.set("general", "show_internal_stages", bool(shown))

    # --- transcription -------------------------------------------------------

    def _describe_asr(self) -> None:
        """Say what a run would do right now, before anyone commits to one.

        Two answers are honest here and this page shows both: which segments would be
        transcribed, and the folders a missing runtime or checkpoint was looked for in. The
        button only becomes clickable when both exist and at least one segment is workable.
        """
        from .recording_page import analysis_root

        self._asr_job = None
        self.asr_run_button.setEnabled(False)
        folder = self.session.recording_folder
        if folder is None:
            self.asr_plan.setText(tr("asr_fill_needs_session"))
            return
        if self.bridge.is_running(SessionAsrJob.name):
            self.asr_plan.setText(tr("asr_fill_running"))
            return
        try:
            job, plan = resolve_for_session(self.session.settings, folder,
                                            analysis_root(self.session),
                                            force=self.asr_force.isChecked())
        except (KeyError, OSError, ValueError) as e:
            self.asr_plan.setText(str(e))
            return
        self._asr_job = job
        if not plan:
            self.asr_plan.setText(tr("asr_fill_nothing", folder=folder.name))
            return
        text = tr("asr_fill_plan", folder=folder.name, count=len(plan),
                  segments=" ".join(f"#{t.index}" for t in plan), device=job.device)
        skipped = job.skipped()
        if skipped:
            text += tr("asr_fill_skipped", reasons="; ".join(
                f"#{t.index}: {self._asr_skip_words(t.skip_reason)}" for t in skipped))
        self.asr_plan.setText(text)
        self.asr_run_button.setEnabled(True)

    @staticmethod
    def _asr_skip_words(reason: str) -> str:
        key = _ASR_SKIP_KEYS.get(str(reason))
        return tr(key) if key is not None else str(reason)

    def _run_asr(self) -> None:
        job = self._asr_job
        if job is None:
            self._describe_asr()
            job = self._asr_job
        if job is None or self.bridge.is_running(SessionAsrJob.name):
            self.asr_result.setText(tr("asr_fill_running"))
            return
        self._asr_folder = job.session_folder
        self.asr_run_button.setEnabled(False)
        self.asr_result.setText(tr("asr_fill_started", folder=self._asr_folder.name,
                                   device=job.device))
        if not self.bridge.start(job):
            self.asr_result.setText(tr("asr_fill_running"))
            self._describe_asr()

    def _on_asr_event(self, event: JobEvent) -> None:
        if event.job != SessionAsrJob.name:
            return
        if event.kind in ("started", "progress", "log"):
            # The strip along the bottom already carries a running job's line; this card only
            # needs to know when the work stopped, and a long child log would push the plan
            # sentence off the card.
            return
        self._asr_job = None
        self.session.refresh()
        self.refresh()
        if event.kind == "finished":
            result = event.result if isinstance(event.result, dict) else {}
            self.asr_result.setText(tr("asr_fill_done",
                                       count=int(result.get("transcribed") or 0),
                                       device=str(result.get("device") or "")))
            self._rebuild_table()
        elif event.kind == "cancelled":
            self.asr_result.setText(tr("asr_fill_cancelled"))
        else:
            self.asr_result.setText(tr("asr_fill_failed",
                                       error=event.message or event.error or ""))

    def _rebuild_table(self) -> None:
        """Give the new words a place to be read.

        Transcripts reach a reviewer through the session table that carries them, so a
        finished run is only half the handoff. The rebuild is the same job the Review page
        posts; its own decisions survive because transcribing adds no candidate row, so the
        table the person decided on is still the table being written.
        """
        from .recording_page import analysis_root

        folder, self._asr_folder = self._asr_folder, None
        if folder is None or self.session.project is None:
            return
        if self.bridge.is_running(SessionTableJob.name):
            return
        try:
            cell_seconds = float(self.session.settings.get("review", "cell_seconds"))
        except (KeyError, TypeError, ValueError):
            cell_seconds = CELL_SECONDS
        self.bridge.start(SessionTableJob(folder, analysis_root(self.session),
                                         cell_seconds=cell_seconds))

    @staticmethod
    def _detail_text(state: Any) -> str:
        """The stage's disk-content sentence, in the interface language."""
        key = getattr(state, "detail_key", None)
        return tr(key, **getattr(state, "detail_args", {})) if key else state.detail

    def _show_details(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._states):
            self.detail.setPlainText("")
            return
        state = self._states[row]
        lines = [f'{_stage_name(state.key, state.label)} -- {state.internal}',
                 self._detail_text(state),
                 f'{tr("table_state")}: {_state_text(state.status)}', ""]
        if not state.artifacts:
            lines.append(tr("msg_no_artifacts_tracked"))
        for entry in state.artifacts:
            size = entry.get("size")
            lines.append(f'{"[x]" if entry.get("exists") else "[ ]"} {entry["key"]}: '
                         f'{entry["path"]}'
                         + (f'  ({size} bytes)' if isinstance(size, int) else ""))
            if not entry.get("exists"):
                lines.append(tr("msg_expected_location"))
        if state.warnings:
            lines += ["", tr("msg_warnings_recorded")]
            lines += [f'- {warning}' for warning in state.warnings]
        self.detail.setPlainText("\n".join(lines))

    def _copy_command(self) -> None:
        from PySide6.QtWidgets import QApplication
        if self.command.text():
            QApplication.clipboard().setText(self.command.text())

    def _on_theme_changed(self) -> None:
        """Table items take one colour, so they need a nudge when the theme flips."""
        for row, state in enumerate(self._states):
            item = self.table.item(row, 1)
            if item is not None:
                item.setForeground(QBrush(QColor(_state_color(state.status))))


# --- export -------------------------------------------------------------------

class _ExportClipsJob(Job):
    """Wrapper around app.export.ExportJob for the GUI bridge."""

    name = "export-clips"

    def __init__(self, session: Session, output_dir: Path,
                 subtitle_mode: str = "srt") -> None:
        from ..core.review_store import ReviewStoreError
        from app.export.job import ExportJob as RealExportJob
        from app.recording.manifest import MANIFEST_NAME

        self.session = session
        self.output_dir = output_dir
        self.subtitle_mode = subtitle_mode

        package = session.package
        if package is None:
            raise ReviewStoreError("no review package loaded")
        # The manifest lives inside the recording session folder, never at the project root,
        # and only a session table names which session that was. Clip seconds are session
        # seconds, so without the manifest there is nothing to map them onto.
        folder = session.recording_folder
        if folder is None:
            raise ReviewStoreError(
                "this review package does not name its recording folder, so its session "
                "times cannot be mapped onto segment files")

        self._real_job = RealExportJob(
            package,
            folder / MANIFEST_NAME,
            output_dir,
            subtitle_mode=subtitle_mode,
            ffmpeg=str(session.settings.get("media", "ffmpeg") or "ffmpeg"),
        )

    def start(self, ctx) -> Dict[str, Any]:
        return self._real_job.start(ctx)

    def run(self, ctx) -> Dict[str, Any]:
        return self._real_job.run(ctx)

    def cancel(self) -> None:
        self._real_job.cancel()

    def status(self) -> Dict[str, Any]:
        return self._real_job.status()


class _PremiereJob(Job):
    """Wrapper around app.export.PremiereExportJob for the GUI bridge.

    The interchange writers need the same two things the clip exporter needs -- the loaded
    table and the manifest of the session it was built from -- so the resolution lives here
    rather than on the page.
    """

    name = "export-premiere"

    def __init__(self, session: Session, output_path: Path, *, kind: str) -> None:
        from ..core.review_store import ReviewStoreError
        from app.export.premiere_job import PremiereExportJob as RealPremiereJob
        from app.recording.manifest import MANIFEST_NAME

        package = session.package
        if package is None:
            raise ReviewStoreError("no review package loaded")
        folder = session.recording_folder
        if folder is None:
            raise ReviewStoreError(
                "this review package does not name its recording folder, so the timeline "
                "has no segment files to point Premiere at")
        self._real_job = RealPremiereJob(package, folder / MANIFEST_NAME,
                                         Path(output_path), kind=kind)

    def start(self, ctx) -> Dict[str, Any]:
        return self._real_job.start(ctx)

    def run(self, ctx) -> Dict[str, Any]:
        return self._real_job.run(ctx)

    def cancel(self) -> None:
        self._real_job.cancel()

    def status(self) -> Dict[str, Any]:
        return self._real_job.status()


class ExportPage(QWidget):
    """What the review says to cut, plus the two handoff steps that really run."""

    def __init__(self, session: Session, bridge: JobBridge,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self.bridge = bridge
        self._rows: List[Dict[str, Any]] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(16)

        header, self.header_title, self.header_note = _page_header(
            tr("nav_export"), tr("export_header_desc"), self)
        outer.addLayout(header)

        body = QWidget(self)
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(16)
        self.plan_card = self._plan_card()
        self.handoff_card = self._handoff_card()
        self.export_card = self._export_card()
        self.premiere_card = self._premiere_card()
        content.addWidget(self.plan_card, 1)
        content.addWidget(self.handoff_card)
        content.addWidget(self.export_card)
        content.addWidget(self.premiere_card)
        outer.addWidget(_scrollable(body, self), 1)

        bridge.eventReceived.connect(self._on_event)
        bridge.eventReceived.connect(self._on_export_event)
        bridge.eventReceived.connect(self._on_premiere_event)

    # --- construction --------------------------------------------------------

    def _plan_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        self.summary = StrongBodyLabel(tr("no_review_package_loaded"), holder)
        self.summary.setWordWrap(True)
        column.addWidget(self.summary)

        self.table = TableWidget(holder)
        self.table.setColumnCount(6)
        self.table.setRowCount(0)
        self.table.setHorizontalHeaderLabels(self._table_headers())
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setWordWrap(False)
        self.table.setMinimumHeight(160)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        column.addWidget(self.table, 1)

        return _SectionCard(tr("export_plan_group"), FluentIcon.LAYOUT, holder, self)

    def _handoff_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        self.handoff_explanation = BodyLabel(tr("handoff_explanation"), holder)
        self.handoff_explanation.setWordWrap(True)
        _tone(self.handoff_explanation, "muted")
        column.addWidget(self.handoff_explanation)

        self.cli_label = LineEdit(holder)
        self.cli_label.setReadOnly(True)
        self.cli_label.setFont(QFont("Consolas", 9))
        column.addWidget(self.cli_label)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.apply_button = PrimaryPushButton(FluentIcon.SYNC,
                                              tr("apply_review_button"), holder)
        self.apply_button.clicked.connect(self._apply)
        row.addWidget(self.apply_button)
        self.cut_button = PushButton(FluentIcon.SAVE_COPY, tr("export_clips_button"),
                                     holder)
        self.cut_button.setEnabled(False)
        self.cut_button.setToolTip(tr("cut_button_tooltip"))
        row.addWidget(self.cut_button)
        self.refresh_button = PushButton(FluentIcon.SYNC, tr("reread_review_button"),
                                         holder)
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        row.addStretch(1)
        column.addLayout(row)

        labels = QFormLayout()
        labels.setContentsMargins(0, 0, 0, 0)
        labels.setSpacing(6)
        labels.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.subtitle_caption = CaptionLabel(tr("subtitles_label"), holder)
        self.subtitle_caption.setMinimumWidth(96)
        _tone(self.subtitle_caption, "muted")
        self.subtitle_label = BodyLabel("", holder)
        self.subtitle_label.setWordWrap(True)
        labels.addRow(self.subtitle_caption, self.subtitle_label)
        self.output_caption = CaptionLabel(tr("output_label"), holder)
        _tone(self.output_caption, "muted")
        self.output_label = BodyLabel("", holder)
        self.output_label.setWordWrap(True)
        labels.addRow(self.output_caption, self.output_label)
        column.addLayout(labels)

        self.result = PlainTextEdit(holder)
        self.result.setReadOnly(True)
        self.result.setPlaceholderText(tr("result_placeholder"))
        self.result.setMaximumHeight(140)
        column.addWidget(self.result)

        return _SectionCard(tr("handoff_group"), FluentIcon.SEND, holder, self)

    def _export_card(self) -> _SectionCard:
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        combo_row = QHBoxLayout()
        combo_row.setSpacing(8)
        self.subtitle_mode_caption = CaptionLabel(tr("subtitle_mode_combo_label"), holder)
        self.subtitle_mode_caption.setMinimumWidth(96)
        _tone(self.subtitle_mode_caption, "muted")
        combo_row.addWidget(self.subtitle_mode_caption)
        self.subtitle_mode_combo = ComboBox(holder)
        self.subtitle_mode_combo.addItem(tr("subtitle_mode_srt"), userData="srt")
        self.subtitle_mode_combo.addItem(tr("subtitle_mode_none"), userData="none")
        self.subtitle_mode_combo.setToolTip(tr("export_tooltip"))
        self.subtitle_mode_combo.setMinimumWidth(180)
        combo_row.addWidget(self.subtitle_mode_combo, 1)
        combo_row.addStretch(1)
        column.addLayout(combo_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        self.output_dir_edit = LineEdit(holder)
        self.output_dir_edit.setPlaceholderText(tr("output_directory_label"))
        output_row.addWidget(self.output_dir_edit, 1)
        self.browse_button = PushButton(FluentIcon.FOLDER, tr("browse_button"), holder)
        self.browse_button.clicked.connect(self._browse_output_dir)
        output_row.addWidget(self.browse_button)
        column.addLayout(output_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.export_now_button = PrimaryPushButton(FluentIcon.SAVE_COPY,
                                                   tr("export_now_button"), holder)
        self.export_now_button.clicked.connect(self._start_export)
        self.export_now_button.setEnabled(False)
        self.export_now_button.setToolTip(tr("export_tooltip"))
        action_row.addWidget(self.export_now_button)
        self.export_status_label = BodyLabel("", holder)
        self.export_status_label.setWordWrap(True)
        _tone(self.export_status_label, "muted")
        action_row.addWidget(self.export_status_label, 1)
        column.addLayout(action_row)

        return _SectionCard(tr("v08_export_group"), FluentIcon.ZIP_FOLDER, holder, self)

    def _premiere_card(self) -> _SectionCard:
        """The V0.9 interchange writers, on a button.

        A finished MP4 is one file per highlight; a Premiere timeline is the thing an editor
        actually wants -- the cuts land on tracks, in order, pointing at the recorded media.
        Both formats V0.9 produces are offered because which one imports cleanly depends on
        the Premiere build, and this machine has only ever had one of them opened.
        """
        holder = QWidget(self)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        format_row = QHBoxLayout()
        format_row.setSpacing(8)
        self.premiere_format_caption = CaptionLabel(tr("premiere_format_label"), holder)
        self.premiere_format_caption.setMinimumWidth(96)
        _tone(self.premiere_format_caption, "muted")
        format_row.addWidget(self.premiere_format_caption)
        self.premiere_format_combo = ComboBox(holder)
        self.premiere_format_combo.addItem(tr("format_otio"), userData="otio")
        self.premiere_format_combo.addItem(tr("format_fcpxml"), userData="fcpxml")
        self.premiere_format_combo.setMinimumWidth(220)
        format_row.addWidget(self.premiere_format_combo, 1)
        format_row.addStretch(1)
        column.addLayout(format_row)

        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        self.premiere_file_edit = LineEdit(holder)
        self.premiere_file_edit.setPlaceholderText(tr("premiere_output_label"))
        file_row.addWidget(self.premiere_file_edit, 1)
        self.premiere_browse_button = PushButton(FluentIcon.FOLDER_ADD,
                                                 tr("premiere_browse"), holder)
        self.premiere_browse_button.clicked.connect(self._browse_premiere_file)
        file_row.addWidget(self.premiere_browse_button)
        column.addLayout(file_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.premiere_button = PrimaryPushButton(FluentIcon.SEND,
                                                 tr("export_to_premiere_button"), holder)
        self.premiere_button.clicked.connect(self._start_premiere)
        self.premiere_button.setEnabled(False)
        self.premiere_button.setToolTip(tr("premiere_export_tooltip"))
        action_row.addWidget(self.premiere_button)
        self.premiere_status_label = BodyLabel(tr("premiere_status_label"), holder)
        self.premiere_status_label.setWordWrap(True)
        _tone(self.premiere_status_label, "muted")
        action_row.addWidget(self.premiere_status_label, 1)
        column.addLayout(action_row)

        return _SectionCard(tr("premiere_export_group"), FluentIcon.CODE, holder, self)

    # --- Premiere interchange ------------------------------------------------

    def _premiere_kind(self) -> str:
        return str(self.premiere_format_combo.currentData() or "otio")

    def _premiere_target(self) -> Optional[Path]:
        """Where the timeline file goes: the typed path, or a name inside the clip folder."""
        text = self.premiere_file_edit.text().strip()
        if text:
            return Path(text)
        directory = self.output_dir_edit.text().strip()
        if not directory:
            return None
        package = self.session.package
        stem = (package.live_id or "timeline") if package is not None else "timeline"
        return Path(directory) / f"blive-{stem}.{self._premiere_kind()}"

    def _browse_premiere_file(self) -> None:
        kind = self._premiere_kind()
        start = self._premiere_target()
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("export_to_premiere_button"),
            str(start or Path.home()), f"*.{kind}")
        if chosen:
            self.premiere_file_edit.setText(chosen)

    def _start_premiere(self) -> None:
        target = self._premiere_target()
        if target is None:
            self.premiere_status_label.setText(tr("msg_select_output_dir"))
            return
        try:
            job = _PremiereJob(self.session, target, kind=self._premiere_kind())
        except Exception as e:
            self.premiere_status_label.setText(
                tr("msg_premiere_export_failed", kind=self._premiere_kind(), error=e))
            return
        if not self.bridge.start(job):
            self.premiere_status_label.setText(tr("msg_premiere_already_running"))
            return
        self.premiere_button.setEnabled(False)
        self.premiere_status_label.setText(tr("msg_premiere_export_started"))

    def _on_premiere_event(self, event: JobEvent) -> None:
        if event.job != _PremiereJob.name:
            return
        if event.kind == "started":
            self.premiere_status_label.setText(tr("msg_premiere_export_started"))
        elif event.kind == "progress":
            self.premiere_status_label.setText(
                tr("msg_premiere_export_progress", percent=event.progress or 0.0))
        elif event.kind == "finished":
            self.premiere_button.setEnabled(True)
            self.premiere_status_label.setText(
                tr("msg_premiere_export_completed",
                   path=(event.result or {}).get("output_path")))
        elif event.kind in ("failed", "cancelled"):
            self.premiere_button.setEnabled(True)
            self.premiere_status_label.setText(
                tr("msg_premiere_export_failed", kind=self._premiere_kind(),
                   error=event.message or event.kind))

    def _table_headers(self) -> List[str]:
        return [tr("priority_label"), tr("col_review"), tr("start_label"),
                tr("end_label"), tr("duration_label"), tr("interval_label")]

    # --- retranslation -------------------------------------------------------

    def retranslate(self) -> None:
        self.header_title.setText(tr("nav_export"))
        self.header_note.setText(tr("export_header_desc"))
        self.plan_card.set_title(tr("export_plan_group"))
        self.handoff_card.set_title(tr("handoff_group"))
        self.export_card.set_title(tr("v08_export_group"))
        self.premiere_card.set_title(tr("premiere_export_group"))
        self.premiere_format_caption.setText(tr("premiere_format_label"))
        self.premiere_format_combo.setItemText(0, tr("format_otio"))
        self.premiere_format_combo.setItemText(1, tr("format_fcpxml"))
        self.premiere_file_edit.setPlaceholderText(tr("premiere_output_label"))
        self.premiere_browse_button.setText(tr("premiere_browse"))
        self.premiere_button.setText(tr("export_to_premiere_button"))
        self.premiere_button.setToolTip(tr("premiere_export_tooltip"))
        self.handoff_explanation.setText(tr("handoff_explanation"))
        self.apply_button.setText(tr("apply_review_button"))
        self.cut_button.setText(tr("export_clips_button"))
        self.cut_button.setToolTip(tr("cut_button_tooltip"))
        self.refresh_button.setText(tr("reread_review_button"))
        self.subtitle_caption.setText(tr("subtitles_label"))
        self.output_caption.setText(tr("output_label"))
        self.result.setPlaceholderText(tr("result_placeholder"))
        self.subtitle_mode_caption.setText(tr("subtitle_mode_combo_label"))
        self.subtitle_mode_combo.setItemText(0, tr("subtitle_mode_srt"))
        self.subtitle_mode_combo.setItemText(1, tr("subtitle_mode_none"))
        self.subtitle_mode_combo.setToolTip(tr("export_tooltip"))
        self.output_dir_edit.setPlaceholderText(tr("output_directory_label"))
        self.browse_button.setText(tr("browse_button"))
        self.export_now_button.setText(tr("export_now_button"))
        self.export_now_button.setToolTip(tr("export_tooltip"))
        self.table.setHorizontalHeaderLabels(self._table_headers())
        self.refresh()

    # --- state ---------------------------------------------------------------

    def refresh(self) -> None:
        package = self.session.package
        if package is None:
            self.summary.setText(self.session.package_error
                                 or tr("open_project_folder_first"))
            self.table.setRowCount(0)
            self._rows = []
            self.export_now_button.setEnabled(False)
        else:
            self._rows = review_store.effective_windows(package)
            edited = sum(1 for row in self._rows
                         if row["interval_source"] != "machine")
            self.summary.setText(
                tr("candidates_summary", total=len(self._rows), edited=edited))
            self.table.setRowCount(len(self._rows))
            for row, entry in enumerate(self._rows):
                source = entry["interval_source"]
                values = (
                    "-" if entry["priority"] is None else entry["priority"],
                    entry["review_id"],
                    f'{entry["start"]:.3f}',
                    f'{entry["end"]:.3f}',
                    f'{entry["duration"]:.1f}',
                    interval_word(source),
                )
                for column, text in enumerate(values):
                    item = QTableWidgetItem(str(text))
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    if column == 5 and source != "machine":
                        item.setForeground(QBrush(QColor(_state_color("done"))))
                    self.table.setItem(row, column, item)
            self.export_now_button.setEnabled(bool(self._rows))
        self._set_premiere_state()
        self._set_labels()

    def _set_premiere_state(self) -> None:
        """The interchange writers need decided rows; a running job owns the button meanwhile."""
        package = self.session.package
        decided = 0 if package is None else sum(
            1 for item in package.items if item.status in ("selected", "maybe"))
        running = self.bridge.is_running(_PremiereJob.name)
        self.premiere_button.setEnabled(bool(decided) and not running)

    def _set_labels(self) -> None:
        project = self.session.project
        if project is None:
            self.output_label.setText(tr("not_resolved_marker")
                                      + tr("no_project_open_suffix"))
        else:
            self.output_label.setText(tr("clips_would_go_under",
                                         path=project.output_path))
        mode, label, workable, why = self.session.settings.subtitle_mode_state()
        name, reason = _mode_words(mode, label, why)
        if workable:
            self.subtitle_label.setText(tr("subtitle_mode_available", label=name,
                                           why=reason))
        else:
            self.subtitle_label.setText(tr("subtitle_mode_not_available", label=name,
                                           why=reason))
        self.cli_label.setText(
            "" if project is None else CUT_HINT.format(
                live_id=project.live_id or "<live-id>",
                out_dir=project.artifact_root,
                video=project.video or "<source video>"))
        self.cli_label.setCursorPosition(0)

    # --- jobs ----------------------------------------------------------------

    def _apply(self) -> None:
        if self.session.package is None:
            self.result.setPlainText(tr("msg_no_review_package"))
            return
        if not self.bridge.start(ApplyReviewJob(self.session)):
            self.result.appendPlainText(tr("validation_running"))
            return
        self.apply_button.setEnabled(False)
        self.result.appendPlainText(tr("validating_review"))

    def _on_event(self, event: JobEvent) -> None:
        if event.job != "apply-review":
            return
        if event.kind == "finished":
            self.apply_button.setEnabled(True)
            result = event.result or {}
            summary = result.get("summary", {})
            self.result.appendPlainText(
                tr("msg_wrote_reviewed", path=result.get("_reviewed_path")) + "\n"
                + tr("summary_counts", selected=summary.get("selected", 0),
                     human_adjusted=summary.get("human_adjusted_intervals", 0),
                     maybe=summary.get("maybe", 0), rejected=summary.get("rejected", 0),
                     unreviewed=summary.get("unreviewed", 0)))
        elif event.kind in ("failed", "cancelled"):
            self.apply_button.setEnabled(True)
            self.result.appendPlainText(
                tr("apply_review_failed", kind=_kind_word(event.kind),
                   message=event.message))

    def _browse_output_dir(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(self, tr("select_output_dir"))
        if dir_path:
            self.output_dir_edit.setText(dir_path)

    def _start_export(self) -> None:
        if self.session.package is None:
            self.export_status_label.setText(tr("msg_no_review_package"))
            return

        output_text = self.output_dir_edit.text().strip()
        if not output_text:
            self.export_status_label.setText(tr("msg_select_output_dir"))
            return

        output_dir = Path(output_text)
        output_dir.mkdir(parents=True, exist_ok=True)
        subtitle_mode = self.subtitle_mode_combo.currentData() or "srt"

        try:
            job = _ExportClipsJob(self.session, output_dir, subtitle_mode=subtitle_mode)
            if not self.bridge.start(job):
                self.export_status_label.setText(tr("export_already_running"))
                return
            self.export_now_button.setEnabled(False)
            self.export_status_label.setText(tr("export_starting"))
        except Exception as e:
            self.export_status_label.setText(tr("export_failed_start", error=e))

    def _on_export_event(self, event: JobEvent) -> None:
        if event.job != "export-clips":
            return

        if event.kind == "started":
            self.export_status_label.setText(tr("export_starting"))
        elif event.kind == "progress":
            self.export_status_label.setText(
                tr("export_progress", percent=event.progress or 0.0))
        elif event.kind == "finished":
            self.export_now_button.setEnabled(True)
            result = event.result or {}
            completed = result.get("completed_clips", 0)
            total = result.get("total_clips", 0)
            paths = result.get("output_paths", [])
            self.export_status_label.setText(
                tr("export_completed", completed=completed, total=total))
            self.result.appendPlainText(
                tr("export_completed", completed=completed, total=total) + "\n"
                + "\n".join(str(path) for path in paths[:5]))
        elif event.kind in ("failed", "cancelled"):
            self.export_now_button.setEnabled(True)
            error = event.message or tr("value_unknown")
            message = tr("export_failed_or_cancelled", kind=_kind_word(event.kind),
                         error=error)
            self.export_status_label.setText(message)
            self.result.appendPlainText(message)


# --- settings -----------------------------------------------------------------

class SettingsPage(QWidget):
    """Preferences, with every option the engine cannot honour shown as such."""

    settingsSaved = Signal()

    def __init__(self, session: Session, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self._modes = supported_modes()
        self._message_tone = "muted"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(16)

        header, self.header_title, self.header_note = _page_header(
            tr("nav_settings"), tr("settings_header_desc"), self)
        outer.addLayout(header)

        body = QWidget(self)
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(16)
        content.addWidget(self._appearance_card())
        content.addWidget(self._playback_card())
        content.addWidget(self._recording_card())
        content.addWidget(self._media_card())
        content.addWidget(self._asr_card())
        content.addWidget(self._subtitles_card())

        footer = QHBoxLayout()
        footer.setSpacing(12)
        self.save_button = PrimaryPushButton(FluentIcon.SAVE, tr("save_settings_button"),
                                             self)
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        self.message = BodyLabel("", self)
        self.message.setWordWrap(True)
        _tone(self.message, "muted")
        footer.addWidget(self.message, 1)
        content.addLayout(footer)

        self.path_label = CaptionLabel("", self)
        self.path_label.setWordWrap(True)
        _tone(self.path_label, "muted")
        content.addWidget(self.path_label)
        self.version_label = CaptionLabel("", self)
        self.version_label.setWordWrap(True)
        _tone(self.version_label, "muted")
        content.addWidget(self.version_label)
        content.addStretch(1)

        outer.addWidget(_scrollable(body, self), 1)

    # --- sections ------------------------------------------------------------

    def _form(self, holder: QWidget) -> QFormLayout:
        form = QFormLayout(holder)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        return form

    def _caption(self, key: str, holder: QWidget, width: int = 140) -> CaptionLabel:
        caption = CaptionLabel(tr(key), holder)
        caption.setMinimumWidth(width)
        _tone(caption, "muted")
        return caption

    def _appearance_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        self.language_combo = ComboBox(holder)
        self.language_combo.addItem("简体中文", userData="zh_CN")
        self.language_combo.addItem("English", userData="en_US")
        self.language_caption = self._caption("interface_language_label", holder)
        form.addRow(self.language_caption, self.language_combo)

        self.theme_combo = ComboBox(holder)
        for name in ("light", "dark", "auto"):
            self.theme_combo.addItem(tr(f"theme_{name}"), userData=name)
        self.theme_caption = self._caption("theme_label", holder)
        form.addRow(self.theme_caption, self.theme_combo)

        self.internal_stages = CheckBox(tr("show_internal_stages"), holder)
        form.addRow(self.internal_stages)

        self.recent_label = BodyLabel("0", holder)
        self.recent_caption = self._caption("recent_projects_label", holder)
        form.addRow(self.recent_caption, self.recent_label)

        self.appearance_card = _SectionCard(tr("appearance_group"), FluentIcon.CONSTRACT,
                                            holder, self)
        return self.appearance_card

    def _playback_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        self.seek_step = DoubleSpinBox(holder)
        self.seek_step.setRange(0.1, 60.0)
        self.seek_step.setDecimals(2)
        self.seek_step.setSuffix(" s")
        self.nudge_step = DoubleSpinBox(holder)
        self.nudge_step.setRange(0.5, 600.0)
        self.nudge_step.setDecimals(2)
        self.nudge_step.setSuffix(" s")
        self.volume = SpinBox(holder)
        self.volume.setRange(0, 100)
        self.volume.setSuffix(" %")

        self._playback_captions: Dict[str, CaptionLabel] = {}
        for key, widget in (("fine_seek_step", self.seek_step),
                            ("coarse_seek_step", self.nudge_step),
                            ("start_volume", self.volume)):
            caption = self._caption(key, holder)
            self._playback_captions[key] = caption
            form.addRow(caption, widget)

        self.playback_card = _SectionCard(tr("playback_group"), FluentIcon.PLAY,
                                          holder, self)
        return self.playback_card

    def _recording_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        self.segment_choice = ComboBox(holder)
        for preset in PRESETS:
            self.segment_choice.addItem(preset_label(preset), userData=preset.key)
        self.segment_caption = self._caption("segment_preset_label", holder)
        form.addRow(self.segment_caption, self.segment_choice)

        self.recording_note = CaptionLabel(tr("recording_settings_note"), holder)
        self.recording_note.setWordWrap(True)
        _tone(self.recording_note, "muted")
        form.addRow(self.recording_note)

        # The two knobs of live danmaku: whose credential asks Bilibili for a chat token. A
        # cookie is masked because it is a login, and the third-party route is a switch because
        # it is somebody else's service -- see app/api/danmaku_conn_client.py.
        self.danmaku_cookie_caption = self._caption("danmaku_cookie_label", holder)
        self.danmaku_cookie = LineEdit(holder)
        self.danmaku_cookie.setEchoMode(QLineEdit.EchoMode.Password)
        self.danmaku_cookie.setPlaceholderText(tr("danmaku_cookie_placeholder"))
        form.addRow(self.danmaku_cookie_caption, self.danmaku_cookie)

        self.danmaku_worker = CheckBox(tr("danmaku_worker_label"), holder)
        form.addRow(self.danmaku_worker)

        self.danmaku_note = CaptionLabel(tr("danmaku_source_note"), holder)
        self.danmaku_note.setWordWrap(True)
        _tone(self.danmaku_note, "muted")
        form.addRow(self.danmaku_note)

        self.recording_card = _SectionCard(tr("recording_defaults_group"),
                                           FluentIcon.VIDEO, holder, self)
        return self.recording_card

    def _media_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        self.ffmpeg_edit = LineEdit(holder)
        self.ffprobe_edit = LineEdit(holder)
        self._media_captions: Dict[str, CaptionLabel] = {}
        for key, widget in (("ffmpeg_command", self.ffmpeg_edit),
                            ("ffprobe_command", self.ffprobe_edit)):
            caption = self._caption(key, holder)
            self._media_captions[key] = caption
            form.addRow(caption, widget)

        self.media_card = _SectionCard(tr("media_tools_group"),
                                       FluentIcon.DEVELOPER_TOOLS, holder, self)
        return self.media_card

    def _asr_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        # Backend and granularity are what the frozen pipeline actually does, so they are
        # reported, not chosen. The three rows under them are the runtime's own shape: which
        # interpreter holds torch, which folder holds the checkpoint, and which device to ask
        # it for. Empty path fields mean "look beside the app", which is how a shipped build
        # is meant to work with nothing filled in.
        self.asr_backend = BodyLabel("", holder)
        self.asr_granularity = BodyLabel("", holder)

        self.asr_device = ComboBox(holder)
        for name in ("cpu", "cuda"):
            self.asr_device.addItem(tr(f"asr_device_{name}"), userData=name)

        self.asr_runtime_edit = LineEdit(holder)
        self.asr_runtime_edit.setPlaceholderText(tr("asr_runtime_placeholder"))
        self.asr_model_edit = LineEdit(holder)
        self.asr_model_edit.setPlaceholderText(tr("asr_model_placeholder"))

        self._asr_captions: Dict[str, CaptionLabel] = {}
        for key, widget in (("backend_label", self.asr_backend),
                            ("granularity_label", self.asr_granularity),
                            ("device_label", self.asr_device),
                            ("runtime_label", self.asr_runtime_edit),
                            ("model_path_label", self.asr_model_edit)):
            caption = self._caption(key, holder)
            self._asr_captions[key] = caption
            form.addRow(caption, widget)

        self.asr_state = BodyLabel("", holder)
        self.asr_state.setWordWrap(True)
        _tone(self.asr_state, "muted")
        form.addRow(self.asr_state)

        self.asr_note = CaptionLabel(tr("asr_note"), holder)
        self.asr_note.setWordWrap(True)
        _tone(self.asr_note, "muted")
        form.addRow(self.asr_note)

        self.asr_card = _SectionCard(tr("asr_group"), FluentIcon.MICROPHONE, holder, self)
        return self.asr_card

    def _asr_state_text(self) -> Tuple[str, str]:
        """(message, tone) for what the ASR settings resolve to on this machine."""
        settings = self.session.settings
        runtime, runtime_search = resolve_runtime(settings.get("asr", "runtime_path"))
        if runtime is None:
            return (tr("asr_state_no_runtime",
                       paths=", ".join(str(p) for p in runtime_search)), "warn")
        model, model_search = resolve_model(settings.get("asr", "model_path"))
        if model is None:
            return (tr("asr_state_no_model",
                       paths=", ".join(str(p) for p in model_search)), "warn")
        return (tr("asr_state_ready", runtime=runtime, model=model), "ok")

    def _subtitles_card(self) -> _SectionCard:
        holder = QWidget(self)
        form = self._form(holder)

        self.subtitles_enabled = CheckBox(tr("enable_subtitles"), holder)
        form.addRow(self.subtitles_enabled)

        self.subtitle_mode = ComboBox(holder)
        self.subtitle_mode.currentIndexChanged.connect(self._describe_subtitles)
        self.subtitles_enabled.toggled.connect(lambda _: self._describe_subtitles())
        self.subtitle_caption = self._caption("mode_label", holder)
        form.addRow(self.subtitle_caption, self.subtitle_mode)

        self.subtitle_state = BodyLabel("", holder)
        self.subtitle_state.setWordWrap(True)
        _tone(self.subtitle_state, "muted")
        form.addRow(self.subtitle_state)

        self.subtitles_card = _SectionCard(tr("subtitles_group"), FluentIcon.FONT,
                                           holder, self)
        return self.subtitles_card

    # --- retranslation -------------------------------------------------------

    def retranslate(self) -> None:
        self.header_title.setText(tr("nav_settings"))
        self.header_note.setText(tr("settings_header_desc"))
        self.appearance_card.set_title(tr("appearance_group"))
        self.playback_card.set_title(tr("playback_group"))
        self.recording_card.set_title(tr("recording_defaults_group"))
        self.media_card.set_title(tr("media_tools_group"))
        self.asr_card.set_title(tr("asr_group"))
        self.subtitles_card.set_title(tr("subtitles_group"))
        self.save_button.setText(tr("save_settings_button"))
        self.language_caption.setText(tr("interface_language_label"))
        self.theme_caption.setText(tr("theme_label"))
        self.theme_combo.setItemText(0, tr("theme_light"))
        self.theme_combo.setItemText(1, tr("theme_dark"))
        self.theme_combo.setItemText(2, tr("theme_auto"))
        self.internal_stages.setText(tr("show_internal_stages"))
        self.recent_caption.setText(tr("recent_projects_label"))
        for key, caption in self._playback_captions.items():
            caption.setText(tr(key))
        for key, caption in self._media_captions.items():
            caption.setText(tr(key))
        for key, caption in self._asr_captions.items():
            caption.setText(tr(key))
        self.asr_device.setItemText(0, tr("asr_device_cpu"))
        self.asr_device.setItemText(1, tr("asr_device_cuda"))
        self.asr_runtime_edit.setPlaceholderText(tr("asr_runtime_placeholder"))
        self.asr_model_edit.setPlaceholderText(tr("asr_model_placeholder"))
        self.segment_caption.setText(tr("segment_preset_label"))
        for index, preset in enumerate(PRESETS):
            self.segment_choice.setItemText(index, preset_label(preset))
        self.recording_note.setText(tr("recording_settings_note"))
        self.danmaku_cookie_caption.setText(tr("danmaku_cookie_label"))
        self.danmaku_cookie.setPlaceholderText(tr("danmaku_cookie_placeholder"))
        self.danmaku_worker.setText(tr("danmaku_worker_label"))
        self.danmaku_note.setText(tr("danmaku_source_note"))
        self.asr_note.setText(tr("asr_note"))
        state, tone = self._asr_state_text()
        self.asr_state.setText(state)
        _tone(self.asr_state, tone)
        self.subtitles_enabled.setText(tr("enable_subtitles"))
        self.subtitle_caption.setText(tr("mode_label"))
        self.path_label.setText(tr("stored_in_label", path=self.session.gui_settings_file))
        self.version_label.setText(tr("version_footer", version=__version__))
        self._fill_modes(str(self.session.settings.get("subtitles", "mode")))
        self._say(self.message.text(), self._message_tone)

    # --- state ---------------------------------------------------------------

    def refresh(self) -> None:
        settings = self.session.settings

        current_lang = load_language_from_settings(settings)
        index = self.language_combo.findData(current_lang)
        self.language_combo.setCurrentIndex(index if index >= 0 else 0)

        theme = str(settings.get("general", "theme"))
        theme_index = self.theme_combo.findData(theme)
        self.theme_combo.setCurrentIndex(theme_index if theme_index >= 0 else 0)

        self.internal_stages.setChecked(
            bool(settings.get("general", "show_internal_stages")))
        self.recent_label.setText(
            str(len(settings.get("general", "recent_projects") or [])))
        self.seek_step.setValue(float(settings.get("media", "seek_step_seconds")))
        self.nudge_step.setValue(float(settings.get("media", "nudge_step_seconds")))
        self.volume.setValue(int(round(float(settings.get("media", "volume")) * 100)))
        preset_index = self.segment_choice.findData(
            str(settings.get("recording", "segment")))
        self.segment_choice.setCurrentIndex(preset_index if preset_index >= 0 else 0)
        self.ffmpeg_edit.setText(str(settings.get("media", "ffmpeg")))
        self.ffprobe_edit.setText(str(settings.get("media", "ffprobe")))
        self.danmaku_cookie.setText(str(settings.get("recording", "danmaku_cookie") or ""))
        self.danmaku_worker.setChecked(bool(settings.get("recording", "danmaku_worker")))
        self.asr_backend.setText(str(settings.get("asr", "backend")))
        self.asr_granularity.setText(str(settings.get("asr", "granularity")))
        device = str(settings.get("asr", "device") or "cpu")
        device_index = self.asr_device.findData(device)
        self.asr_device.setCurrentIndex(device_index if device_index >= 0 else 0)
        self.asr_runtime_edit.setText(
            str(settings.get("asr", "runtime_path") or ""))
        self.asr_model_edit.setText(str(settings.get("asr", "model_path") or ""))
        state, tone = self._asr_state_text()
        self.asr_state.setText(state)
        _tone(self.asr_state, tone)
        self.subtitles_enabled.setChecked(bool(settings.get("subtitles", "enabled")))
        self._fill_modes(str(settings.get("subtitles", "mode")))
        self.path_label.setText(tr("stored_in_label", path=self.session.gui_settings_file))
        self.version_label.setText(tr("version_footer", version=__version__))

    def _fill_modes(self, selected: str) -> None:
        # Fluent's ComboBox keeps one userData slot per item (the mode key), so the
        # "why" text rides on the combo's own tooltip instead of a per-item role.
        self.subtitle_mode.blockSignals(True)
        self.subtitle_mode.clear()
        current = 0
        for index, (mode, label, workable, why) in enumerate(self._modes):
            name, _reason = _mode_words(mode, label, why)
            suffix = "" if workable else tr("subtitle_mode_unavailable_suffix")
            self.subtitle_mode.addItem(name + suffix, userData=mode)
            if mode == selected:
                current = index
        self.subtitle_mode.setCurrentIndex(current)
        self.subtitle_mode.blockSignals(False)
        self._describe_subtitles()

    def _selected_mode(self) -> Tuple[str, str, bool, str]:
        index = max(0, min(self.subtitle_mode.currentIndex(), len(self._modes) - 1))
        return self._modes[index]

    def _describe_subtitles(self) -> None:
        if not self._modes:
            return
        mode, label, workable, why = self._selected_mode()
        name, reason = _mode_words(mode, label, why)
        self.subtitle_mode.setToolTip(reason)
        if not self.subtitles_enabled.isChecked():
            self.subtitle_state.setText(tr("subtitle_state_off"))
            return
        if workable:
            self.subtitle_state.setText(tr("subtitle_state_on", label=name, why=reason))
        else:
            self.subtitle_state.setText(tr("subtitle_state_not_available", label=name,
                                           why=reason))

    def _save(self) -> None:
        settings = self.session.settings

        lang_code = self.language_combo.currentData() or "zh_CN"
        save_language(settings, lang_code)
        set_language(lang_code)

        mode, label, workable, why = self._selected_mode()
        if self.subtitles_enabled.isChecked() and not workable:
            name, reason = _mode_words(mode, label, why)
            self._say(tr("msg_subtitles_not_available", label=name, why=reason), "error")
            return
        try:
            settings.set("general", "show_internal_stages",
                         self.internal_stages.isChecked())
            settings.set("general", "theme", self.theme_combo.currentData() or "light")
            segment = self.segment_choice.currentData()
            if segment:
                settings.set("recording", "segment", segment)
            settings.set("media", "seek_step_seconds", self.seek_step.value())
            settings.set("media", "nudge_step_seconds", self.nudge_step.value())
            settings.set("media", "volume", self.volume.value() / 100.0)
            settings.set("media", "ffmpeg", self.ffmpeg_edit.text().strip() or "ffmpeg")
            settings.set("media", "ffprobe",
                         self.ffprobe_edit.text().strip() or "ffprobe")
            settings.set("recording", "danmaku_cookie",
                         self.danmaku_cookie.text().strip())
            settings.set("recording", "danmaku_worker", self.danmaku_worker.isChecked())
            settings.set("asr", "device", self.asr_device.currentData() or "cpu")
            settings.set("asr", "runtime_path",
                         self.asr_runtime_edit.text().strip() or None)
            settings.set("asr", "model_path", self.asr_model_edit.text().strip() or None)
            settings.set("subtitles", "enabled", self.subtitles_enabled.isChecked())
            settings.set("subtitles", "mode", mode)
            path = save_settings(settings, self.session.gui_settings_file)
        except (SettingsError, OSError) as e:
            self._say(tr("msg_cannot_save_settings", error=e), "error")
            return
        self._say(tr("msg_saved_to", path=path), "ok")
        state, tone = self._asr_state_text()
        self.asr_state.setText(state)
        _tone(self.asr_state, tone)
        self.settingsSaved.emit()

    def _say(self, text: str, tone_name: str = "muted") -> None:
        self._message_tone = tone_name
        self.message.setText(text)
        _tone(self.message, tone_name)
