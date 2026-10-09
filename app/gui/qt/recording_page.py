"""Recording page: the control surface for a recording and the analysis behind it.

The layering is the one :mod:`app.recording.control` documents::

    this page  ->  RecordController  -->  RecordingJob   ->  RecordingBackend  ->  ffmpeg
                             |
                             +---------  AnalysisQueue  ->  AnalysisJob       ->  run_pipeline

So nothing here builds an FFmpeg command, holds a process, or reads ``recording.json``: the
page asks the controller to start and stop, then renders the :class:`RecordStatus` snapshot
it gets back. **Starting a recording also starts that session's analysis queue** -- the
controller owns that lifecycle, and the page only displays it. The recording and the queue
are two jobs on the application's single
:class:`~app.gui.core.jobs.JobRunner` (the one :class:`~app.gui.qt.jobs_qt.JobBridge` owns),
which is why a stop is requested with ``wait=False`` -- waiting for a recorder to shut down
is the worker thread's job, never the GUI thread's. Stopping the recording does not stop the
queue: it drains the segments that were closed and ends by itself.

What this page deliberately does not do: record more than one room at a time, or show a
wall-clock timer. The elapsed figure is *recorded media time* summed from the segments the
recorder closed, which is the only duration this project has verified; segment boundaries are
not stream offsets, so no clock here pretends otherwise, and a segment still being written
shows no duration at all.

Visually it is a Fluent dashboard: a page header, the session controls as the one place a
command is given (Start primary, Stop tinted as the destructive action), and three read-only
cards -- recording, analysis, danmaku -- whose every value comes from the controller's
snapshot. The surface scrolls, so the cards keep their spacing on a 1366x768 screen instead
of being squeezed flat.

Below the session controls sits the other way a session enters this application: **an
externally obtained replay**. Same layering, different owner --
:class:`~app.recording.import_session.ReplayImporter` posts the archive walk and the analysis
queue the walk hands off to, and this page only reads :meth:`~…ImportStatus`. A person names
the wall-clock second the replay's first frame happened; the importer never guesses it, which
is why the alignment row is a text field rather than a default.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    IconWidget,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SmoothScrollArea,
    StrongBodyLabel,
    SubtitleLabel,
    isDarkTheme,
    qconfig,
    setCustomStyleSheet,
)

from ...clips.extract import ffprobe_duration
from ..core.settings import media_command
from ...i18n import tr
from ...recording.backends import FFmpegRecordingBackend
from ...recording.bilibili import BilibiliStreamResolver
from ...recording.control import (QUEUE_LIVE_STATES, RecordControlError, RecordController,
                                  RecordStatus)
from ...recording.import_session import (ImportStatus, ReplayImportError, ReplayImporter,
                                         parse_alignment)
from ...recording.presets import PRESETS
from ..core.jobs import JobEvent
from ..core.project import RECORDINGS_DIRNAME
from ..core.session import Session
from .jobs_qt import JobBridge
from .pages import preset_label
from .player import clock

#: Folder under the project the pipeline writes its artifacts to -- its ``--out-dir``.
ARTIFACTS_DIRNAME = "data"

#: The controller's states mapped onto the words the mock asked for: what is happening,
#: not the internal enum name.
_STATE_KEYS: Dict[str, str] = {
    "idle": "state_idle",
    "recording": "state_recording",
    "stopping": "state_stopping",
    "stopped": "state_stopped",
    "failed": "state_failed",
}

#: The import states, phrased as what the machine is doing for the person: fetching an
#: archive, analyzing what it wrote, then nothing left to run.
_IMPORT_STATE_KEYS: Dict[str, str] = {
    "idle": "import_state_idle",
    "importing": "import_state_importing",
    "analyzing": "import_state_analyzing",
    "ready": "import_state_ready",
    "failed": "import_state_failed",
    "cancelled": "import_state_cancelled",
}

#: The analysis queue's own states. ``idle`` here is the queue sitting still, which is not
#: the same sentence as the recorder being off -- that is why it has its own key.
_QUEUE_STATE_KEYS: Dict[str, str] = {
    "idle": "queue_state_idle",
    "watching": "state_watching",
    "working": "state_working",
    "drained": "state_drained",
    "stopped": "state_stopped",
    "failed": "state_failed",
}

#: Per-segment analysis states, phrased for a person deciding what to do next.
_QUEUE_COUNT_KEYS: Dict[str, str] = {
    "unanalyzed": "queue_pending",
    "analyzing": "queue_analyzing",
    "analyzed": "queue_analyzed",
    "failed": "queue_failed",
}

#: The frozen backend vocabulary the snapshot can carry. These maps are the page's display
#: words for it -- the strings themselves stay the data currency, so the manifest, the
#: queue's own state file and the JSON schema are untouched.
_SESSION_STATE_KEYS: Dict[str, str] = {
    "recording": "session_state_recording",
    "stopped": "session_state_stopped",
    "failed": "session_state_failed",
}

_ALIGNMENT_KEYS: Dict[str, str] = {
    "unverified": "alignment_unverified",
    "estimated": "alignment_estimated",
}

_COLLECTOR_STATE_KEYS: Dict[str, str] = {
    "idle": "collector_state_idle",
    "starting": "collector_state_starting",
    "collecting": "collector_state_collecting",
    "degraded": "collector_state_degraded",
    "finished": "collector_state_finished",
    "unavailable": "collector_state_unavailable",
    "cancelled": "collector_state_cancelled",
    "failed": "collector_state_failed",
}

_SEGMENT_STATUS_KEYS: Dict[str, str] = {
    "recording": "segment_status_recording",
    "complete": "segment_status_complete",
    "incomplete": "segment_status_incomplete",
    "missing": "segment_status_missing",
}

_ANALYSIS_STATUS_KEYS: Dict[str, str] = {
    "unanalyzed": "segment_analysis_unanalyzed",
    "analyzing": "segment_analysis_analyzing",
    "analyzed": "segment_analysis_analyzed",
    "failed": "segment_analysis_failed",
}

#: The recorder's own stop sentences. The frozen job layer writes them in English into the
#: manifest; the page a person reads is here, so the exact sentences are matched and
#: re-worded. Anything else -- a resolver refusal, an exception -- passes through as it came.
_STOP_MESSAGE_KEYS: Dict[str, str] = {
    "stopped by the user": "recorder_stop_user",
    "the recorder finished": "recorder_stop_finished",
    "asking the recorder to stop": "recorder_stop_asking",
    "the recorder is still shutting down": "recorder_stop_waiting",
}
_RECORDED_RE = re.compile(r"^recorded (\S+) s$")

#: The runtime limit behind the one-minute test mode. Never a segment preset: the user's
#: segment length is a setting this page does not touch. It is stored as the *data* of the
#: segment combo's extra entry -- a number, where every real preset carries a string key --
#: so the page tells "a segment length" and "a runtime limit" apart by type alone.
TEST_DURATION_SECONDS = 60.0


def _word(value: Optional[str], keys: Dict[str, str]) -> str:
    """The display word for one frozen backend value; an unknown value shows as it came."""
    text = str(value or "")
    key = keys.get(text)
    if key is not None:
        return tr(key)
    return text or tr("value_unknown")


def _message_text(message: str) -> str:
    """Re-word one of the recorder's own stop sentences, or hand it back unchanged."""
    key = _STOP_MESSAGE_KEYS.get(message)
    if key is not None:
        return tr(key)
    recorded = _RECORDED_RE.match(message)
    if recorded is not None:
        return tr("recorder_stop_recorded", seconds=recorded.group(1))
    return message


def _status_color(error: bool = False) -> str:
    """The semantic status tone, kept readable in both themes.

    The tests in ``test_gui_recording`` pin the light-theme values (``#666``/``#c33``); the
    dark variants are the same signal at a legible contrast. Fluent's own labels take their
    colour from the theme, but a state that means "broken" has to read as one in either.
    """
    if error:
        return "#ff99a4" if isDarkTheme() else "#c33"
    return "#b3b3b3" if isDarkTheme() else "#666"


def recordings_root(session: Session) -> Path:
    """Where session folders are created -- the setting, else inside the project."""
    configured = session.settings.get("recording", "root")
    if configured:
        return Path(str(configured))
    base = Path(session.project.root) if session.project is not None else Path.cwd()
    return base / RECORDINGS_DIRNAME


def analysis_root(session: Session) -> Path:
    """Where the pipeline writes: the project's artifact root, else ``./data``."""
    if session.project is not None:
        return Path(session.project.artifact_root)
    return Path.cwd() / ARTIFACTS_DIRNAME


def build_controller(session: Session, bridge: JobBridge) -> RecordController:
    """The real controller: verified resolver, FFmpeg backend, shared runner.

    The segment length comes from settings as a preset key, and
    :meth:`RecordController.start` turns it into seconds -- GUI wording never reaches
    FFmpeg directly (see :mod:`app.recording.presets`). Giving it ``analysis_root`` is what
    makes a recording analyze its own segments: the controller then starts an
    :class:`~app.recording.queue.AnalysisQueue` for every session folder it creates.

    V0.5: collect this session's live danmaku while it records, so M2 has evidence about a
    live that is still happening. The collector runs on the same shared runner as the recorder
    and the queue; nothing here blocks anything else.
    """
    settings = session.settings
    api = settings.api_settings()
    return RecordController(
        BilibiliStreamResolver(api),
        FFmpegRecordingBackend(media_command(settings, "ffmpeg")),
        recordings_root=recordings_root(session),
        runner=bridge.runner,
        segment=str(settings.get("recording", "segment")),
        analysis_root=analysis_root(session),
        collect_danmaku=True,
        danmaku_settings=api,
    )


def build_importer(session: Session, bridge: JobBridge) -> ReplayImporter:
    """The real importer: the project's roots, the window's shared runner, the archive API.

    It is a sibling of :func:`build_controller` rather than a helper inside it, because the two
    own different jobs on purpose -- a recording writes media as it goes and collects live
    danmaku, an import is handed its media and reads an archive. What they share is the rest of
    the application: both end with a session folder whose segments an
    :class:`~app.recording.queue.AnalysisQueue` drains into ``data/``.

    ``settings`` is the API settings object, so a real import asks the danmakus archive through
    the same URL/timeout/retries the rest of the app uses; ``probe`` is the configured ffprobe,
    because an import refuses to build a timeline out of a length nobody measured.
    """
    settings = session.settings
    api = settings.api_settings()
    return ReplayImporter(
        recordings_root=recordings_root(session),
        analysis_root=analysis_root(session),
        runner=bridge.runner,
        settings=api,
        probe=lambda video: ffprobe_duration(
            video, ffprobe=media_command(settings, "ffprobe")),
    )


class RecordingPage(QWidget):
    """Start, stop and read one background recording, or import a replay in its place."""
    #: A session's own work is finished: the recorder stopped and its analysis queue drained.
    #: Carries the session folder as text, because a signal slot may run in another page.
    sessionReady = Signal(str)

    #: The dashboard column every card shares, so the three cards line up.
    _CAPTION_COLUMN = 118

    def __init__(self, session: Session, bridge: JobBridge, *,
                 controller: Optional[RecordController] = None,
                 importer: Optional[ReplayImporter] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session = session
        self.bridge = bridge
        #: Injectable so the page can be tested without a live room or FFmpeg.
        self.controller = (controller if controller is not None
                           else build_controller(session, bridge))
        #: Likewise for the replay import: a test hands in an importer over a scripted
        #: archive client, so no GUI test opens a socket.
        self.importer = (importer if importer is not None
                         else build_importer(session, bridge))
        self._job_name = ""
        #: The queue the controller started for this session, so its events count too.
        self._queue_job_name = ""
        #: The session this page has already announced as finished, so the hand-off to review
        #: happens once rather than on every poll tick.
        self._handed_off = ""
        #: Kept so a theme switch can repaint the status tones without re-reading disk.
        self._last_status: Optional[RecordStatus] = None
        #: The runtime limit of the run on screen, or None for a normal one. Cleared when the
        #: run ends, so the mode row only names a test while the test is actually happening.
        self._test_seconds: Optional[float] = None
        #: The last real preset under the segment combo, kept so picking the test entry can
        #: never erase the segment length the user actually chose.
        self._last_preset_key = ""
        #: The colour the stop button already carries, so a re-render with the same state does
        #: not rebuild its stylesheet.
        self._stop_tint = ""
        #: The replay files chosen for the next import, in play order. The page holds paths,
        #: never copies: an import references a person's own media where it lies.
        self.import_videos: List[Path] = []
        #: The last import snapshot drawn, so a language or theme switch can re-word it without
        #: asking the importer again, and a repaint can tell whether anything actually moved.
        self._last_import_status: Optional[ImportStatus] = None
        self._import_signature: Tuple[Any, ...] = ()
        #: The imported folder this page has already handed to review, once per import.
        self._import_announced = ""
        #: (widget, key, "text" | "tooltip" | "placeholder") for language switches.
        self._relabel: List[Tuple[Any, str, str]] = []

        # One scroll surface keeps the dashboard's spacing intact on a short screen.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll = SmoothScrollArea(self)
        self.scroll.setWidgetResizable(True)
        outer.addWidget(self.scroll)

        content = QWidget(self.scroll)
        self.scroll.setWidget(content)
        # Has to come after setWidget: the transparency is applied to the inner widget.
        self.scroll.enableTransparentBackground()
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(16)

        root.addLayout(self._header(content))
        root.addWidget(self._session_card(content))
        root.addLayout(self._dashboard_row(content))
        root.addWidget(self._import_card(content))
        root.addStretch(1)

        self.start_button.clicked.connect(self.start_recording)
        self.stop_button.clicked.connect(self.stop_recording)
        self.import_files_button.clicked.connect(self.choose_import_files)
        self.import_start_button.clicked.connect(self.start_import)
        self.import_cancel_button.clicked.connect(self.cancel_import)
        bridge.eventReceived.connect(self._on_event)
        qconfig.themeChanged.connect(self._on_theme_changed)

        #: The recorder reports on its own cadence; this only catches up with the
        #: manifest between events so the segment counter does not look frozen.
        self.poll = QTimer(self)
        self.poll.setInterval(2000)
        self.poll.timeout.connect(self.refresh)

        #: An import's archive walk is HTTP, so its pages arrive between events; this keeps
        #: its own row honest without borrowing the recorder's poll condition.
        self.import_poll = QTimer(self)
        self.import_poll.setInterval(2000)
        self.import_poll.timeout.connect(self.refresh_import)

        self.refresh()
        self.refresh_import()

    # --- language ------------------------------------------------------------

    def _bind(self, widget: Any, key: str, kind: str = "text") -> Any:
        """Register a static text so :meth:`retranslate` can re-word it."""
        self._relabel.append((widget, key, kind))
        return widget

    def retranslate(self) -> None:
        """Re-word every static label, then re-render the controller's snapshot."""
        for widget, key, kind in self._relabel:
            text = tr(key)
            if kind == "tooltip":
                widget.setToolTip(text)
            elif kind == "placeholder":
                widget.setPlaceholderText(text)
            else:
                widget.setText(text)
        for index, preset in enumerate(PRESETS):
            self.segment_choice.setItemText(index, preset_label(preset))
        self.segment_choice.setItemText(len(PRESETS), tr("test_mode_option_one_minute"))
        self.refresh()
        self.refresh_import()

    # --- construction --------------------------------------------------------

    def _header(self, parent: QWidget) -> QVBoxLayout:
        header = QVBoxLayout()
        header.setSpacing(4)
        header.addWidget(self._bind(SubtitleLabel(tr("nav_recording"), parent),
                                    "nav_recording"))
        description = BodyLabel(tr("recording_header_desc"), parent)
        description.setWordWrap(True)
        self._bind(description, "recording_header_desc")
        header.addWidget(description)
        return header

    def _card_title(self, parent: QWidget, icon: FluentIcon, key: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        badge = IconWidget(icon, parent)
        badge.setFixedSize(20, 20)
        row.addWidget(badge)
        row.addWidget(self._bind(StrongBodyLabel(tr(key), parent), key))
        row.addStretch(1)
        return row

    def _field_caption(self, key: str, parent: QWidget) -> CaptionLabel:
        label = CaptionLabel(tr(key), parent)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return self._bind(label, key)

    def _metric_row(self, grid: QGridLayout, row: int, key: str,
                    value: QWidget) -> None:
        label = CaptionLabel(tr(key))
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        grid.addWidget(self._bind(label, key), row, 0)
        grid.addWidget(value, row, 1)

    @classmethod
    def _metric_grid(cls) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(0, cls._CAPTION_COLUMN)
        return grid

    def _session_card(self, parent: QWidget) -> CardWidget:
        card = CardWidget(parent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(self._card_title(card, FluentIcon.VIDEO, "session_group"))

        grid = self._metric_grid()

        self.room_edit = LineEdit(card)
        self.room_edit.setPlaceholderText(tr("room_id_label"))
        self._bind(self.room_edit, "room_id_label", "placeholder")
        self.room_edit.setClearButtonEnabled(True)
        self.room_edit.setMinimumWidth(260)

        self.segment_choice = ComboBox(card)
        for preset in PRESETS:
            # Fluent's addItem takes (text, icon, userData): the preset key is data, not an icon.
            self.segment_choice.addItem(preset_label(preset), userData=preset.key)
        # The one-minute test is not a segment length: it is a runtime limit on the next
        # start, so it lives here annotated, and the number under it -- where every preset
        # carries a string key -- is what a start reads. Picking it leaves the preset the
        # user chose underneath untouched; that preset is still what the recorder receives.
        self.segment_choice.addItem(tr("test_mode_option_one_minute"),
                                    userData=TEST_DURATION_SECONDS)
        self.segment_choice.setMinimumWidth(180)
        self.segment_choice.currentIndexChanged.connect(self._remember_segment_choice)
        self._select_default_segment()

        self.start_button = PrimaryPushButton(FluentIcon.PLAY_SOLID,
                                              tr("start_recording_button"), card)
        self._bind(self.start_button, "start_recording_button")
        self.stop_button = PushButton(FluentIcon.CANCEL,
                                      tr("stop_recording_button"), card)
        self._bind(self.stop_button, "stop_recording_button")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)

        segment_row = QHBoxLayout()
        segment_row.addWidget(self.segment_choice)
        segment_row.addStretch(1)

        grid.addWidget(self._field_caption("room_id_label", card), 0, 0)
        grid.addWidget(self.room_edit, 0, 1)
        grid.addWidget(self._field_caption("segment_label", card), 1, 0)
        grid.addLayout(segment_row, 1, 1)
        grid.addLayout(buttons, 2, 1)
        layout.addLayout(grid)

        self.message_label = BodyLabel("", card)
        self.message_label.setWordWrap(True)
        self._say("")

        self.folder_label = CaptionLabel("", card)
        self.folder_label.setWordWrap(True)
        layout.addWidget(self.message_label)
        layout.addWidget(self.folder_label)
        return card

    def _dashboard_row(self, parent: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self._recording_card(parent), 1)
        row.addWidget(self._analysis_card(parent), 1)
        row.addWidget(self._danmaku_card(parent), 1)
        return row

    def _recording_card(self, parent: QWidget) -> CardWidget:
        card = CardWidget(parent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(self._card_title(card, FluentIcon.STOP_WATCH, "status_group"))

        self.state_label = StrongBodyLabel(tr("state_idle"), card)
        #: Names the run actually on screen -- "1-minute test mode" only while a test is
        #: running, "Normal" otherwise. It never shows the mode of a finished run as if the
        #: next start had been chosen for you.
        self.mode_label = BodyLabel(tr("test_mode_normal"), card)
        self.segment_label = BodyLabel(tr("no_segment_yet"), card)
        self.segment_label.setWordWrap(True)
        self.recorded_label = BodyLabel(
            tr("recorded_media_format", clock=clock(0.0), seconds=0), card)
        self.recorded_label.setWordWrap(True)
        self.session_id_label = BodyLabel("--", card)
        self.alignment_label = BodyLabel(tr("value_unknown"), card)
        self.elapsed_label = BodyLabel(tr("no_run_yet"), card)

        grid = self._metric_grid()
        self._metric_row(grid, 0, "recording_status_label", self.state_label)
        self._metric_row(grid, 1, "test_mode_label", self.mode_label)
        self._metric_row(grid, 2, "current_segment_label", self.segment_label)
        self._metric_row(grid, 3, "recorded_label", self.recorded_label)
        self._metric_row(grid, 4, "session_id_label", self.session_id_label)
        self._metric_row(grid, 5, "alignment_label", self.alignment_label)
        self._metric_row(grid, 6, "elapsed_label", self.elapsed_label)
        layout.addLayout(grid)
        layout.addStretch(1)
        return card

    def _analysis_card(self, parent: QWidget) -> CardWidget:
        card = CardWidget(parent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(self._card_title(card, FluentIcon.DEVELOPER_TOOLS,
                                          "analysis_status_label"))

        self.analysis_label = BodyLabel(tr("queue_state_idle"), card)
        self.analysis_label.setWordWrap(True)
        self.queue_label = BodyLabel(tr("nothing_recorded_yet"), card)
        self.queue_label.setWordWrap(True)
        self.latest_label = BodyLabel("--", card)

        grid = self._metric_grid()
        self._metric_row(grid, 0, "analysis_status_label", self.analysis_label)
        self._metric_row(grid, 1, "queue_label", self.queue_label)
        self._metric_row(grid, 2, "latest_segment_label", self.latest_label)
        layout.addLayout(grid)
        layout.addStretch(1)
        return card

    def _danmaku_card(self, parent: QWidget) -> CardWidget:
        card = CardWidget(parent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(self._card_title(card, FluentIcon.CHAT, "danmaku_group"))

        self.danmaku_state_label = BodyLabel(tr("queue_state_idle"), card)
        self.danmaku_records_label = BodyLabel("0", card)
        self.danmaku_unmapped_label = BodyLabel("0", card)
        self.danmaku_sliced_label = BodyLabel(tr("value_none"), card)

        grid = self._metric_grid()
        self._metric_row(grid, 0, "collector_label", self.danmaku_state_label)
        self._metric_row(grid, 1, "records_label", self.danmaku_records_label)
        self._metric_row(grid, 2, "unmapped_label", self.danmaku_unmapped_label)
        self._metric_row(grid, 3, "sliced_label", self.danmaku_sliced_label)
        layout.addLayout(grid)

        self.danmaku_error_label = BodyLabel("", card)
        self.danmaku_error_label.setWordWrap(True)
        self.danmaku_error_label.setStyleSheet(f"color: {_status_color(True)};")
        self.danmaku_error_label.hide()
        layout.addWidget(self.danmaku_error_label)
        layout.addStretch(1)
        return card

    def _import_card(self, parent: QWidget) -> CardWidget:
        """The two facts an import needs, asked for in the words a person owns.

        A live id and the wall-clock second the replay's first frame happened. Nothing here is
        a default: an invented alignment would place every archived danmaku minutes away from
        the moment it was sent, and the whole point of importing is that the review table can
        be trusted. Frame OCR could in principle read a broadcast clock out of the video, but
        this application ships no OCR dependency, so the time is typed -- and the note says so
        rather than letting the field look optional.
        """
        card = CardWidget(parent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(self._card_title(card, FluentIcon.SYNC, "import_group"))

        description = BodyLabel(tr("import_header_desc"), card)
        description.setWordWrap(True)
        self._bind(description, "import_header_desc")
        layout.addWidget(description)

        grid = self._metric_grid()

        self.import_live_edit = LineEdit(card)
        self.import_live_edit.setClearButtonEnabled(True)
        self.import_live_edit.setMinimumWidth(260)
        self._bind(self.import_live_edit, "import_live_placeholder", "placeholder")

        self.import_room_edit = LineEdit(card)
        self.import_room_edit.setClearButtonEnabled(True)
        self.import_room_edit.setMinimumWidth(260)
        self._bind(self.import_room_edit, "import_room_placeholder", "placeholder")

        self.import_files_button = PushButton(FluentIcon.FOLDER,
                                              tr("import_choose_files_button"), card)
        self._bind(self.import_files_button, "import_choose_files_button")
        self.import_files_label = CaptionLabel(tr("import_no_files_selected"), card)
        self.import_files_label.setWordWrap(True)
        files = QVBoxLayout()
        files.setSpacing(4)
        # The button keeps its own width: a grid cell would otherwise stretch it across the
        # whole column, which reads like a bar rather than an action.
        pick = QHBoxLayout()
        pick.setSpacing(8)
        pick.addWidget(self.import_files_button)
        pick.addStretch(1)
        files.addLayout(pick)
        files.addWidget(self.import_files_label)

        self.import_align_edit = LineEdit(card)
        self.import_align_edit.setClearButtonEnabled(True)
        self.import_align_edit.setMinimumWidth(260)
        self._bind(self.import_align_edit, "import_align_placeholder", "placeholder")
        #: Says out loud that this build has no frame OCR, so the field reads as a required
        #: fact rather than an optional one the person can leave alone.
        self.import_note_label = BodyLabel(tr("import_align_note"), card)
        self.import_note_label.setWordWrap(True)
        self._bind(self.import_note_label, "import_align_note")
        align = QVBoxLayout()
        align.setSpacing(4)
        align.addWidget(self.import_align_edit)
        align.addWidget(self.import_note_label)

        self.import_start_button = PrimaryPushButton(FluentIcon.DOWNLOAD,
                                                     tr("import_start_button"), card)
        self._bind(self.import_start_button, "import_start_button")
        self.import_cancel_button = PushButton(FluentIcon.CANCEL,
                                               tr("import_cancel_button"), card)
        self._bind(self.import_cancel_button, "import_cancel_button")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.import_start_button)
        buttons.addWidget(self.import_cancel_button)
        buttons.addStretch(1)

        grid.addWidget(self._field_caption("import_live_label", card), 0, 0)
        grid.addWidget(self.import_live_edit, 0, 1)
        grid.addWidget(self._field_caption("import_room_label", card), 1, 0)
        grid.addWidget(self.import_room_edit, 1, 1)
        grid.addWidget(self._field_caption("import_files_label", card), 2, 0)
        grid.addLayout(files, 2, 1)
        grid.addWidget(self._field_caption("import_align_label", card), 3, 0)
        grid.addLayout(align, 3, 1)
        grid.addLayout(buttons, 4, 1)
        layout.addLayout(grid)

        self.import_state_label = StrongBodyLabel(tr("import_state_idle"), card)
        self.import_detail_label = BodyLabel("", card)
        self.import_detail_label.setWordWrap(True)
        self.import_folder_label = CaptionLabel("", card)
        self.import_folder_label.setWordWrap(True)
        layout.addWidget(self.import_state_label)
        layout.addWidget(self.import_detail_label)
        layout.addWidget(self.import_folder_label)
        return card

    # --- commands ------------------------------------------------------------

    def selected_segment(self) -> str:
        """The preset key the recorder gets; the controller turns it into seconds.

        While the test entry is on top this is the preset the user chose underneath it: a
        runtime limit is never a segment length, and arming a test does not rewrite the
        choice the next normal start will use.
        """
        if self._selected_limit() is not None:
            return self._last_preset_key
        return str(self.segment_choice.currentData())

    def selected_test_seconds(self) -> Optional[float]:
        """The runtime limit the next start should carry, or None for a normal recording."""
        return self._selected_limit()

    def _selected_limit(self) -> Optional[float]:
        """The runtime limit under the combo's current entry, or None when it is a preset."""
        data = self.segment_choice.currentData()
        if isinstance(data, (int, float)):
            return float(data)
        return None

    def start_recording(self) -> Optional[RecordStatus]:
        """Ask the controller to start. Returns the snapshot, or None with a message shown."""
        room_id = self.room_edit.text().strip()
        if not room_id:
            self._say(tr("msg_enter_room_id"), error=True)
            return None
        if self.controller.status().active:
            self._say(tr("msg_already_recording"), error=True)
            return None
        limit = self.selected_test_seconds()
        try:
            status = self.controller.start(room_id, segment=self.selected_segment(),
                                           test_duration_seconds=limit)
        except RecordControlError as e:
            self._say(str(e), error=True)
            return None
        self._test_seconds = limit
        self.render(status)
        return status

    def stop_recording(self) -> Optional[RecordStatus]:
        """Ask the running recorder to stop without blocking this thread."""
        try:
            status = self.controller.stop(wait=False)
        except RecordControlError as e:
            self._say(str(e), error=True)
            return None
        self.render(status)
        return status

    def choose_import_files(self) -> List[Path]:
        """Pick the replay files an import should reference, in the order they play."""
        chosen, _selected = QFileDialog.getOpenFileNames(
            self, tr("import_choose_files_title"), "", tr("import_media_filter"))
        if not chosen:
            return self.import_videos
        self.import_videos = [Path(path) for path in chosen]
        self.import_files_label.setText(self._files_text())
        return self.import_videos

    def _files_text(self) -> str:
        """How many files were chosen, naming the first few so a wrong pick is visible."""
        names = [video.name for video in self.import_videos]
        if not names:
            return tr("import_no_files_selected")
        shown = ", ".join(names[:3])
        if len(names) > 3:
            shown = f'{shown} (+{len(names) - 3})'
        return tr("import_files_selected_format", count=len(names), names=shown)

    def start_import(self) -> Optional[ImportStatus]:
        """Post the archive walk. The three facts come from the fields; nothing is guessed."""
        live_id = self.import_live_edit.text().strip()
        if not live_id:
            self._say_import(tr("msg_import_need_live_id"), error=True)
            return None
        if not self.import_videos:
            self._say_import(tr("msg_import_need_files"), error=True)
            return None
        try:
            aligned_at = parse_alignment(self.import_align_edit.text().strip())
        except ReplayImportError:
            self._say_import(tr("msg_import_need_alignment"), error=True)
            return None
        try:
            status = self.importer.start(videos=self.import_videos, live_id=live_id,
                                         room_id=self.import_room_edit.text().strip(),
                                         aligned_at=aligned_at)
        except ReplayImportError as e:
            # The importer's refusals are its own sentences about the folder and the running
            # walk, which is the fact a person needs in order to fix them.
            self._say_import(str(e), error=True)
            return None
        self._import_announced = ""
        self.render_import(status)
        return status

    def cancel_import(self) -> Optional[ImportStatus]:
        """Ask the running import to end; the walk finishes the page it is on first."""
        status = self.importer.cancel()
        self.render_import(status)
        return status

    # --- rendering -----------------------------------------------------------

    def refresh(self) -> None:
        """Re-read the controller's snapshot. Whatever is on screen came from disk."""
        self.render(self.controller.status())

    def render(self, status: RecordStatus) -> None:
        self._last_status = status
        self._job_name = status.job_name or self._job_name
        self._queue_job_name = status.queue_job_name or self._queue_job_name
        active = status.active
        if not active:
            # The test limit belongs to one run: the moment the run has ended, the row goes
            # back to naming the normal mode the next start would use.
            self._test_seconds = None
        self.start_button.setEnabled(not active)
        self.stop_button.setEnabled(active)
        self._tint_stop_button()
        self.room_edit.setEnabled(not active)
        self.segment_choice.setEnabled(not active)

        self.state_label.setText(self._recording_text(status))
        self.state_label.setStyleSheet(
            f"color: {_status_color(status.state == 'failed')};")
        self.mode_label.setText(tr("test_mode_one_minute")
                                if self._test_seconds is not None
                                else tr("test_mode_normal"))
        self.segment_label.setText(self._segment_text(status))
        self.recorded_label.setText(
            tr("recorded_media_format", clock=clock(status.recorded_seconds),
               seconds=status.recorded_seconds))
        self.analysis_label.setText(self._analysis_text(status))
        self.analysis_label.setStyleSheet(
            f"color: {_status_color(status.queue_state == 'failed')};")
        self.queue_label.setText(self._queue_text(status))
        self.latest_label.setText(self._latest_text(status))
        note = status.error or status.queue_error or status.message
        self._say(_message_text(note) if note else self._idle_note(status),
                  error=bool(status.error or status.queue_error))
        where = (status.folder or self.controller.recordings_root
                 or recordings_root(self.session))
        self.folder_label.setText(tr("msg_recording_sessions_in", path=where))

        self.session_id_label.setText(status.session_id or "--")
        self.alignment_label.setText(_word(status.alignment_status, _ALIGNMENT_KEYS))
        elapsed = status.elapsed_session_seconds
        self.elapsed_label.setText(
            tr("elapsed_format", seconds=elapsed) if elapsed is not None
            else tr("no_run_yet"))

        self.danmaku_state_label.setText(_word(status.danmaku_state,
                                               _COLLECTOR_STATE_KEYS))
        self.danmaku_records_label.setText(str(status.danmaku_records or 0))
        self.danmaku_unmapped_label.setText(str(status.danmaku_unmapped or 0))
        sliced = status.danmaku_sliced or []
        self.danmaku_sliced_label.setText(
            ", ".join(str(i) for i in sliced) if sliced else tr("value_none"))
        error = status.danmaku_error
        self.danmaku_error_label.setText(error or "")
        self.danmaku_error_label.setStyleSheet(f"color: {_status_color(True)};")
        self.danmaku_error_label.setVisible(bool(error))

        if active or self._work_remains(status):
            if not self.poll.isActive():
                self.poll.start()
        else:
            self.poll.stop()
        self._announce_handoff(status, active)

    def _announce_handoff(self, status: RecordStatus, active: bool) -> None:
        """Say once, to whoever will listen, that a session's own work is finished.

        "Finished" means the recorder stopped *and* the analysis queue has no work left, so
        this arrives after the last segment is analyzed rather than the instant Stop is pressed.
        Edge-triggered on purpose: the poll that keeps this page honest runs every couple of
        seconds, and a hand-off that fired from each one would rebuild the same table while the
        person was still reading it.
        """
        folder = status.folder
        if folder is None or active or self._work_remains(status):
            return
        if str(folder) == self._handed_off:
            return
        self._handed_off = str(folder)
        self.sessionReady.emit(str(folder))

    def _tint_stop_button(self) -> None:
        """Stop is the destructive action: red while armed, plain while it cannot act.

        The tint goes through :func:`setCustomStyleSheet`, which appends a rule to the sheet
        Fluent composed for the widget. A bare ``setStyleSheet`` replaces that whole sheet and
        with it the ``PushButton[hasIcon=true]`` left padding that keeps the CANCEL icon clear
        of the label -- the icon/text overlap this used to cause.
        """
        wanted = _status_color(True) if self.stop_button.isEnabled() else ""
        if wanted == self._stop_tint:
            return
        self._stop_tint = wanted
        rule = f"PushButton {{ color: {wanted}; }}" if wanted else ""
        setCustomStyleSheet(self.stop_button, rule, rule)

    def _recording_text(self, status: RecordStatus) -> str:
        """``recording`` before the recorder has written anything is really ``starting``.

        The controller reports ``recording`` as soon as the job is posted; the manifest only
        appears once the resolver answered and FFmpeg opened the first segment. Showing
        "recording" across that gap would claim a file exists when none does.
        """
        if status.state == "recording" and status.manifest is None:
            return tr("state_starting")
        return tr(_STATE_KEYS.get(status.state, status.state))

    def _work_remains(self, status: RecordStatus) -> bool:
        """True while anything on screen can still change on its own.

        Two writers move these rows: the recorder and the analysis queue. Both outlive the
        last event this page is told about, so the poll has to keep running after the
        recording stops -- otherwise the queue summary freezes mid-drain (seen against a real
        live stream on 2026-10-04: the screen said "2 pending" after the manifest said 0) and
        the queue's own ending would never be shown.
        """
        if status.queue_state in QUEUE_LIVE_STATES:
            return True
        counts = status.analysis_counts or {}
        return any(counts.get(analysis) for analysis in ("unanalyzed", "analyzing"))

    def _segment_text(self, status: RecordStatus) -> str:
        if status.last_index is None:
            return tr("no_segment_yet")
        if status.last_status == "recording":
            # A file still being written has no measured length: the recorder only measures a
            # segment when the muxer closes it. The configured split is the honest number.
            return tr("segment_being_written", index=status.last_index,
                      duration=status.segment_seconds)
        return self._closed_segment(status, status.last_duration_seconds)

    @staticmethod
    def _closed_segment(status: RecordStatus, seconds: Optional[float]) -> str:
        """A closed segment names its measured length; without one it names none."""
        word = _word(status.last_status, _SEGMENT_STATUS_KEYS)
        if seconds is None:
            return f'#{status.last_index} -- {word}'
        return tr("segment_closed_format", index=status.last_index,
                  status=word, seconds=seconds)

    def _analysis_text(self, status: RecordStatus) -> str:
        label = tr(_QUEUE_STATE_KEYS.get(status.queue_state, status.queue_state))
        if status.queue_state == "idle":
            return label
        return tr("queue_processed_note", state=label, count=status.queue_processed)

    def _queue_text(self, status: RecordStatus) -> str:
        counts = status.analysis_counts or {}
        parts = [f'{counts[analysis]} {tr(key)}'
                 for analysis, key in _QUEUE_COUNT_KEYS.items() if counts.get(analysis)]
        return ", ".join(parts) or tr("nothing_recorded_yet")

    def _latest_text(self, status: RecordStatus) -> str:
        if status.last_index is None:
            return "--"
        return (f'#{status.last_index} -- '
                f'{_word(status.last_analysis_status, _ANALYSIS_STATUS_KEYS)}')

    def _idle_note(self, status: RecordStatus) -> str:
        if status.state == "idle":
            return ""
        session = _word(status.session_status, _SESSION_STATE_KEYS)
        if status.queue_state == "idle":
            return tr("note_no_artifacts_folder", status=session)
        return tr("note_queue_drains", status=session)

    def _say(self, text: str, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(f"color: {_status_color(error)};")

    def refresh_import(self) -> None:
        """Re-read the importer's snapshot; every row in that card came from it."""
        self.render_import(self.importer.status())

    def render_import(self, status: ImportStatus) -> None:
        self._last_import_status = status
        active = status.active
        self.import_start_button.setEnabled(not active)
        self.import_cancel_button.setEnabled(active)
        for widget in (self.import_live_edit, self.import_room_edit, self.import_align_edit,
                       self.import_files_button):
            widget.setEnabled(not active)

        signature = (status.state, status.folder, status.live_id, status.message,
                     status.error, status.progress, status.queue_state,
                     tuple(sorted((key, str(value))
                                  for key, value in (status.summary or {}).items())))
        if signature == self._import_signature:
            return
        self._import_signature = signature

        failed = status.state in ("failed", "cancelled")
        self.import_state_label.setText(_word(status.state, _IMPORT_STATE_KEYS))
        self.import_state_label.setStyleSheet(f"color: {_status_color(failed)};")
        detail = self._import_text(status)
        self.import_detail_label.setText(detail)
        self.import_detail_label.setStyleSheet(f"color: {_status_color(bool(status.error))};")
        folder = status.folder
        self.import_folder_label.setText(
            tr("import_folder_format", path=folder) if folder is not None
            else tr("import_folder_hint",
                    path=self.importer.recordings_root))

        if status.state == "ready" and folder is not None:
            if str(folder) != self._import_announced:
                self._import_announced = str(folder)
                self.sessionReady.emit(str(folder))
        if active:
            if not self.import_poll.isActive():
                self.import_poll.start()
        else:
            self.import_poll.stop()

    def _import_text(self, status: ImportStatus) -> str:
        """One honest sentence about where the import is, from the snapshot alone."""
        if status.error:
            return str(status.error)
        summary = status.summary or {}
        if status.state == "ready" and summary:
            return tr("import_ready_note", records=summary.get("records", 0),
                      unmapped=summary.get("unmapped", 0),
                      segments=summary.get("segments", 0),
                      sliced=len(summary.get("sliced") or []))
        if status.state == "analyzing":
            return tr("import_analyzing_note")
        if status.progress is not None:
            return tr("import_progress_format", percent=int(round(status.progress * 100)))
        return status.message

    def _say_import(self, text: str, error: bool = False) -> None:
        self.import_detail_label.setText(text)
        self.import_detail_label.setStyleSheet(f"color: {_status_color(error)};")

    # --- events --------------------------------------------------------------

    def _on_event(self, event: JobEvent) -> None:
        """React to this session's two jobs and nothing else on the shared runner.

        The recording and its queue are separate jobs; the nested analysis job the queue
        posts is a third, and it is not named here -- the poll covers its rows, which keeps
        this page out of the queue's internals.

        An import is a fourth pair of jobs the page cannot name (the walk and the queue the
        walk handed off to belong to the importer), so every event re-reads its snapshot. The
        repaint is guarded by the snapshot's own signature, which is why listening broadly
        here costs nothing a person would notice.
        """
        watched = {name for name in (self._job_name, self._queue_job_name) if name}
        if event.job in watched:
            self.refresh()
        self.refresh_import()

    def _on_theme_changed(self) -> None:
        """Re-render the tones from the last snapshot so dark mode keeps its contrast."""
        if self._last_status is not None:
            self.render(self._last_status)
        if self._last_import_status is not None:
            # Forced: the snapshot has not moved, but its colours have to be recomputed.
            self._import_signature = ()
            self.render_import(self._last_import_status)

    def _remember_segment_choice(self, index: int) -> None:
        """Keep the last real preset so the test entry cannot erase it."""
        data = self.segment_choice.itemData(index)
        if isinstance(data, str):
            self._last_preset_key = data

    def _select_default_segment(self) -> None:
        configured = str(self.session.settings.get("recording", "segment"))
        for index in range(self.segment_choice.count()):
            if self.segment_choice.itemData(index) == configured:
                self.segment_choice.setCurrentIndex(index)
                break
        self._last_preset_key = str(self.segment_choice.currentData())
