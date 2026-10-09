"""Review-page widgets: player, candidate list, danmaku timeline, evidence, controls.

Each one renders state handed to it and signals intent back out. None of them opens a
file, writes review.json, or computes a score -- that is :mod:`app.gui.core`'s job.

The widgets are built from PySide6-Fluent-Widgets components and pick their colours
from the active Fluent theme, so the workspace reads correctly in light and dark mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtMultimediaWidgets import QVideoWidget

from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    DoubleSpinBox,
    FluentIcon,
    IconWidget,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    Slider,
    SpinBox,
    StrongBodyLabel,
    TableWidget,
    TransparentToolButton,
    isDarkTheme,
)

from ..core.danmaku_series import DanmakuProfile
from ..core.review_store import Candidate
from ...i18n import tr
from .pages import interval_word
from .player import MediaEngine, QtMultimediaEngine, clock

#: Verdict names, in the order the segmented control shows them.
STATUS_ORDER = ("selected", "maybe", "rejected", "unreviewed")

#: Verdict name -> row tint, (light, dark). Text stays readable: light tints take dark
#: ink, dark tints take light ink.
_STATUS_TINTS = {
    "unreviewed": ("#f3f3f3", "#303030"),
    "selected": ("#d6ecd6", "#1f3d27"),
    "maybe": ("#fdeecb", "#3d3320"),
    "rejected": ("#f4d9d9", "#3d2323"),
}


def muted_color() -> str:
    """Body text that recedes: labels, hints, secondary metadata."""
    return "#a0a0a0" if isDarkTheme() else "#605e5c"


def status_color(status: str) -> QColor:
    """Row tint for a verdict, resolved against the active theme."""
    light, dark = _STATUS_TINTS.get(status, _STATUS_TINTS["unreviewed"])
    return QColor(dark if isDarkTheme() else light)


def status_ink(status: str) -> QColor:
    """Text colour that stays readable on top of :func:`status_color`."""
    return QColor("#f2f2f2" if isDarkTheme() else "#1b1b1b")


def canvas_ink() -> QColor:
    """Text drawn onto a canvas (timelines, empty states)."""
    return QColor("#c8c8c8" if isDarkTheme() else "#5a5a5a")


def canvas_background() -> QColor:
    return QColor("#1f1f1f" if isDarkTheme() else "#fbfbfb")


def _muted_label(text: str, parent: Optional[QWidget] = None) -> CaptionLabel:
    label = CaptionLabel(text, parent)
    label.setTextColor(QColor(muted_color()), QColor(muted_color()))
    return label


# --- video -------------------------------------------------------------------

class VideoPlayerPanel(QWidget):
    """Real playback with candidate-aware controls.

    The engine sits behind :class:`MediaEngine`, so replacing Qt Multimedia later is a
    constructor argument, not a rewrite.
    """

    positionSecondsChanged = Signal(float)
    windowEndReached = Signal()

    def __init__(self, parent: Optional[QWidget] = None, *,
                 engine: Optional[MediaEngine] = None) -> None:
        super().__init__(parent)
        self.engine = engine if engine is not None else QtMultimediaEngine(self)
        self._bounds: Optional[Tuple[int, int]] = None
        self._slider_pressed = False
        #: Kept so a language switch can re-word the labels from the same state.
        self._media: Optional[Path] = None
        self._candidate: Optional[Candidate] = None

        self.video = QVideoWidget(self)
        self.video.setMinimumHeight(120)
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.engine.attach_video(self.video)

        mono = QFont("Consolas", 10)
        self.position_label = StrongBodyLabel("--:--:--", self)
        self.duration_label = QLabel("/ --:--:--", self)
        self.duration_label.setFont(mono)
        self.position_label.setFont(mono)
        self.status_label = _muted_label(tr("player_no_media"), self)
        self.window_label = _muted_label(tr("player_no_candidate"), self)
        self.video_label = _muted_label(tr("player_no_file"), self)
        self.video_label.setWordWrap(False)

        self.slider = Slider(Qt.Horizontal, self)
        self.slider.setRange(0, 0)
        self.slider.setTracking(True)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_slider_pressed", True))
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_moved)

        self.play_button = PrimaryPushButton(FluentIcon.PLAY_SOLID,
                                             tr("play_button_text"), self)
        self.play_button.setShortcut("")
        self.play_button.clicked.connect(self.toggle_play)
        self.fine_step = 1.0
        self.coarse_step = 5.0
        self._deltas: List[float] = []
        self._nudge_buttons: List[PushButton] = []
        nudge_row = QHBoxLayout()
        nudge_row.setSpacing(6)
        for index in range(4):
            button = PushButton("", self)
            button.setMinimumWidth(52)
            button.clicked.connect(lambda _=False, i=index: self.seek_by(self._deltas[i]))
            nudge_row.addWidget(button)
            self._nudge_buttons.append(button)
        self._layout_nudge_buttons()
        self.play_window_button = PushButton(FluentIcon.VIDEO,
                                             tr("play_candidate_button_text"), self)
        self.play_window_button.clicked.connect(self.play_window)

        transport = QHBoxLayout()
        transport.setSpacing(8)
        transport.addWidget(self.play_button)
        transport.addWidget(self.play_window_button)
        transport.addStretch(1)
        transport.addLayout(nudge_row)

        self.volume = Slider(Qt.Horizontal, self)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setFixedWidth(110)
        self.volume.setToolTip(tr("volume_label_player"))
        self.volume.valueChanged.connect(
            lambda value: self.engine.set_volume(value / 100.0))
        self.engine.set_volume(0.8)

        times = QHBoxLayout()
        times.setSpacing(8)
        times.addWidget(self.position_label)
        times.addWidget(self.duration_label)
        times.addWidget(self.video_label, 1)
        times.addWidget(IconWidget(FluentIcon.MIX_VOLUMES, self))
        times.addWidget(self.volume)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.video, 1)
        layout.addWidget(self.slider)
        layout.addLayout(times)
        layout.addLayout(transport)
        window_row = QHBoxLayout()
        window_row.setSpacing(8)
        window_row.addWidget(self.window_label, 1)
        window_row.addWidget(self.status_label)
        layout.addLayout(window_row)
        self._set_enabled(False)

        self.engine.positionChanged.connect(self._on_position)
        self.engine.durationChanged.connect(self._on_duration)
        self.engine.statusChanged.connect(self.status_label.setText)
        self.engine.errorChanged.connect(self._on_error)
        self.engine.playingChanged.connect(self._on_playing)

    # --- public API ----------------------------------------------------------

    def set_steps(self, fine_seconds: float, coarse_seconds: float) -> None:
        """Rename/rewire the nudge buttons from the user's media settings."""
        self.fine_step = max(0.1, float(fine_seconds))
        self.coarse_step = max(self.fine_step, float(coarse_seconds))
        self._layout_nudge_buttons()

    def _layout_nudge_buttons(self) -> None:
        self._deltas = [-self.coarse_step, -self.fine_step,
                        self.fine_step, self.coarse_step]
        for button, delta in zip(self._nudge_buttons, self._deltas):
            button.setText(f'{"-" if delta < 0 else "+"} {abs(delta):g} s')

    def load_media(self, path: Optional[Path]) -> None:
        self._media = path
        self._render_media()
        if path is not None and Path(path).is_file():
            self.engine.load(Path(path))

    def _render_media(self) -> None:
        path = self._media
        if path is None or not Path(path).is_file():
            self.video_label.setText(tr("no_file_label"))
            self.status_label.setText(tr("status_no_video"))
            self._set_enabled(False)
            return
        path = Path(path)
        self.video_label.setText(f"{path.name} ({path.stat().st_size / 1e6:.0f} MB)")
        self._set_enabled(True)

    def show_window(self, candidate: Candidate, autoplay: bool = False, *,
                    offset: float = 0.0) -> None:
        """Point the player at a window: seek to its start and remember its bounds.

        ``offset`` is where the loaded file begins on the session clock. A session table's rows
        are session seconds while every segment file restarts its own clock at zero, so the
        bounds the player stops at are the window minus the offset; the label keeps showing the
        session seconds, because those are the numbers the row is named by.
        """
        self._candidate = candidate
        low = max(0.0, candidate.start - float(offset))
        high = max(low, candidate.end - float(offset))
        self._bounds = (int(low * 1000), int(high * 1000))
        self._render_window_label()
        self.engine.seek(self._bounds[0])
        if autoplay:
            self.engine.play()

    def _render_window_label(self) -> None:
        candidate = self._candidate
        if candidate is None:
            self.window_label.setText(tr("player_no_candidate"))
            return
        edited = (tr("player_window_edited", start=candidate.machine_start,
                     end=candidate.machine_end) if candidate.is_edited else "")
        self.window_label.setText(
            tr("player_window_label", review_id=candidate.review_id,
               start_clock=clock(candidate.start), end_clock=clock(candidate.end),
               start=candidate.start, end=candidate.end, duration=candidate.duration,
               source=interval_word(candidate.interval_source), edited=edited))

    def retranslate(self) -> None:
        self.play_window_button.setText(tr("play_candidate_button_text"))
        self.volume.setToolTip(tr("volume_label_player"))
        self._on_playing(self.engine.is_playing())
        self._layout_nudge_buttons()
        self._render_media()
        self._render_window_label()

    def seek_by(self, seconds: float) -> None:
        self.engine.seek(int(self.engine.position() + seconds * 1000))

    def seek_to_segment(self, segment_path: Path, local_seconds: float) -> None:
        """Load a segment file and seek to a specific position within it.

        Parameters
        ----------
        segment_path:
            Path to the segment video file.
        local_seconds:
            Seconds into this segment's file (local time, since each segment starts at 0).
        """
        # Resolve the path relative to the manifest folder if needed
        if not segment_path.is_absolute():
            # Try to find it relative to the current media or project
            segment_path = Path(segment_path)

        # Load the segment if it's different from what's currently loaded
        current_media = self.engine._media_path if hasattr(self.engine, '_media_path') else None
        if str(segment_path) != str(current_media):
            self.load_media(segment_path)

        # Seek to the specified position
        milliseconds = int(local_seconds * 1000)
        self.engine.seek(milliseconds)

    def toggle_play(self) -> None:
        if self.engine.is_playing():
            self.engine.pause()
        else:
            self.engine.play()

    def play_window(self) -> None:
        if self._bounds is None:
            self.status_label.setText(tr("no_candidate_selected"))
            return
        self.engine.seek(self._bounds[0])
        self.engine.play()

    def position_seconds(self) -> float:
        return self.engine.position() / 1000.0

    # --- signals -------------------------------------------------------------

    def _on_position(self, milliseconds: int) -> None:
        if not self._slider_pressed:
            self.slider.setValue(milliseconds)
        duration = self.engine.duration()
        self.position_label.setText(clock(milliseconds / 1000.0))
        if duration and milliseconds >= duration:
            self.duration_label.setText(f"/ {clock(duration / 1000.0)}")
        if (self._bounds is not None and self.engine.is_playing()
                and milliseconds >= self._bounds[1]):
            self.engine.pause()
            self._bounds_pause_notice()
            self.windowEndReached.emit()
        self.positionSecondsChanged.emit(milliseconds / 1000.0)

    def _bounds_pause_notice(self) -> None:
        start, end = self._bounds
        self.status_label.setText(tr("player_window_finished", seconds=end / 1000.0))

    def _on_duration(self, milliseconds: int) -> None:
        self.slider.setRange(0, max(0, int(milliseconds)))
        self.duration_label.setText(f"/ {clock(milliseconds / 1000.0)}")

    def _on_error(self, message: str) -> None:
        self.status_label.setText(message or tr("player_ready"))

    def _on_playing(self, playing: bool) -> None:
        key = "pause_button" if playing else "play_button_text"
        self.play_button.setText(tr(key))
        self.play_button.setIcon(FluentIcon.PAUSE_BOLD if playing
                                 else FluentIcon.PLAY_SOLID)

    def _on_slider_moved(self, value: int) -> None:
        if self._slider_pressed:
            self.position_label.setText(clock(value / 1000.0))

    def _on_slider_released(self) -> None:
        self._slider_pressed = False
        self.engine.seek(self.slider.value())

    def _set_enabled(self, enabled: bool) -> None:
        for child in (self.play_button, self.play_window_button, self.slider,
                      self.volume):
            child.setEnabled(enabled)
        for button in self._nudge_buttons:
            button.setEnabled(enabled)


# --- candidate list ----------------------------------------------------------

class CandidateList(QWidget):
    """Compact candidate rows: identity, machine evidence, human state -- kept apart."""

    candidateSelected = Signal(str)          # candidate_id

    COLUMNS = ("Review", "Start", "End", "Dur", "Machine rank", "Human")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(220)
        self.table = TableWidget(self)
        self.table.setColumnCount(len(self.COLUMNS))
        self.table.setRowCount(0)
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setMinimumSectionSize(40)
        self.table.itemSelectionChanged.connect(self._emit_selection)
        self.hint = _muted_label(tr("candidate_order_hint"), self)
        self.hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.hint)
        self.retranslate()

    def retranslate(self) -> None:
        """Column titles follow the language, but only the titles."""
        self.table.setHorizontalHeaderLabels([tr(key) for key in
                                              ("col_review", "col_start", "col_end",
                                               "col_dur", "col_machine_rank",
                                               "col_human")])
        self.hint.setText(tr("candidate_order_hint"))
        self._fit_columns()

    def resizeEvent(self, event) -> None:     # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._fit_columns()

    def set_candidates(self, candidates: List[Candidate],
                       selected_id: Optional[str] = None) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(candidates))
        for row, item in enumerate(candidates):
            human = tr(f"status_{item.status}") if item.status in STATUS_ORDER \
                else item.status
            if item.priority is not None:
                human += "  " + tr("priority_marker", value=item.priority)
            if item.is_edited:
                human += f"  {tr('re_timed_marker')}"
            cells = [
                item.review_id,
                clock(item.start),
                clock(item.end),
                f"{item.duration:.0f}s",
                "-" if item.machine_rank is None else str(item.machine_rank),
                human,
            ]
            tint = status_color(item.status)
            ink = status_ink(item.status)
            for column, text in enumerate(cells):
                entry = QTableWidgetItem(text)
                if column == 0:
                    entry.setData(Qt.UserRole, item.candidate_id)
                if column in (0, 5):
                    entry.setBackground(tint)
                    entry.setForeground(ink)
                self.table.setItem(row, column, entry)
        self.table.blockSignals(False)
        self._fit_columns()
        if selected_id:
            self.select(selected_id)

    def _fit_columns(self) -> None:
        """Show what fits: the human verdict must never be the column that is cut off.

        The pane is a third of the window, so at 1366 the six columns cannot all be
        shown. The duration and then the machine rank are dropped -- both are in the
        evidence panel -- and come back when the pane is wide enough again. Slack, when
        there is any, goes to the verdict column rather than to an empty strip.
        """
        available = self.table.viewport().width()
        if available <= 0:
            return
        header = self.table.horizontalHeader()
        # Measure content widths, not the stretched width of the last section.
        header.setStretchLastSection(False)
        for column in (2, 3, 4):
            self.table.setColumnHidden(column, False)
        self.table.resizeColumnsToContents()
        widths = [self.table.columnWidth(column) for column in range(6)]
        needed = sum(widths)
        # Machine rank, then duration, then the end clock: each is reported in full by
        # the evidence panel, and a column is dropped rather than squeezed to nothing.
        for column in (4, 3, 2):
            if needed <= available:
                break
            self.table.setColumnHidden(column, True)
            needed -= widths[column]
        if needed <= available:
            header.setStretchLastSection(True)

    def select(self, candidate_id: str) -> None:
        for row in range(self.table.rowCount()):
            entry = self.table.item(row, 0)
            if entry is not None and entry.data(Qt.UserRole) == candidate_id:
                self.table.setCurrentCell(row, 0)
                return

    def current_id(self) -> Optional[str]:
        row = self.table.currentRow()
        if row < 0:
            return None
        entry = self.table.item(row, 0)
        return None if entry is None else entry.data(Qt.UserRole)

    def _emit_selection(self) -> None:
        candidate_id = self.current_id()
        if candidate_id:
            self.candidateSelected.emit(candidate_id)


# --- danmaku timeline --------------------------------------------------------

class DanmakuTimeline(QWidget):
    """Audience-response bars for one candidate, with start/end and the playhead.

    Counts come straight from the M2 timeline file. Nothing is rescored here, and the
    picture is labelled as response, not quality.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._profile: Optional[DanmakuProfile] = None
        self._candidate: Optional[Candidate] = None
        self._playhead: Optional[float] = None
        self.caption = _muted_label(tr("danmaku_caption"), self)
        self.caption.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(_Canvas(self), 1)
        layout.addWidget(self.caption)

    def set_data(self, profile: Optional[DanmakuProfile],
                 candidate: Optional[Candidate]) -> None:
        self._profile = profile
        self._candidate = candidate
        if profile is None:
            self.caption.setText(tr("no_danmaku_series"))
        else:
            baseline = (tr("danmaku_baseline", value=f"{profile.baseline:g}")
                        if profile.baseline is not None else "")
            self.caption.setText(
                tr("danmaku_bins_info", bins=len(profile.counts),
                   bin_seconds=profile.bin_seconds, peak=profile.peak,
                   total=profile.total, baseline=baseline))
        self.update()

    def set_playhead(self, seconds: Optional[float]) -> None:
        self._playhead = seconds
        self.update()

    def retranslate(self) -> None:
        self.set_data(self._profile, self._candidate)

    def paint_children(self, canvas: QWidget) -> None:
        """Draw onto ``canvas`` (called from its paintEvent)."""
        profile, candidate = self._profile, self._candidate
        rect = canvas.rect()
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.fillRect(rect, canvas_background())
        try:
            if profile is None or not profile.counts:
                painter.setPen(canvas_ink())
                painter.drawText(rect, Qt.AlignCenter,
                                 tr("no_danmaku_available_widget"))
                return
            levels = profile.levels()
            margin_bottom = 18
            top, bottom = 6, rect.height() - margin_bottom
            plot = rect.adjusted(2, top, -2, 0)
            width = max(1.0, plot.width() / len(levels))
            bar = QColor(88, 150, 232) if isDarkTheme() else QColor(80, 120, 190)
            for index, level in enumerate(levels):
                height = max(1.0, (bottom - top) * max(0.0, min(1.0, level)))
                painter.fillRect(int(plot.left() + index * width), int(bottom - height),
                                 max(1, int(width) - 1), int(height), bar)
            span = max(1e-6, profile.end - profile.start)

            def x_at(seconds: float) -> int:
                ratio = min(1.0, max(0.0, (seconds - profile.start) / span))
                return int(plot.left() + ratio * plot.width())

            if candidate is not None:
                pen = QPen(QColor(220, 90, 90) if isDarkTheme() else QColor(200, 60, 60))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.drawLine(x_at(candidate.machine_start), top,
                                 x_at(candidate.machine_start), bottom)
                painter.drawLine(x_at(candidate.machine_end), top,
                                 x_at(candidate.machine_end), bottom)
                if candidate.is_edited:
                    dashed = QPen(QColor(90, 200, 120) if isDarkTheme()
                                  else QColor(30, 140, 60))
                    dashed.setStyle(Qt.DashLine)
                    dashed.setWidth(2)
                    painter.setPen(dashed)
                    painter.drawLine(x_at(candidate.human_start), top + 4,
                                     x_at(candidate.human_start), bottom)
                    painter.drawLine(x_at(candidate.human_end), top + 4,
                                     x_at(candidate.human_end), bottom)
            if self._playhead is not None:
                marker = QPen(QColor(255, 200, 60) if isDarkTheme()
                              else QColor(255, 180, 0))
                marker.setWidth(1)
                painter.setPen(marker)
                painter.drawLine(x_at(self._playhead), top, x_at(self._playhead), bottom)
            painter.setPen(canvas_ink())
            painter.drawText(4, rect.height() - 4, f"{profile.start:.0f} s")
            painter.drawText(rect.width() - 54, rect.height() - 4,
                             f"{profile.end:.0f} s")
        finally:
            painter.end()


class _Canvas(QWidget):
    """Paint surface that delegates to the timeline widget owning it."""

    def __init__(self, owner: DanmakuTimeline) -> None:
        super().__init__(owner)
        self._owner = owner
        self.setMinimumHeight(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event) -> None:      # noqa: N802 - Qt naming
        self._owner.paint_children(self)


# --- evidence ----------------------------------------------------------------

class EvidencePanel(QWidget):
    """Everything the machine knows about one candidate, plus the shared transcript."""

    _FIELD_KEYS = (("interval", "interval_label"), ("duration", "duration_label"),
                   ("rank", "machine_rank_label"), ("score", "machine_score_label"),
                   ("danmaku", "danmaku_label"), ("burst", "burst_label"),
                   ("asr", "asr_source_label"),
                   ("granularity", "granularity_label_evidence"))

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._fields: Dict[str, QLabel] = {}
        self._field_labels: Dict[str, QLabel] = {}
        #: (candidate, transcript, raw item) from the last render, for a language switch.
        self._last: Tuple[Any, Any, Any] = (None, None, None)
        for key, title_key in self._FIELD_KEYS:
            title = BodyLabel(tr(title_key), self)
            title.setTextColor(QColor(muted_color()), QColor(muted_color()))
            label = QLabel(tr("evidence_placeholder"), self)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._fields[key] = label
            self._field_labels[key] = title
            self.form.addRow(title, label)

        self.transcript_header = StrongBodyLabel(tr("transcript_header_default"), self)
        self.transcript_text = PlainTextEdit(self)
        self.transcript_text.setReadOnly(True)
        self.transcript_text.setPlaceholderText(tr("transcript_placeholder_text"))
        self.transcript_text.setMinimumHeight(104)

        self.debug_toggle = PushButton(FluentIcon.CHEVRON_RIGHT_MED,
                                       tr("raw_review_group_title"), self)
        self.debug_toggle.setCheckable(True)
        self.debug_text = PlainTextEdit(self)
        self.debug_text.setReadOnly(True)
        self.debug_text.setMaximumHeight(140)
        self.debug_text.setVisible(False)
        self.debug_toggle.toggled.connect(self._toggle_debug)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(self.form)
        layout.addWidget(self.transcript_header)
        layout.addWidget(self.transcript_text, 1)
        layout.addWidget(self.debug_toggle)
        layout.addWidget(self.debug_text)

    def _toggle_debug(self, checked: bool) -> None:
        self.debug_text.setVisible(checked)
        self.debug_toggle.setIcon(FluentIcon.CHEVRON_DOWN_MED if checked
                                  else FluentIcon.CHEVRON_RIGHT_MED)

    def retranslate(self) -> None:
        for key, title_key in self._FIELD_KEYS:
            self._field_labels[key].setText(tr(title_key))
        self.transcript_text.setPlaceholderText(tr("transcript_placeholder_text"))
        self.debug_toggle.setText(tr("raw_review_group_title"))
        candidate, transcript, raw_item = self._last
        if candidate is None:
            self.transcript_header.setText(tr("transcript_header_default"))
            for label in self._fields.values():
                label.setText(tr("evidence_placeholder"))
            return
        self.set_item(candidate, transcript, raw_item)

    def set_item(self, candidate: Candidate, transcript: Optional[Dict[str, Any]],
                 raw_item: Optional[Dict[str, Any]] = None) -> None:
        import json

        self._last = (candidate, transcript, raw_item)
        if candidate is None:
            for label in self._fields.values():
                label.setText(tr("evidence_placeholder"))
            self.transcript_text.setPlainText("")
            self.debug_text.setPlainText("")
            return
        dm = candidate.danmaku
        tx = candidate.transcript
        edited = (tr("evidence_human_suffix", start_clock=clock(candidate.start),
                     end_clock=clock(candidate.end), duration=candidate.duration)
                  if candidate.is_edited else "")
        self._fields["interval"].setText(
            tr("evidence_interval_value", start=candidate.machine_start,
               end=candidate.machine_end, start_clock=clock(candidate.machine_start),
               end_clock=clock(candidate.machine_end), edited=edited))
        self._fields["duration"].setText(f"{candidate.duration:.1f} s")
        rank = (tr("evidence_na") if candidate.machine_rank is None
                else str(candidate.machine_rank))
        self._fields["rank"].setText(
            tr("evidence_rank_value", rank=rank, source=candidate.machine_rank_source))
        score = (tr("evidence_na") if candidate.machine_score is None
                 else f'{candidate.machine_score:.4f}')
        self._fields["score"].setText(score)
        self._fields["danmaku"].setText(
            tr("evidence_danmaku_value", peak=dm.get("peak_count", tr("evidence_na")),
               ratio=dm.get("peak_ratio", 0),
               total=dm.get("total_count", tr("evidence_na"))))
        burst = dm.get("burst_score")
        self._fields["burst"].setText(tr("evidence_na") if burst is None
                                      else f"{burst:.4f}")
        ref = tx.get("transcript_ref")
        # An item only carries the ref; provenance and granularity belong to the shared
        # transcript source, so read them from the resolved source like review.md does.
        source = transcript or {}
        provenance = source.get("provenance") or tx.get("provenance")
        granularity = source.get("granularity") or tx.get("granularity")
        self._fields["asr"].setText(
            tr("evidence_asr_value", ref=ref, provenance=provenance or tr("evidence_na"))
            if ref else tr("no_asr_overlap"))
        self._fields["granularity"].setText(f'{granularity or tr("evidence_na")}')

        if transcript:
            ranges = ", ".join(f'{r.get("start")}–{r.get("end")} s'
                               for r in transcript.get("source_ranges") or [])
            self.transcript_header.setText(
                tr("transcript_shared_range", id=transcript.get("transcript_id")))
            self.transcript_text.setPlainText(
                tr("transcript_covers_source", ranges=ranges or tr("evidence_na"),
                   granularity=transcript.get("granularity"))
                + "\n\n" + (transcript.get("text") or "").strip())
        else:
            self.transcript_header.setText(tr("transcript_header_default"))
            self.transcript_text.setPlainText("")
        self.debug_text.setPlainText(
            json.dumps(raw_item, ensure_ascii=False, indent=2) if raw_item else "")


# --- review controls ---------------------------------------------------------

class ReviewControls(QWidget):
    """Human verdicts and the optional interval edit, with one explicit Save."""

    saveRequested = Signal()
    windowApplied = Signal(float, float)
    windowReset = Signal()
    statusChanged = Signal(str)
    priorityChanged = Signal(int)
    notesChanged = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        #: The candidate last handed to :meth:`set_candidate`, for a language switch.
        self._candidate: Optional[Candidate] = None
        #: (widget, key, "text" | "tooltip" | "placeholder") rows re-applied on a switch.
        self._relabel: List[Tuple[Any, str, str]] = []

        self.verdict = SegmentedWidget(self)
        for status in STATUS_ORDER:
            self.verdict.addItem(status, tr(f"status_{status}"))
        self.verdict.currentItemChanged.connect(self._on_verdict)

        verdict_label = BodyLabel(tr("verdict_label"), self)
        verdict_label.setTextColor(QColor(muted_color()), QColor(muted_color()))
        self._bind(verdict_label, "verdict_label")

        self.priority = SpinBox(self)
        self.priority.setRange(0, 999)
        self.priority.setSpecialValueText(tr("priority_none"))
        self.priority.setToolTip(tr("priority_tooltip"))
        self.priority.valueChanged.connect(self.priorityChanged.emit)
        self._bind(self.priority, "priority_tooltip", "tooltip")
        priority_row = QHBoxLayout()
        priority_row.setSpacing(8)
        priority_label = BodyLabel(tr("priority_label_widget"), self)
        priority_label.setTextColor(QColor(muted_color()), QColor(muted_color()))
        self._bind(priority_label, "priority_label_widget")
        priority_row.addWidget(priority_label)
        priority_row.addWidget(self.priority)
        priority_row.addStretch(1)

        notes_label = BodyLabel(tr("notes_label_widget"), self)
        notes_label.setTextColor(QColor(muted_color()), QColor(muted_color()))
        self._bind(notes_label, "notes_label_widget")
        self.notes = PlainTextEdit(self)
        self.notes.setPlaceholderText(tr("notes_placeholder_text"))
        self._bind(self.notes, "notes_placeholder_text", "placeholder")
        self.notes.setMinimumHeight(72)
        self.notes.textChanged.connect(self._emit_notes)

        self.machine_label = BodyLabel(tr("machine_window_placeholder"), self)
        self.machine_label.setWordWrap(True)
        self.machine_label.setTextColor(QColor(muted_color()), QColor(muted_color()))
        self.start_input = DoubleSpinBox(self)
        self.end_input = DoubleSpinBox(self)
        for spin in (self.start_input, self.end_input):
            spin.setDecimals(3)
            spin.setRange(0.0, 1_000_000.0)
            spin.setSingleStep(0.5)
            spin.setSuffix(" s")
            # Two spins and two buttons on one row want ~560px, which the right-hand
            # column does not have at 1366 wide: bounds on one row, actions on the next.
            spin.setMinimumWidth(118)
        self.apply_window = PushButton(tr("apply_window_button_text"), self)
        self.apply_window.clicked.connect(self._apply_window)
        self.reset_window = PushButton(tr("reset_window_button_text"), self)
        self.reset_window.clicked.connect(self.windowReset.emit)
        self._bind(self.apply_window, "apply_window_button_text")
        self._bind(self.reset_window, "reset_window_button_text")

        bounds_row = QHBoxLayout()
        bounds_row.setSpacing(8)
        bounds_row.addWidget(self.start_input)
        bounds_row.addWidget(QLabel("–", self))
        bounds_row.addWidget(self.end_input)
        bounds_row.addStretch(1)
        window_row = QHBoxLayout()
        window_row.setSpacing(8)
        window_row.addWidget(self.apply_window)
        window_row.addWidget(self.reset_window)
        window_row.addStretch(1)

        window_box, window_title = _section(tr("human_interval_group_title"),
                                            tr("human_interval_tooltip"), self)
        self._bind(window_title, "human_interval_group_title")
        self._bind(window_box, "human_interval_tooltip", "tooltip")
        window_box.layout().addWidget(self.machine_label)
        window_box.layout().addLayout(bounds_row)
        window_box.layout().addLayout(window_row)

        self.save = PrimaryPushButton(FluentIcon.SAVE, tr("save_review_button"), self)
        self.save.clicked.connect(self.saveRequested.emit)
        self._bind(self.save, "save_review_button")
        self.message = _muted_label("", self)
        self.message.setWordWrap(True)
        save_row = QHBoxLayout()
        save_row.setSpacing(10)
        save_row.addWidget(self.save)
        save_row.addWidget(self.message, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(verdict_label)
        layout.addWidget(self.verdict)
        layout.addLayout(priority_row)
        layout.addWidget(notes_label)
        layout.addWidget(self.notes, 1)
        layout.addWidget(window_box)
        layout.addLayout(save_row)

    # --- language ------------------------------------------------------------

    def _bind(self, widget: Any, key: str, kind: str = "text") -> Any:
        self._relabel.append((widget, key, kind))
        return widget

    def retranslate(self) -> None:
        """Re-word the static labels, then the state-driven ones from the candidate."""
        for widget, key, kind in self._relabel:
            text = tr(key)
            if kind == "tooltip":
                widget.setToolTip(text)
            elif kind == "placeholder":
                widget.setPlaceholderText(text)
            else:
                widget.setText(text)
        for status in STATUS_ORDER:
            self.verdict.setItemText(status, tr(f"status_{status}"))
        self.priority.setSpecialValueText(tr("priority_none"))
        if self._candidate is None:
            self.machine_label.setText(tr("machine_window_placeholder"))
            return
        candidate = self._candidate
        self.machine_label.setText(
            tr("machine_window_label", start=candidate.machine_start,
               end=candidate.machine_end, duration=candidate.machine_duration))

    # --- state ---------------------------------------------------------------

    def set_candidate(self, candidate: Optional[Candidate],
                      source_duration: Optional[float] = None) -> None:
        self._candidate = candidate
        self.message.setText("")
        if candidate is None:
            for status in STATUS_ORDER:
                self.verdict.setItemText(status, tr(f"status_{status}"))
            self.notes.setPlainText("")
            self.start_input.setValue(0)
            self.end_input.setValue(0)
            self.machine_label.setText(tr("machine_window_placeholder"))
            self.setEnabled(False)
            return
        self.setEnabled(True)
        self.verdict.blockSignals(True)
        self.verdict.setCurrentItem(candidate.status if candidate.status in STATUS_ORDER
                                    else "unreviewed")
        self.verdict.blockSignals(False)
        self.priority.blockSignals(True)
        self.priority.setValue(candidate.priority or 0)
        self.priority.blockSignals(False)
        self.notes.blockSignals(True)
        self.notes.setPlainText(candidate.notes or "")
        self.notes.blockSignals(False)
        self.machine_label.setText(
            tr("machine_window_label", start=candidate.machine_start,
               end=candidate.machine_end, duration=candidate.machine_duration))
        for spin, value in ((self.start_input, candidate.start),
                            (self.end_input, candidate.end)):
            spin.blockSignals(True)
            spin.setMaximum(max(candidate.machine_end + 300.0,
                                (source_duration or 0.0) + 300.0,
                                value + 300.0))
            spin.setValue(value)
            spin.blockSignals(False)
        self.reset_window.setEnabled(candidate.is_edited)

    def current_status(self) -> Optional[str]:
        route = self.verdict.currentRouteKey()
        return route if route in STATUS_ORDER else None

    def current_priority(self) -> Optional[int]:
        return None if self.priority.value() == 0 else self.priority.value()

    def current_notes(self) -> str:
        return self.notes.toPlainText().strip()

    def say(self, text: str, color: str = "") -> None:
        self.message.setText(text)
        if not color:
            color = muted_color()
        self.message.setTextColor(QColor(color), QColor(color))

    def set_status(self, status: str) -> None:
        if status in STATUS_ORDER:
            self.verdict.setCurrentItem(status)

    def _on_verdict(self, status: str) -> None:
        if status != "selected":
            self.priority.setValue(0)
        self.statusChanged.emit(status)

    def _emit_notes(self) -> None:
        self.notesChanged.emit(self.notes.toPlainText())

    def _apply_window(self) -> None:
        self.windowApplied.emit(self.start_input.value(), self.end_input.value())


def _section(title: str, tooltip: str,
             parent: Optional[QWidget] = None) -> Tuple[QWidget, BodyLabel]:
    """A titled, tooltipped block used inside the controls column."""
    box = QWidget(parent)
    if tooltip:
        box.setToolTip(tooltip)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    label = BodyLabel(title, box)
    label.setTextColor(QColor(muted_color()), QColor(muted_color()))
    layout.addWidget(label)
    return box, label


class SessionTimelineWidget(QWidget):
    """Session-level timeline showing segments, gaps, danmaku activity, and playhead.

    Clicking anywhere on the timeline seeks to that session time via the canonical mapping
    API. Danmaku markers are shown as vertical bars whose height represents activity in that
    bin. Segment boundaries are drawn as solid lines; gaps between runs are shown explicitly
    with a hatched pattern.
    """

    #: Emitted when the user clicks on the timeline: (session_time_seconds,)
    seekRequested = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # State
        self._segments: List[Dict[str, Any]] = []  # [{index, start, end, duration}]
        self._gaps: List[Tuple[float, float]] = []  # [(start, end)] session seconds
        self._danmaku_bins: List[Tuple[float, int]] = []  # [(session_time, count)]
        self._playhead: Optional[float] = None
        self._total_duration: float = 0.0

        # Caption
        self.caption = _muted_label(tr("session_timeline_click_hint"), self)
        #: The last data handed to :meth:`set_data`, for a language switch.
        self._last_data: Optional[Tuple[Any, Any, Any, float]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(_TimelineCanvas(self), 1)
        layout.addWidget(self.caption)

    def set_data(
        self,
        segments: List[Dict[str, Any]],
        gaps: List[Tuple[float, float]],
        danmaku_counts: Dict[float, int],
        total_duration: float,
    ) -> None:
        """Set the session timeline data.

        Parameters
        ----------
        segments:
            List of dicts with keys: index, start (session sec), end (session sec),
            duration (measured seconds).
        gaps:
            List of (start, end) tuples for known gaps between recorder runs.
        danmaku_counts:
            Mapping from session_time to danmaku count for that bin.
        total_duration:
            Total recorded session seconds.
        """
        self._last_data = (segments, gaps, danmaku_counts, total_duration)
        self._segments = sorted(segments, key=lambda s: s["start"])
        self._gaps = sorted(gaps)
        self._danmaku_bins = sorted(danmaku_counts.items())
        self._total_duration = total_duration

        if total_duration > 0:
            mins = int(total_duration // 60)
            secs = int(total_duration % 60)
            self.caption.setText(
                tr("session_timeline_summary", mins=mins, secs=secs,
                   segments=len(segments), gaps=len(gaps),
                   danmaku=sum(danmaku_counts.values()))
            )
        else:
            self.caption.setText(tr("no_session_media"))

        self.update()

    def set_playhead(self, session_time: Optional[float]) -> None:
        """Update the playhead position in session seconds."""
        self._playhead = session_time
        self.update()

    def retranslate(self) -> None:
        self.caption.setText(tr("session_timeline_click_hint"))
        if self._last_data is not None:
            self.set_data(*self._last_data)
        else:
            self.caption.setText(tr("no_session_media"))
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        """Convert click x-coordinate to session time and emit seek request."""
        if self._total_duration <= 0:
            return
        rect = self.rect()
        x = event.position().x() if hasattr(event, 'position') else event.x()
        fraction = max(0.0, min(1.0, (x - rect.left()) / rect.width()))
        session_time = fraction * self._total_duration
        self.seekRequested.emit(session_time)

    def paint_children(self, canvas: QWidget) -> None:
        """Draw the timeline onto the canvas (called from its paintEvent)."""
        dark = isDarkTheme()
        rect = canvas.rect()
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing, False)

        # Background
        painter.fillRect(rect, canvas_background())

        if not self._segments or self._total_duration <= 0:
            painter.setPen(canvas_ink())
            painter.drawText(rect.center(), tr("no_session_data_text"))
            painter.end()
            return

        margin = 4
        draw_width = rect.width() - 2 * margin
        draw_height = rect.height() - 20  # Leave space for caption

        # Helper: session_time → x coordinate
        def time_to_x(time_sec: float) -> int:
            fraction = time_sec / self._total_duration if self._total_duration > 0 else 0
            return margin + int(fraction * draw_width)

        # Draw gaps first (background layer)
        painter.setBrush(QColor("#3a3a3a") if dark else QColor(220, 220, 220))
        painter.setPen(QPen(QColor("#4a4a4a") if dark else QColor(180, 180, 180),
                            1, Qt.DashLine))
        for gap_start, gap_end in self._gaps:
            x1 = time_to_x(gap_start)
            x2 = time_to_x(gap_end)
            painter.drawRect(x1, 0, x2 - x1, draw_height)

        # Draw segments
        segment_fill = QColor(46, 74, 52) if dark else QColor(220, 240, 220)
        segment_edge = QColor(110, 200, 130) if dark else QColor(80, 160, 80)
        segment_text = QColor(150, 220, 165) if dark else QColor(60, 120, 60)
        for seg in self._segments:
            x1 = time_to_x(seg["start"])
            x2 = time_to_x(seg["end"])
            width = max(2, x2 - x1)

            # Segment background
            painter.fillRect(x1, 0, width, draw_height, segment_fill)

            # Segment boundary
            painter.setPen(QPen(segment_edge, 2))
            painter.drawLine(x1, 0, x1, draw_height)
            painter.drawLine(x2 - 1, 0, x2 - 1, draw_height)

            # Segment label
            painter.setPen(segment_text)
            painter.setFont(QFont("Consolas", 7))
            label = f"#{seg['index']}"
            painter.drawText(x1 + 2, 12, label)

        # Draw danmaku markers
        if self._danmaku_bins:
            max_count = max(c for _, c in self._danmaku_bins) or 1
            bar_height = draw_height * 0.6
            painter.setPen(Qt.NoPen)

            for time_sec, count in self._danmaku_bins:
                x = time_to_x(time_sec)
                height = int((count / max_count) * bar_height) if max_count > 0 else 0
                # Colour intensity based on count
                intensity = min(255, int(100 + 155 * (count / max_count)))
                painter.setBrush(QColor(intensity, 100, 100))
                painter.drawRect(x - 1, draw_height - height, 2, height)

        # Draw playhead
        if self._playhead is not None:
            x = time_to_x(self._playhead)
            painter.setPen(QPen(QColor(255, 110, 110) if dark else QColor(255, 0, 0), 2))
            painter.drawLine(x, 0, x, draw_height)

        # Draw time ruler at bottom
        painter.setPen(canvas_ink())
        painter.setFont(QFont("Consolas", 7))
        num_ticks = min(10, int(draw_width / 60))
        for i in range(num_ticks + 1):
            time_sec = (i / num_ticks) * self._total_duration
            x = time_to_x(time_sec)
            mins = int(time_sec // 60)
            secs = int(time_sec % 60)
            label = f"{mins}:{secs:02d}"
            painter.drawLine(x, draw_height, x, draw_height + 4)
            painter.drawText(x - 10, draw_height + 14, label)

        painter.end()


class _TimelineCanvas(QWidget):
    """Internal canvas for SessionTimelineWidget painting."""

    def __init__(self, timeline: SessionTimelineWidget) -> None:
        super().__init__(timeline)
        self._timeline = timeline

    def paintEvent(self, event) -> None:  # noqa: N802
        self._timeline.paint_children(self)
