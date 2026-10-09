"""Qt bridge for :mod:`app.gui.core.jobs`.

The runner and its event vocabulary live in the Qt-free core. This module only
marshals those events onto the GUI thread (a signal emitted from a worker thread is
queued to the receiver's thread) and renders them. Pages start jobs through
:class:`JobBridge`; none of them spawns a thread of its own.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from qfluentwidgets import (
    HorizontalSeparator,
    ProgressBar,
    PushButton,
    StrongBodyLabel,
    isDarkTheme,
    qconfig,
)

from ..core.jobs import Job, JobEvent, JobRunner, status_line
from ...i18n import tr

_MAX_LOG_LINES = 400
_PROGRESS_WIDTH = 260

#: Event kind -> the word the strip shows when the event carries no message of its own.
_STATE_KEYS = {
    "started": "job_state_started",
    "progress": "job_state_running",
    "log": "job_state_running",
    "finished": "job_state_finished",
    "failed": "job_state_failed",
    "cancelled": "job_state_cancelled",
}

#: The progress sentences the frozen jobs emit, matched exactly and re-worded for the strip
#: that is always on screen. Anything else -- a job's own log line -- passes through as it
#: came, which is what the Details log is for. The recording sentence and the analysis
#: queue's two per-segment sentences are the whole visible set.
_PROGRESS_PATTERNS = (
    (re.compile(r"^(\d+) segment\(s\) complete, (\d+) being written, (\d+) s recorded$"),
     "job_progress_segments", ("complete", "writing", "recorded")),
    (re.compile(r"^segment (\d+) -> (.+)$"),
     "job_progress_segment_start", ("index", "segment")),
    (re.compile(r"^segment (\d+) (.+)$"),
     "job_progress_segment_done", ("index", "note")),
)


def _progress_text(message: str) -> str:
    """Re-word one of the jobs' progress sentences; unknown messages show as they came."""
    for pattern, key, fields in _PROGRESS_PATTERNS:
        match = pattern.match(message)
        if match is not None:
            return tr(key, **dict(zip(fields, match.groups())))
    return message


def _state_colour(kind: str) -> str:
    """Theme-aware text colour; a failed job has to read as failed in both themes."""
    if kind in ("failed", "cancelling"):
        return "#ff99a4" if isDarkTheme() else "#c42b1c"
    if kind in ("started", "progress", "log"):
        return "#6cb4ff" if isDarkTheme() else "#005fb8"
    return "#a0a0a0" if isDarkTheme() else "#767676"


class JobBridge(QObject):
    """Start jobs and re-publish their events on the GUI thread."""

    eventReceived = Signal(object)              # JobEvent
    finished = Signal(str, object)              # job name, result

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._runner = JobRunner(on_event=self._publish)
        self._handles: Dict[str, object] = {}
        self.eventReceived.connect(self._on_event)

    def _publish(self, event: JobEvent) -> None:
        # Called on the worker thread; Qt queues it to the thread this bridge lives in.
        self.eventReceived.emit(event)

    def _on_event(self, event: JobEvent) -> None:
        if event.kind == "finished":
            self._handles.pop(event.job, None)
            self.finished.emit(event.job, event.result)
        elif event.kind in ("failed", "cancelled"):
            self._handles.pop(event.job, None)

    # --- API -----------------------------------------------------------------

    def start(self, job: Job) -> bool:
        """Run ``job`` in the background. False when one with that name is running."""
        if self.is_running(job.name):
            return False
        handle = self._runner.start(job)
        self._handles[job.name] = handle
        return True

    def is_running(self, name: str) -> bool:
        handle = self._handles.get(name)
        return bool(handle and handle.running)

    def cancel(self, name: str) -> bool:
        handle = self._handles.get(name)
        if handle is None:
            return False
        handle.cancel()
        return True

    def cancel_all(self) -> None:
        for handle in list(self._handles.values()):
            handle.cancel()

    @property
    def active(self) -> List[str]:
        return self._runner.active

    @property
    def runner(self) -> JobRunner:
        """The one runner this application posts jobs on.

        Given to a controller that owns its own job -- e.g. the recorder -- so that work
        still happens on the shared thread pool and its events still reach the job panel.
        A controller added as a listener keeps its own state in step without a second
        runner existing.
        """
        return self._runner


class JobPanel(QWidget):
    """The strip along the bottom of the window where background work reports in.

    Idle it is one quiet line -- what ran last, how far it got, Cancel while something is
    live -- and the raw event log sits behind Details. Every page's background work shows
    up here, so no page has to invent its own progress display.
    """

    def __init__(self, bridge: JobBridge, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._last_kind = "idle"
        self._last_message: Optional[str] = None

        self.status = StrongBodyLabel(tr("job_idle"), self)
        self.status.setStyleSheet(f"color: {_state_colour('idle')};")

        self.progress = ProgressBar(self)
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(_PROGRESS_WIDTH)

        self.details_button = PushButton(tr("job_details"), self)
        self.details_button.setCheckable(True)
        self.details_button.setChecked(False)
        self.details_button.clicked.connect(self._toggle_log)

        self.cancel_button = PushButton(tr("job_cancel"), self)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)

        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.status)
        row.addStretch(1)
        row.addWidget(self.progress)
        row.addWidget(self.details_button)
        row.addWidget(self.cancel_button)

        self.log = QPlainTextEdit(self)
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(_MAX_LOG_LINES)
        self.log.setMaximumHeight(96)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setVisible(False)

        body = QVBoxLayout()
        body.setContentsMargins(16, 8, 16, 8)
        body.setSpacing(8)
        body.addLayout(row)
        body.addWidget(self.log)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(HorizontalSeparator(self))
        layout.addLayout(body)

        qconfig.themeChanged.connect(self._on_theme_changed)
        bridge.eventReceived.connect(self.on_event)

    # --- rendering -----------------------------------------------------------

    def on_event(self, event: JobEvent) -> None:
        self.log.appendPlainText(status_line(event))
        self._last_kind = event.kind
        self._last_message = event.message if event.kind in ("progress", "log") else None
        self.status.setText(self._state_text())
        self.status.setStyleSheet(f"color: {_state_colour(event.kind)};")
        if event.kind == "started":
            self.progress.setRange(0, 0)
        elif event.kind == "progress" and event.progress is not None:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(event.progress * 1000))
        elif event.kind in ("finished", "failed", "cancelled"):
            self.progress.setRange(0, 1000)
            self.progress.setValue(1000 if event.kind == "finished" else 0)
        self.cancel_button.setEnabled(bool(self._bridge.active))

    def _state_text(self) -> str:
        if self._last_kind == "cancelling":
            return tr("job_cancelling")
        if self._last_kind == "progress" and self._last_message:
            return _progress_text(self._last_message)
        if self._last_kind == "log" and self._last_message:
            return self._last_message
        return tr(_STATE_KEYS.get(self._last_kind, "job_idle"))

    def _toggle_log(self) -> None:
        self.log.setVisible(self.details_button.isChecked())

    def _cancel(self) -> None:
        self._last_kind = "cancelling"
        self._last_message = None
        self.status.setText(self._state_text())
        self.status.setStyleSheet(f"color: {_state_colour('cancelling')};")
        self._bridge.cancel_all()

    def _on_theme_changed(self) -> None:
        self.status.setStyleSheet(f"color: {_state_colour(self._last_kind)};")

    def retranslate(self) -> None:
        """Re-word the strip after the language changed; the log keeps its history."""
        self.details_button.setText(tr("job_details"))
        self.cancel_button.setText(tr("job_cancel"))
        self.status.setText(self._state_text())
        self.status.setStyleSheet(f"color: {_state_colour(self._last_kind)};")
