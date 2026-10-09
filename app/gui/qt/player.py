"""Video playback behind a replaceable engine.

``MediaEngine`` is the seam the Review page talks to: load, play, pause, seek, volume,
position, duration. ``QtMultimediaEngine`` is the Phase 1 implementation on top of
Qt Multimedia. If Qt Multimedia turns out to be insufficient (frame stepping, precise
keyframe seeking, a codec it cannot decode), another engine can be dropped in without
touching a widget -- and no custom video decoder is written here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget

from ...highlights.review import format_clock
from ...i18n import tr


class MediaEngine(QObject):
    """Position/duration in milliseconds, plus human-readable state."""

    positionChanged = Signal(int)
    durationChanged = Signal(int)
    statusChanged = Signal(str)
    errorChanged = Signal(str)
    playingChanged = Signal(bool)

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def play(self) -> None:
        raise NotImplementedError

    def pause(self) -> None:
        raise NotImplementedError

    def seek(self, milliseconds: int) -> None:
        raise NotImplementedError

    def set_volume(self, level: float) -> None:
        raise NotImplementedError

    def position(self) -> int:
        raise NotImplementedError

    def duration(self) -> int:
        raise NotImplementedError

    def is_playing(self) -> bool:
        raise NotImplementedError

    def attach_video(self, widget: QVideoWidget) -> None:
        """Show the decoded picture in ``widget`` (no-op for a headless engine)."""


_STATUS_KEYS = {
    "InvalidMedia": "player_status_invalid",
    "NoMedia": "player_status_no_media",
    "LoadingMedia": "player_status_loading",
    "LoadedMedia": "player_status_loaded",
    "BufferedMedia": "player_status_ready",
    "BufferingMedia": "player_status_buffering",
    "StalledMedia": "player_status_stalled",
}


def _status_text(status) -> str:
    """MediaStatus -> words a user can act on (enum lookup by name, not by int)."""
    name = getattr(status, "name", None) or str(status)
    key = _STATUS_KEYS.get(name)
    return tr(key) if key else name.lower()


class QtMultimediaEngine(MediaEngine):
    """Qt Multimedia (FFmpeg backend) player."""

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._player.setAudioOutput(self._audio)
        # The sink opens on whichever device is default at that moment and never revisits it,
        # so headphones plugged in after the window opened play into silence until the app
        # restarts. Naming the device makes what we bound observable, and watching the list
        # lets a running player follow the system default instead.
        self._audio.setDevice(QMediaDevices.defaultAudioOutput())
        self._devices = QMediaDevices(self)
        self._path: Optional[Path] = None
        self._player.positionChanged.connect(self.positionChanged.emit)
        self._player.durationChanged.connect(self.durationChanged.emit)
        self._player.mediaStatusChanged.connect(self._on_status)
        self._player.errorOccurred.connect(self._on_error)
        self._player.playbackStateChanged.connect(
            lambda state: self.playingChanged.emit(
                state == QMediaPlayer.PlayingState))
        self._devices.audioOutputsChanged.connect(self._on_audio_outputs_changed)

    # --- engine API ----------------------------------------------------------

    def load(self, path: Path) -> None:
        self._path = Path(path)
        self.statusChanged.emit(tr("player_status_loading"))
        self._player.setSource(QUrl.fromLocalFile(str(self._path)))

    def play(self) -> None:
        if not self._player.source().toString():
            self.errorChanged.emit(
                tr("player_error_open", detail=tr("player_error_no_file")))
            return
        self._player.play()

    def pause(self) -> None:
        self._player.pause()

    def seek(self, milliseconds: int) -> None:
        duration = self._player.duration()
        target = max(0, int(milliseconds))
        if duration > 0:
            target = min(target, duration)
        self._player.setPosition(target)

    def set_volume(self, level: float) -> None:
        self._audio.setVolume(max(0.0, min(1.0, float(level))))

    def position(self) -> int:
        return int(self._player.position())

    def duration(self) -> int:
        return int(self._player.duration())

    def is_playing(self) -> bool:
        return self._player.playbackState() == QMediaPlayer.PlayingState

    def attach_video(self, widget: QVideoWidget) -> None:
        self._player.setVideoOutput(widget)

    # --- signals -------------------------------------------------------------

    def _on_status(self, status) -> None:
        if getattr(status, "name", "") == "InvalidMedia" and self._path:
            self.errorChanged.emit(
                tr("player_error_open",
                   detail=tr("player_error_undecodable", path=self._path,
                             backend="Qt Multimedia")))
        self.statusChanged.emit(_status_text(status))

    def _on_error(self, error: QMediaPlayer.Error) -> None:
        if error == QMediaPlayer.NoError:
            self.errorChanged.emit("")
            return
        detail = self._player.errorString() or str(error)
        self.errorChanged.emit(tr("player_error_open", detail=detail))

    def _on_audio_outputs_changed(self) -> None:
        """Re-bind the sink to the system default once it moves (plugging in headphones)."""
        target = QMediaDevices.defaultAudioOutput()
        if target.isNull() or target == self._audio.device():
            return
        self._audio.setDevice(target)


def clock(seconds: float) -> str:
    """Seconds to HH:MM:SS, the same clock the review documents use."""
    return format_clock(max(0.0, float(seconds)))


def window_label(start: float, end: float) -> Tuple[str, str]:
    return f"{clock(start)} ({start:.1f} s)", f"{clock(end)} ({end:.1f} s)"
