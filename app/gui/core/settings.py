"""Application settings: the sections a user recognizes, stored as one JSON file.

Settings are preferences, not pipeline state. Phase 1 records what the user wants
(media paths, subtitle intent, export folder) and the pages refuse any option the
engine cannot honour yet, rather than accepting it and doing nothing.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ...storage import fsutil
from ...recording.presets import DEFAULT_PRESET_MINUTES, preset_for
from .subtitles import NOT_REQUIRED, PROVIDERS, supported_modes

SETTINGS_FILENAME = "settings.json"

SECTION_LABELS: Tuple[Tuple[str, str], ...] = (
    ("general", "General"),
    ("recording", "Recording"),
    ("media", "Media"),
    ("asr", "ASR"),
    ("subtitles", "Subtitles"),
)

DEFAULTS: Dict[str, Dict[str, Any]] = {
    "general": {
        "recent_projects": [],
        "show_internal_stages": False,
        "ui_language": "zh_CN",  # i18n language code (zh_CN or en_US)
        "theme": "light",        # light, dark, or auto (follow the system)
    },
    "recording": {
        # Where a session folder is created when the page does not name one. None means
        # "<project folder>/recordings", decided by the page, not stored here.
        "root": None,
        # A preset key from :mod:`app.recording.presets`; the recorder is given seconds.
        "segment": preset_for(DEFAULT_PRESET_MINUTES).key,
        # A pasted Bilibili cookie, which is what lets the live danmaku collector ask the
        # official endpoint for a chat token. Empty means the anonymous route below is used.
        # It is a login credential: stored here, never in a session folder, never in a log.
        "danmaku_cookie": "",
        # Whether a third-party worker may be asked for that token when no cookie is set. It
        # is an undocumented endpoint belonging to somebody else, so it is a switch, not a
        # certainty -- switching it off with no cookie means a session records without chat.
        "danmaku_worker": True,
    },
    "media": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffprobe",
        "seek_step_seconds": 1.0,
        "nudge_step_seconds": 5.0,
        "volume": 0.8,
    },
    "review": {
        #: The width of one row in a session-wide table. Deliberately not on the Settings page:
        #: a different width cuts a different table, and a table a person already decided on
        #: refuses to be replaced by one whose rows mean something else. Advanced preference.
        "cell_seconds": 60.0,
    },
    "asr": {
        "backend": "qwen3-asr",
        "model_path": None,
        # Which device the ASR child is told to use. "cpu" is what has actually been run on this
        # machine; "cuda" is offered because the runtime can, and the run reports what it got.
        "device": "cpu",
        # python.exe of the torch environment, when it is not the one shipped beside the app.
        "runtime_path": None,
        "granularity": "range-level",
    },
    "subtitles": {
        "enabled": False,
        "mode": NOT_REQUIRED,
        "language": "zh",
        "provider": "asr-range",
    },
}


class SettingsError(ValueError):
    """A setting the application will not accept."""


def _defaults() -> Dict[str, Dict[str, Any]]:
    return {section: dict(values) for section, values in DEFAULTS.items()}


@dataclass
class Settings:
    """Sectioned preference store."""

    sections: Dict[str, Dict[str, Any]] = field(default_factory=_defaults)

    def get(self, section: str, key: str) -> Any:
        return self.sections[section][key]

    def set(self, section: str, key: str, value: Any) -> None:
        if section not in self.sections:
            raise SettingsError(f"unknown settings section {section!r}")
        if key not in self.sections[section]:
            raise SettingsError(f"unknown {section} setting {key!r}")
        self.sections[section][key] = value

    # --- subtitles: refuse to look supported when they are not ----------------

    def subtitle_mode_state(self) -> Tuple[str, str, bool, str]:
        """(mode, label, workable, why) for the currently requested subtitle mode."""
        mode = str(self.get("subtitles", "mode"))
        states = {entry[0]: entry for entry in supported_modes()}
        if mode not in states:
            return (mode, mode, False, f"Unknown subtitle mode {mode!r}.")
        entry = states[mode]
        if self.get("subtitles", "enabled") and mode == NOT_REQUIRED:
            return (mode, entry[1], False,
                    "Subtitles are switched on but the mode is 'None'; choose a mode.")
        return entry

    def provider(self):
        """The subtitle provider this configuration asks for."""
        from .subtitles import build_provider

        return build_provider(str(self.get("subtitles", "provider")))

    def known_providers(self) -> Tuple[str, ...]:
        return tuple(sorted(PROVIDERS))

    # --- danmaku: what the collector may ask for ------------------------------

    def api_settings(self):
        """The pipeline's :class:`~app.config.settings.Settings`, with these choices applied.

        A bridge rather than one shared object: the API Settings is a dataclass of endpoint
        defaults that M1 reads, this store is a JSON preference document a person edits, and the
        recorder and the collector are built in different places. Only the two danmaku settings
        travel, because they are the only ones a person has an opinion about.
        """
        from ...config.settings import Settings as ApiSettings

        return ApiSettings(
            bilibili_cookie=str(self.get("recording", "danmaku_cookie") or "").strip(),
            danmaku_conn_worker_allowed=bool(self.get("recording", "danmaku_worker")))

    # --- round-tripping -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": "1.0",
                **{section: dict(values) for section, values in self.sections.items()}}

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "Settings":
        merged = _defaults()
        for section, values in (raw or {}).items():
            if section in merged and isinstance(values, dict):
                for key, value in values.items():
                    if key in merged[section]:
                        merged[section][key] = value
        return cls(sections=merged)


def app_folder() -> Optional[Path]:
    """The folder a packaged build was installed in, or None when running from source.

    Source runs report None on purpose: the repository has no ffmpeg beside ``python.exe``, so
    there is nothing bundled to prefer.
    """
    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent


def bundled_tool(name: str, root: Optional[Path] = None) -> Optional[str]:
    """The path of ``name`` shipped inside the package, or None if it is not there.

    ``shutil.which`` looks in the current directory on Windows, so a packaged build started by
    double-click finds its own ffmpeg only because its working directory happens to be its own
    folder. Start the same exe from a shortcut with another "start in" folder, or from a shell
    elsewhere, and that accident disappears: the tool is missing, or a different machine-wide
    ffmpeg answers instead. Naming the copy we shipped removes the dependence.
    """
    folder = app_folder() if root is None else Path(root)
    if folder is None:
        return None
    for candidate in (folder / f"{name}.exe", folder / name):
        if candidate.is_file():
            return str(candidate)
    return None


def media_command(settings: "Settings", key: str,
                  root: Optional[Path] = None) -> str:
    """What to actually run for a ``media`` setting: a bundled copy beats a bare name.

    Only the untouched default word triggers it. A value with a directory in it is a path
    somebody chose -- ``D:\\ffmpeg\\bin\\ffmpeg.exe`` has ``ffmpeg.exe`` for a basename too, and
    swapping that for our copy would silently override the choice they made.
    """
    value = str(settings.get("media", key) or key).strip()
    if value.lower() in {key, f"{key}.exe"}:
        return bundled_tool(key, root) or value
    return value


def settings_path(root: Path) -> Path:
    return Path(root) / ".blive-gui" / SETTINGS_FILENAME


def load_settings(path: Path) -> Settings:
    p = Path(path)
    if not p.exists():
        return Settings()
    try:
        return Settings.from_dict(fsutil.read_json_dict(p))
    except (ValueError, OSError):
        return Settings()


def save_settings(settings: Settings, path: Path) -> Path:
    out = Path(path)
    fsutil.write_json(out, settings.to_dict())
    return out
