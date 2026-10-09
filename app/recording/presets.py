"""Segment length: the choices the UI shows, and the number the recorder is given.

The GUI speaks in presets ("20 minutes", "Custom..."); :class:`RecordingJob` and the
backend speak in seconds. This module is the only place that knows both, so a settings
string can never reach FFmpeg's ``-segment_time`` by accident.

Validation is strict on purpose: a typo in a segment length should be a message next to
the field, not a recording that silently splits every 0.05 seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

#: The fixed choices a settings page shows, plus "Custom" for anything else.
PRESET_MINUTES: Tuple[float, ...] = (10.0, 20.0, 30.0)
DEFAULT_PRESET_MINUTES = 20.0

#: Outside this range a "segment" stops being a segment: below it the keyframe-aligned
#: split makes files shorter than the recording overhead; above it one lost open file is
#: too much footage.
MIN_SEGMENT_MINUTES = 1.0
MAX_SEGMENT_MINUTES = 240.0

CUSTOM_KEY = "custom"
CUSTOM_LABEL = "Custom..."


class PresetError(ValueError):
    """A segment length the recorder will not accept."""


@dataclass(frozen=True)
class SegmentPreset:
    """One entry of the segment-length choice."""

    key: str
    label: str
    minutes: Optional[float] = None

    @property
    def is_custom(self) -> bool:
        return self.minutes is None

    @property
    def seconds(self) -> float:
        if self.minutes is None:
            raise PresetError(f"{self.key!r} is a placeholder: a custom length needs "
                              f"a number of minutes")
        return minutes_to_seconds(self.minutes)


def _presets(minutes: Iterable[float]) -> Tuple[SegmentPreset, ...]:
    return tuple(SegmentPreset(key=f"{value:g}m", label=f"{value:g} minutes",
                               minutes=float(value)) for value in minutes)


PRESETS: Tuple[SegmentPreset, ...] = _presets(PRESET_MINUTES)
CUSTOM = SegmentPreset(key=CUSTOM_KEY, label=CUSTOM_LABEL, minutes=None)


def choices() -> Tuple[SegmentPreset, ...]:
    """The presets a settings page should offer, custom last."""
    return PRESETS + (CUSTOM,)


def preset_for(value: Any) -> SegmentPreset:
    """Find the preset for a key, a label, or a number of minutes."""
    if isinstance(value, SegmentPreset):
        return value
    text = str(value).strip().lower()
    for preset in choices():
        if text in (preset.key.lower(), preset.label.lower()):
            return preset
    minutes = minutes_to_seconds(value)
    for preset in PRESETS:
        if preset.minutes == minutes:
            # A number that happens to be a listed preset is that preset, not a custom
            # length: the settings page stores a key and must read back as a choice.
            return preset
    return SegmentPreset(key=CUSTOM_KEY, label=f"{minutes:g} minutes", minutes=minutes)


def minutes_to_seconds(value: Any) -> float:
    """Normalize any accepted spelling of a length to **minutes**, or raise.

    Accepts a number of minutes, a numeric string, a preset key (``"20m"``) or a preset
    label (``"20 minutes"``). Everything downstream gets minutes, then seconds.
    """
    if value is None:
        raise PresetError("no segment length given")
    if isinstance(value, SegmentPreset):
        if value.minutes is None:
            raise PresetError(f"preset {value.key!r} carries no length")
        return float(value.minutes)
    if isinstance(value, bool):
        raise PresetError(f"segment length must be a number of minutes, got {value!r}")
    if isinstance(value, (int, float)):
        minutes = float(value)
    else:
        text = str(value).strip().lower()
        if not text:
            raise PresetError("no segment length given")
        for preset in choices():
            if text in (preset.key.lower(), preset.label.lower()):
                if preset.minutes is None:
                    raise PresetError("a custom segment length needs a number of minutes")
                return float(preset.minutes)
        trimmed = text.replace("minutes", "").replace("minute", "").replace("m", "").strip()
        try:
            minutes = float(trimmed)
        except ValueError:
            raise PresetError(f"segment length must be a number of minutes, got {value!r}") from None
    if math.isnan(minutes) or math.isinf(minutes):
        raise PresetError(f"segment length must be finite, got {value!r}")
    if minutes < MIN_SEGMENT_MINUTES:
        raise PresetError(f"segment length must be at least "
                          f"{MIN_SEGMENT_MINUTES:g} minute(s), got {minutes:g}")
    if minutes > MAX_SEGMENT_MINUTES:
        raise PresetError(f"segment length must be at most "
                          f"{MAX_SEGMENT_MINUTES:g} minute(s), got {minutes:g}")
    return minutes


def seconds_for(value: Any) -> float:
    """The normalized duration handed to the recording backend, in seconds."""
    return round(minutes_to_seconds(value) * 60.0, 3)


def default_seconds() -> float:
    return seconds_for(DEFAULT_PRESET_MINUTES)


def describe(value: Any) -> str:
    """A short, safe rendering for a log line or a label."""
    seconds = seconds_for(value)
    return f"{seconds / 60.0:g} minute(s) ({seconds:g} s)"
