"""Tests for the segment-length presets (``app.recording.presets``).

The point of these tests is the boundary: a preset label or key is a UI thing, and the only
thing that may cross into the recording layer is a normalized number of seconds.
"""

from __future__ import annotations

import math

import pytest

from app.recording.backends import DEFAULT_SEGMENT_SECONDS
from app.recording.presets import (CUSTOM, DEFAULT_PRESET_MINUTES, MAX_SEGMENT_MINUTES,
                                   MIN_SEGMENT_MINUTES, PRESETS, PresetError, choices,
                                   describe, minutes_to_seconds, preset_for, seconds_for)


def test_the_choices_are_ten_twenty_thirty_plus_custom():
    assert [p.key for p in choices()] == ["10m", "20m", "30m", "custom"]
    assert [p.minutes for p in choices()] == [10.0, 20.0, 30.0, None]
    assert choices()[-1] is CUSTOM


def test_twenty_minutes_is_the_default_and_matches_the_backend_default():
    assert DEFAULT_PRESET_MINUTES == 20.0
    assert seconds_for(DEFAULT_PRESET_MINUTES) == 1200.0 == DEFAULT_SEGMENT_SECONDS


@pytest.mark.parametrize("value,seconds", [
    (10, 600.0),
    (20.0, 1200.0),
    ("30", 1800.0),
    ("10m", 600.0),
    ("30 minutes", 1800.0),
    ("20 Minutes", 1200.0),
    (7.5, 450.0),
])
def test_every_spelling_normalizes_to_seconds(value, seconds):
    assert seconds_for(value) == seconds


def test_a_preset_object_is_accepted_directly():
    assert seconds_for(PRESETS[0]) == 600.0
    assert preset_for(PRESETS[1]) is PRESETS[1]


def test_preset_for_names_a_custom_length_as_custom():
    preset = preset_for(45)
    assert (preset.key, preset.minutes, preset.label) == ("custom", 45.0, "45 minutes")
    assert preset.is_custom is False        # "custom" here means "not one of the three"


def test_custom_never_stands_for_a_number_on_its_own():
    with pytest.raises(PresetError):
        seconds_for("custom")
    with pytest.raises(PresetError):
        _ = CUSTOM.seconds


@pytest.mark.parametrize("value", ["", None, "abc", "20 bananas", {}, [],
                                   MIN_SEGMENT_MINUTES / 2, 0, -10,
                                   MAX_SEGMENT_MINUTES * 2,
                                   float("nan"), float("inf")])
def test_invalid_lengths_are_rejected(value):
    with pytest.raises(PresetError):
        seconds_for(value)


def test_true_is_not_the_number_one():
    # bool is an int subclass; a checkbox must never silently become a one-minute segment.
    assert minutes_to_seconds(1) == MIN_SEGMENT_MINUTES
    with pytest.raises(PresetError):
        minutes_to_seconds(True)


def test_the_range_is_inclusive_at_both_ends():
    assert seconds_for(MIN_SEGMENT_MINUTES) == 60.0
    assert seconds_for(MAX_SEGMENT_MINUTES) == 14400.0


def test_seconds_are_never_floating_point_noise():
    assert repr(seconds_for(7.5)) == "450.0"
    assert math.isclose(seconds_for(0.25 * 40), 600.0)


def test_describe_shows_both_units():
    assert describe("20m") == "20 minute(s) (1200 s)"
    assert describe(10).endswith("(600 s)")
