"""Subtitle architecture for the export stage -- designed now, honestly unavailable today.

The shape is what matters: a provider turns a candidate's transcript evidence plus a
clip window into cues, and every cue carries its own provenance and timestamp
granularity. That lets a real timestamped ASR or forced-alignment backend drop in later
without changing a widget.

What Phase 1 must never do is invent cue timings. The Qwen3-ASR backend in this project
produces **range-level** text: one block of prose for a range that can span hundreds of
seconds, with no word or segment timestamps. A range-level transcript is not a
subtitle-ready transcript, so ``RangeASRSubtitleProvider`` reports the situation instead
of spreading one block of text evenly across a clip and calling it a subtitle.

What it does allow is the block itself: the exporter's sidecar writes one cue per range,
timed by that range's own start and end clipped to the clip. Nobody has to pretend a
sentence began at 12.4 s when the only evidence says "somewhere inside 0-250 s".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

#: Granularity vocabulary, mirroring review.json's ``transcript_granularity``.
RANGE_LEVEL = "range-level"
TIMESTAMPED = "timestamped"

NOT_REQUIRED = "none"
BURN_IN = "burn_in"
SIDECAR_SRT = "srt"
SIDECAR_ASS = "ass"

#: Cue timings that could not be derived from the available evidence.
UNAVAILABLE_TIMESTAMPS = (
    "Subtitle generation requires timestamped ASR or forced alignment: this candidate's "
    "transcript is {granularity} text covering {ranges}, which carries no per-cue timing, "
    "so it cannot be aligned inside a {duration} s clip."
)
UNAVAILABLE_NO_TRANSCRIPT = ("No transcript covers this candidate, so there is no subtitle "
                             "source at all.")


class SubtitleError(ValueError):
    """A subtitle request the provider layer refuses to guess its way through."""


@dataclass(frozen=True)
class SubtitleCue:
    """One cue. ``start``/``end`` are source-relative until made clip-relative."""

    start: float
    end: float
    text: str
    granularity: str = TIMESTAMPED
    confidence: Optional[float] = None
    provenance: Optional[str] = None

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise SubtitleError(f"cue ends before it starts: {self.start}-{self.end}")
        if not self.text.strip():
            raise SubtitleError("cue text is empty")

    def clip_relative(self, clip_start: float) -> "SubtitleCue":
        """Move onto the clip's own clock: source 4882 s in a clip starting 4870 s is 12 s."""
        from .intervals import source_to_clip

        return SubtitleCue(
            start=round(source_to_clip(self.start, clip_start), 3),
            end=round(source_to_clip(self.end, clip_start), 3),
            text=self.text,
            granularity=self.granularity,
            confidence=self.confidence,
            provenance=self.provenance,
        )


@dataclass(frozen=True)
class SubtitlePlan:
    """What a provider can do for one candidate -- availability, not a fake preview."""

    provider: str
    available: bool
    reason: str
    cues: List[SubtitleCue]
    granularity: Optional[str] = None
    transcript_ref: Optional[str] = None

    @property
    def cue_count(self) -> int:
        return len(self.cues)


class SubtitleProvider(ABC):
    """Contract the export stage codes against."""

    name = "abstract"

    @abstractmethod
    def plan(self, transcript_source: Optional[Dict[str, Any]], clip_start: float,
             clip_end: float) -> SubtitlePlan:
        raise NotImplementedError


class NoSubtitleProvider(SubtitleProvider):
    """Subtitles are switched off for this export."""

    name = "none"

    def plan(self, transcript_source: Optional[Dict[str, Any]], clip_start: float,
             clip_end: float) -> SubtitlePlan:
        return SubtitlePlan(provider=self.name, available=False,
                            reason="Subtitles are disabled for this export.",
                            cues=[])


class RangeASRSubtitleProvider(SubtitleProvider):
    """The current backend: range-level text, therefore no cue timings to offer."""

    name = "asr-range"

    def plan(self, transcript_source: Optional[Dict[str, Any]], clip_start: float,
             clip_end: float) -> SubtitlePlan:
        if not transcript_source:
            return SubtitlePlan(provider=self.name, available=False,
                                reason=UNAVAILABLE_NO_TRANSCRIPT, cues=[])
        ranges = transcript_source.get("source_ranges") or []
        label = ", ".join(f'{r.get("start")}–{r.get("end")} s' for r in ranges) or "unknown"
        granularity = str(transcript_source.get("granularity") or RANGE_LEVEL)
        ref = transcript_source.get("transcript_id") or transcript_source.get("ref")
        if granularity != RANGE_LEVEL:
            return SubtitlePlan(
                provider=self.name, available=False,
                reason=f"Transcript granularity {granularity!r} is not handled by this "
                       f"provider; only range-level text and timestamped alignment exist.",
                cues=[], granularity=granularity, transcript_ref=ref)
        return SubtitlePlan(
            provider=self.name, available=False,
            reason=UNAVAILABLE_TIMESTAMPS.format(
                granularity=granularity, ranges=label,
                duration=round(clip_end - clip_start, 1)),
            cues=[], granularity=granularity, transcript_ref=ref)


class ForcedAlignSubtitleProvider(SubtitleProvider):
    """Future adapter: alignment over audio would produce real cue times. Not built yet.

    It exists so the export code can ask for it and get a truthful "not implemented"
    rather than a plausible-looking track.
    """

    name = "forced-align"

    def plan(self, transcript_source: Optional[Dict[str, Any]], clip_start: float,
             clip_end: float) -> SubtitlePlan:
        return SubtitlePlan(
            provider=self.name, available=False,
            reason="Forced alignment is not implemented in Phase 1; it needs a "
                   "timestamped ASR or an aligner before any cue time is trustworthy.",
            cues=[], granularity=None)


PROVIDERS = {cls.name: cls for cls in (NoSubtitleProvider, RangeASRSubtitleProvider,
                                      ForcedAlignSubtitleProvider)}


def build_provider(name: str) -> SubtitleProvider:
    try:
        return PROVIDERS[name]()
    except KeyError:
        raise SubtitleError(f"unknown subtitle provider {name!r} "
                            f"(available: {', '.join(sorted(PROVIDERS))})") from None


#: What the Settings/Export pages can offer, and what each one really writes. Anything the
#: exporter does not produce stays visibly unavailable -- a mode that saves nothing and says
#: nothing is worse than a mode that is not offered.
#:
#: ``SIDECAR_SRT`` is workable because ``app.export.clipper.generate_srt`` writes it from the
#: transcript file the review package names: one cue per ASR range, clipped to the clip, on the
#: clip's own clock. Those are the range's real start and end, not timings inferred from a
#: reading speed -- which is why a cue can be as long as the range it came from.
EXPORT_MODES: List[Tuple[str, str, bool, str]] = [
    (NOT_REQUIRED, "None", True, "No subtitle track is written."),
    (BURN_IN, "Burn into video", False,
     "The clipper writes sidecar files only; it has no second pass that draws text into "
     "the picture."),
    (SIDECAR_SRT, "External .srt", True,
     "One cue per ASR range, clipped to the clip: block timings, not per-sentence ones."),
    (SIDECAR_ASS, "External .ass", False,
     "No .ass writer exists; the same cues are only available as .srt."),
]


def supported_modes() -> List[Tuple[str, str, bool, str]]:
    return list(EXPORT_MODES)
