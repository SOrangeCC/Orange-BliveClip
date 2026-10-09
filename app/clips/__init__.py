"""M5: highlight clip generation.

Re-exports the public surface used by the CLI and tests.
"""

from __future__ import annotations

from .extract import build_clip_ffmpeg_args, extract_clip, ffmpeg_available, ffprobe_duration
from .manifest import clips_manifest_path, read_manifest, write_manifest
from .plan import ClipPlan, clip_filename, plan_clips
from .pipeline import run_clips

__all__ = [
    "ClipPlan",
    "clip_filename",
    "plan_clips",
    "extract_clip",
    "build_clip_ffmpeg_args",
    "ffmpeg_available",
    "ffprobe_duration",
    "clips_manifest_path",
    "read_manifest",
    "write_manifest",
    "run_clips",
]
