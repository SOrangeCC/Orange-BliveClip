"""M5 FFmpeg clip extraction (video + audio).

Reuses the project's established FFmpeg patterns from ``app.asr.audio``:
  - ``ffmpeg_available`` check
  - atomic temp-file write + os.replace
  - stderr capture on failure
  - ``-ss`` before ``-i`` for fast+accurate seek
  - ``-t`` for duration, not ``-to``

The arg builder is video-oriented (not audio-only like M3B), so it lives here
rather than modifying the frozen M3B module.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

#: Windows gives a console child of a console-less parent (the packaged GUI) a black window of
#: its own. This changes only how the process is spawned, never what it is asked to do.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ffmpeg_available(ffmpeg: str = "ffmpeg") -> bool:
    return shutil.which(ffmpeg) is not None


def ffprobe_duration(video: Path, ffprobe: str = "ffprobe") -> Optional[float]:
    """Probe the video duration via ffprobe. Returns None on failure."""
    args = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video),
    ]
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
            creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            return None
        out = proc.stdout.decode("utf-8", "replace").strip()
        return float(out)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def build_clip_ffmpeg_args(
    video: Path,
    start: float,
    end: float,
    out_path: Path,
    mode: str = "copy",
    ffmpeg: str = "ffmpeg",
    output_format: Optional[str] = None,
) -> List[str]:
    """Build ffmpeg args for a video clip.

    ``mode`` = ``"copy"`` (default) or ``"reencode"``.
    ``output_format`` forces the muxer via ``-f``; needed when the output
    filename's extension is not a format ffmpeg recognizes (e.g. the atomic
    ``.tmp.part`` temp name).
    """
    duration = round(end - start, 3)
    if duration <= 0:
        raise ValueError(f"non-positive duration: {duration}")

    args: List[str] = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-ss", f"{start}",
        "-i", str(video),
        "-t", f"{duration}",
    ]

    if mode == "copy":
        args += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    elif mode == "reencode":
        args += ["-c:v", "libx264", "-c:a", "aac"]
    else:
        raise ValueError(f"unsupported mode: {mode}")

    if output_format:
        args += ["-f", output_format]
    args.append(str(out_path))
    return args


def extract_clip(
    video: Path,
    start: float,
    end: float,
    out_path: Path,
    mode: str = "copy",
    ffmpeg: str = "ffmpeg",
) -> None:
    """Extract one clip atomically.

    Raises ``RuntimeError`` on FFmpeg failure.
    The source video is never modified.
    """
    if start < 0:
        raise ValueError(f"negative start: {start}")
    if end <= start:
        raise ValueError(f"end <= start: {end} <= {start}")

    tmp = out_path.with_suffix(out_path.suffix + ".tmp.part")
    # ffmpeg infers the muxer from the output extension; ".tmp.part" is not a
    # known format, so force it to match the final file's extension.
    fmt = out_path.suffix.lstrip(".") or None
    args = build_clip_ffmpeg_args(video, start, end, tmp, mode=mode, ffmpeg=ffmpeg,
                                  output_format=fmt)
    logger.info("extracting %s [%.3f-%.3f] -> %s", video, start, end, out_path)
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=300.0,
            creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace")
            raise RuntimeError(f"ffmpeg exit {proc.returncode}: {err[-500:]}")
        if not tmp.exists():
            raise RuntimeError("ffmpeg completed but output file missing")
        os.replace(str(tmp), str(out_path))
    except Exception:
        # Cleanup temp on any failure.
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
