"""Export job: runs clip export on the existing JobRunner architecture.

This module wraps the clipper functions in a Job so export is non-blocking,
cancellable, and reports progress through the same event vocabulary the rest
of the application uses.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..gui.core.jobs import Job, JobCancelled, JobContext
from ..gui.core.review_store import ReviewPackage
from .clipper import (
    ClipSpec,
    ExportStatus,
    build_clip_specs,
    export_clip,
    generate_srt,
)

logger = logging.getLogger(__name__)


class ExportJob(Job):
    """Export selected review items as video clips.

    This job runs on the shared JobRunner and exports clips one at a time,
    reporting progress after each clip completes. It is cancellable between
    clips (not mid-clip, since FFmpeg cannot be safely interrupted without
    corrupting the output).
    """

    name = "export-clips"

    def __init__(
        self,
        package: ReviewPackage,
        manifest_path: Path,
        output_dir: Path,
        *,
        subtitle_mode: str = "srt",
        ffmpeg: str = "ffmpeg",
    ) -> None:
        self.package = package
        self.manifest_path = manifest_path
        self.output_dir = output_dir
        self.subtitle_mode = subtitle_mode
        self.ffmpeg = ffmpeg
        self._status = ExportStatus()

    def start(self, ctx: JobContext) -> Dict[str, Any]:
        """Start the export job. Returns initial status."""
        self._status.state = "starting"
        self._status.total_clips = len([
            item for item in self.package.items
            if item.status in ("selected", "maybe")
        ])
        return self._status.__dict__

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        """Execute the export. Called by the JobRunner on a worker thread."""
        ctx.log(f"starting export of {self._status.total_clips} clip(s)")
        self._status.state = "exporting"

        # Generate SRT files first (if requested)
        if self.subtitle_mode == "srt":
            ctx.log("generating subtitle files from ASR evidence")
            srt_files = generate_srt(self.package, self.manifest_path, self.output_dir)
            ctx.log(f"generated {len(srt_files)} subtitle file(s)")

        # Build clip specifications
        try:
            specs = build_clip_specs(
                self.package,
                self.manifest_path,
                self.output_dir,
                subtitle_mode=self.subtitle_mode,
            )
        except Exception as e:
            self._status.state = "failed"
            self._status.error = f"failed to build clip specs: {e}"
            raise

        if not specs:
            self._status.state = "completed"
            ctx.log("no clips to export")
            return self._status.__dict__

        self._status.total_clips = len(specs)

        # Export each clip
        for i, spec in enumerate(specs, 1):
            ctx.check_cancelled()

            self._status.current_clip = spec.name
            self._status.current_progress = 0.0
            ctx.log(f"exporting clip {i}/{len(specs)}: {spec.name}")

            try:
                output_path = export_clip(spec, ffmpeg=self.ffmpeg)
                self._status.completed_clips = i
                self._status.current_progress = 1.0
                self._status.output_paths.append(output_path)
                ctx.log(f"exported {spec.name} → {output_path}")

                # Report progress
                progress = i / len(specs)
                ctx.progress(progress)

            except Exception as e:
                logger.error("failed to export %s: %s", spec.name, e)
                self._status.error = f"clip {spec.name}: {e}"
                # Continue with remaining clips rather than aborting all
                ctx.log(f"skipping failed clip {spec.name}, continuing...")

        self._status.state = "completed"
        ctx.log(
            f"export completed: {self._status.completed_clips}/{self._status.total_clips} "
            f"clip(s) exported"
        )
        return self._status.__dict__

    def cancel(self) -> None:
        """Request cancellation. The job will stop between clips."""
        self._status.state = "cancelled"

    def status(self) -> Dict[str, Any]:
        """Current export status."""
        return self._status.__dict__
