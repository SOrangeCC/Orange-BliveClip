"""Premiere export job running on the existing JobRunner architecture.

This wraps the interchange generation in a Job so it is non-blocking, cancellable, and
reports progress through the same event vocabulary the rest of the application uses.
Both formats V0.9 writes are reachable from here: OTIO JSON (``kind="otio"``) and
FCPXML (``kind="fcpxml"``), which differ only in the writer they call.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from ..gui.core.jobs import Job, JobContext
from ..gui.core.review_store import ReviewPackage
from .fcpxml import generate_fcpxml
from .premiere import PremiereExportStatus, generate_otio

#: Interchange formats this job can produce, keyed the way the GUI's combo names them.
INTERCHANGE_KINDS = {"otio": generate_otio, "fcpxml": generate_fcpxml}

logger = logging.getLogger(__name__)


class PremiereExportJob(Job):
    """Export selected review items as an OTIO file for Premiere Pro import.

    This job runs on the shared JobRunner and generates the OTIO file in one shot
    (not cancellable mid-generation since it's fast). It reports completion/failure
    through the event system.
    """

    name = "export-premiere"

    def __init__(
        self,
        package: ReviewPackage,
        manifest_path: Path,
        output_path: Path,
        *,
        kind: str = "otio",
    ) -> None:
        if kind not in INTERCHANGE_KINDS:
            raise ValueError(f"unknown interchange format {kind!r}; "
                             f"expected one of {sorted(INTERCHANGE_KINDS)}")
        self.package = package
        self.manifest_path = manifest_path
        self.output_path = output_path
        self.kind = kind
        self._status = PremiereExportStatus()

    def start(self, ctx: JobContext) -> Dict[str, Any]:
        """Start the Premiere export job."""
        self._status.state = "starting"
        self._status.total_clips = len([
            item for item in self.package.items
            if item.status in ("selected", "maybe")
        ])
        return self._status.__dict__

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        """Execute the export. Called by the JobRunner on a worker thread."""
        # The runner only ever calls run(), so the count cannot be left to start(): a job
        # that reports zero total clips is a job whose progress line can never fill up.
        self._status.total_clips = len([
            item for item in self.package.items
            if item.status in ("selected", "maybe")
        ])
        ctx.log(f"generating {self.kind.upper()} file for {self._status.total_clips} clip(s)")
        self._status.state = "exporting"

        try:
            output_path = INTERCHANGE_KINDS[self.kind](
                self.package,
                self.manifest_path,
                self.output_path,
            )
            self._status.completed_clips = self._status.total_clips
            self._status.output_path = output_path
            self._status.state = "completed"
            ctx.log(f"{self.kind.upper()} file written: {output_path}")
            ctx.progress(1.0)

        except Exception as e:
            logger.error("failed to generate %s: %s", self.kind, e)
            self._status.state = "failed"
            self._status.error = str(e)
            raise

        return self._status.__dict__

    def cancel(self) -> None:
        """Request cancellation."""
        self._status.state = "cancelled"

    def status(self) -> Dict[str, Any]:
        """Current export status."""
        return self._status.__dict__
