"""M6: end-to-end highlight pipeline orchestration.

Thin layer over the frozen milestones -- see ``docs/M6.md``. Public surface:

* :func:`run_pipeline` -- execute (or plan, with ``dry_run=True``) the stage graph.
* :data:`STAGE_NAMES` -- the ordered stage registry.
* :func:`pipeline_status_path` -- where a run writes ``pipeline.json``.
"""

from .runner import InvalidRequest, resolve_range, run_pipeline
from .stages import EXECUTORS, STAGE_NAMES, StageContext, plan_stage
from .status import pipeline_status_path, read_state

__all__ = [
    "EXECUTORS",
    "InvalidRequest",
    "STAGE_NAMES",
    "StageContext",
    "pipeline_status_path",
    "plan_stage",
    "read_state",
    "resolve_range",
    "run_pipeline",
]
