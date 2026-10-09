"""The ASR runtime: the second interpreter the packaged app hands transcription to.

Qwen3-ASR needs torch and a multi-gigabyte checkpoint. The GUI executable is a deliberately
torch-free build, so transcription runs in a separate Python that sits beside it, driven through
the same ``run-pipeline`` CLI the command line uses -- one route in, no parallel implementation.

Nothing here downloads. A missing runtime or a missing checkpoint is a refusal that names the
folders it looked at: the alternative is a silent multi-gigabyte fetch nobody asked for, on a
machine that may not have a network.

The child process is the only ASR code the GUI runs. It is given the app folder as its working
directory, because that is where ``app/`` sits -- unpacked beside the executable in a build, the
repository itself in development -- and the CLI resolves its artifacts from ``--out-dir``, which
stays the project's own ``data`` folder.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ...asr.qwen_backend import DEFAULT_MODEL_ID, MODEL_ENV_VAR
from ...recording.analysis import segment_key
from ...recording.manifest import load_manifest
from ...recording.session import timeline_of
from .jobs import Job, JobCancelled, JobContext

#: A Windows venv keeps its launcher beside its ``pyvenv.cfg``, so the layout is preserved.
RUNTIME_DIRNAME = "asr-runtime"
RUNTIME_RELATIVE = Path(RUNTIME_DIRNAME) / "Scripts" / "python.exe"

#: Where a build puts the checkpoint: ``<app>/models/<basename of the default id>``.
MODELS_DIRNAME = "models"
MODEL_DIRNAME = DEFAULT_MODEL_ID.rsplit("/", 1)[-1]

#: The stages that produce transcripts, and nothing past them. Re-ranking highlights is a
#: separate decision: the machine's ranks must stay the ones the reviewer already read.
ASR_FROM_STAGE = "asr-ranges"
ASR_TO_STAGE = "asr-transcribe"

#: What ``app.cli.main`` means by an exit code, in the words the GUI shows.
EXIT_MEANING = {
    0: "done",
    2: "a prerequisite artifact is missing",
    3: "a stage failed",
    4: "CUDA was asked for and this machine cannot provide it",
    130: "interrupted",
}

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class AsrRuntimeError(ValueError):
    """The runtime, the checkpoint, or the session is not in a state to transcribe."""


def app_root() -> Path:
    """The folder the app was started from: the executable's in a build, the repo otherwise."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def _runtime_search(explicit: Optional[str], root: Path) -> List[Path]:
    found: List[Path] = []
    if explicit:
        found.append(Path(explicit))
    found.append(root / RUNTIME_RELATIVE)
    if not getattr(sys, "frozen", False):
        found.append(root / ".venv-asr" / "Scripts" / "python.exe")
    return found


def resolve_runtime(explicit: Optional[str] = None,
                    root: Optional[Path] = None) -> Tuple[Optional[Path], Sequence[Path]]:
    """The first interpreter that exists, and every place it was looked for."""
    base = Path(root) if root is not None else app_root()
    search = _runtime_search(explicit, base)
    for candidate in search:
        if candidate.is_file():
            return candidate, search
    return None, search


def resolve_model(explicit: Optional[str] = None,
                  root: Optional[Path] = None) -> Tuple[Optional[Path], Sequence[Path]]:
    """A local checkpoint directory, or nothing.

    Only directories are accepted. A bare model id would be resolved by ``transformers`` against
    Hugging Face, which means a download -- and a job that starts a multi-gigabyte fetch the user
    never asked for is not something this module does quietly.
    """
    base = Path(root) if root is not None else app_root()
    search: List[Path] = []
    if explicit:
        search.append(Path(explicit))
    search.append(base / MODELS_DIRNAME / MODEL_DIRNAME)
    home = Path.home()
    if home != base:
        search.append(home / MODELS_DIRNAME / MODEL_DIRNAME)
    for candidate in search:
        if candidate.is_dir():
            return candidate, search
    return None, search


def build_command(runtime: Path, live_id: str, video: Path, out_dir: Path, *,
                  device: str = "cpu") -> List[str]:
    """The CLI call for one segment: transcribe it, change nothing else."""
    argv = [str(runtime), "-m", "app.cli.main", "run-pipeline",
            "--live-id", str(live_id),
            "--video", str(video),
            "--out-dir", str(out_dir),
            "--from-stage", ASR_FROM_STAGE,
            "--to-stage", ASR_TO_STAGE,
            "--asr-backend", "qwen3-asr",
            "--asr-device", str(device)]
    return argv


def child_env(model: Path, root: Path, base: Optional[Dict[str, str]] = None
              ) -> Dict[str, str]:
    """The child's environment: offline, UTF-8, and pointed at the local checkpoint."""
    env = dict(os.environ if base is None else base)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env[MODEL_ENV_VAR] = str(model)
    # The child imports the unfrozen ``app/`` tree that ships beside the executable. Without
    # this, the first transcription leaves ``__pycache__`` folders inside the installed package
    # -- files the release verification says the bundle must not gain.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # ffmpeg sits next to the executable; the child shells out to it to pull audio out.
    env["PATH"] = os.pathsep.join([str(root), env.get("PATH", "")])
    return env


# --- which segments need it ---------------------------------------------------------

@dataclass(frozen=True)
class AsrTarget:
    """One closed segment of a session, and what the runtime would find if it started there."""

    index: int
    key: str
    video: Path
    artifact_dir: Path
    analyzed: bool
    transcripts_exist: bool

    @property
    def has_candidates(self) -> bool:
        """What the range builder reads: the danmaku analysis has to have run first."""
        return (self.artifact_dir / "candidates.json").is_file()

    @property
    def ready(self) -> bool:
        return self.video.is_file() and self.analyzed and self.has_candidates

    @property
    def needs_run(self) -> bool:
        return self.ready and not self.transcripts_exist

    @property
    def skip_reason(self) -> str:
        """Why this segment is not on the work list, in the words a person can act on."""
        if not self.video.is_file():
            return "the segment file is not on disk"
        if not self.analyzed or not self.has_candidates:
            return "the danmaku analysis has not run for it yet"
        if self.transcripts_exist:
            return "already transcribed"
        return ""


def asr_targets(session_folder: Path, artifact_root: Path) -> List[AsrTarget]:
    """Every closed segment of a session, with the artifact folder the pipeline would write.

    Only closed segments appear: a row still being written has no verified end, so there is
    nothing to seek through.
    """
    manifest = load_manifest(Path(session_folder))
    timeline = timeline_of(manifest)
    analyzed = {s.index for s in manifest.segments if s.analysis_status == "analyzed"}
    targets: List[AsrTarget] = []
    for window in sorted(timeline.windows, key=lambda w: w.index):
        key = segment_key(manifest, window.index)
        media = window.path if window.path.is_absolute() else timeline.folder / window.path
        out_dir = Path(artifact_root) / "processed" / key
        targets.append(AsrTarget(
            index=window.index, key=key, video=media, artifact_dir=out_dir,
            analyzed=window.index in analyzed,
            transcripts_exist=(out_dir / "transcripts.jsonl").exists()))
    return targets


# --- the job ------------------------------------------------------------------------

Spawn = Callable[..., Any]


class SessionAsrJob(Job):
    """Transcribe one session's analyzed segments, one child process each.

    One process per segment rather than one for the session: the pipeline resumes per range inside
    a segment, a crash costs the segment it happened in, and "3 of 7 segments" is a progress line
    a person waiting for subtitles can actually use.
    """

    name = "asr-session"

    def __init__(self, session_folder: Path, artifact_root: Path, *, runtime: Path,
                 model: Path, device: str = "cpu", force: bool = False,
                 root: Optional[Path] = None, popen: Optional[Spawn] = None) -> None:
        self.session_folder = Path(session_folder)
        self.artifact_root = Path(artifact_root)
        self.runtime = Path(runtime)
        self.model = Path(model)
        self.device = str(device)
        self.force = bool(force)
        self.root = Path(root) if root is not None else app_root()
        self._popen = popen or subprocess.Popen
        self._process: Optional[Any] = None

    def plan(self) -> List[AsrTarget]:
        """The segments this job would start -- readable before any work begins."""
        targets = asr_targets(self.session_folder, self.artifact_root)
        if self.force:
            return [t for t in targets if t.ready]
        return [t for t in targets if t.needs_run]

    def skipped(self) -> List[AsrTarget]:
        """The segments left out of the plan, each with its reason."""
        planned = {t.index for t in self.plan()}
        return [t for t in asr_targets(self.session_folder, self.artifact_root)
                if t.index not in planned]

    def cancel(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def run(self, ctx: JobContext) -> Dict[str, Any]:
        if not (self.root / "app" / "cli" / "main.py").is_file():
            raise AsrRuntimeError(
                f"{self.root} has no app/ package for the runtime to run, so "
                f"`python -m app.cli.main` could not start there.")
        # Read the session once, before any work: a segment this run transcribes must not be
        # reported as "already transcribed" in the same run's own summary.
        all_targets = asr_targets(self.session_folder, self.artifact_root)
        keep = (lambda t: t.ready) if self.force else (lambda t: t.needs_run)
        targets = [t for t in all_targets if keep(t)]
        left_out = [t for t in all_targets if t.index not in {p.index for p in targets}]
        for target in left_out:
            ctx.log(f"segment {target.index} ({target.key}): {target.skip_reason}")
        if not targets:
            ctx.log("nothing to transcribe: a segment needs its media file, its danmaku "
                    "analysis, and no transcript already written")
            return {"segments": [], "transcribed": 0, "failed": 0,
                    "skipped": [{"index": t.index, "reason": t.skip_reason}
                                for t in left_out]}

        env = child_env(self.model, self.root)
        results: List[Dict[str, Any]] = []
        for position, target in enumerate(targets, 1):
            ctx.check_cancelled()
            ctx.progress((position - 1) / len(targets),
                         f"segment {target.index} of {len(targets)} ({target.key})")
            argv = build_command(self.runtime, target.key, target.video, self.artifact_root,
                                 device=self.device)
            if self.force:
                argv.append("--force")
            ctx.log("running: " + " ".join(argv[1:]))
            code = self._spawn_and_stream(argv, ctx, env)
            meaning = EXIT_MEANING.get(code, f"exit code {code}")
            results.append({"index": target.index, "key": target.key, "code": code,
                            "ok": code == 0, "message": meaning})
            if code != 0:
                raise AsrRuntimeError(f"segment {target.index} ({target.key}) stopped: {meaning}")
            ctx.progress(position / len(targets), f"segment {target.index} transcribed")

        return {"segments": results, "transcribed": len(results), "failed": 0,
                "device": self.device,
                "skipped": [{"index": t.index, "reason": t.skip_reason}
                            for t in left_out]}

    def _spawn_and_stream(self, argv: Sequence[str], ctx: JobContext,
                          env: Dict[str, str]) -> int:
        process = self._popen(list(argv), cwd=str(self.root), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              creationflags=_NO_WINDOW)
        self._process = process
        try:
            for line in (process.stdout or ()):
                ctx.check_cancelled()
                ctx.log(line.rstrip())
        finally:
            if process.poll() is None:
                process.terminate()
        code = process.wait()
        self._process = None
        if ctx.cancelled:
            raise JobCancelled(ctx.name)
        return int(code)


def resolve_for_session(settings: Any, session_folder: Path,
                        artifact_root: Path, *,
                        force: bool = False) -> Tuple[SessionAsrJob, List[AsrTarget]]:
    """Build the job a session's settings describe, refusing what it cannot run.

    The refusal names the folders it looked in: "ASR is not available" without a path is a
    message nobody can act on.
    """
    runtime, runtime_search = resolve_runtime(settings.get("asr", "runtime_path"))
    if runtime is None:
        raise AsrRuntimeError(
            "no ASR runtime found. Looked in: " + ", ".join(str(p) for p in runtime_search)
            + ". The runtime is the Python environment holding torch; set its python.exe under "
              "Settings -> ASR.")
    model, model_search = resolve_model(settings.get("asr", "model_path"))
    if model is None:
        raise AsrRuntimeError(
            f"no local checkpoint for {DEFAULT_MODEL_ID}. Looked in: "
            + ", ".join(str(p) for p in model_search)
            + ". This build never downloads a model, so point Settings -> ASR at the folder that "
              "already holds it.")
    job = SessionAsrJob(session_folder, artifact_root, runtime=runtime, model=model,
                        device=str(settings.get("asr", "device") or "cpu"),
                        force=force, root=app_root())
    return job, job.plan()
