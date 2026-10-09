"""Tests for :mod:`app.gui.core.asr_runtime` -- resolution, refusal, and a job with a fake child.

Nothing here starts torch, downloads a checkpoint, or runs the real CLI. What is under test is
the wiring between the GUI and a second interpreter: which folders get searched, what a refusal
says, the exact command and environment handed to the child, and how the job reports a child that
exited badly or was cancelled mid-segment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from app.asr.qwen_backend import MODEL_ENV_VAR
from app.gui.core import asr_runtime
from app.gui.core.asr_runtime import (
    ASR_FROM_STAGE,
    ASR_TO_STAGE,
    MODEL_DIRNAME,
    MODELS_DIRNAME,
    RUNTIME_RELATIVE,
    AsrRuntimeError,
    SessionAsrJob,
    asr_targets,
    build_command,
    child_env,
    resolve_for_session,
    resolve_model,
    resolve_runtime,
)
from app.gui.core.jobs import JobCancelled, JobContext
from app.gui.core.settings import Settings
from app.recording.analysis import segment_key
from app.recording.manifest import MANIFEST_NAME, RecordingManifest, Segment

ROOM = "90000001"
LIVE = "live-abc-123"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- fixtures ------------------------------------------------------------------------

@pytest.fixture
def app_dir(tmp_path: Path, monkeypatch) -> Path:
    """A build-shaped root: ``app/`` unpacked, a runtime beside it, a checkpoint too.

    ``Path.home`` is pointed at a folder that does not exist. The real home is where a
    developer's own checkpoint sits, and leaving it visible would make every "refused" test
    here pass or fail on the machine's contents rather than on the code.
    """
    root = tmp_path / "OrangeBliveClip"
    (root / "app" / "cli").mkdir(parents=True)
    (root / "app" / "cli" / "main.py").write_text("", encoding="utf-8")
    runtime = root / RUNTIME_RELATIVE
    runtime.parent.mkdir(parents=True)
    runtime.write_text("", encoding="utf-8")
    model = root / MODELS_DIRNAME / MODEL_DIRNAME
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "no-home"))
    # Resolution must not reach the real repository, where a developer's own .venv-asr lives.
    monkeypatch.setattr(asr_runtime, "app_root", lambda: root)
    return root


def _bare_root(tmp_path: Path, name: str) -> Path:
    """A root with no bundled runtime and no bundled checkpoint."""
    root = tmp_path / name
    root.mkdir(parents=True)
    return root


def _session(tmp_path: Path, rows: List[Dict[str, Any]]) -> Path:
    """A recording folder whose segments exist, each optionally analyzed.

    ``rows`` entries are ``{index, start, end, analyzed, media}``; ``media`` False leaves the
    file off disk, which is the state a deleted or not-yet-moved segment sits in.
    """
    folder = tmp_path / "recordings" / f"{ROOM}-20261005-221632"
    (folder / "segments").mkdir(parents=True)
    segments = []
    for row in rows:
        name = f"segments/segment_{row['index']:06d}.mp4"
        if row.get("media", True):
            (folder / name).write_text("not a video", encoding="utf-8")
        segments.append(Segment(
            index=row["index"], path=name, started_at=_now(), ended_at=_now(),
            duration_seconds=row["end"] - row["start"], status="complete",
            analysis_status="analyzed" if row.get("analyzed") else "unanalyzed",
            session_start=row["start"], session_end=row["end"],
            session_time_basis="measured"))
    RecordingManifest(path=folder / MANIFEST_NAME, room_id=ROOM, live_id=LIVE,
                      segment_seconds=60.0, started_at=_now(), media_started_at=_now(),
                      status="stopped", segments=segments).save()
    return folder


def _artifacts(artifact_root: Path, index: int, *,
               transcripts: Optional[List[Dict[str, Any]]] = None) -> Path:
    """The files a segment must already hold before the runtime can be asked about it."""
    out = artifact_root / "processed" / f"{LIVE}-seg{index:06d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text('{"candidates": []}', encoding="utf-8")
    if transcripts is not None:
        (out / "transcripts.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in transcripts),
            encoding="utf-8")
    return out


# --- resolve_runtime -----------------------------------------------------------------

def test_the_runtime_beside_the_app_needs_no_setting(app_dir: Path) -> None:
    found, search = resolve_runtime()
    assert found == app_dir / RUNTIME_RELATIVE
    assert found in list(search)


def test_an_explicit_runtime_wins_and_is_still_listed(app_dir: Path, tmp_path: Path) -> None:
    other = tmp_path / "my-env" / "Scripts" / "python.exe"
    other.parent.mkdir(parents=True)
    other.write_text("", encoding="utf-8")
    found, search = resolve_runtime(str(other))
    assert found == other
    assert list(search)[0] == other


def test_a_missing_runtime_is_refused_with_the_folders_it_checked(tmp_path: Path) -> None:
    empty = tmp_path / "nothing-here"
    empty.mkdir()
    found, search = resolve_runtime(root=empty)
    assert found is None
    assert str(empty / RUNTIME_RELATIVE) in ", ".join(str(p) for p in search)


def test_a_directory_where_the_launcher_belongs_is_not_a_runtime(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / RUNTIME_RELATIVE).parent.mkdir(parents=True)
    assert resolve_runtime(root=root)[0] is None


# --- resolve_model -------------------------------------------------------------------

def test_the_checkpoint_beside_the_app_is_the_default(app_dir: Path) -> None:
    found, search = resolve_model()
    assert found == app_dir / MODELS_DIRNAME / MODEL_DIRNAME
    assert found in list(search)


def test_a_bare_model_id_is_never_taken_as_a_local_checkpoint(app_dir: Path,
                                                              tmp_path: Path) -> None:
    """``Qwen/Qwen3-ASR-1.7B-hf`` is a Hugging Face id; honouring it would mean a gigabyte fetch."""
    empty = _bare_root(tmp_path, "no-bundle")
    found, search = resolve_model("Qwen/Qwen3-ASR-1.7B-hf", root=empty)
    assert found is None
    assert str(empty / MODELS_DIRNAME / MODEL_DIRNAME) in ", ".join(str(p) for p in search)


def test_a_file_is_not_a_checkpoint(app_dir: Path, tmp_path: Path) -> None:
    loose = tmp_path / "loose.json"
    loose.write_text("{}", encoding="utf-8")
    empty = _bare_root(tmp_path, "without-bundle")
    assert resolve_model(str(loose), root=empty)[0] is None


def test_a_checkpoint_in_the_users_home_models_is_found(app_dir: Path, tmp_path: Path,
                                                       monkeypatch) -> None:
    """The route a build takes when only the runtime is bundled and the weights already sit in
    the user's own ``~/models``: the second search entry, found without any setting."""
    home = tmp_path / "someone"
    (home / MODELS_DIRNAME / MODEL_DIRNAME).mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    found, search = resolve_model(root=_bare_root(tmp_path, "no-bundle-home"))
    assert found == home / MODELS_DIRNAME / MODEL_DIRNAME


# --- the child's command and environment ---------------------------------------------

def test_the_command_names_the_asr_slice_and_nothing_after_it(app_dir: Path) -> None:
    argv = build_command(app_dir / RUNTIME_RELATIVE, f"{LIVE}-seg000001",
                         Path("segments") / "segment_000001.mp4", app_dir / "data",
                         device="cpu")
    assert argv[0] == str(app_dir / RUNTIME_RELATIVE)
    assert argv[1:4] == ["-m", "app.cli.main", "run-pipeline"]
    assert argv[argv.index("--live-id") + 1] == f"{LIVE}-seg000001"
    assert argv[argv.index("--out-dir") + 1] == str(app_dir / "data")
    assert argv[argv.index("--from-stage") + 1] == ASR_FROM_STAGE
    assert argv[argv.index("--to-stage") + 1] == ASR_TO_STAGE
    assert argv[argv.index("--asr-backend") + 1] == "qwen3-asr"
    assert argv[argv.index("--asr-device") + 1] == "cpu"
    assert "--force" not in argv
    # Re-ranking highlights is a separate decision: the machine's ranks must stay the ones the
    # reviewer already read.
    assert "analyze-highlights" not in argv


def test_the_child_is_told_to_stay_offline_and_where_the_weights_are(app_dir: Path) -> None:
    env = child_env(app_dir / MODELS_DIRNAME / MODEL_DIRNAME, app_dir, base={"PATH": "/usr/bin"})
    assert env[MODEL_ENV_VAR] == str(app_dir / MODELS_DIRNAME / MODEL_DIRNAME)
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    # ffmpeg ships beside the executable; the child shells out to it for the audio.
    assert env["PATH"].startswith(str(app_dir))


def test_the_child_is_told_not_to_write_bytecode(app_dir: Path) -> None:
    env = child_env(app_dir / MODELS_DIRNAME / MODEL_DIRNAME, app_dir, base={})
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_a_real_child_leaves_no_pycache_in_the_package(tmp_path: Path) -> None:
    """The proof, with its own control: an interpreter asked politely writes nothing.

    The shipped package carries an unpacked ``app/`` for the ASR child to import, and release
    verification expects that tree to stay exactly as it was built. This is the one test here
    that starts a real interpreter -- no torch, no CLI, just an import.
    """
    root = tmp_path / "OrangeBliveClip"
    (root / "app").mkdir(parents=True)
    (root / "app" / "__init__.py").write_text("", encoding="utf-8")
    (root / "app" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    script = (f"import sys; sys.path.insert(0, {str(root)!r}); "
              f"import app.mod; print(app.mod.VALUE)")

    child = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                           env=child_env(tmp_path / "model", root, base=dict(os.environ)),
                           capture_output=True, text=True, check=True)
    assert child.stdout.strip() == "1"
    assert not list(root.rglob("__pycache__")), "the child wrote into the installed package"

    plain = dict(os.environ)
    plain.pop("PYTHONDONTWRITEBYTECODE", None)
    subprocess.run([sys.executable, "-c", script], cwd=str(root), env=plain,
                   capture_output=True, text=True, check=True)
    assert list(root.rglob("__pycache__")), "the control left nothing, so the check proves nil"


# --- which segments are work ---------------------------------------------------------

def test_targets_cover_every_closed_segment(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True},
                                 {"index": 1, "start": 60.0, "end": 120.0, "analyzed": False}])
    _artifacts(artifacts, 0)
    targets = asr_targets(folder, artifacts)
    assert [t.index for t in targets] == [0, 1]
    assert targets[0].key == f"{LIVE}-seg000000"
    assert targets[0].video == folder / "segments" / "segment_000000.mp4"
    assert targets[0].artifact_dir == artifacts / "processed" / f"{LIVE}-seg000000"
    assert targets[0].ready is True and targets[0].needs_run is True
    assert targets[0].skip_reason == ""
    assert targets[1].ready is False
    assert "danmaku analysis" in targets[1].skip_reason


def test_a_segment_already_transcribed_is_left_alone_unless_asked(tmp_path: Path,
                                                                  app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0, transcripts=[{"range_id": "r0", "start": 1.0, "end": 5.0,
                                           "text": "你好"}])
    target = asr_targets(folder, artifacts)[0]
    assert target.transcripts_exist is True
    assert target.needs_run is False
    assert target.skip_reason == "already transcribed"


def test_a_missing_media_file_is_reported_first(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True,
                                  "media": False}])
    _artifacts(artifacts, 0)
    assert "not on disk" in asr_targets(folder, artifacts)[0].skip_reason


# --- the job, with a fake child process ----------------------------------------------

class _FakeProcess:
    """A subprocess stand-in: yields its lines while alive, then reports the code it was given.

    The child counts as alive until its output actually runs out, which is what makes the
    job's ``finally: terminate()`` observable -- a fake that reported "exited" as soon as you
    asked for ``stdout`` could not tell a cleaned-up child from a left-behind one.
    """

    def __init__(self, lines: List[str], code: int, *, on_output=None) -> None:
        self._lines = list(lines)
        self._code = code
        self._on_output = on_output
        self.terminates = 0
        self._alive = True

    @property
    def stdout(self):
        if self._on_output is not None:
            self._on_output()
        yield from self._lines
        self._alive = False

    def poll(self) -> Optional[int]:
        return None if self._alive else self._code

    def terminate(self) -> None:
        self.terminates += 1
        self._alive = False

    def wait(self) -> int:
        return self._code


class _Spawn:
    """Records every child started, and answers with the process the test prepared."""

    def __init__(self, process: _FakeProcess) -> None:
        self.process = process
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append({"argv": list(argv), "kwargs": kwargs})
        return self.process


def _job(folder: Path, artifacts: Path, app_dir: Path, *, spawn: _Spawn,
         **kwargs: Any) -> SessionAsrJob:
    return SessionAsrJob(folder, artifacts, runtime=app_dir / RUNTIME_RELATIVE,
                         model=app_dir / MODELS_DIRNAME / MODEL_DIRNAME,
                         root=app_dir, popen=spawn, **kwargs)


def _ctx():
    events: List[Any] = []
    return JobContext(name=SessionAsrJob.name, _emit=events.append), events


def test_one_segment_one_child_and_a_summary(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True},
                                 {"index": 1, "start": 60.0, "end": 120.0, "analyzed": False}])
    _artifacts(artifacts, 0)
    spawn = _Spawn(_FakeProcess(["transcribing range 0-60", "wrote transcripts.jsonl"], 0))
    ctx, events = _ctx()
    result = _job(folder, artifacts, app_dir, spawn=spawn).run(ctx)

    assert result["transcribed"] == 1
    assert result["failed"] == 0
    assert result["device"] == "cpu"
    assert [s["index"] for s in result["segments"]] == [0]
    assert result["skipped"] == [{"index": 1,
                                  "reason": "the danmaku analysis has not run for it yet"}]
    assert len(spawn.calls) == 1
    argv = spawn.calls[0]["argv"]
    assert argv[argv.index("--live-id") + 1] == f"{LIVE}-seg000000"
    # The child is started in the app folder, where the unpacked ``app`` package it imports
    # actually lives.
    assert spawn.calls[0]["kwargs"]["cwd"] == str(app_dir)
    assert [e.kind for e in events] == ["log",       # segment 1 left out, with its reason
                                        "progress",  # 0/1: starting segment 0
                                        "log",       # the command being run
                                        "log",       # the child's first output line
                                        "log",       # ... and its second
                                        "progress"]  # 1/1


def test_a_segment_this_run_transcribes_is_not_reported_as_skipped(tmp_path: Path,
                                                                    app_dir: Path) -> None:
    """The plan is read once: a run must not call its own output 'already transcribed'."""
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    out = _artifacts(artifacts, 0)

    def finished():
        (out / "transcripts.jsonl").write_text(
            json.dumps({"range_id": "r0", "start": 1.0, "end": 5.0, "text": "你好"}) + "\n",
            encoding="utf-8")

    spawn = _Spawn(_FakeProcess(["done"], 0, on_output=finished))
    result = _job(folder, artifacts, app_dir, spawn=spawn).run(_ctx()[0])
    assert result["transcribed"] == 1
    assert result["skipped"] == []


def test_cuda_unavailable_is_said_in_words_not_swallowed(tmp_path: Path,
                                                          app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    spawn = _Spawn(_FakeProcess(["no CUDA device"], 4))
    job = _job(folder, artifacts, app_dir, spawn=spawn, device="cuda")
    with pytest.raises(AsrRuntimeError) as exc:
        job.run(_ctx()[0])
    assert "CUDA was asked for and this machine cannot provide it" in str(exc.value)
    assert "segment 0" in str(exc.value)


def test_an_unknown_exit_code_is_still_named(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    spawn = _Spawn(_FakeProcess([], 7))
    with pytest.raises(AsrRuntimeError, match="exit code 7"):
        _job(folder, artifacts, app_dir, spawn=spawn).run(_ctx()[0])


def test_cancel_mid_segment_terminates_the_child(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    ctx, _events = _ctx()

    def asked_to_stop():
        ctx._cancel.set()

    process = _FakeProcess(["line one", "line two"], 0, on_output=asked_to_stop)
    spawn = _Spawn(process)
    with pytest.raises(JobCancelled):
        _job(folder, artifacts, app_dir, spawn=spawn).run(ctx)
    assert len(spawn.calls) == 1
    assert process.terminates == 1


def test_a_cancelled_job_starts_no_child(tmp_path: Path, app_dir: Path) -> None:
    """Cancellation checked before the first spawn means nothing to clean up afterwards."""
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    process = _FakeProcess(["line one"], 0)
    spawn = _Spawn(process)
    ctx, _events = _ctx()
    ctx._cancel.set()
    with pytest.raises(JobCancelled):
        _job(folder, artifacts, app_dir, spawn=spawn).run(ctx)
    assert spawn.calls == []
    assert process.terminates == 0


def test_force_asks_for_a_second_pass_and_lists_the_finished_ones(tmp_path: Path,
                                                                  app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0, transcripts=[{"range_id": "r0", "start": 1.0, "end": 5.0,
                                           "text": "你好"}])
    spawn = _Spawn(_FakeProcess([], 0))
    job = _job(folder, artifacts, app_dir, spawn=spawn, force=True)
    assert [t.index for t in job.plan()] == [0]
    result = job.run(_ctx()[0])
    argv = spawn.calls[0]["argv"]
    assert argv[-1] == "--force"
    assert result["transcribed"] == 1


def test_nothing_to_do_is_reported_without_starting_a_child(tmp_path: Path,
                                                            app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": False}])
    spawn = _Spawn(_FakeProcess([], 0))
    result = _job(folder, artifacts, app_dir, spawn=spawn).run(_ctx()[0])
    assert result == {"segments": [], "transcribed": 0, "failed": 0,
                      "skipped": [{"index": 0,
                                   "reason": "the danmaku analysis has not run for it yet"}]}
    assert spawn.calls == []


def test_a_build_without_the_unpack_app_package_refuses_before_spawning(tmp_path: Path,
                                                                         app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    bare = tmp_path / "no-source"
    bare.mkdir()
    spawn = _Spawn(_FakeProcess([], 0))
    job = _job(folder, artifacts, app_dir, spawn=spawn)
    job.root = bare
    with pytest.raises(AsrRuntimeError, match="no app/ package"):
        job.run(_ctx()[0])
    assert spawn.calls == []


def test_cancel_only_reaches_a_live_child(tmp_path: Path, app_dir: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    job = _job(folder, artifacts, app_dir, spawn=_Spawn(_FakeProcess([], 0)))
    job.cancel()                      # never started: nothing to terminate
    process = _FakeProcess(["x"], 0)
    job._process = process
    job.cancel()
    assert process.terminates == 1


# --- resolve_for_session -------------------------------------------------------------

def test_the_settings_build_a_job_and_hand_back_the_plan(app_dir: Path, tmp_path: Path) -> None:
    artifacts = tmp_path / "data"
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    _artifacts(artifacts, 0)
    settings = Settings()
    settings.set("asr", "device", "cuda")
    job, plan = resolve_for_session(settings, folder, artifacts)
    assert job.device == "cuda"
    assert job.runtime == app_dir / RUNTIME_RELATIVE
    assert [t.index for t in plan] == [0]


def test_a_missing_runtime_is_refused_naming_what_it_checked(app_dir: Path, tmp_path: Path,
                                                            monkeypatch) -> None:
    root = _bare_root(tmp_path, "no-runtime")
    (root / "app" / "cli").mkdir(parents=True)
    (root / "app" / "cli" / "main.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(asr_runtime, "app_root", lambda: root)
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    with pytest.raises(AsrRuntimeError) as exc:
        resolve_for_session(Settings(), folder, tmp_path / "data")
    assert "no ASR runtime found" in str(exc.value)
    assert str(root / RUNTIME_RELATIVE) in str(exc.value)
    assert "Settings -> ASR" in str(exc.value)


def test_a_runtime_without_a_checkpoint_is_refused_naming_both(app_dir: Path,
                                                               tmp_path: Path) -> None:
    shutil.rmtree(app_dir / MODELS_DIRNAME)
    folder = _session(tmp_path, [{"index": 0, "start": 0.0, "end": 60.0, "analyzed": True}])
    with pytest.raises(AsrRuntimeError) as exc:
        resolve_for_session(Settings(), folder, tmp_path / "data")
    assert "no local checkpoint" in str(exc.value)
    assert "Qwen/Qwen3-ASR-1.7B-hf" in str(exc.value)
    assert str(app_dir / MODELS_DIRNAME / MODEL_DIRNAME) in str(exc.value)
    assert "never downloads" in str(exc.value)
