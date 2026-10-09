"""CLI tests: argument parsing plus the ``run-pipeline`` exit-code contract.

No network, no GPU, no real media. The M6 tests here check what the *CLI layer* owns:
flag parsing, option forwarding, printed plan, and the process exit code that comes out
of ``pipeline.runner``. Stage-decision behavior itself is covered in test_pipeline.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpers import run_standalone
from app.cli.main import build_parser, main


def test_fetch_args_parse():
    p = build_parser()
    args = p.parse_args(
        ["fetch", "--live-id", "abc", "--out-dir", "data",
         "--page-size", "1000", "--resume", "--start-offset", "4000",
         "--live-start", "1786273700"]
    )
    assert args.command == "fetch"
    assert args.live_id == "abc"
    assert args.page_size == 1000
    assert args.resume is True
    assert args.start_offset == 4000
    assert args.live_start == "1786273700"


def test_analyze_args_defaults():
    p = build_parser()
    args = p.parse_args(["analyze-danmaku", "--live-id", "abc"])
    assert args.command == "analyze-danmaku"
    assert args.out_dir == "data"
    assert args.window_size == 5.0
    assert args.min_burst_score == 0.5
    assert args.merge_gap == 5.0
    assert args.min_duration == 10.0
    assert args.max_duration == 300.0
    assert args.padding_before == 10.0
    assert args.padding_after == 10.0
    assert args.timelines == "1,5,10"
    assert args.no_timelines is False
    assert args.policy == "text"
    assert args.top == 10


def test_analyze_args_custom():
    p = build_parser()
    args = p.parse_args(
        ["analyze-danmaku", "--live-id", "abc", "--out-dir", "out",
         "--window-size", "10", "--min-burst-score", "0.7",
         "--merge-gap", "2", "--min-duration", "20", "--max-duration", "120",
         "--padding-before", "15", "--padding-after", "5",
         "--timelines", "1,5", "--no-timelines", "--policy", "all", "--top", "3"]
    )
    assert args.out_dir == "out"
    assert args.window_size == 10.0
    assert args.min_burst_score == 0.7
    assert args.merge_gap == 2.0
    assert args.min_duration == 20.0
    assert args.max_duration == 120.0
    assert args.padding_before == 15.0
    assert args.padding_after == 5.0
    assert args.timelines == "1,5"
    assert args.no_timelines is True
    assert args.policy == "all"
    assert args.top == 3


def test_policy_choices_rejected():
    import pytest
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["analyze-danmaku", "--live-id", "abc", "--policy", "bogus"])


def test_unknown_command_rejected():
    import pytest
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["frobnicate"])


def test_format_clock():
    from app.cli.main import _format_clock
    assert _format_clock(0) == "00:00:00"
    assert _format_clock(3661) == "01:01:01"
    assert _format_clock(-5) == "00:00:00"  # clamped


def test_module_entrypoint_actually_runs(tmp_path):
    """`python -m app.cli.main` must execute the CLI, not import-and-exit-0.

    A missing M2 artifact maps to exit 2, which can only happen if the process
    really dispatched a command.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "app.cli.main", "analyze-highlights",
         "--live-id", "nope", "--out-dir", str(tmp_path)],
        cwd=str(root), capture_output=True, text=True,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "candidates.json" in proc.stderr


# ================================================================ M6: run-pipeline

LIVE = "m6-cli"
BASE_MS = 1_786_273_788_000


def _seed_danmaku(root: Path, live_id: str = LIVE) -> None:
    from app.storage import fsutil, progress
    from app.storage.normalized_store import jsonl_path

    p = jsonl_path(root, live_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({
                "live_id": live_id, "seq": i, "timestamp": BASE_MS + i * 1000,
                "relative_time": float(i), "payload_kind": 1, "text": "hi",
            }) + "\n")
    fsutil.write_json(progress.progress_path(root, live_id),
                      {"live_id": live_id, "done": True, "last_written_seq": 19,
                       "total": 20, "page_size": 2000})


def _seed_candidates(root: Path, live_id: str = LIVE) -> None:
    from app.analysis.runner import candidates_path
    from app.storage import fsutil

    fsutil.write_json(candidates_path(root, live_id), {
        "live_id": live_id, "stream_duration": 100.0, "candidate_count": 1,
        "parameters": {"window_size": 5.0, "min_score": 0.5},
        "candidates": [{"start": 10.0, "end": 30.0, "duration": 20.0, "peak_count": 12,
                        "peak_ratio": 3.2, "total_count": 16, "score": 0.6}],
    })


def test_run_pipeline_defaults():
    args = build_parser().parse_args(["run-pipeline", "--live-id", "abc"])
    assert args.command == "run-pipeline"
    assert args.out_dir == "data"
    assert args.video is None
    assert args.from_stage is None and args.to_stage is None
    assert args.force is False and args.refetch is False and args.dry_run is False
    assert args.asr_backend == "none"          # ASR off unless asked for
    assert args.asr_device is None
    assert args.max_clips == 10 and args.pre_roll == 2.0 and args.post_roll == 2.0
    assert args.min_duration == 1.0 and args.duration is None
    assert args.accurate is False
    assert args.window_size == 5.0 and args.min_burst_score == 0.5


def test_run_pipeline_custom_args():
    args = build_parser().parse_args([
        "run-pipeline", "--live-id", "abc", "--video", "rec.mp4", "--out-dir", "out",
        "--from-stage", "asr-ranges", "--to-stage", "cut-clips",
        "--force", "--refetch", "--dry-run",
        "--asr-backend", "qwen3-asr", "--asr-device", "cpu",
        "--max-clips", "3", "--pre-roll", "1.5", "--post-roll", "0.5",
        "--min-duration", "2", "--duration", "7216.75", "--accurate",
        "--window-size", "10", "--min-burst-score", "0.7",
    ])
    assert args.video == "rec.mp4" and args.out_dir == "out"
    assert args.from_stage == "asr-ranges" and args.to_stage == "cut-clips"
    assert args.force is True and args.refetch is True and args.dry_run is True
    assert args.asr_backend == "qwen3-asr" and args.asr_device == "cpu"
    assert args.max_clips == 3 and args.pre_roll == 1.5 and args.post_roll == 0.5
    assert args.min_duration == 2.0 and args.duration == 7216.75
    assert args.accurate is True
    assert args.window_size == 10.0 and args.min_burst_score == 0.7


def test_run_pipeline_rejects_unknown_choices():
    p = build_parser()
    for extra in (["--from-stage", "nope"], ["--to-stage", "cut"],
                  ["--asr-backend", "whisper"], ["--asr-device", "tpu"]):
        with pytest.raises(SystemExit):
            p.parse_args(["run-pipeline", "--live-id", "abc"] + extra)


def test_every_stage_name_is_a_valid_range_endpoint():
    from app.pipeline.stages import STAGE_NAMES

    p = build_parser()
    for name in STAGE_NAMES:
        args = p.parse_args(["run-pipeline", "--live-id", "abc", "--from-stage", name])
        assert args.from_stage == name


def test_run_pipeline_help_lists_every_stage_and_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["run-pipeline", "--help"])
    assert excinfo.value.code == 0
    text = capsys.readouterr().out
    for flag in ("--video", "--from-stage", "--to-stage", "--dry-run", "--force",
                 "--refetch", "--asr-backend", "--asr-device", "--duration",
                 "--max-clips", "--min-burst-score"):
        assert flag in text, flag


def test_cli_dry_run_changes_nothing(tmp_path, capsys):
    code = main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(tmp_path),
                 "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "dry run" in out
    assert "status: dry_run" in out
    from app.pipeline.stages import STAGE_NAMES
    for name in STAGE_NAMES:
        assert name in out
    # not a pipeline artifact, not a state file, not even a log file
    assert not (tmp_path / "processed").exists()
    assert not (tmp_path / "raw").exists()
    assert not (tmp_path / "logs").exists()


def _summary(status: str = "ok", exit_code: int = 0, dry_run: bool = False) -> dict:
    return {
        "live_id": LIVE, "status": status, "exit_code": exit_code, "dry_run": dry_run,
        "state_path": f"processed/{LIVE}/pipeline.json",
        "counts": {"ok": 7, "skipped": 0, "disabled": 0, "blocked": 0, "failed": 0,
                   "degraded": 0, "ran": 7},
        "stages": [{"stage": "fetch", "status": "ok", "reason": "resumed",
                    "error_class": None}],
        "plan": [{"stage": "fetch", "action": "run", "reason": "x",
                  "error_class": None}],
        "time_base": {"canonical": "stream_seconds", "stream_duration": 19646.561,
                      "file_duration": 7216.754688, "duration_source": "ffprobe",
                      "coverage_ratio": 0.3673, "alignment": "unverified_partial",
                      "offset_seconds": None},
        "asr": {"backend": "none", "enabled": False, "device_requested": None,
                "device_used": None, "transcript_provenance": "absent"},
        "assurance": {"cuda_validated": False, "asr_validated": False,
                      "timeline_alignment_validated": False,
                      "highlight_quality_validated": False},
        "warnings": ["a warning"], "artifacts": {}, "request": {},
    }


@pytest.mark.parametrize("status,exit_code", [
    ("ok", 0), ("partial", 0), ("blocked", 2), ("failed", 3),
    ("blocked", 4), ("failed", 1), ("interrupted", 130),
])
def test_cli_returns_the_run_status_exit_code(tmp_path, monkeypatch, capsys,
                                              status, exit_code):
    monkeypatch.setattr("app.pipeline.runner.run_pipeline",
                        lambda *a, **k: _summary(status, exit_code))
    assert main(["run-pipeline", "--live-id", LIVE,
                 "--out-dir", str(tmp_path)]) == exit_code
    out = capsys.readouterr().out
    assert f"status: {status}" in out
    assert "warning: a warning" not in out        # warnings go to stderr


def test_cli_reports_time_base_without_an_offset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("app.pipeline.runner.run_pipeline", lambda *a, **k: _summary())
    assert main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "alignment=unverified_partial" in out
    assert "offset_seconds=None" in out
    assert "asr: backend=none enabled=False" in out
    assert "cuda=False" in out


def test_cli_forwards_every_option_to_the_runner(tmp_path, monkeypatch):
    seen: dict = {}

    def spy(root, live_id, **kwargs):
        seen["root"] = root
        seen["live_id"] = live_id
        seen.update(kwargs)
        return _summary()

    monkeypatch.setattr("app.pipeline.runner.run_pipeline", spy)
    code = main([
        "run-pipeline", "--live-id", "abc", "--out-dir", str(tmp_path),
        "--video", "rec.mp4", "--from-stage", "asr-ranges", "--to-stage", "cut-clips",
        "--force", "--refetch", "--asr-backend", "qwen3-asr", "--asr-device", "cpu",
        "--max-clips", "3", "--pre-roll", "1.5", "--post-roll", "0.5",
        "--min-duration", "2", "--duration", "7216.75", "--accurate",
        "--window-size", "10", "--min-burst-score", "0.7",
    ])
    assert code == 0
    assert Path(seen["root"]) == tmp_path and seen["live_id"] == "abc"
    assert seen["video"] == Path("rec.mp4")
    assert seen["from_stage"] == "asr-ranges" and seen["to_stage"] == "cut-clips"
    assert seen["force"] is True and seen["refetch"] is True
    assert seen["asr_backend"] == "qwen3-asr" and seen["asr_device"] == "cpu"
    assert seen["max_clips"] == 3 and seen["pre_roll"] == 1.5 and seen["post_roll"] == 0.5
    assert seen["min_clip_duration"] == 2.0 and seen["duration"] == 7216.75
    assert seen["accurate"] is True
    assert seen["window_size"] == 10.0 and seen["min_burst_score"] == 0.7
    assert seen["dry_run"] is False
    # M6 v1 exposes no --llm flag, so the runner keeps its llm_adapter=None default.
    assert "llm_adapter" not in seen


def test_cli_maps_invalid_request_to_usage_exit_2(tmp_path, monkeypatch, capsys):
    from app.pipeline.runner import InvalidRequest

    def boom(*args, **kwargs):
        raise InvalidRequest("empty stage range: --from-stage 'cut-clips' ...")

    monkeypatch.setattr("app.pipeline.runner.run_pipeline", boom)
    assert main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(tmp_path)]) == 2
    assert "empty stage range" in capsys.readouterr().err


def test_cli_real_run_without_danmaku_is_a_prerequisite_block(tmp_path, capsys):
    """No stubbing: the real planner reports the missing input and exits 2."""
    root = tmp_path / "out"
    code = main(["run-pipeline", "--live-id", "nope", "--out-dir", str(root),
                 "--from-stage", "analyze-danmaku", "--to-stage", "analyze-danmaku"])
    out = capsys.readouterr().out
    assert code == 2
    assert "[missing_live_data]" in out
    assert "status: blocked" in out
    state = root / "processed" / "nope" / "pipeline.json"
    assert state.exists()
    assert json.loads(state.read_text(encoding="utf-8"))["exit_code"] == 2


def test_cli_partial_run_leaves_other_stages_disabled(tmp_path, capsys):
    root = tmp_path / "out"
    _seed_danmaku(root)
    code = main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(root),
                 "--from-stage", "fetch", "--to-stage", "analyze-danmaku"])
    out = capsys.readouterr().out
    assert code == 0
    assert "fetch" in out and "analyze-danmaku" in out
    assert "outside --from-stage/--to-stage range" in out
    assert (root / "processed" / LIVE / "candidates.json").exists()


def test_cli_cuda_requested_but_unavailable_exits_4(tmp_path, monkeypatch, capsys):
    import app.pipeline.stages as pipeline_stages

    root = tmp_path / "out"
    _seed_candidates(root)
    monkeypatch.setattr(pipeline_stages, "cuda_available",
                        lambda: (False, "cuda_not_available"))
    code = main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(root),
                 "--asr-backend", "qwen3-asr", "--asr-device", "cuda",
                 "--from-stage", "asr-transcribe", "--to-stage", "asr-transcribe"])
    captured = capsys.readouterr()
    assert code == 4
    assert "[gpu_unavailable]" in captured.out
    assert "device_requested=cuda" in captured.out and "device_used=None" in captured.out
    assert "CUDA NOT validated" in captured.err
    assert "cuda=False" in captured.out


def test_cli_stage_failure_exits_3(tmp_path, monkeypatch, capsys):
    import app.pipeline.stages as pipeline_stages

    root = tmp_path / "out"
    _seed_danmaku(root)

    def broken(ctx):
        return pipeline_stages.StageOutcome("failed", reason="analysis crashed",
                                           error_class="stage_failed")

    monkeypatch.setitem(pipeline_stages.EXECUTORS, "analyze-danmaku", broken)
    code = main(["run-pipeline", "--live-id", LIVE, "--out-dir", str(root),
                 "--from-stage", "fetch", "--to-stage", "analyze-danmaku"])
    captured = capsys.readouterr()
    assert code == 3
    assert "failed" in captured.out
    assert "status: failed" in captured.out
    state = json.loads((root / "processed" / LIVE / "pipeline.json")
                       .read_text(encoding="utf-8"))
    assert state["counts"]["failed"] == 1


def test_module_entrypoint_runs_the_pipeline_command(tmp_path):
    """The real process must return the pipeline's exit code, not 0-by-accident."""
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "app.cli.main", "run-pipeline",
         "--live-id", "nope", "--out-dir", str(tmp_path),
         "--from-stage", "analyze-danmaku", "--to-stage", "analyze-danmaku"],
        cwd=str(repo), capture_output=True, text=True,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "missing_live_data" in proc.stdout


def test_existing_commands_still_parse_after_m6():
    """run-pipeline must not disturb the M1-M5 subcommands."""
    p = build_parser()
    for argv in (["fetch", "--live-id", "a"],
                 ["analyze-danmaku", "--live-id", "a"],
                 ["build-asr-ranges", "--live-id", "a"],
                 ["transcribe", "--live-id", "a", "--backend", "fake"],
                 ["extract-asr-audio", "--live-id", "a", "--video", "v.mp4"],
                 ["analyze-highlights", "--live-id", "a"],
                 ["cut-clips", "--live-id", "a", "--video", "v.mp4"]):
        assert p.parse_args(argv).command == argv[0]


if __name__ == "__main__":
    raise SystemExit(run_standalone(__dict__))
