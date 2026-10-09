"""Tests for the Phase 2 background recording foundation (``app.recording``).

Nothing in the deterministic tests touches FFmpeg or the network: a fake backend writes
plausible segment files on a schedule, so the manifest semantics -- what counts as closed,
what is safe to analyze, what a resume appends -- are proven on their own. The FFmpeg argv
is asserted as data, never executed, except in the final test, which records a locally
generated file when FFmpeg is installed. The log-redaction tests do run a real process --
a plain Python child standing in for the recorder -- because the point of that code is what
reaches the pipe, which a mock cannot show.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from app.gui.core.jobs import JobCancelled, JobContext, JobEvent, JobRunner
from app.recording import backends
from app.recording.backends import (DEFAULT_SEGMENT_SECONDS, BackendStatus, REDACTION,
                                    FFmpegRecordingBackend, RecordingBackend, RecordingError,
                                    RecordingHandle, StreamSource, redact_signed_url,
                                    segment_glob, segment_index, segments_dir)
from app.recording.job import RecordingJob
from app.recording.manifest import (MANIFEST_NAME, ManifestError, RecordingManifest, Segment,
                                    load_manifest, new_manifest)
from app.recording.source import ResolveError, StaticStreamResolver, StreamResolver
from app.storage import fsutil

ROOM = "90000001"
URL = "https://example.com/stream.m3u8"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolver(sources: Optional[Dict[str, StreamSource]] = None) -> StaticStreamResolver:
    return StaticStreamResolver(
        sources if sources is not None
        else {ROOM: StreamSource(url=URL, referer="https://live.bilibili.com")})


def _ctx(cancel: bool = False):
    events: List[JobEvent] = []
    flag = threading.Event()
    if cancel:
        flag.set()
    return JobContext(name="recording-test", _emit=events.append, _cancel=flag), events


class FakeBackend(RecordingBackend):
    """A recorder that produces segment files on a schedule instead of reading a stream.

    ``steps`` maps a poll number to the segment index that starts being written at that
    poll. The recorder reports itself exited from poll ``exit_after`` onward, or keeps
    running forever when that is None -- which is what makes cancellation testable.
    """

    name = "fake"

    def __init__(self, out_dir: Path, *, steps: Optional[Dict[int, int]] = None,
                 exit_after: Optional[int] = None, exit_code: int = 0,
                 stop_code: Optional[int] = None, error: Optional[str] = None,
                 start_error: Optional[str] = None,
                 hook: Optional[Callable[[int], None]] = None) -> None:
        self.out_dir = Path(out_dir)
        self.steps = dict(steps or {})
        self.exit_after = exit_after
        self.exit_code = exit_code
        self.stop_code = exit_code if stop_code is None else stop_code
        self.error = error
        self.start_error = start_error
        self.hook = hook
        self.argv: List[str] = []
        self.source: Optional[Any] = None
        self.start_number: Optional[int] = None
        self.started = 0
        self.stop_calls = 0
        self._polls = 0
        self._running = True

    def build_command(self, source, out_dir, segment_seconds, start_number=0):
        self.argv = ["fake-recorder", "-i", source.url,
                     "-segment_time", f"{float(segment_seconds):g}",
                     str(Path(out_dir) / "segment_%06d.mkv")]
        return list(self.argv)

    def start(self, source, out_dir, segment_seconds=DEFAULT_SEGMENT_SECONDS,
              start_number=0):
        self.started += 1
        if self.start_error:
            raise RecordingError(self.start_error)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.source = source
        self.start_number = start_number
        self.build_command(source, out_dir, segment_seconds, start_number)
        return RecordingHandle(out_dir=out_dir, pattern="segment_%06d.mkv",
                               started_at="2026-10-04T00:00:00+00:00",
                               log_path=out_dir / "recorder.log", process=None)

    def poll(self, handle):
        self._polls += 1
        index = self.steps.get(self._polls)
        if index is not None:
            self.write(index)
        if self.hook is not None:
            self.hook(self._polls)
        if self.exit_after is not None and self._polls >= self.exit_after:
            self._running = False
        if not self._running:
            return BackendStatus(running=False, return_code=self.exit_code,
                                 error=self.error)
        return BackendStatus(running=True, message="recording")

    def stop(self, handle, timeout=10.0):
        self.stop_calls += 1
        self._running = False
        return BackendStatus(running=False, return_code=self.stop_code, message="stopped")

    def write(self, index: int, size: int = 4096) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * size)
        return path

    @property
    def polls(self) -> int:
        return self._polls


def _job(folder: Path, backend: RecordingBackend, *, room: str = ROOM,
         resolver: Optional[StreamResolver] = None, **kwargs) -> RecordingJob:
    kwargs.setdefault("poll_interval", 0.01)
    kwargs.setdefault("sleeper", lambda seconds: None)
    kwargs.setdefault("duration_probe", lambda path: 1200.0)
    return RecordingJob(room, folder, resolver or _resolver(), backend, **kwargs)


def _rows(manifest: RecordingManifest) -> Dict[int, str]:
    return {s.index: s.status for s in manifest.segments}


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def test_new_manifest_writes_a_readable_document(tmp_path):
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM, live_id="live-9", segment_seconds=1200.0,
                            source_url=URL)
    assert manifest.path == folder / MANIFEST_NAME
    assert manifest.path.is_file()

    loaded = load_manifest(folder)
    assert loaded.room_id == ROOM
    assert loaded.live_id == "live-9"
    assert loaded.segment_seconds == 1200.0
    assert loaded.status == "recording"
    assert loaded.segments == []

    raw = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "1.1"
    assert raw["source_url"] == URL


def test_a_schema_1_0_session_still_loads(tmp_path):
    """A folder recorded before the session clock is readable, with no boundaries invented.

    Migration here is additive: every 1.1 field has a default, so the honest reading of a 1.0
    row is ``session_start is None`` -- it sits nowhere on a timeline the file never kept --
    and a suspicious 0.0 would put old segments on the clock by accident.
    """
    manifest = new_manifest(tmp_path, ROOM)
    (tmp_path / "segments").mkdir()
    piece = tmp_path / "segments" / "segment_000000.mkv"
    piece.write_bytes(b"x" * 100)
    manifest.upsert_segment(piece, index=0, status="complete", duration_seconds=60.0)
    manifest.save()
    raw = manifest.to_dict()
    raw["schema_version"] = "1.0"
    for key in ("session_id", "media_started_at", "session_time_base", "alignment_status",
                "runs"):
        raw.pop(key, None)
    for row in raw["segments"]:
        for key in ("session_start", "session_end", "session_time_basis"):
            row.pop(key, None)
    manifest.path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = load_manifest(manifest.path)

    assert loaded.session_id == "" and loaded.runs == []
    assert loaded.media_started_at is None and loaded.media_origin is None
    assert loaded.alignment_status == "unverified", "no origin, so nothing is estimated"
    row = loaded.get(0)
    assert row.session_start is None and row.session_end is None
    assert row.session_time_basis == "unset"


def test_a_foreign_session_time_base_is_refused_not_remapped(tmp_path):
    """Seconds in some other base cannot be mapped by reading them as session seconds."""
    manifest = new_manifest(tmp_path, ROOM)
    raw = json.loads(manifest.path.read_text(encoding="utf-8"))
    raw["session_time_base"] = "livestream_seconds"
    manifest.path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ManifestError, match="cannot map"):
        load_manifest(manifest.path)


def test_manifest_refuses_a_foreign_schema(tmp_path):
    manifest = new_manifest(tmp_path, ROOM)
    data = json.loads(manifest.path.read_text(encoding="utf-8"))
    data["schema_version"] = "2.0"
    manifest.path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ManifestError, match="unsupported manifest schema"):
        load_manifest(manifest.path)


def test_manifest_requires_a_file(tmp_path):
    with pytest.raises(ManifestError, match="no manifest"):
        load_manifest(tmp_path / "nothing")


def test_rows_are_keyed_by_index_and_survive_a_reap(tmp_path):
    manifest = new_manifest(tmp_path, ROOM)
    segments = segments_dir(tmp_path)
    segments.mkdir(parents=True)
    first = segments / "segment_000000.mkv"
    first.write_bytes(b"x" * 100)

    row = manifest.upsert_segment(first, index=0)
    assert row.path == "segments/segment_000000.mkv"
    assert row.size_bytes == 100
    started = row.started_at

    first.write_bytes(b"x" * 300)
    again = manifest.upsert_segment(first, index=0)
    assert len(manifest.segments) == 1
    assert again.size_bytes == 300
    # The row remembers when the recorder opened the file, not when it was last polled.
    assert again.started_at == started


def test_closed_rows_are_the_only_ones_offered_for_analysis(tmp_path):
    manifest = new_manifest(tmp_path, ROOM)
    segments = segments_dir(tmp_path)
    segments.mkdir(parents=True)
    for index in range(4):
        path = segments / f"segment_{index:06d}.mkv"
        path.write_bytes(b"x" * 10)
        manifest.upsert_segment(path, index=index)
    manifest.mark_status(0, "complete")
    manifest.mark_status(1, "complete")
    manifest.mark_status(2, "incomplete")
    manifest.mark_analysis(1, "analyzed")

    assert _rows(manifest) == {0: "complete", 1: "complete", 2: "incomplete",
                               3: "recording"}
    assert [s.index for s in manifest.segments_to_analyze()] == [0]
    assert manifest.closed_count() == 2
    assert manifest.counts() == {"recording": 1, "complete": 2, "incomplete": 1,
                                 "missing": 0}


def test_a_row_whose_file_vanished_becomes_missing(tmp_path):
    manifest = new_manifest(tmp_path, ROOM)
    segments = segments_dir(tmp_path)
    segments.mkdir(parents=True)
    path = segments / "segment_000000.mkv"
    path.write_bytes(b"x" * 10)
    manifest.upsert_segment(path, index=0)
    path.unlink()

    assert manifest.mark_status(0, "complete").status == "missing"


def test_stop_and_fail_demote_every_open_row(tmp_path):
    segments = segments_dir(tmp_path)
    segments.mkdir(parents=True)
    open_path = segments / "segment_000000.mkv"
    open_path.write_bytes(b"x" * 10)

    manifest = new_manifest(tmp_path, ROOM)
    manifest.upsert_segment(open_path, index=0)
    manifest.fail("ffmpeg exited with code 1")
    assert manifest.status == "failed"
    assert manifest.stop_reason == "ffmpeg exited with code 1"
    assert manifest.get(0).status == "incomplete"
    assert manifest.get(0).notes == "ffmpeg exited with code 1"
    assert manifest.closed_count() == 0

    other_folder = tmp_path / "two"
    other = new_manifest(other_folder, ROOM)
    other_dir = segments_dir(other_folder)
    other_dir.mkdir(parents=True)
    path = other_dir / "segment_000000.mkv"
    path.write_bytes(b"x" * 10)
    other.upsert_segment(path, index=0)
    other.mark_analysis(0, "analyzing")
    other.stop("stopped by the user")
    assert other.status == "stopped"
    assert other.get(0).status == "incomplete"
    # Whether a segment was analyzed is a separate fact; stopping the recorder cannot fake it.
    assert other.get(0).analysis_status == "analyzing"


def test_unknown_statuses_and_indexes_are_refused(tmp_path):
    folder = tmp_path / "session"
    manifest = new_manifest(folder, ROOM)
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    path = segments / "segment_000000.mkv"
    path.write_bytes(b"x" * 10)
    manifest.upsert_segment(path, index=0)

    with pytest.raises(ManifestError, match="unknown segment status"):
        manifest.mark_status(0, "done")
    with pytest.raises(ManifestError, match="no segment index 7"):
        manifest.mark_status(7, "complete")
    with pytest.raises(ManifestError, match="unknown segment status"):
        Segment(index=0, path="a.mkv", status="done")
    with pytest.raises(ManifestError, match="segment_seconds must be positive"):
        new_manifest(tmp_path / "bad", ROOM, segment_seconds=0)


# ---------------------------------------------------------------------------
# resolver seam
# ---------------------------------------------------------------------------
def test_static_resolver_is_the_only_working_resolver():
    resolver = _resolver()
    assert isinstance(resolver, StreamResolver)
    assert resolver.name == "static"
    assert resolver.resolve(ROOM).url == URL
    with pytest.raises(ResolveError, match="no stream source is configured"):
        resolver.resolve("1")
    with pytest.raises(ResolveError, match="no room id given"):
        resolver.resolve("   ")
    with pytest.raises(RecordingError, match="non-empty url"):
        StreamSource(url="   ")


# ---------------------------------------------------------------------------
# ffmpeg argv, as data only
# ---------------------------------------------------------------------------
def test_ffmpeg_argv_is_a_list_and_never_a_shell_string(tmp_path):
    nasty = "http://x.example/a.flv?k=1; rm -rf /"
    backend = FFmpegRecordingBackend(ffmpeg="ffmpeg")
    argv = backend.build_command(StreamSource(url=nasty, referer="https://live.bilibili.com"),
                                 tmp_path / "segments", 1200.0, start_number=3)

    assert isinstance(argv, list)
    assert all(isinstance(part, str) for part in argv)
    assert argv[0] == "ffmpeg"
    assert argv[argv.index("-i") + 1] == nasty          # one element, never split
    assert argv.count(nasty) == 1
    assert argv[argv.index("-referer") + 1] == "https://live.bilibili.com"
    assert argv[argv.index("-c") + 1] == "copy"
    assert argv[argv.index("-f") + 1] == "segment"
    assert argv[argv.index("-segment_time") + 1] == "1200"
    assert argv[argv.index("-segment_start_number") + 1] == "3"
    assert argv[-1].endswith("segment_%06d.mkv")
    assert (tmp_path / "segments").is_dir()


def test_ffmpeg_argv_drops_the_referer_when_there_is_none(tmp_path):
    argv = FFmpegRecordingBackend().build_command(StreamSource(url=URL),
                                                  tmp_path / "s", 600.0)
    assert "-referer" not in argv
    assert argv[argv.index("-segment_time") + 1] == "600"
    assert argv[argv.index("-segment_start_number") + 1] == "0"


def test_ffmpeg_argv_carries_the_user_agent_the_source_demands(tmp_path):
    """A 2026-10-04 live finding: the CDN answers 403 to FFmpeg's own ``Lavf`` agent and 200
    to the very same url once an explicit agent is set, so the header belongs to the source."""
    source = StreamSource(url=URL, referer="https://live.bilibili.com/1",
                          user_agent="blive-clip/0.1")
    argv = FFmpegRecordingBackend().build_command(source, tmp_path / "s", 120.0)

    assert argv[argv.index("-user_agent") + 1] == "blive-clip/0.1"
    assert argv.index("-user_agent") < argv.index("-i")     # an input option: it must precede -i
    assert argv.count(URL) == 1

    plain = FFmpegRecordingBackend().build_command(StreamSource(url=URL), tmp_path / "p", 120.0)
    assert "-user_agent" not in plain


def test_ffmpeg_argv_refuses_nonsense(tmp_path):
    backend = FFmpegRecordingBackend()
    with pytest.raises(RecordingError, match="segment_seconds must be positive"):
        backend.build_command(StreamSource(url=URL), tmp_path, 0)
    with pytest.raises(RecordingError, match="start_number must be 0 or greater"):
        backend.build_command(StreamSource(url=URL), tmp_path, 60.0, start_number=-1)


def test_backend_availability_reports_the_real_tool():
    assert FFmpegRecordingBackend().available() == (shutil.which("ffmpeg") is not None)


# ---------------------------------------------------------------------------
# signed stream URLs never reach the recorder log
# ---------------------------------------------------------------------------
#: Shaped like the playurl this project resolves: a readable CDN path plus a query that is
#: entirely credential material. None of these values exist anywhere but in this file.
SIGNED_URL = ("https://cn-bj-04.bilivideo.com/live-bvc/584477/"
              "live_90000001_1234567890123456789.flv"
              "?deadline=1790000000&sign=0e1f2a3b4c5d6e7f"
              "&token=Zm9vYmFyYmF6c3RyZWFt&cdn_key=9d8c7b6a5f4e3d2c")
SECRETS = ("1790000000", "0e1f2a3b4c5d6e7f", "Zm9vYmFyYmF6c3RyZWFt", "9d8c7b6a5f4e3d2c")
CDN_PATH = "cn-bj-04.bilivideo.com/live-bvc/584477/live_90000001_1234567890123456789.flv"


def test_redaction_keeps_the_cdn_path_and_drops_the_whole_query():
    out = redact_signed_url(f"[flv @ 0x7f8e] Opening '{SIGNED_URL}'\n", SIGNED_URL)

    assert CDN_PATH in out, "the path is the debugging information the log exists for"
    assert REDACTION in out
    for secret in SECRETS:
        assert secret not in out


def test_redaction_reaches_an_echo_the_recorder_requoted():
    """FFmpeg does not print the input faithfully, so a query it echoes must go even when
    the exact URL string is not among the known secrets."""
    echoed = "[tcp @ 0x1] Connection to https://other-cdn.example/live.flv?token=SECRETTOKEN failed\n"
    out = redact_signed_url(echoed, SIGNED_URL)

    assert "SECRETTOKEN" not in out
    assert "https://other-cdn.example/live.flv?REDACTED" in out


def test_redaction_reaches_a_query_the_url_pattern_cannot_span():
    """A ``|`` ends the pattern's character class; the exact known URL still has to go whole."""
    url = "https://cdn.example/live.flv?sign=abc|defghijkl"
    out = redact_signed_url(f"opening {url}\n", url)

    assert "defghijkl" not in out
    assert out == f"opening https://cdn.example/live.flv{REDACTION}\n"


def test_redaction_reaches_a_credential_echoed_without_its_url():
    out = redact_signed_url("[https] Authorization: token=Zm9vYmFyYmF6c3RyZWFt\n", SIGNED_URL)

    assert "Zm9vYmFyYmF6c3RyZWFt" not in out
    assert "token=REDACTED" in out


def test_redaction_leaves_an_ordinary_log_line_alone():
    line = "[segment] Writing 'segment_000007.mkv' of 1200.4 kbytes\n"
    assert redact_signed_url(line, SIGNED_URL) == line
    assert redact_signed_url("", SIGNED_URL) == ""


def test_redaction_is_stable_when_a_line_is_scrubbed_twice():
    once = redact_signed_url(f"opening {SIGNED_URL}\n", SIGNED_URL)
    assert redact_signed_url(once, SIGNED_URL) == once


def test_start_pipes_the_recorder_output_instead_of_logging_it_raw(tmp_path, monkeypatch):
    """The security property is a property of ``start``, not of a helper nobody calls:
    FFmpeg's output has to come back through a pipe so every line can be scrubbed."""
    calls: Dict[str, Any] = {}
    lines = [f"[flv @ 0x1] Opening '{SIGNED_URL}'\n".encode(),
             b"[segment] wrote segment_000000.mkv\n"]

    class _PipedProcess:
        def __init__(self) -> None:
            self.stdout = iter(lines)

        def poll(self) -> int:
            return 0

    def fake_popen(argv, **kwargs):
        calls["argv"] = argv
        calls["kwargs"] = kwargs
        return _PipedProcess()

    monkeypatch.setattr(backends.subprocess, "Popen", fake_popen)
    handle = FFmpegRecordingBackend(ffmpeg="ffmpeg").start(
        StreamSource(url=SIGNED_URL), tmp_path / "segments", 60.0)

    assert calls["kwargs"]["stdout"] is subprocess.PIPE
    assert calls["kwargs"]["stderr"] is subprocess.STDOUT
    assert calls["kwargs"].get("shell", False) is False
    assert handle.log_thread is not None
    handle.log_thread.join(5.0)

    text = handle.log_path.read_text(encoding="utf-8")
    assert REDACTION in text and CDN_PATH in text
    assert "segment_000000.mkv" in text
    for secret in SECRETS:
        assert secret not in text


def test_the_log_pump_drains_a_real_pipe_and_writes_only_redacted_bytes(tmp_path):
    """A real process, a real pipe and a real reader thread -- the mechanism, not a mock.

    The child also writes far more than a pipe buffer holds: a recorder nobody reads blocks
    once the kernel buffer fills, so draining is part of what this thread is for.
    """
    script = tmp_path / "noisy_recorder.py"
    script.write_text(
        "import sys\n"
        f"sys.stdout.write(\"[flv @ 0x1] Opening '{SIGNED_URL}'\\n\")\n"
        "sys.stdout.write('[flv @ 0x1] token=Zm9vYmFyYmF6c3RyZWFt was refused\\n')\n"
        "for n in range(4000):\n"
        "    sys.stdout.write(f'frame {n:04d} encoded, 812 kbytes\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8")

    out_dir = tmp_path / "session" / "segments"
    out_dir.mkdir(parents=True)
    log_path = out_dir / "recorder.log"
    process = subprocess.Popen([sys.executable, str(script)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    thread = FFmpegRecordingBackend()._attach_log(process, log_path, (SIGNED_URL,))
    thread.join(60.0)
    assert not thread.is_alive(), "the log pump outlived the process that fed it"

    text = log_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 4002
    for secret in SECRETS:
        assert secret not in text
    assert REDACTION in text and CDN_PATH in text
    assert "frame 3999" in text, "the pump stopped draining before the pipe emptied"
    process.wait(timeout=10)


def test_segment_names_are_parsed_and_globbed():
    assert segment_index(Path("segments/segment_000007.mkv")) == 7
    assert segment_index(Path("segment_42.mkv")) == 42
    assert segment_index(Path("recorder.log")) is None
    assert segment_index(Path("segments_2026.mkv")) is None
    assert segment_glob() == "segment_*.mkv"


def test_stop_escalates_quit_to_terminate_to_kill():
    class Stubborn:
        def __init__(self):
            self.stdin = None            # a dead pipe: asking ffmpeg to quit cannot work
            self.terminated = False
            self.killed = False

        def poll(self):
            return -9 if self.killed else None

        def wait(self, timeout=None):
            if self.killed:
                return -9
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 1)

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    process = Stubborn()
    handle = RecordingHandle(out_dir=Path("."), pattern="segment_%06d.mkv",
                             started_at="t", process=process)
    status = FFmpegRecordingBackend().stop(handle, timeout=0.01)

    assert process.terminated and process.killed
    assert status.running is False
    assert status.return_code == -9

    before = process.terminated
    FFmpegRecordingBackend().stop(handle, timeout=0.01)   # already closed: no re-escalation
    assert before is True


# ---------------------------------------------------------------------------
# recording job
# ---------------------------------------------------------------------------
def test_a_run_records_discovers_closes_and_writes_the_manifest(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1}, exit_after=3)
    context, events = _ctx()

    summary = _job(folder, backend).run(context)

    manifest = load_manifest(folder)
    assert _rows(manifest) == {0: "complete", 1: "complete"}
    assert manifest.status == "stopped"
    assert manifest.get(0).duration_seconds == 1200.0
    assert manifest.get(0).size_bytes == 4096
    assert manifest.get(1).ended_at is not None
    assert summary["to_analyze"] == [0, 1]
    assert summary["session_status"] == "stopped"
    assert summary["recorded_seconds"] == 2400.0
    assert summary["manifest"] == str(folder / MANIFEST_NAME)
    assert backend.start_number == 0
    assert backend.stop_calls == 0            # it exited on its own
    logs = [e.message for e in events if e.kind == "log"]
    assert "segment 0 opened" in logs
    assert "segment 1 opened" in logs
    assert any(line.startswith("segment 0 complete") for line in logs)
    assert any(line.startswith("session stopped") for line in logs)


def test_an_open_segment_is_never_offered_when_the_recorder_dies(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), steps={1: 0}, exit_after=2,
                          exit_code=1, error="ffmpeg exited with code 1")
    summary = _job(folder, backend).run(_ctx()[0])

    manifest = load_manifest(folder)
    assert manifest.status == "failed"
    assert _rows(manifest) == {0: "incomplete"}
    assert summary["to_analyze"] == []
    assert summary["reason"] == "ffmpeg exited with code 1"


def test_adopting_analysis_state_takes_only_what_another_writer_changed(tmp_path):
    folder = tmp_path / "session"
    written = new_manifest(folder, ROOM)
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    first = segments / "segment_000000.mkv"
    first.write_bytes(b"x" * 10)
    written.upsert_segment(first, index=0)
    written.save()

    mine = load_manifest(folder)                      # the recorder's copy
    theirs = load_manifest(folder)                    # an analysis pass's copy
    theirs.mark_analysis(0, "failed", analysis_notes="90000001-seg000000: blocked")
    theirs.save()

    assert mine.adopt_analysis_state() == 1
    assert mine.get(0).analysis_status == "failed"
    assert mine.get(0).analysis_notes == "90000001-seg000000: blocked"
    assert mine.get(0).status == "recording"          # the lifecycle half stays its own
    assert mine.adopt_analysis_state() == 0           # and adopting is idempotent


def test_a_poll_does_not_reopen_a_segment_a_concurrent_pass_just_judged(tmp_path):
    """Two writers share ``recording.json``; a poll must not erase a verdict it never read.

    Reproduced against a real live stream on 2026-10-04: an analysis pass judged a closed
    segment while the recorder kept polling, and the next recorder save rewrote the whole
    document from a copy that had never seen the verdict -- so the segment went back to
    ``unanalyzed`` and was analyzed again.
    """
    folder = tmp_path / "session"

    def judge(poll: int) -> None:
        if poll != 3:
            return                          # row 0 is closed on disk from poll 2 onward
        other = load_manifest(folder)
        assert other.get(0).status == "complete"
        other.mark_analysis(0, "analyzed", analysis_notes="90000001-seg000000: done")
        other.save()

    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1, 3: 2}, exit_after=4,
                          hook=judge)
    summary = _job(folder, backend).run(_ctx()[0])

    manifest = load_manifest(folder)
    assert _rows(manifest) == {0: "complete", 1: "complete", 2: "complete"}
    assert [manifest.get(i).analysis_status for i in range(3)] == \
        ["analyzed", "unanalyzed", "unanalyzed"]
    assert manifest.get(0).analysis_notes == "90000001-seg000000: done"
    assert "closed by the segment muxer" in manifest.get(0).notes
    assert summary["to_analyze"] == [1, 2]  # the judged row is not offered again


def test_a_verdict_that_lands_while_a_save_is_waiting_does_not_reopen_its_segment(
        tmp_path, monkeypatch):
    """The merge only helps if nobody writes between reading it and publishing it.

    A refused replace is retried for up to a second on Windows, so a recorder's write can land
    a whole second after the merge it was built from -- long enough for a verdict to appear in
    between and be overwritten. Same bug as the one :func:`adopt_analysis_state` fixed, in the
    window the retry opens: reproduced against the V0.4 queue on 2026-10-04, two segments and
    three analysis runs. The manifest lock is what closes it, and this test drives the exact
    interleaving instead of hoping a thread lands there.
    """
    folder = tmp_path / "session"
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    (segments / "segment_000000.mkv").write_bytes(b"x" * 4096)
    written = new_manifest(folder, ROOM, live_id="90000001", segment_seconds=1200.0)
    written.upsert_segment(segments / "segment_000000.mkv", index=0, status="complete",
                           duration_seconds=1200.0)
    written.save()

    mine = load_manifest(folder)                  # the recorder's copy, from before the verdict
    mine.status = "stopped"
    judged = threading.Event()

    def judge() -> None:
        theirs = load_manifest(folder)
        theirs.mark_analysis(0, "analyzed", analysis_notes="2 burst(s)")
        theirs.save_adopting_recording()
        judged.set()

    real_replace = fsutil._replace_with_retry
    def stalled_replace(tmp_name: str, target: Path) -> None:
        if Path(target) == mine.path:
            threading.Thread(target=judge, daemon=True).start()
            time.sleep(0.2)              # the verdict is being written while this save holds on
        real_replace(tmp_name, target)

    monkeypatch.setattr(fsutil, "_replace_with_retry", stalled_replace)
    mine.save_adopting_analysis()

    assert judged.wait(5.0), "the analysis side never got its save in"
    final = load_manifest(folder)
    assert final.get(0).analysis_status == "analyzed", "a stale merge erased a verdict"
    assert final.status == "stopped", "and the recorder's own lifecycle still reached the file"


def _cancel_when_two_segments_exist(poll: int, cancel: threading.Event) -> None:
    """Cancel once two segments exist, so one row is closed and one is still owned."""
    if poll >= 3:
        cancel.set()


def test_a_clean_stop_finalizes_the_segment_still_being_written(tmp_path):
    folder = tmp_path / "session"
    cancel = threading.Event()
    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1},
                          hook=lambda poll: _cancel_when_two_segments_exist(poll, cancel))
    context = JobContext(name="recording-test", _emit=lambda e: None, _cancel=cancel)

    with pytest.raises(JobCancelled):
        _job(folder, backend).run(context)

    manifest = load_manifest(folder)
    assert backend.stop_calls == 1
    assert manifest.status == "stopped"
    assert manifest.stop_reason == "stopped by the user"
    assert _rows(manifest) == {0: "complete", 1: "complete"}
    assert "closed by a graceful stop" in manifest.get(1).notes
    assert "closed by the segment muxer" in manifest.get(0).notes


def test_a_recorder_that_will_not_quit_cleanly_leaves_the_open_row_untrusted(tmp_path):
    folder = tmp_path / "session"
    cancel = threading.Event()
    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1}, stop_code=-9,
                          hook=lambda poll: _cancel_when_two_segments_exist(poll, cancel))
    context = JobContext(name="recording-test", _emit=lambda e: None, _cancel=cancel)

    with pytest.raises(JobCancelled):
        _job(folder, backend).run(context)

    manifest = load_manifest(folder)
    # The muxer had moved past row 0, so that file finished; row 1 died with the recorder.
    assert _rows(manifest) == {0: "complete", 1: "incomplete"}
    assert [s.index for s in manifest.segments_to_analyze()] == [0]


def test_cancellation_before_any_segment_leaves_an_empty_stopped_session(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder))
    context, _ = _ctx(cancel=True)

    with pytest.raises(JobCancelled):
        _job(folder, backend).run(context)

    assert backend.started == 1
    assert backend.stop_calls == 1
    manifest = load_manifest(folder)
    assert manifest.status == "stopped"
    assert manifest.segments == []


def test_resume_appends_numbering_and_does_not_requeue_processed_rows(tmp_path):
    folder = tmp_path / "session"
    first = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1}, exit_after=3)
    _job(folder, first).run(_ctx()[0])

    done = load_manifest(folder)
    done.mark_analysis(0, "analyzed")
    done.mark_analysis(1, "analyzed")
    done.save()

    second = FakeBackend(segments_dir(folder), steps={1: 2}, exit_after=2)
    summary = _job(folder, second).run(_ctx()[0])

    assert second.start_number == 2          # continues the series, never overwrites
    manifest = load_manifest(folder)
    assert [s.index for s in manifest.segments] == [0, 1, 2]
    assert _rows(manifest) == {0: "complete", 1: "complete", 2: "complete"}
    assert manifest.get(0).analysis_status == "analyzed"
    assert summary["to_analyze"] == [2]      # analyzed rows are not offered again
    assert summary["segments"] == 3


def test_resume_demotes_rows_left_recording_by_an_interrupted_run(tmp_path):
    folder = tmp_path / "session"
    broken = new_manifest(folder, ROOM)
    segments = segments_dir(folder)
    segments.mkdir(parents=True)
    orphan = segments / "segment_000000.mkv"
    orphan.write_bytes(b"x" * 512)
    broken.upsert_segment(orphan, index=0)
    broken.save()
    assert broken.get(0).status == "recording"

    backend = FakeBackend(segments_dir(folder), steps={1: 1}, exit_after=2)
    context, events = _ctx()
    _job(folder, backend).run(context)

    assert _rows(load_manifest(folder)) == {0: "incomplete", 1: "complete"}
    assert backend.start_number == 1
    assert any("marked incomplete" in e.message for e in events if e.kind == "log")


def test_resume_refuses_a_manifest_from_another_room(tmp_path):
    folder = tmp_path / "session"
    new_manifest(folder, "999")
    backend = FakeBackend(segments_dir(folder))
    with pytest.raises(RecordingError, match="belongs to room 999"):
        _job(folder, backend).run(_ctx()[0])
    assert backend.started == 0


def test_a_refusal_to_resume_leaves_the_existing_manifest_untouched(tmp_path):
    folder = tmp_path / "session"
    path = new_manifest(folder, ROOM).path
    original = path.read_text(encoding="utf-8")
    backend = FakeBackend(segments_dir(folder))

    with pytest.raises(RecordingError, match="already exists"):
        _job(folder, backend, resume=False).run(_ctx()[0])

    assert path.read_text(encoding="utf-8") == original
    assert backend.started == 0


def test_a_room_that_cannot_be_resolved_creates_no_manifest(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder))
    with pytest.raises(ResolveError):
        _job(folder, backend, resolver=StaticStreamResolver({})).run(_ctx()[0])
    assert not (folder / MANIFEST_NAME).exists()
    assert backend.started == 0


def test_a_backend_that_cannot_start_marks_the_session_failed(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), start_error="no such binary")
    context, events = _ctx()
    with pytest.raises(RecordingError, match="no such binary"):
        _job(folder, backend).run(context)

    manifest = load_manifest(folder)
    assert manifest.status == "failed"
    assert "could not start the recorder" in manifest.stop_reason
    assert backend.stop_calls == 0
    assert any("no such binary" in e.message for e in events if e.kind == "log")


def test_a_bad_room_or_segment_request_is_refused_up_front(tmp_path):
    backend = FakeBackend(tmp_path)
    with pytest.raises(RecordingError, match="needs a room id"):
        RecordingJob("  ", tmp_path, _resolver(), backend)
    with pytest.raises(RecordingError, match="segment_seconds must be positive"):
        RecordingJob(ROOM, tmp_path, _resolver(), backend, segment_seconds=0)


def test_a_duration_limit_stops_the_recorder_without_external_input(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), steps={1: 0}, stop_code=0)
    summary = _job(folder, backend, duration_limit=0.0).run(_ctx()[0])

    assert backend.stop_calls == 1
    assert summary["reason"] == "recorded 0 s"
    assert _rows(load_manifest(folder)) == {0: "complete"}


def test_progress_is_indeterminate_until_a_limit_is_known(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1}, exit_after=3)
    context, events = _ctx()
    _job(folder, backend).run(context)

    progress = [e for e in events if e.kind == "progress"]
    assert progress
    assert all(e.progress is None for e in progress)
    assert any("segment(s) complete" in e.message for e in progress)

    other_folder = tmp_path / "two"
    limited = FakeBackend(segments_dir(other_folder), steps={1: 0, 2: 1}, exit_after=3)
    _, other_events = _ctx()
    _job(other_folder, limited, duration_limit=60.0).run(
        JobContext(name="x", _emit=other_events.append))
    fractions = [e.progress for e in other_events if e.kind == "progress"]
    assert fractions
    assert all(f is not None and 0.0 <= f <= 1.0 for f in fractions)


def test_the_job_runs_on_the_shared_runner_like_every_other_job(tmp_path):
    folder = tmp_path / "session"
    backend = FakeBackend(segments_dir(folder), steps={1: 0, 2: 1}, exit_after=3)
    events: List[JobEvent] = []
    runner = JobRunner(on_event=events.append)
    handle = runner.start(_job(folder, backend, poll_interval=0.05, sleeper=time.sleep,
                               name="recording-90000001"))
    assert runner.active == ["recording-90000001"]

    assert handle.wait(timeout=30.0)
    kinds = [e.kind for e in events]
    assert kinds[0] == "started"
    assert "progress" in kinds
    assert kinds[-1] == "finished"
    assert events[-1].result["to_analyze"] == [0, 1]
    assert load_manifest(folder).status == "stopped"


def test_a_running_job_can_be_cancelled_through_its_handle(tmp_path):
    folder = tmp_path / "session"
    writing = threading.Event()
    backend = FakeBackend(segments_dir(folder), steps={1: 0},
                          hook=lambda poll: writing.set())
    events: List[JobEvent] = []
    handle = JobRunner(on_event=events.append).start(
        _job(folder, backend, poll_interval=0.05, sleeper=time.sleep))
    assert writing.wait(5.0)
    handle.cancel()

    assert handle.wait(timeout=30.0)
    assert events[-1].kind == "cancelled"
    assert backend.stop_calls == 1
    manifest = load_manifest(folder)
    assert manifest.status == "stopped"
    assert _rows(manifest) == {0: "complete"}


# ---------------------------------------------------------------------------
# the real recorder, against a local file (no network, no live stream)
# ---------------------------------------------------------------------------
def _generate_fixture(out_path: Path, duration: float) -> None:
    """A tiny local clip with a short GOP.

    Stream copy can only split a recording at keyframes, so the fixture forces one every
    second; that also explains why a real livestream's segments land near the requested
    length rather than exactly on it.
    """
    args = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
        "-f", "lavfi", "-i", f"color=c=black:s=64x64:d={duration}:r=10",
        "-shortest", "-acodec", "aac", "-ar", "16000", "-ac", "1",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-g", "10", str(out_path),
    ]
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[:300])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_real_ffmpeg_segments_a_local_file_through_the_job(tmp_path):
    source = tmp_path / "input.mp4"
    try:
        _generate_fixture(source, 6.0)
    except (RuntimeError, OSError) as e:
        pytest.skip(f"cannot build the local fixture: {e}")

    folder = tmp_path / "session"
    resolver = StaticStreamResolver({"local": StreamSource(url=str(source),
                                                            label="generated fixture")})
    job = RecordingJob("local", folder, resolver, FFmpegRecordingBackend(),
                       segment_seconds=2.0, poll_interval=0.2)
    context, events = _ctx()
    summary = job.run(context)

    files = sorted(segments_dir(folder).glob("segment_*.mkv"))
    assert len(files) >= 2, [e.message for e in events if e.kind == "log"]
    assert all(path.stat().st_size > 0 for path in files)

    manifest = load_manifest(folder)
    assert manifest.status == "stopped"
    assert summary["counts"]["complete"] == len(files)
    assert [s.index for s in manifest.segments] == list(range(len(files)))
    assert [manifest.resolve(s).name for s in manifest.segments] == [p.name for p in files]
    assert manifest.segments_to_analyze(), "a finished recording must queue its segments"
    # ffprobe is a separate binary; measure durations only when this machine has it.
    if shutil.which("ffprobe") is not None:
        assert summary["recorded_seconds"] == pytest.approx(6.0, abs=1.5), \
            [s.duration_seconds for s in manifest.segments]
