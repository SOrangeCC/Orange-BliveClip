"""Opt-in real recording against a live Bilibili room. Off by default, and skipped unless
a room is named, because an offline room's playurl answer is refused by the CDN (see
``.probe-playurl/endpoint-verification.json``): a skipped test is honest, a faked pass
would not be.

To run it, pick a room that is **actually broadcasting** and record a short window:

    BLIVE_RECORD_ROOM=90000001 python -m pytest tests/test_live_recording.py -q -s

Optional: ``BLIVE_RECORD_SECONDS`` (wall-clock capture length, default 45) and
``BLIVE_RECORD_KEEP=1`` to leave the files for inspection instead of deleting them.
Nothing here is long-running, and the media goes to a system temp directory, never into
the repository.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.gui.core.jobs import JobContext
from app.recording.backends import FFmpegRecordingBackend, segments_dir
from app.recording.bilibili import BilibiliStreamResolver
from app.recording.job import RecordingJob
from app.recording.manifest import load_manifest

ROOM = os.environ.get("BLIVE_RECORD_ROOM", "").strip()
SECONDS = float(os.environ.get("BLIVE_RECORD_SECONDS", "45") or 45)
KEEP = bool(os.environ.get("BLIVE_RECORD_KEEP"))

pytestmark = pytest.mark.skipif(
    not ROOM,
    reason="set BLIVE_RECORD_ROOM=<living room id> to exercise the real stream path",
)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_a_short_real_recording_produces_readable_segments():
    out = Path(tempfile.mkdtemp(prefix="blive-live-"))
    events: list = []
    try:
        settings = Settings()
        job = RecordingJob(ROOM, out / "session", BilibiliStreamResolver(settings),
                           FFmpegRecordingBackend(),
                           segment_seconds=min(1200.0, max(30.0, SECONDS / 2)),
                           duration_limit=SECONDS, poll_interval=1.0)
        summary = job.run(JobContext(name="recording", _emit=events.append))

        manifest = load_manifest(out / "session")
        assert summary["session_status"] == "stopped", summary
        assert manifest.source_url, "the resolved stream url must be recorded"
        complete = [s for s in manifest.segments if s.status == "complete"]
        assert complete, [e.message for e in events if e.kind == "log"]

        for segment in complete:
            path = manifest.resolve(segment)
            assert path.is_file() and path.stat().st_size > 0, str(path)
            assert segment.size_bytes == path.stat().st_size
            if shutil.which("ffprobe"):
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_streams", "-show_format",
                     "-of", "default=noprint_wrappers=1", str(path)],
                    capture_output=True, timeout=60)
                assert probe.returncode == 0, probe.stderr.decode("utf-8", "replace")[:400]
                text = probe.stdout.decode("utf-8", "replace")
                assert "codec_type=video" in text and "codec_type=audio" in text, text[:400]
                print(f"segment {segment.index}: {path.name}, "
                      f"{path.stat().st_size} bytes, {segment.duration_seconds} s")
        print("manifest:", manifest.path)
        print("analysis queue:", [s.index for s in manifest.segments_to_analyze()])
    finally:
        if KEEP:
            print("kept:", out)
        else:
            shutil.rmtree(out, ignore_errors=True)
