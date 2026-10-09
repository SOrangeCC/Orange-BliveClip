"""Tests for the atomic-write seam (``app.storage.fsutil``).

These exist because of a Windows behaviour the shared recording manifest runs into: a
replace onto a file another thread has open for reading is refused with
``PermissionError [WinError 5]``. On POSIX the replace would simply win, so the tests below
assert the property that matters on every platform -- a transient lock is waited out, a real
one is reported -- rather than the error text of one OS.

The other half is :func:`fsutil.advisory_lock`. Retrying a write keeps the document readable
but cannot keep a writer's *content* current, and both the recorder and the analysis queue
merge the other's fields before saving. These lock tests drive the exclusion directly --
between two threads, through a crash, and on both platforms -- because the interleaving they
protect is the one thing a timing-based test cannot pin down.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.storage import fsutil

#: A reader handle only blocks a replace on Windows; POSIX lets the replace win.
windows_lock = pytest.mark.skipif(
    os.name != "nt",
    reason="POSIX does not refuse a replace onto an open reader, so there is no lock to wait out")


def _writer_thread(path: Path, payload: str, done: dict) -> threading.Thread:
    def run() -> None:
        try:
            fsutil.atomic_write_text(path, payload)
            done["ok"] = True
        except Exception as e:                       # reported, never swallowed
            done["error"] = f"{type(e).__name__}: {e}"
    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_a_write_waits_out_a_reader_that_is_about_to_let_go(tmp_path):
    path = tmp_path / "recording.json"
    fsutil.atomic_write_text(path, '{"v": 1}')
    held = path.open("r", encoding="utf-8")           # the lock a concurrent poll takes
    done: dict = {}

    thread = _writer_thread(path, '{"v": 2}', done)
    time.sleep(0.05)                                  # still held: the write may not land yet
    held.close()
    thread.join(30.0)

    assert not thread.is_alive()
    assert done.get("ok"), done
    assert fsutil.read_json(path) == {"v": 2}


@windows_lock
def test_a_lock_that_never_clears_is_reported_not_swallowed(tmp_path, monkeypatch):
    monkeypatch.setattr(fsutil, "REPLACE_WAITS", (0.005, 0.005, 0.005))
    path = tmp_path / "recording.json"
    fsutil.atomic_write_text(path, '{"v": 1}')
    held = path.open("r", encoding="utf-8")
    done: dict = {}

    thread = _writer_thread(path, '{"v": 2}', done)
    thread.join(30.0)
    held.close()

    assert "error" in done and "Permission" in done["error"], done
    assert fsutil.read_json(path) == {"v": 1}, "a refused write must not half-replace the file"


@windows_lock
def test_a_refused_write_leaves_no_temp_file_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(fsutil, "REPLACE_WAITS", (0.005,))
    path = tmp_path / "state.json"
    fsutil.atomic_write_text(path, "{}")
    held = path.open("r", encoding="utf-8")
    try:
        with pytest.raises(PermissionError):
            fsutil.atomic_write_text(path, '{"v": 2}')
    finally:
        held.close()

    assert list(tmp_path.glob(".tmp_*")) == []


def test_a_reader_releases_the_file_before_parsing_it(tmp_path, monkeypatch):
    """``read_json`` closes the handle before it parses.

    That hold is what refuses a concurrent replace on Windows, so the ordering is asserted
    directly -- and on every platform -- by watching the file object rather than by racing.
    """
    path = tmp_path / "state.json"
    fsutil.write_json(path, {"v": 1})
    real_open, real_loads = Path.open, json.loads
    opened: list = []

    def tracking_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        opened.append(handle)
        return handle

    def loads_after_close(text: str):
        assert opened and opened[-1].closed, "the file was still held while parsing"
        return real_loads(text)

    monkeypatch.setattr(Path, "open", tracking_open)
    monkeypatch.setattr(fsutil.json, "loads", loads_after_close)
    assert fsutil.read_json(path) == {"v": 1}
    assert len(opened) == 1


def test_a_read_waits_out_a_replace_that_is_still_landing(tmp_path, monkeypatch):
    """The mirror case, and the one that crashed a GUI refresh: opening a file the instant a
    replace is swapping it in is refused too. A poll must wait, not report a state it never
    read."""
    path = tmp_path / "state.json"
    fsutil.write_json(path, {"v": 1})
    refusals = [PermissionError(13, "Permission denied"), PermissionError(13, "Permission denied")]
    real_open = Path.open
    calls: list = []

    def flaky_open(self, *args, **kwargs):
        calls.append(self.name)
        if refusals:
            refusals.pop(0)
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(fsutil.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(Path, "open", flaky_open)
    assert fsutil.read_json(path) == {"v": 1}
    assert len(calls) == 3, "the read gave up before the swap finished"


def test_a_read_that_never_gets_through_still_reports(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    fsutil.write_json(path, {"v": 1})
    attempts: list = []

    def always_refused(self, *args, **kwargs):
        attempts.append(1)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(fsutil, "READ_WAITS", (0.005, 0.005))
    monkeypatch.setattr(fsutil.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(Path, "open", always_refused)
    with pytest.raises(PermissionError):
        fsutil.read_json(path)
    assert len(attempts) == 3, "the retry budget is bounded, not indefinite"


def test_a_missing_file_is_not_retried(tmp_path, monkeypatch):
    """Only a lock is transient. A file that is simply absent must stay a plain, fast error."""
    monkeypatch.setattr(fsutil.time, "sleep",
                        lambda seconds: pytest.fail("a missing file should not be retried"))
    with pytest.raises(FileNotFoundError):
        fsutil.read_json(tmp_path / "never-written.json")


# --- the writer lock ---------------------------------------------------------

def test_a_second_writer_is_turned_away_until_the_first_leaves(tmp_path):
    """One read-modify-write at a time, in this process."""
    path = tmp_path / "recording.json"
    inside, release = threading.Event(), threading.Event()
    order: list = []

    def holder() -> None:
        with fsutil.advisory_lock(path):
            inside.set()
            release.wait(10.0)
            order.append("first")

    thread = threading.Thread(target=holder)
    thread.start()
    assert inside.wait(10.0)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        with fsutil.advisory_lock(path, timeout=0.2):
            order.append("second")
    assert time.monotonic() - started < 5.0, "waiting for the lock is bounded"

    release.set()
    thread.join(10.0)
    with fsutil.advisory_lock(path, timeout=5.0):
        order.append("second")
    assert order == ["first", "second"], "the lock is only held for the section"


def test_a_holder_that_raises_still_gives_the_lock_up(tmp_path):
    """A failed save must not leave the manifest unwritable for the rest of the session."""
    path = tmp_path / "recording.json"
    with pytest.raises(RuntimeError):
        with fsutil.advisory_lock(path):
            raise RuntimeError("the write blew up inside the section")

    entered: list = []
    with fsutil.advisory_lock(path, timeout=5.0):
        entered.append("next writer")
    assert entered == ["next writer"]


def test_a_process_that_dies_leaves_the_lock_free(tmp_path):
    """The lock is the OS's, so a crashed writer cannot strand the document.

    A create-the-marker lock would need stale-lock logic and a rule about who may delete it;
    a byte-range/flock lock disappears with the handle. The child is killed rather than
    allowed to finish, because being killed while holding it is the case being tested.
    """
    path = tmp_path / "recording.json"
    code = ("import sys, time\n"
            "sys.path.insert(0, {repo!r})\n"
            "from app.storage import fsutil\n"
            "from pathlib import Path\n"
            "with fsutil.advisory_lock(Path(sys.argv[1])):\n"
            "    print('held', flush=True)\n"
            "    time.sleep(60)\n").format(repo=str(Path(fsutil.__file__).parents[2]))

    child = subprocess.Popen([sys.executable, "-c", code, str(path)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(TimeoutError):
            with fsutil.advisory_lock(path, timeout=0.3):
                pass
    finally:
        child.kill()
        child.wait(10)

    with fsutil.advisory_lock(path, timeout=5.0):
        assert Path(str(path) + ".lock").exists(), \
            "the sidecar stays: deleting it would let two writers lock two different files"
