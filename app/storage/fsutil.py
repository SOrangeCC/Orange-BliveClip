"""Filesystem helpers: atomic writes, an advisory lock, and JSON round-tripping.

Raw JSON is persisted with atomic write (write temp -> fsync -> replace) so a
crash mid-download never leaves a half-written page file that the collector
would then treat as a valid, already-fetched page.

Windows adds a constraint the shared recording manifest runs straight into: a replace onto a
file another thread has open for reading is refused with ``PermissionError [WinError 5]``,
because a normal Python reader does not share its handle for deletion -- and a reader that
opens the file while a replace is landing is refused the same way. Two jobs share
``recording.json`` by design (the recorder and the analysis queue) and a GUI polls it on a
timer, so both directions wait out the other for a short, bounded window. Losing a manifest
write, or crashing a refresh over a momentary lock, is worse than one more attempt.

Waiting is not enough on its own though, because each writer's *content* also has to be
current: see :func:`advisory_lock`.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

if os.name == "nt":                      # pragma: no cover - platform specific
    import msvcrt
else:                                   # pragma: no cover - platform specific
    import fcntl

#: How long a writer waits to be allowed to save. The lock is held for one read of the
#: document plus one write of it, so a wait of this length means another process is stuck.
LOCK_TIMEOUT_SECONDS = 10.0

#: How often to retry a refused lock attempt.
LOCK_POLL_SECONDS = 0.005

#: How long to keep trying a refused replace. ~0.7 s total covers a concurrent reader and
#: is short enough that a genuinely stuck lock still surfaces as an error in this run.
REPLACE_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)

#: The mirror case: opening a file while another thread is replacing it is refused too, and a
#: reader (the GUI's 2-second poll, the analysis queue) has to wait out the swap rather than
#: report a state it never read.
READ_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)

#: ``ERROR_ACCESS_DENIED`` (a handle without delete-sharing) and ``ERROR_SHARING_VIOLATION``.
_TRANSITIVE_WINERRORS = (5, 32)


def _is_transient_lock(error: OSError) -> bool:
    """Is this refusal "somebody is holding the destination", i.e. worth another attempt?"""
    return isinstance(error, PermissionError) \
        or getattr(error, "winerror", None) in _TRANSITIVE_WINERRORS


def _replace_with_retry(tmp_name: str, path: Path) -> None:
    for wait in REPLACE_WAITS:
        try:
            os.replace(tmp_name, path)
            return
        except OSError as error:
            if not _is_transient_lock(error):
                raise
            time.sleep(wait)
    os.replace(tmp_name, path)


def _byte_lock(handle: Any, exclusive: bool) -> None:
    """Lock (or unlock) the first byte of an open handle, without blocking."""
    if os.name == "nt":
        mode = msvcrt.LK_NBLCK if exclusive else msvcrt.LK_UNLCK
        handle.seek(0)
        msvcrt.locking(handle.fileno(), mode, 1)
    else:
        flag = fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_UN
        fcntl.flock(handle.fileno(), flag)


@contextmanager
def advisory_lock(target: Path, *, timeout: float = LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Hold ``<target>.lock`` exclusively -- for one writer at a time, threads and processes.

    :func:`_replace_with_retry` makes a shared document *survive* concurrent writes; it cannot
    make them *correct*. Both writers of ``recording.json`` read it, merge the fields the other
    one owns, and write the result back, and a retry puts that write seconds after the read it
    was based on -- long enough for the other writer's newer state to be published and then
    overwritten. A stale verdict is worse than a lost write: the segment reads as never
    analyzed and gets analyzed again. So the whole read-modify-write happens inside this lock.

    A sidecar file rather than the document, because the document is replaced on every save
    and a lock on a replaced file means nothing. An OS lock rather than a create-the-marker
    dance, because the OS drops it when the holder exits -- a crashed recorder cannot leave the
    manifest permanently unwritable, and there is no stale lock to clean up. The sidecar itself
    is left in place on purpose: deleting it would let a second writer lock a *new* file while
    a first is still inside the section.
    """
    lock_path = Path(str(target) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        handle.seek(0)
        deadline = time.monotonic() + timeout
        while True:
            try:
                _byte_lock(handle, True)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{lock_path} is still held by another writer after {timeout:.1f} s") \
                        from None
                time.sleep(LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            _byte_lock(handle, False)
    finally:
        handle.close()


def _read_text(path: Path) -> str:
    """Read a file, waiting out a replace that is still landing on it."""
    attempt = 0
    while True:
        try:
            with path.open("r", encoding="utf-8") as f:
                return f.read()
        except PermissionError as error:
            if not _is_transient_lock(error) or attempt >= len(READ_WAITS):
                raise
            time.sleep(READ_WAITS[attempt])
            attempt += 1


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file in same dir + replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(tmp_name, path)
    except BaseException:
        # Best-effort cleanup of the temp file on failure.
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except OSError:
            pass
        raise


def write_json(path: Path, obj: Any) -> None:
    """Serialize ``obj`` as pretty JSON and write it atomically."""
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    atomic_write_text(path, text)


def read_json(path: Path) -> Any:
    """Read JSON, closing the file before parsing it.

    The open handle is what refuses a concurrent replace on Windows, so the read is kept as
    short as possible and the parse happens off-disk. A replace that is still landing refuses
    this read in return, which :func:`_read_text` waits out.
    """
    return json.loads(_read_text(Path(path)))


def read_json_dict(path: Path) -> Dict[str, Any]:
    obj = read_json(path)
    if not isinstance(obj, dict):
        raise ValueError(f"expected a JSON object in {path}, got {type(obj).__name__}")
    return obj
