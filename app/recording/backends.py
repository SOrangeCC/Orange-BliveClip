"""Recording backends: how a stream becomes segment files on disk.

The GUI never sees an FFmpeg command line. :class:`RecordingBackend` is the contract --
start, poll, stop, discover segments -- and :class:`FFmpegRecordingBackend` is the Phase 1
implementation: one long-lived ``ffmpeg`` process using its own segment muxer, so the split
into ~20-minute pieces happens inside FFmpeg rather than in a Python loop that would have
to restart the recorder.

Three deliberate limits are documented here instead of hidden:

* The process is started with pipes to a log file, never through a shell, and no command
  string is ever built by concatenation -- an untrusted stream URL cannot inject argv.
* Stopping is not guaranteed to land on a clean segment boundary. FFmpeg is asked to quit
  gracefully and, if it does not answer in time, is terminated; a segment the recorder
  still held is then marked ``incomplete`` by the manifest rather than trusted.
* A signed stream URL is a bearer credential, and FFmpeg echoes the input URL into its own
  diagnostics. The log is therefore scrubbed line by line before it reaches the file: the
  path stays so a person can tell which CDN and file were used, every query string and
  every credential the source was built from goes. See :func:`redact_signed_url`.
"""

from __future__ import annotations

import re
import subprocess
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

from ..clips.extract import ffmpeg_available

#: Windows gives a console child of a console-less parent a black window of its own. The
#: packaged app is console-less (PyInstaller ``console=False``) and ffmpeg is a console
#: program, so every recorder start would otherwise flash a terminal at the person watching
#: the Recording page. Zero everywhere else: the flag exists only on Windows.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: Segments are written as Matroska: stream copy into it survives a hard stop of all but
#: the open file, and it needs no re-encode of a live stream.
SEGMENT_SUFFIX = "mkv"
SEGMENT_PATTERN = f"segment_%06d.{SEGMENT_SUFFIX}"
SEGMENT_PREFIX = "segment_"
DEFAULT_SEGMENT_SECONDS = 1200.0
#: Segment files live in a subfolder of the recording session so the manifest and the
#: recorder log stay next to the session, not among thousands of media files.
SEGMENTS_SUBDIR = "segments"

#: What replaces a query string in a log line. A Bilibili playurl keeps its expiry and its
#: signature there -- ``token``, ``deadline``, ``sign``, ``cdn_key`` and whatever else the
#: CDN adds next season -- so the whole query goes rather than a list of names.
REDACTION = "?REDACTED"

#: What replaces a credential echoed on its own, with no URL around it for the pattern to
#: anchor on. Short query values are skipped: a two-character one would shred ordinary text.
SECRET_REDACTION = "REDACTED"
SECRET_MIN_LENGTH = 6

_URL_WITH_QUERY = re.compile(r"(https?://[^\s'\"<>|\[\]]+?)\?[^\s'\"<>|\[\]]*")


def _query_values(*urls: str) -> List[str]:
    """The values a signed URL carries, for scrubbing them where they appear alone."""
    values: List[str] = []
    for url in urls:
        _, _, query = (url or "").partition("?")
        for part in query.split("&"):
            _, _, value = part.partition("=")
            if len(value) >= SECRET_MIN_LENGTH:
                values.append(value)
    return values


def redact_signed_url(text: str, *urls: str) -> str:
    """Strip credentials out of one log line, keeping the part worth reading.

    Three passes on purpose. A known URL is replaced first because it is exact, so a query
    that contains a character the pattern below stops at still goes whole. Then every
    remaining ``http(s)`` query string is replaced, because FFmpeg does not echo an input
    faithfully -- it re-quotes, truncates and splits it across lines -- and a whitelist of
    parameter names would leak whatever name it had not been told about. Finally the values
    of the known URLs are removed wherever they survive, because a diagnostic can name a
    token without naming the URL that carried it.

    The URL path is deliberately kept: it says which CDN and which stream file the recorder
    used, which is the debugging information worth having. Credentials belong to the query in
    every source this project resolves.
    """
    out = text or ""
    known = sorted({u for u in urls if u}, key=len, reverse=True)
    for url in known:
        if url in out:
            base = url.split("?", 1)[0]
            out = out.replace(url, f"{base}{REDACTION}" if "?" in url else base)
    out = _URL_WITH_QUERY.sub(rf"\1{REDACTION}", out)
    for value in sorted(set(_query_values(*known)), key=len, reverse=True):
        out = out.replace(value, SECRET_REDACTION)
    return out


class RecordingError(RuntimeError):
    """The backend could not be started, or refused to stop cleanly."""


@dataclass(frozen=True)
class StreamSource:
    """One playable input for the recorder: a URL plus the headers it demands.

    ``live_id`` is the per-session uuid the source knows about, when it has one. It is
    recorded in the manifest because the danmaku side of the pipeline keys on it, and it
    is never inferred: a resolver that cannot read it leaves it None.

    ``user_agent`` exists because the 2026-10-04 live probe found the CDN answering
    ``403 Forbidden`` to FFmpeg's own ``Lavf/...`` agent and ``200`` to the very same URL
    with any explicit agent set, so the source -- not the recorder -- has to say which
    agent the request carries.
    """

    url: str
    referer: Optional[str] = None
    label: str = "source"
    live_id: Optional[str] = None
    user_agent: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.url).strip():
            raise RecordingError("a stream source needs a non-empty url")

    @property
    def redacted_url(self) -> str:
        """This source as it may be written to disk: path kept, whole query gone.

        A persisted playurl is a persisted bearer credential, and ``recording.json`` outlives
        the hour the signature is valid for, so the manifest stores this rather than
        :attr:`url`. The URL path stays because it says which CDN and file were used -- the
        part worth reading in a bug report.
        """
        return redact_signed_url(self.url)

    @property
    def origin(self) -> str:
        """``scheme://host/path`` with no query at all, for provenance that cannot leak."""
        parts = urlsplit(self.url)
        return f"{parts.scheme}://{parts.netloc}{parts.path}" if parts.netloc else self.url


@dataclass
class BackendStatus:
    """What the recorder process is doing right now."""

    running: bool
    return_code: Optional[int] = None
    message: str = ""
    error: Optional[str] = None


@dataclass
class RecordingHandle:
    """Bookkeeping for one started backend run."""

    out_dir: Path
    pattern: str
    started_at: str
    log_path: Optional[Path] = None
    process: Any = None
    #: The thread that scrubs and copies the recorder's own output into ``log_path``.
    log_thread: Any = None
    _closed: bool = field(default=False, repr=False)


def segments_dir(session_folder: Path) -> Path:
    """Where one session's segment files go, under the folder holding its manifest."""
    return Path(session_folder) / SEGMENTS_SUBDIR


def segment_index(path: Path) -> Optional[int]:
    """The number FFmpeg put in this file's name, or None if it is not a segment file."""
    stem = Path(path).stem
    if not stem.startswith(SEGMENT_PREFIX):
        return None
    tail = stem[len(SEGMENT_PREFIX):]
    return int(tail) if tail.isdigit() else None


def segment_glob() -> str:
    return f"{SEGMENT_PREFIX}*.{SEGMENT_SUFFIX}"


class RecordingBackend(ABC):
    """Start a segmented recording, report on it, stop it, and list what it wrote."""

    name = "backend"

    @abstractmethod
    def build_command(self, source: StreamSource, out_dir: Path,
                      segment_seconds: float, start_number: int = 0) -> List[str]:
        """The exact argv this backend would run. Must be a list, never a shell string."""

    @abstractmethod
    def start(self, source: StreamSource, out_dir: Path,
              segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
              start_number: int = 0) -> RecordingHandle:
        """Begin writing into ``out_dir``, numbering segments from ``start_number``.

        The offset is what lets a resumed session continue the file series instead of
        overwriting segments an earlier run already wrote.
        """
        raise NotImplementedError

    @abstractmethod
    def poll(self, handle: RecordingHandle) -> BackendStatus:
        raise NotImplementedError

    @abstractmethod
    def stop(self, handle: RecordingHandle, timeout: float = 10.0) -> BackendStatus:
        raise NotImplementedError

    def segments(self, handle: RecordingHandle) -> List[Path]:
        """Segment files written so far, oldest first -- the last one may still be open."""
        return sorted(Path(handle.out_dir).glob(segment_glob()))

    def available(self) -> bool:
        return True


class FFmpegRecordingBackend(RecordingBackend):
    """``ffmpeg -i <url> -c copy -f segment ...`` as one long-lived process."""

    name = "ffmpeg"

    def __init__(self, ffmpeg: str = "ffmpeg") -> None:
        self.ffmpeg = ffmpeg

    # --- argv ------------------------------------------------------------------

    def build_command(self, source: StreamSource, out_dir: Path,
                      segment_seconds: float, start_number: int = 0) -> List[str]:
        if segment_seconds <= 0:
            raise RecordingError(f"segment_seconds must be positive, got {segment_seconds}")
        if start_number < 0:
            raise RecordingError(f"start_number must be 0 or greater, got {start_number}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        argv = [self.ffmpeg, "-hide_banner", "-loglevel", "warning"]
        if source.referer:
            argv += ["-referer", source.referer]
        if source.user_agent:
            argv += ["-user_agent", source.user_agent]
        argv += [
            "-y",
            "-i", source.url,
            "-c", "copy",
            "-f", "segment",
            "-segment_time", f"{float(segment_seconds):g}",
            "-segment_format", SEGMENT_SUFFIX,
            "-reset_timestamps", "1",
            "-segment_start_number", str(int(start_number)),
            str(out_dir / SEGMENT_PATTERN),
        ]
        return argv

    def available(self) -> bool:
        return bool(ffmpeg_available())

    # --- process ---------------------------------------------------------------

    def start(self, source: StreamSource, out_dir: Path,
              segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
              start_number: int = 0) -> RecordingHandle:
        out_dir = Path(out_dir)
        argv = self.build_command(source, out_dir, segment_seconds, start_number)
        log_path = out_dir / "recorder.log"
        try:
            # stdout, not the file: FFmpeg repeats the input URL in its diagnostics and that
            # URL is a signed, expiring credential, so the line has to pass through
            # :func:`redact_signed_url` before it is anything on disk.
            process = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       creationflags=_NO_WINDOW)
        except OSError as e:
            raise RecordingError(f"could not start {self.ffmpeg}: {e}") from e
        try:
            log_thread = self._attach_log(process, log_path, (source.url,))
        except OSError as e:
            process.kill()
            process.wait()
            raise RecordingError(f"could not open {log_path}: {e}") from e
        return RecordingHandle(out_dir=out_dir, pattern=SEGMENT_PATTERN,
                               started_at=datetime.now(timezone.utc)
                               .isoformat(timespec="seconds"),
                               log_path=log_path, process=process,
                               log_thread=log_thread)

    def _attach_log(self, process: Any, log_path: Path,
                    secrets: Iterable[str]) -> threading.Thread:
        """Copy the recorder's output into ``log_path`` with the credentials scrubbed out."""
        thread = threading.Thread(target=self._pump_log,
                                  args=(process, open(log_path, "ab"),
                                        tuple(u for u in secrets if u)),
                                  name=f"blive-recorder-log-{log_path.parent.name}",
                                  daemon=True)
        thread.start()
        return thread

    @staticmethod
    def _pump_log(process: Any, log: Any, secrets: Tuple[str, ...]) -> None:
        """Drain the process' output until it closes.

        Reading is not optional: FFmpeg stops writing once its pipe buffer is full, and a
        recorder that blocks on stderr stops appending to the segment. The thread therefore
        lives exactly as long as the process and swallows its own errors -- a log that stops
        must never be able to stop a recording.
        """
        try:
            for raw in process.stdout:
                text = redact_signed_url(raw.decode("utf-8", "replace"), *secrets)
                log.write(text.encode("utf-8", "replace"))
                log.flush()
        except (OSError, ValueError):
            pass
        finally:
            try:
                log.close()
            except OSError:
                pass

    def poll(self, handle: RecordingHandle) -> BackendStatus:
        code = handle.process.poll()
        if code is None:
            return BackendStatus(running=True, message="recording")
        if code == 0:
            return BackendStatus(running=False, return_code=0, message="finished")
        return BackendStatus(running=False, return_code=code,
                             error=f"ffmpeg exited with code {code}")

    def stop(self, handle: RecordingHandle, timeout: float = 10.0) -> BackendStatus:
        """Ask ffmpeg to quit, then escalate. The open segment is not trusted either way."""
        if handle._closed:
            return self.poll(handle)
        try:
            handle.process.stdin.write(b"q\n")
            handle.process.stdin.flush()
        except (OSError, ValueError, AttributeError):
            pass                     # some builds never read stdin; terminate below
        try:
            handle.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            handle.process.terminate()
            try:
                handle.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                handle.process.kill()
                handle.process.wait(timeout=timeout)
        handle._closed = True
        if handle.log_thread is not None:
            # The exit diagnostics are the reason a person opens this file; give the reader
            # a moment to flush them rather than returning with the tail still in the pipe.
            handle.log_thread.join(timeout=2.0)
        return self.poll(handle)
