"""One job abstraction for the whole GUI, so no page invents its own threading.

Long work -- ASR, analysis, FFmpeg, future export, subtitle generation -- runs on a
worker thread and reports back through a single event vocabulary:
``started``, ``progress``, ``log``, ``finished``, ``failed``, ``cancelled``. The Qt layer
subscribes once and marshals events onto the GUI thread; nothing else needs to know a
thread exists.

This module is Qt-free on purpose: the runner is testable without a display.
"""

from __future__ import annotations

import threading
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

EVENT_KINDS = ("started", "progress", "log", "finished", "failed", "cancelled")

Listener = Callable[["JobEvent"], None]


@dataclass(frozen=True)
class JobEvent:
    kind: str
    job: str
    message: str = ""
    progress: Optional[float] = None
    result: Any = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"unknown job event kind: {self.kind!r}")


class JobCancelled(RuntimeError):
    """Raised by :meth:`JobContext.check_cancelled` when the caller asked to stop."""


@dataclass
class JobContext:
    """The only surface a job has for talking to the application."""

    name: str
    _emit: Listener = field(repr=False, default=lambda event: None)
    _cancel: threading.Event = field(repr=False, default_factory=threading.Event)

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled(self.name)

    def progress(self, fraction: Optional[float], message: str = "") -> None:
        if fraction is not None and not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(f"progress must be within 0..1, got {fraction!r}")
        self._emit(JobEvent("progress", self.name, message=message,
                            progress=None if fraction is None else round(float(fraction), 4)))

    def log(self, message: str) -> None:
        self._emit(JobEvent("log", self.name, message=str(message)))

    def child(self, name: str) -> "JobContext":
        """A context for work this job runs inside its own thread.

        Same emitter, same cancellation event, different label: the nested work reports as
        its own job in a log view, and cancelling the parent reaches it. Used when one job
        legitimately drives another instead of duplicating the other's logic.
        """
        return JobContext(name=name, _emit=self._emit, _cancel=self._cancel)


class Job(ABC):
    """A unit of long-running work. ``run`` must poll ``ctx.check_cancelled`` when it
    can, and may call ``ctx.progress`` -- it must never touch widgets."""

    name: str = "job"

    @abstractmethod
    def run(self, ctx: JobContext) -> Any:
        raise NotImplementedError


@dataclass
class JobHandle:
    job: Job
    context: JobContext
    thread: Optional[threading.Thread] = None
    _cancel: threading.Event = field(repr=False, default_factory=threading.Event)

    def cancel(self) -> None:
        self._cancel.set()
        self.context._cancel.set()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self.thread is None:
            return True
        self.thread.join(timeout)
        return not self.thread.is_alive()


class JobRunner:
    """Start jobs on background threads and publish their events to whoever is watching."""

    def __init__(self, on_event: Optional[Listener] = None) -> None:
        self._listeners: List[Listener] = [] if on_event is None else [on_event]
        self._handles: List[JobHandle] = []
        self._lock = threading.Lock()

    def add_listener(self, listener: Listener) -> None:
        """Watch what runs on this runner, without replacing its first listener.

        A recorder control and the job panel both need to see the same events: one updates
        its own state from them, the other renders them. There is still exactly one runner
        per application, so no component gets to invent its own threading.
        """
        with self._lock:
            if listener not in self._listeners:
                self._listeners = [*self._listeners, listener]

    def emit(self, event: JobEvent) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # a UI callback must never abort the work it reports on
                traceback.print_exc()

    def start(self, job: Job) -> JobHandle:
        cancel = threading.Event()
        context = JobContext(name=job.name, _emit=self.emit, _cancel=cancel)
        handle = JobHandle(job=job, context=context, _cancel=cancel)
        thread = threading.Thread(target=self._run, args=(job, context, cancel, handle),
                                  name=f"blive-job-{job.name}", daemon=True)
        handle.thread = thread
        with self._lock:
            self._handles = [h for h in self._handles if h.running]
            self._handles.append(handle)
        thread.start()
        return handle

    def _run(self, job: Job, context: JobContext, cancel: threading.Event,
             handle: JobHandle) -> None:
        self.emit(JobEvent("started", job.name))
        try:
            result = job.run(context)
        except JobCancelled:
            self.emit(JobEvent("cancelled", job.name, message="cancelled by the user"))
        except Exception as e:
            detail = "".join(traceback.format_exception_only(type(e), e)).strip()
            self.emit(JobEvent("failed", job.name, message=detail,
                               error=type(e).__name__))
        else:
            self.emit(JobEvent("finished", job.name, message="done", result=result))

    def cancel_all(self) -> None:
        with self._lock:
            handles = list(self._handles)
        for handle in handles:
            handle.cancel()

    @property
    def active(self) -> List[str]:
        with self._lock:
            return [h.job.name for h in self._handles if h.running]


def status_line(event: JobEvent) -> str:
    """Compact rendering for the status bar / log view."""
    if event.kind == "progress" and event.progress is not None:
        return f'{event.job}: {event.progress * 100:5.1f}% {event.message}'.rstrip()
    suffix = f' -- {event.error}' if event.kind == "failed" and event.error else ""
    return f'{event.job}: {event.kind}{suffix}'
