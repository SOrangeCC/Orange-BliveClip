"""V0.2 background recording (Phase 2).

The product path this package serves is: room id -> resolve the stream -> record
continuously -> split into segments -> stop safely -> leave a manifest -> analyze the
finished segments, all from a background job the window only starts, displays and stops.

Two boundaries keep it honest:

* Nothing in here reaches for Bilibili or FFmpeg unless it is told to. Resolution is an
  interface (:mod:`app.recording.source`, implemented for the verified endpoint in
  :mod:`app.recording.bilibili`), capture is an interface
  (:class:`app.recording.backends.RecordingBackend`), and the orchestration is a
  :class:`~app.gui.core.jobs.Job` -- so the GUI controls a recording through
  :class:`app.recording.control.RecordController` and never manages a subprocess.
* Analysis reuses M1-M6 through ``run_pipeline`` instead of reimplementing any of it, and
  stops at the stage range a recorded segment can actually justify (see
  :mod:`app.recording.analysis`). Retention reports; it does not delete
  (:mod:`app.recording.retention`).
"""
