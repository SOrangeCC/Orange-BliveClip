"""Desktop GUI layer (Phase 1).

Two halves, deliberately separated:

``app.gui.core``
    Qt-free application layer -- project model, review store, danmaku adapter,
    interval maths, subtitle providers and the job runner. Testable with the
    plain interpreter, no display, no PySide6.

``app.gui.qt``
    PySide6 widgets and the media player. Importing :mod:`app.gui` never imports
    Qt, so the CLI and the test suite stay independent of the GUI dependency.

Entry point: ``python -m app.gui`` (requires PySide6; see docs/GUI.md).
"""
