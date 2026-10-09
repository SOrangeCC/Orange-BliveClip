"""Entry point for the desktop GUI: ``python -m app.gui [project-folder]``.

The Qt layer is imported inside :func:`run`, so the Qt-free core stays importable --
and testable -- on a machine without PySide6 installed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from .core.project import ProjectError
from .core.session import Session
from .core.settings import app_folder, media_command

_MISSING_PYSIDE = (
    "The GUI needs PySide6, which is not installed in this interpreter.\n"
    "    pip install PySide6            # or: pip install -e .[gui]\n"
    "The pipeline and CLI work without it: python -m app.cli.main --help")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.gui",
        description="Orange BliveClip: record Bilibili livestreams and cut them into "
                    "highlight clips in a desktop window")
    parser.add_argument("project", nargs="?", default=None,
                        help="project folder to open (a folder holding review.json, "
                             "or the repository root)")
    parser.add_argument("--selftest", action="store_true",
                        help="build the window and exit without entering the event "
                             "loop (used by the launch check)")
    parser.add_argument("--offscreen", action="store_true",
                        help="run without a display server (QT_QPA_PLATFORM=offscreen)")
    return parser


def app_root() -> Path:
    """The folder the app lives in, which doubles as the default workspace.

    Frozen that is the directory holding ``OrangeBliveClip.exe``; from source the repository
    root. Either way it is the tree where ``recordings/`` and ``data/`` already appear when
    nothing was chosen, so opening it as the project keeps the paths on screen and the paths
    on disk in one place -- and keeps a recording from handing off to a review page that has
    no project to write its table into.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd().resolve()


def prefer_bundled_tools() -> Optional[str]:
    """Put the installed folder first on this process's PATH, and report what moved.

    A package ships ffmpeg beside its executable, but ``shutil.which`` only finds that copy when
    the working directory happens to be the package. Start the exe from a shortcut with another
    "start in" folder -- or from a shell somewhere else -- and the in-process analysis pipeline,
    which asks for ffmpeg by bare name, blocks. The change is to this process's environment:
    nothing on the machine, and nobody else's PATH, is touched.
    """
    folder = app_folder()
    if folder is None:
        return None
    path = str(folder)
    if path in os.environ.get("PATH", "").split(os.pathsep):
        return None
    os.environ["PATH"] = os.pathsep.join([path, os.environ.get("PATH", "")])
    return path


def select_language(session: Session) -> str:
    """Make the language the session's own settings ask for active, before any widget exists.

    This belongs after :meth:`Session.open_project`: a project folder carries its own
    ``.blive-gui/settings.json``, so reading the language from a session that has no project
    reads some other folder's settings -- the window then builds in one language and the
    settings page quietly switches it under the already-built labels, which is what leaves a
    half-translated screen.
    """
    from app.i18n import load_language_from_settings

    return load_language_from_settings(session.settings)


def run(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(_MISSING_PYSIDE, file=sys.stderr)
        return 2

    session = Session()
    root = Path(args.project) if args.project else app_root()
    prefer_bundled_tools()
    try:
        session.open_project(root)
        opened = True
    except (ProjectError, OSError, ValueError) as e:
        if args.project:
            print(f"could not open {args.project}: {e}", file=sys.stderr)
            return 2
        # The default workspace is a convenience, not a requirement: an unwritable app
        # folder must not cost someone the window. Start project-less and let them open
        # one from the Project page.
        print(f"default workspace {root} unavailable ({e}); starting without a project",
              file=sys.stderr)
        opened = False

    # The Qt layer is imported once the language is settled, because building the window is
    # where the strings are read.
    select_language(session)
    from .qt.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = MainWindow(session)
    window.show()
    if opened:
        window.reload()
    if args.selftest:
        project = session.project
        print("GUI built: " + window.windowTitle()
              + f" | project {project.root if project else 'none'}"
              + f" | {len(session.candidates)} candidates"
              # Which media command the window would actually run. Naming it here is what lets a
              # packaged build be started from another folder, with a PATH that holds no FFmpeg,
              # and still be seen to answer with the copy it shipped.
              + f" | ffmpeg={media_command(session.settings, 'ffmpeg')}"
              + f" | ffprobe={media_command(session.settings, 'ffprobe')}"
              + f" | pages {window.pages.count()}")
        window.close()
        return 0
    return app.exec()


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":      # pragma: no cover - use python -m app.gui
    sys.exit(main())
