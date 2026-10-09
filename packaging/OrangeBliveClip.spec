# -*- mode: python ; coding: utf-8 -*-
r"""PyInstaller spec for the Orange BliveClip GUI Windows build.

Name note: the product the person sees is "Orange BliveClip" (the window title comes from
`window_title` in app/i18n/*.json). The executable and the distribution folder are named
`OrangeBliveClip` without the space, because a spaced exe name is quoted in every script and
shortcut that touches it and buys nothing.
"""

import os
import re
import sys
from pathlib import Path

block_cipher = None
# The version a person sees in Explorer is the version the Settings page prints, which is the
# version pyproject.toml installs. All three read app/__init__.py:__version__, so a release bump
# stays the one-line change it has to be; a hand-copied number in a text template is how a build
# ends up labelled with a version it does not have.
PRODUCT_NAME = "Orange BliveClip"
EXE_NAME = "OrangeBliveClip"


def project_root() -> Path:
    """The repository this spec belongs to, whatever folder pyinstaller was started from.

    A spec file has no ``__file__``, but PyInstaller always puts the spec's own directory in
    ``SPECPATH``, so the root is that directory's parent. Taking the current working directory
    instead lets a build launched from somewhere else read its version out of a different tree.
    """
    spec_dir = globals().get("SPECPATH")
    if spec_dir:
        return Path(spec_dir).resolve().parent
    return Path.cwd()


PROJECT_ROOT = project_root()


def read_version() -> str:
    """Pull __version__ out of app/__init__.py without importing the package."""
    source = (PROJECT_ROOT / "app" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r"^__version__\s*=\s*['\"]([^\'\"]+)['\"]", source, re.M)
    if not match:
        raise SystemExit("packaging: no __version__ in app/__init__.py")
    return match.group(1)


def build_scratch_dir() -> Path:
    """Where generated build files go: PyInstaller's own work directory when it has one.

    ``workpath`` is in the spec namespace and holds the value of ``--workpath``, so a release build
    that asks for a fresh intermediate folder writes the version resource into that folder instead
    of into an older build tree. Specs exec'd outside PyInstaller have no such entry and keep the
    repository's own ``build/``.
    """
    workpath = globals().get("workpath")
    if workpath:
        path = Path(workpath)
        return path if path.is_absolute() else Path.cwd() / path
    return PROJECT_ROOT / "build"


def write_version_info(version: str) -> str:
    """Render the VSVersionInfo resource block and drop it in the build tree."""
    parts = tuple(int(x) for x in version.split("."))
    numeric = parts + (0,) * (4 - len(parts))
    quad = ", ".join(str(x) for x in numeric)
    rendered = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=({quad}),
    prodvers=({quad}),
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable('080404b0', [
        StringStruct('FileDescription', '{PRODUCT_NAME}'),
        StringStruct('InternalName', '{EXE_NAME}'),
        StringStruct('FileVersion', '{version}'),
        StringStruct('OriginalFilename', '{EXE_NAME}.exe'),
        StringStruct('ProductName', '{PRODUCT_NAME}'),
        StringStruct('ProductVersion', '{version}'),
        StringStruct('LegalTrademarks', 'Qt is a registered trademark of Qt Company Ltd.'),
        StringStruct('Comments', 'Built from source; see LICENSE and THIRD_PARTY_NOTICES.md')
      ])
    ]),
    VarFileInfo([VarStruct('Translation', [2052, 1200])])
  ]
)
"""
    target = build_scratch_dir() / "version_info.generated.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return str(target)


APP_VERSION = read_version()
VERSION_INFO_FILE = write_version_info(APP_VERSION)
print(f"[spec] OrangeBliveClip.exe {APP_VERSION} "
      f"(from app/__init__.py) -> {VERSION_INFO_FILE}")


# Collect i18n JSON files
i18n_dir = PROJECT_ROOT / "app" / "i18n"
i18n_datas = [
    (str(i18n_dir / "zh_CN.json"), "app/i18n"),
    (str(i18n_dir / "en_US.json"), "app/i18n"),
    # The window/taskbar icon: EXE(icon=) only paints the file icon, so the same .ico has to
    # travel as a resource for MainWindow.setWindowIcon to find at runtime.
    (str(PROJECT_ROOT / "packaging" / "OrangeBliveClip.ico"), "packaging"),
]


# Collect all Python source files from app/ package
def collect_app_sources(root: Path) -> list:
    """Gather all .py files under app/ for inclusion as datas."""
    sources = []
    app_dir = root / "app"
    if not app_dir.exists():
        return sources
    for py_file in app_dir.rglob("*.py"):
        rel_path = py_file.relative_to(root)
        dest_dir = str(rel_path.parent)
        sources.append((str(py_file), dest_dir))
    return sources


app_sources = collect_app_sources(PROJECT_ROOT)
all_datas = i18n_datas + app_sources

a = Analysis(
    [str(PROJECT_ROOT / "packaging" / "run_gui.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=all_datas,
    hiddenimports=[
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "app.gui.qt.main_window",
        "app.gui.qt.pages",
        "app.gui.qt.recording_page",
        "app.gui.qt.review_page",
        "app.gui.qt.widgets",
        "app.gui.qt.player",
        "app.gui.qt.jobs_qt",
        "app.gui.core.session",
        "app.gui.core.project",
        "app.gui.core.settings",
        "app.gui.core.review_store",
        "app.gui.core.jobs",
        "app.i18n",
        # The recording stack is imported from inside functions in places, and the live
        # danmaku source is built by a factory the controller only names at runtime.
        "app.recording.collection",
        "app.recording.control",
        "app.recording.queue",
        "app.recording.import_session",
        "app.danmaku.ws",
        "app.api.danmaku_conn_client",
        "ssl",
        "zlib",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tests",
        ".git",
        ".venv",
        ".venv-gui",
        "docs",
        "build",
        "dist",
        "*.pyc",
        "__pycache__",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OrangeBliveClip",
    icon=str(PROJECT_ROOT / "packaging" / "OrangeBliveClip.ico"),
    version=VERSION_INFO_FILE,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # GUI application, no console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="OrangeBliveClip",
)
