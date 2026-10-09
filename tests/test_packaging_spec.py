"""The PyInstaller spec has to find its version from any working directory.

The build broke once when ``APP_VERSION = read_version()`` sat above ``PROJECT_ROOT = ...``: a
spec file is exec'd top to bottom, so packaging died in seconds with ``NameError`` and nothing
was built. These tests exec the spec's prelude the way PyInstaller does -- ``SPECPATH`` in the
namespace, current directory somewhere unrelated -- which catches both halves of that failure:
the ordering, and any drift back to cwd-relative paths.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "packaging" / "OrangeBliveClip.spec"

#: Everything before the first PyInstaller class call is plain Python: imports, the version
#: helpers, and the paths the build collects from.
PRELUDE_CUT = "\na = Analysis("


def prelude() -> str:
    source = SPEC.read_text(encoding="utf-8")
    assert PRELUDE_CUT in source, "spec layout changed: update PRELUDE_CUT"
    return source[:source.index(PRELUDE_CUT)]


def fake_tree(root: Path, version: str) -> Path:
    """A minimal tree shaped like this repository, carrying a version of our own."""
    (root / "app").mkdir(parents=True, exist_ok=True)
    (root / "app" / "__init__.py").write_text(f'"""x"""\n__version__ = "{version}"\n',
                                              encoding="utf-8")
    (root / "packaging").mkdir(parents=True, exist_ok=True)
    return root


def run_prelude(namespace: dict) -> dict:
    exec(compile(prelude(), str(SPEC), "exec"), namespace)
    return namespace


def test_the_spec_reads_the_tree_it_lives_in_not_the_working_directory(tmp_path, monkeypatch):
    tree = fake_tree(tmp_path / "tree", "9.9.9")
    unrelated = tmp_path / "somewhere_else"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)

    built = run_prelude({"SPECPATH": str(tree / "packaging")})

    assert built["PROJECT_ROOT"] == tree.resolve()
    assert built["APP_VERSION"] == "9.9.9"


def test_the_spec_still_works_without_specpath_by_using_the_working_directory(tmp_path,
                                                                              monkeypatch):
    tree = fake_tree(tmp_path, "8.8.8")
    monkeypatch.chdir(tree)

    built = run_prelude({})

    assert built["PROJECT_ROOT"] == tree
    assert built["APP_VERSION"] == "8.8.8"


def test_the_generated_version_resource_carries_the_same_version(tmp_path, monkeypatch):
    tree = fake_tree(tmp_path, "1.2.3")
    monkeypatch.chdir(tmp_path.parent)

    built = run_prelude({"SPECPATH": str(tree / "packaging")})
    rendered = Path(built["VERSION_INFO_FILE"])

    text = rendered.read_text(encoding="utf-8")
    assert "filevers=(1, 2, 3, 0)" in text
    assert "prodvers=(1, 2, 3, 0)" in text
    assert "StringStruct('FileVersion', '1.2.3')" in text
    assert "StringStruct('ProductVersion', '1.2.3')" in text
    assert "StringStruct('ProductName', 'Orange BliveClip')" in text
    # No --workpath means the repository's own build/ folder, inside the tree it read.
    assert rendered == tree / "build" / "version_info.generated.txt"


@pytest.mark.parametrize("form", ["relative", "absolute"])
def test_a_release_build_keeps_its_generated_files_in_its_own_workpath(tmp_path, monkeypatch,
                                                                       form):
    """A build asked for a fresh intermediate folder must not write into an older one.

    ``workpath`` is the value PyInstaller puts in the spec namespace for ``--workpath``, and it is
    relative to the invocation directory, which is how PyInstaller resolves it itself.
    """
    tree = fake_tree(tmp_path / "tree", "4.5.6")
    work = tmp_path / "build_release_candidate_1.0.0"
    monkeypatch.chdir(tmp_path)

    built = run_prelude({"SPECPATH": str(tree / "packaging"),
                         "workpath": str(work) if form == "absolute" else work.name})

    target = Path(built["VERSION_INFO_FILE"])
    assert target == work / "version_info.generated.txt"
    assert target.read_text(encoding="utf-8").count("4.5.6") == 2
    assert not (tree / "build").exists(), "the spec wrote into the tree's own build/"


def test_the_repository_version_has_exactly_one_literal(tmp_path):
    from app import __version__ as app_version

    spec_text = SPEC.read_text(encoding="utf-8")
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")

    # The spec must not carry a number of its own.
    assert not re.search(r"['\"]\d+\.\d+\.\d+['\"]", spec_text), \
        "packaging/OrangeBliveClip.spec hardcodes a version"
    # setuptools takes it from app/__init__.py rather than repeating it. Only a quoted number
    # is a second source of truth; the dynamic table's `version = { attr = ... }` line is the
    # single-source mechanism itself, so the search has to be for a literal, not for the key.
    assert 'version = { attr = "app.__version__" }' in pyproject
    assert not re.search(r'^version\s*=\s*[\'"]\d', pyproject, re.M), \
        "pyproject.toml declares a second version literal"

    # And the value the real spec would read is the value the package reports. The copy keeps
    # the test from writing into the repository's own build/ folder.
    mirror = tmp_path / "mirror"
    (mirror / "app").mkdir(parents=True)
    (mirror / "app" / "__init__.py").write_text((REPO / "app" / "__init__.py").read_text(
        encoding="utf-8"), encoding="utf-8")
    (mirror / "packaging").mkdir()
    built = run_prelude({"SPECPATH": str(mirror / "packaging")})
    assert built["APP_VERSION"] == app_version
    assert re.fullmatch(r"\d+\.\d+\.\d+", built["APP_VERSION"])
