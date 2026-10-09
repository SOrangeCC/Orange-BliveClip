# Contributing

Thanks for reading this before opening a pull request.

## What this project is

Orange BliveClip records a Bilibili livestream, collects its danmaku while recording, analyses
the result into highlight candidates, and lets a person review those windows and export clips,
subtitles or an editing-suite timeline. The desktop application is the product; the CLI runs the
same pipeline without a window.

## Development setup

Windows is the only platform this project has been run on, and CI therefore runs on
`windows-latest`. Nothing here claims a working Linux build; if you try one, report what breaks
rather than assuming the suite is green there.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[gui,dev]"      # the desktop app + pytest
python -m pip install -e ".[asr]"          # optional: speech-to-text for subtitles
python -m app.gui                          # launch
```

`ffmpeg` and `ffprobe` must be on `PATH` for audio extraction, clip cutting and any real
recording. Nothing in the repository points at a particular install directory.

## Layout

| path | what lives there |
|---|---|
| `app/analysis`, `app/api`, `app/asr`, `app/clips`, `app/danmaku`, `app/export`, `app/highlights`, `app/pipeline`, `app/recording`, `app/storage`, `app/config`, `app/cli` | the pipeline. The stages are historically named **M1–M6**; those identifiers stay in the code and in `docs/` and are not product features. |
| `app/gui/core` | the application core: no Qt import, so it is testable on a machine without PySide6. |
| `app/gui/qt` | the Qt layer: window, pages, workers. |
| `app/i18n` | `zh_CN.json` / `en_US.json`, every user-visible string. |
| `docs/` | `RECORDING.md` and `GUI.md` describe the running system; `M4.md`–`M6.md` describe the analysis stages; `USAGE.md` is the Chinese end-user guide. |
| `tests/` | pytest suite. `fixtures/` holds recorded API envelopes with synthetic identities. |
| `packaging/` | the PyInstaller spec and the entry point used to freeze the app. |

`docs/` cites probe scripts under `.scratch/` and folders like `.dist-data-backup/`. That is the
developer's local scratch workspace; it is git-ignored on purpose. Those citations say *where a
measurement came from*, not that a file is checked out here.

## The rule that saves you time: the pipeline is behaviour-frozen

The analysis and recording stages were validated against real broadcasts. Changing their
behaviour means re-validating them, so a pull request that edits `app/analysis`, `app/asr`,
`app/highlights` or `app/pipeline` needs a reason that is not "it reads nicer". Presentation,
orchestration, export and bug fixes are welcome.

If you find a defect in a frozen stage, open an issue with the reproduction rather than a
silent fix — the fix has to come with a re-validation of whatever the stage claims.

## Testing

```powershell
python -m pytest -q -rs                          # everything
python -m pytest tests/test_danmaku_ws.py tests/test_recording_control.py -q -rs
python -m pytest tests/test_gui_smoke.py tests/test_gui_recording.py -q -rs
python -m compileall -q app tests
```

* Run one pytest process at a time. The suite shares `.pytest_tmp` and locks recording manifests.
* GUI tests set `QT_QPA_PLATFORM=offscreen` themselves, so they run headless.
* Tests that need a real broadcast, a real Premiere install, a local video file or the ASR
  checkpoint are gated behind environment variables and **skip by default**. Do not remove a skip
  to make a failure disappear, and do not add one to make a job green: a skip has to describe the
  missing capability.
* Anything that talks to Bilibili for real is opt-in:
  nine variables: `BLIVE_RECORD_ROOM`, `BLIVE_RECORD_SECONDS`, `BLIVE_RECORD_KEEP`,
  `BLIVE_GUI_TEST_VIDEO`, `BLIVE_GUI_TEST_DURATION`, `BLIVE_GUI_TEST_SECONDS`,
  `BLIVE_QWEN_ASR_MODEL`, `BLIVE_QWEN_FORCED_ALIGNER_MODEL`, `BLIVE_VALIDATE_PREMIERE`.
  Never wire those into CI.

## Internationalisation

Every user-visible string goes through `tr()` and must exist in **both** `app/i18n/zh_CN.json` and
`app/i18n/en_US.json` with the same placeholder names. A string that only exists in one file
renders as its key in the other language, which the i18n tests fail on.

## Privacy and identity in this repository

This is a hard rule, not a style preference:

* no cookies, `SESSDATA`, `bili_jct`, `buvid3`, tokens or API keys — in code, tests, docs, logs,
  fixtures or commit messages;
* no real room numbers, `liveId`s, streamer names or session directory names. The identifiers you
  see in the tree (`90000001`, `90000002`, `90000003`, `abcdef12-3456-…`) are synthetic stand-ins;
  keep new test data synthetic too;
* no real danmaku text or nicknames in fixtures. The live source never reads a uid or a nickname
  out of the packet (`app/danmaku/ws.py` fills each batch's actor table with an anonymous slot),
  so a new session holds no speaker identity; test data must not reintroduce one either;
* no machine-bound absolute paths. Resolve executables through `PATH`, and everything else through
  the project folder, a setting or an environment variable.

## Versioning

`app/__init__.py::__version__` is the only place a version number is written. `pyproject.toml`
reads it through `[tool.setuptools.dynamic]`, and `packaging/OrangeBliveClip.spec` formats it into
the Windows file properties at build time. Bump that one line; do not add a copy.

## Licence

This project is GPL-3.0-or-later (see `LICENSE`). By submitting a contribution you license it
under the same terms, and you confirm you have the right to do so. Third-party components keep
their own licences; `THIRD_PARTY_NOTICES.md` records what was checked and how.
