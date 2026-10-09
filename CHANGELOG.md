# Changelog

All notable changes to Orange BliveClip are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version numbers are generated from `app/__init__.py`; that file is the only place one is typed.

## [1.0.0] - 2026-10-08

First release prepared for public source distribution. It is a usable desktop application, not a
stable API: the internal pipeline stage names (M1–M6) and the on-disk session layout are still
subject to change.

### Added

- **Recording** — capture a live Bilibili room into timed Matroska segments
  (`segment_000000.mkv` …) with a session manifest (`app/recording/`), plus import of an
  external replay archive (`app/recording/import_session.py`).
  Segment splitting, wall-clock start time, and stderr/log redaction of signed stream URLs.
- **Live danmaku collection** — a WebSocket client for Bilibili's chat room (`app/danmaku/ws.py`)
  that runs alongside recording and writes timestamped danmaku messages to the session folder. Only
  `DANMU_MSG` frames become rows; entries, gifts and super-chats are counted and not stored. Runs
  without a login cookie, and no speaker identity is written: the source fills each batch's actor
  slot with an anonymous one instead of reading the uid or nickname out of the packet.
- **Highlight analysis** — danmaku-density signals (`app/analysis/`, `app/highlights/`) produce
  candidate ranges, optionally re-scored with Qwen3-ASR transcripts (`app/asr/`). Scoring is a
  ranking aid, not a decision: a human confirms every cut in the review page.
- **Review window** — per-session table covering all recorded content, with editable start/end
  times, accept/reject decisions, and a built-in player (`app/gui/qt/review_page.py`).
- **Export** — direct MP4 + SRT clip export from review decisions, including multi-segment clips
  (`app/export/`, `app/clips/`), and Premiere Pro interchange as OTIO JSON and FCPXML
  (`docs/M6.md`).
- **Desktop GUI** — PySide6 + QFluentWidgets window with six pages (Project, Recording, Analysis,
  Review, Export, Settings), dark/light theme, and full Chinese/English localisation
  (`app/i18n/zh_CN.json`, `app/i18n/en_US.json`).
- **Command line** — `blive-clip` with subcommands for each stage: `fetch`, `analyze-danmaku`,
  `build-asr-ranges`, `transcribe`, `extract-asr-audio`, `analyze-highlights`, `prepare-review`,
  `apply-review`, `cut-clips`, `run-pipeline`.
- **Windows build** — PyInstaller spec producing a folder distribution
  (`packaging/OrangeBliveClip.spec`) with a single-source version number in the file properties.
- Automated test suite (unit + GUI smoke + recording integration), most of it runnable without
  network access, a GPU, or FFmpeg.

### Known limitations in 1.0.0

Documented rather than hidden; see `README.md` for the full list.

- GPU/CUDA transcription has not been validated on real hardware; the documented ASR path runs on CPU.
- 1080P ("原画") sources require the user's own login cookie and are unverified.
- Forced audio-to-transcript alignment is unverified; range timing comes from recorded wall-clock
  timestamps.
- Audio-device hot-plug during playback is fixed in source but not yet proven by ear on hardware.
- External replay import is built and packaged but has never been run against a real archive.
- Long-running danmaku WebSocket sessions (multi-hour, with cookie) are unverified.
- Premiere Pro interchange files are generated and schema-checked, but real in-application import
  has not been automated.

## [Unreleased]

Nothing is in progress toward a 1.0.1 yet. The next milestone is Keyword/LLM-assisted highlight
selection, and it has not started.
