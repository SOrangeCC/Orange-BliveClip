# GUI: desktop review workspace + Recording page

Status: **AS-BUILT** — Phase 1 (review workspace) on 2026-10-04, extended the same day by
the Phase 2 **Recording** page, and by V0.4 the same week: **one Start on that page now
records *and* analyzes** (the `RecordController` starts and drains the session's
`AnalysisQueue`), the page shows the queue's state, and a signed stream URL can no longer
reach `recorder.log`. Since V1.0 that same Start also collects the room's realtime danmaku
over B站's own chat WebSocket (§6, §9; RECORDING.md §9.1). It is not a production editor and
does not claim to be:
what is missing is listed in §9.

Everything below was read out of `app/gui/*`, `app/recording/control.py` and
`tests/test_gui_core.py` / `tests/test_gui_smoke.py` / `tests/test_gui_recording.py`, and
was run on this machine.

Verification snapshot (Python 3.14.7, PySide6 6.11.2 in `.venv-gui`, pytest 9.1.1; re-measured
2026-10-09 for the 1.0.0 source release, with FFmpeg on `PATH` and the `asr` extra not installed):

| command | result |
|---|---|
| `.venv-gui/Scripts/python.exe -m pytest -q -rs` | **1063 passed, 5 skipped** in about 403 s. Four skips are opt-in env gates (`BLIVE_GUI_TEST_VIDEO`, `BLIVE_RECORD_ROOM`, `BLIVE_VALIDATE_PREMIERE` twice); the fifth is `test_the_player_follows_the_system_default_output_device`, which skips when the machine has only one audio output, because there is then no second endpoint to move away from |
| `... -m pytest tests/test_danmaku_ws.py tests/test_danmaku_collection.py tests/test_recording_control.py tests/test_bilibili_resolver.py -q` | **144 passed** in 14 s |
| `... -m pytest tests/test_gui_smoke.py tests/test_gui_recording.py -q` | **69 passed, 2 skipped** in 225 s |
| `python -m compileall -q app tests` | exit 0 |

Every figure above is from one round of runs on this machine, not carried over from an older
revision; the suite has only grown as features landed, and no case was removed to keep a run green.

## 1. Vocabulary

The GUI never says M1–M6 to the user. The six pages are **Project, Recording, Analysis,
Review, Export, Settings**. The internal stage ids (`fetch`, `analyze-danmaku`, …) appear on
the Analysis page only when "Show internal pipeline stage names" is switched on.

## 2. Architecture

Three layers, one direction of dependency:

```
app/gui/qt/*     PySide6 widgets: render state, emit intent. No file IO, no scoring.
app/gui/core/*   Qt-free application layer: project, review store, session, danmaku
                 series, intervals, subtitles, settings, jobs. Importable and testable
                 with no display and no PySide6.
app/pipeline,
app/highlights,  The existing M1-M6 code, reused read-only through its own APIs.
app.analysis
app/recording/   The Phase 2 engine. The GUI reaches it only through RecordController
                 (page -> controller -> {job -> backend -> ffmpeg, queue -> analysis job})
                 -- see RECORDING.md. The page never touches a queue, a pipeline or a
                 manifest; the controller owns that whole lifecycle since V0.4.
```

`import app.gui` never imports Qt, so the CLI and the non-GUI tests stay independent of
the GUI dependency. The GUI calls `prepare_review`, `apply_review`, `review_paths`,
`score_candidates`, `artifact_path`, `read_state`, `timeline_path` and `format_clock`
directly; it re-implements none of them.

Entry point:

```
python -m app.gui [PROJECT_FOLDER] [--selftest] [--offscreen]
```

`--selftest` builds the window, prints one line and exits 0 — that is what CI-style
validation uses. Without PySide6 installed the entry point prints the install hint and
returns 2 instead of raising an ImportError traceback.

**Window chrome.** The shell is a `SplitFluentWindow` whose stock title bar is 32 px tall,
starts 46 px inside the window and bottom-aligns its icon and caption — all three tuned to a
navigation rail that is 46 px wide when collapsed, which this window does not have (its rail is
200 px once it shows labels). `MainWindow` re-anchors that bar instead of shipping a copy of the
library class. `TITLE_BAND_HEIGHT` (40 px) is both the bar's height and the top margin of
everything under it, and 40 px is exactly the strip above the white content panel, so the caption
is centred between the window's top edge and the panel's top edge rather than in the upper part of
that strip. `resizeEvent` moves the bar to x=0 and stretches it to the full width, so the logo and
the page name read to the window's own left edge, and `_centre_title_widgets` re-flags the two
labels `AlignLeft | AlignVCenter` like the buttons beside them. `_place_return_button` takes the
rail's own return button out of its row and puts it in the band's left corner: the rail's rows
(menu button first, then the six pages) come up by the 40 px that row used to cost, the button
keeps the library's route-history wiring so it greys out while there is no page to go back to.
The three caption buttons fill the band top-to-bottom, so their highlight reaches the window's
own edges like a native title bar's. `app/gui/qt/caption_buttons.py` subclasses them for that: the
library fixes them at 46x32 and paints the minimize dash at y=16, the maximize square at y=11..21
and the close cross into the widget's rect, so a stretched button shows the first two above the
middle line with an elongated X. The subclasses let the widget take the band's height and keep the
vendor's glyph geometry, translated onto the band's middle line. `MainWindow.nativeEvent` covers the
other half of the corner: the library answers `WM_NCHITTEST` with `HTTOP`/`HTTOPRIGHT` for the
window's first 5 px, which is why clicking the top-right corner resized the window instead of
closing it, so over the caption buttons' rects the client answer is forced (that corner stops
being a resize grip). Drag, double-click-to-maximize and the buttons' wiring stay the library's. A page slides 76 px up as it
comes to the front, except the Review page: its video surface is a native child window (Qt
Multimedia asks the widget for a `winId`), so the compositor cannot follow that per-frame `pos`
animation and the black box arrived a frame late against the card around it — `_freeze_slide`
zeroes that one page's offset and leaves the other five animated.
`tests/test_gui_window_layout.py` pins the band, the corner button and the slide offsets at
1366x768 and 1920x1080, across a collapse/expand cycle and across resizing.

## 3. State on disk

| file | written by | notes |
|---|---|---|
| `<project>/project.json` | the Project page's **Save project.json** | live id, artifact root, review dir, source video; paths inside the project are stored **relative**, so the folder stays portable. Opening a folder only *discovers*; nothing is written until you save. |
| `<project>/.blive-gui/settings.json` | Settings page, and the Project page's recent list | per-project preferences, in sections `general`, `recording`, `media`, `asr`, `subtitles`. The recent-project list is carried across folders when you open a new one. `recording` holds the sessions root (`null` = `<project>/recordings`) and the segment preset key (`"20m"`). |
| `<project>/.m6-manual-review/review.json` (or whatever the package records) | Review page **Save review** | the same document the CLI reads and writes. |

Paths are never baked into the application: `discover()` reads the live id, source
duration and (via `extracted_selected/manifest.json`) the source video from the
artifacts themselves.

## 4. Review page (the point of Phase 1)

Three blocks, kept visibly separate:

- **what the machine proposed** — rank, score, burst numbers, danmaku counts, the
  machine window, the shared range-level transcript. Read-only.
- **what the human decided** — `status`, `priority`, `notes`.
- **what the human re-timed** — an optional window stored *beside* the machine's.

Widgets: candidate table (ordered by machine rank, labelled "order = machine rank; it is
evidence, not a verdict"), video panel, danmaku density strip, evidence panel with the
raw JSON item behind a collapsible "Advanced" box, and the verdict controls.

Keyboard: `Alt+Right` / `Alt+Left` step candidates, `Alt+S` / `Alt+M` / `Alt+X` mark
selected / maybe / rejected, `Ctrl+S` saves, `Ctrl+O` opens a folder.

Saving writes **only** `review` blocks back into `review.json`; `candidate`, `machine`,
`evidence` and `transcript_sources` are byte-identical afterwards (asserted field by
field in `test_a_verdict_writes_only_the_review_block`). "Reload from disk" discards
unsaved edits; closing the window with unsaved decisions asks Save / Discard / Cancel.

## 5. Schema 1.2: machine window vs human window

`review.json` schema `1.2` (accepts `1.1`, rejects `1.0`) adds one optional field:

```json
"review": {
  "status": "selected", "priority": 1, "notes": "…",
  "window": {"start": 4873.0, "end": 4937.0, "edited_at": "2026-10-04T00:38:19+00:00"}
}
```

- The machine window lives in `candidate.start` / `candidate.end` and is **never**
  rewritten by the GUI. An edit goes into `review.window`, so carry-over, stale
  detection and candidate identity all keep working — a re-generated package still
  matches the same candidate ids.
- `window` is written **only when the reviewer actually moved the window**, so an
  untouched package keeps the plain 1.1 shape. A reset removes the key.
- First edit in a 1.1 file bumps `schema_version` to `1.2`.
- Validation is the CLI's own `normalize_window`: numeric start < end, start ≥ 0, plus
  the GUI's extra rule that the end may not pass `timebase.source_duration` — a window
  past the available file can never be cut, so it is refused on screen with the reason.
- `apply-review` resolves `effective_interval()` per item and records
  `interval_source` (`machine` | `human_adjusted`), `machine_start`, `machine_end` and
  `edited_at` in `reviewed_highlights.json`, and counts
  `summary.human_adjusted_intervals`. Verified on the real 53-item package: exactly one
  review block changed, 53/53 machine and evidence blocks identical, handoff row
  reported `4873.000-4937.000 (human_adjusted, machine rank 23)`.

## 6. Pages, and what they refuse to do

- **Project** — open a folder, set the source video (path relative to the project when
  possible), stage chips, artifact details. States on screen that the video is only read
  and played.
- **Recording** (`app/gui/qt/recording_page.py`) — the Phase 2 control surface, and the
  only page that starts long work besides apply-review:

  | field | source |
  |---|---|
  | Room id | text input, trimmed; empty is refused before the controller is asked |
  | Segment | the `presets.py` choices (10 / 20 / 30 minutes); the **preset key** is passed down and `RecordController` turns it into seconds |
  | Recording | `not recording` / `starting` / `recording` / `stopping...` / `stopped` / `error` — `STATE_LABELS` over `RecordStatus.state`, where `starting` is what `recording` means before a manifest exists (`_recording_text`) |
  | Current segment | `#<last_index> is being written -- the recorder splits every N s`, or `#<last_index> -- <status>, <duration> s` once closed |
  | Recorded | `clock(recorded_seconds)` plus the words "segment durations, not a wall clock" |
  | Analysis | the queue's own state (`idle` / `watching` / `working` / `drained` / `stopped` / `error`) plus `<queue_processed> segment(s) processed by this queue` (`_analysis_text`) |
  | Analysis queue | `analysis_counts` rendered as "2 pending, 1 analyzing, ..." |
  | Latest segment | `#<last_index> -- <analysis_status>` |
  | Message | `RecordStatus.error` in red, else `message`; folder line shows where sessions go |
  | **Session** (V0.5) | `session_id` (unique identifier for this recording session), `alignment_status` (from the manifest's run chain), `elapsed_session_seconds` (wall-clock time since the session started, stopping when the run ends) |
  | **Danmaku** (V0.5, source from V1.0) | `danmaku_state` (collector lifecycle: `idle`/`starting`/`collecting`/`degraded`/`finished`/`unavailable`/`cancelled`/`failed` — `degraded` is a poll that has been refused fewer than five times and is still being retried, `unavailable` means it will not be retried this session), `danmaku_records` (total rows in `danmaku/session.jsonl`), `danmaku_unmapped` (rows whose timestamp could not be mapped to a session run, which therefore belong to no segment), `danmaku_sliced` (segment indices that have been sliced), `danmaku_error` (collector error message) |

  It calls `RecordController.start(collect_danmaku=True)` / `stop(wait=False)` / `status` and
  nothing else -- no argv, no `Popen`, no manifest parsing, no queue, no pipeline and no
  collector import in the widget (`test_the_page_module_knows_nothing_about_queues_or_pipelines`
  checks the module's own imports, and `test_the_page_asks_the_controller_for_nothing_but_start_stop_status`
  checks the calls). It subscribes to `JobBridge` events filtered on `RecordStatus.job_name`,
  plus a 2 s `QTimer` that runs while a recording is active, while the queue is
  `watching`/`working`, **or** while a row on disk is still `unanalyzed`/`analyzing` — an
  analysis queue keeps moving rows after the recorder's last event, and a stopped poll was
  seen freezing the queue summary against a real stream. Reload re-reads the controller (which
  re-reads `recording.json` and the collector's own state (which re-reads
  `danmaku/state.json` and `danmaku/slices.json` from disk); the page caches no state of its own, so it
  cannot invent a session. **One Start therefore covers the whole documented workflow**: the
  controller posts the recorder, that session's danmaku collector and analysis queue, and every
  row above is the page reading their state back. What the page still does not do is offer a
  verb for the queue on its own — there is no "analyze this folder" button (RECORDING.md §10).
  A controller built without an artifacts folder records only, and `_idle_note` says so in
  words instead of leaving `Analysis: idle` looking stuck.
- **Import an external replay** (the card below the session controls) — the same page's second
  way in, over `ReplayImporter` instead of `RecordController`, and with the same three verbs:
  `start(videos, live_id, room_id, aligned_at)` / `cancel()` / `status()`.

  | Field | What it is | Why it is asked for |
  | --- | --- | --- |
  | 存档 liveid | the key the danmakus archive files that broadcast under | the room number is not it (RECORDING.md §9.1) |
  | 房间号（可选） | the room, for the folder and manifest | blank falls back to the live id |
  | 回放文件 | one or more existing video files, in play order | referenced by absolute path: no download, no copy, no re-encode, no re-split |
  | 对轴时间 | the wall-clock second of the replay's first frame, typed | `parse_alignment` accepts local / ISO / `Z` / epoch; **nothing is guessed**, and frame OCR is not built (no OCR dependency ships, RECORDING.md §9.5) |

  A missing live id, no chosen files or an unreadable clock are refused on the page before the
  importer is asked for anything. `ImportStatus.state` then renders as 正在读取弹幕存档 →
  存档已写入，正在分析分段 → 导入完成，可以审核, with the walk's percentage while it has a
  total to divide by and the importer's own refusal sentence in red when it does not. The card's
  fields lock while an import is active, 取消导入 is the only armed verb, and the `ready` state
  emits `sessionReady` once -- so an imported session reaches the review table through the same
  automatic hand-off a recording uses, not a special case. `tests/test_gui_recording.py` pins
  the layering again here (`test_the_page_asks_the_importer_for_nothing_but_start_cancel_status`,
  `test_the_import_card_never_becomes_a_second_pipeline`): the widget holds no archive client, no
  job object and no queue.
- **Analysis** — reads `pipeline.json` plus the artifacts and reports per-stage state
  and exact artifact paths (`[x]` / `[ ]`), FFmpeg presence, and the real CLI command to
  copy. Opening a project still runs nothing. One card does start work, and it is the
  transcription card:
  - It asks `app.gui.core.asr_runtime.resolve_for_session(settings, session_folder,
    analysis_root)` what a run would do *before* anyone commits to one: the plan names the
    segments, the device and the folder; a missing runtime or checkpoint is a refusal that
    lists the folders it searched, and the button stays disabled for it.
  - Pressing it posts `SessionAsrJob`, which starts **one child process per segment** in the
    app folder (`python -m app.cli.main run-pipeline --from-stage asr-ranges --to-stage
    asr-transcribe --asr-backend qwen3-asr --asr-device <device>`), streams that child's
    output into the job log, and maps the exit code through `EXIT_MEANING` (4 is reported as
    "CUDA was asked for and this machine cannot provide it" -- there is no silent fallback).
  - It never runs `analyze-highlights`, so the machine ranks a reviewer already read stay
    comparable; re-ranking is a separate decision.
  - A finished run re-posts `SessionTableJob`, because transcripts only reach a reviewer
    through the session table that carries them. The reviewer's own decisions survive:
    transcribing adds no candidate row, so `candidates_sha256` is unchanged.
  - **A recorded session is read one segment at a time** — a session folder's
    `project.live_id` is the synthetic key its review table writes (`…-session`), and no
    artifact folder carries that name: the pipeline writes one folder per closed segment
    (`…-seg000001`, `…-seg000002`, …). So
    `core.project.recording_session()` re-derives those keys by loading `recording.json` and
    walking `timeline_of(...).windows`, and the stage table reads the session segment by segment:
    the Video row lists the closed segment files with their sizes and total recorded seconds, and
    the danmaku / ASR / highlights rows report how many segments have a complete artifact set
    (`stage_detail_artifact_segments`) instead of one key's kind presence. Those rows'
    `pipeline_status` and `warnings` are the aggregate over every segment's own `pipeline.json`,
    joined when the verdicts disagree. A whole-stream project (a real `live_id` with stream
    artifacts at the root) keeps the single-key reading untouched, and the session's `-session`
    label is never quoted as an artifact folder. The CLI hint line still shows placeholders for a
    session: no single `run-pipeline` command covers several segment keys, and the table says so
    rather than printing a command that would analyze the wrong thing. Pinned by
    `test_the_stage_table_counts_a_recorded_session_by_segment`,
    `test_a_session_with_every_segment_analyzed_reads_as_done`,
    `test_the_session_a_table_was_built_from_is_the_one_the_table_reads`,
    `test_a_session_label_is_not_quoted_as_an_artifact_folder`,
    `test_the_stage_table_shows_every_segment_run_verdict`,
    `test_a_whole_stream_project_keeps_the_single_key_reading`.
- **Review** — §4, plus the session-table bar: a picker over `recorded_sessions()` of the
  project's `recordings/`, a "生成整场表" button that posts `SessionTableJob`, and a note
  saying whether the selected session already has a table and whether its analysis is
  drained. The same build runs automatically once when a recording and its queue finish --
  and only when that session has no table yet, so nobody returns to discarded verdicts.
- **Export** — lists `effective_windows()` (selected items in human priority order, with
  the cut interval and its source; human-adjusted rows are marked), the resolved output
  folder and the subtitle state. **Apply review** works: it runs the real engine in a job
  and prints the handoff path plus the counts. **V0.8 clip export works**: it maps each
  selected window onto the segment files through the session manifest (one clip may span
  several segments) and re-encodes. Its subtitle dropdown offers `SRT (sidecar)` and
  `none`; the sidecar writes one cue per ASR range clipped to the clip, which is the
  honest granularity a range-level model gives -- and `烧进画面` / `.ass` are refused with
  the real reason (no such writer), not an invented one. **V0.9 Premiere export** is the
  same two interchange writers the CLI has: OTIO JSON or FCPXML, one timeline, pointers at
  the recorded segment files. It cuts no media.
- **Settings** — media steps and volume, internal stage names, FFmpeg/FFprobe names,
  subtitles, and the ASR runtime: backend and granularity are reported read-only (they are
  what the frozen pipeline actually does), while device (`cpu` / `cuda`), the runtime
  interpreter path and the checkpoint folder are editable, with a live line under them
  saying what those settings resolve to on this machine -- or which folders were checked
  when nothing was found. Empty path fields mean "look beside the app", which is how a
  shipped build is meant to work with nothing filled in. Choosing `cuda` here only sets the
  flag the child is given; it starts no CUDA work and cannot make a machine with no GPU
  answer for one. Subtitle modes the current ASR output cannot honour are greyed with the
  reason, and saving with one selected is **refused** rather than accepted and ignored.
  V1.0 added one section to it, and it is the only place a credential is entered:

  | Field | `recording.danmaku_cookie` |
  | --- | --- |
  | Widget | masked `QLineEdit` (password echo), blank by default |
  | Meaning | the browser cookie (`SESSDATA`, `buvid3`) used for B站's own `getDanmuInfo`, which is the route that always answers. The same string goes on the playurl request, and that is the only way to record above 720p: the anonymous answer is `current_qn=250` / 1280x720 whatever the caller asks for (RECORDING.md §3.1) |
  | Where it goes | the GUI preference file and nowhere else — not a session folder, not `recorder.log`, not any artifact the analyzer reads (`test_the_danmaku_cookie_is_masked_and_stays_out_of_the_session_folder` walks the whole project tree for the pasted value) |

  | Field | `recording.danmaku_worker` |
  | --- | --- |
  | Widget | switch, on by default |
  | Meaning | whether the anonymous conn-info worker may be used when there is no cookie, or the cookie call fails |
  | Off | collection ends `unavailable` with a message instead of asking a third party; recording continues |

  A cookie is never required: with a blank field and the switch on, collection runs on the
  worker route, which is enough for most rooms. The string is echoed nowhere, including in the
  `ConnInfo` repr and in the error text of a refused token, which quotes only B站's code.

Timebase policy is unchanged and shown on the Export page: stream-relative seconds,
`offset_seconds = null`, `alignment = unverified_partial`, and "these are not offsets
into a clip file".

## 7. Player and jobs

`MediaEngine` (`app/gui/qt/player.py`) is the seam: load / play / pause / seek / volume /
position / duration / attach_video. `QtMultimediaEngine` is the Phase 1 implementation on
Qt Multimedia's FFmpeg backend; a different engine is a constructor argument, and no
custom decoder exists here. `VideoPlayerPanel` seeks to a candidate's start, labels the
row with machine and human values, nudges by ±fine / ±coarse steps, and pauses itself at
the candidate's end.

The engine binds the audio sink to the system's default output device at startup and then
follows it: `QMediaDevices::audioOutputsChanged` re-binds to whatever is default now, so
plugging in headphones mid-review moves the sound instead of leaving the running player
writing into the endpoint that was current when the window opened (`QtMultimediaEngine`
watches this; `test_the_player_follows_the_system_default_output_device`).

That test needs two audio outputs before it has anything to switch away from, so on a machine
with a single speaker — and on a CI runner, which has none — it reports SKIPPED with that reason
instead of passing vacuously. Reconnect a second output device and the same case runs its
assertions again. The behaviour itself has still not been proven by ear through a real
plug/unplug.

Long work goes through one abstraction (`app.gui/core/jobs.py`, Qt-free): a `Job` reports
`started / progress / log / finished / failed / cancelled` on a worker thread, and
`JobBridge` re-publishes those events onto the GUI thread by signal (queued, not polled).
No page starts a thread of its own; `JobPanel` is the single place background work is
visible, and cancelling goes through the bridge.

Two seams were added for the recorder, and they are the only two:

- **`JobRunner` takes several watchers** (`add_listener` deduplicates under the lock, and
  `emit` snapshots the listener list and calls each one outside it; a listener that raises
  is caught and printed so a UI callback can never abort the work it reports on).
  `JobBridge.runner` exposes the application's one runner, and
  `RecordController` registers itself on it, which is how the controller learns its job
  ended while the job panel still shows the same stream. One runner per application is
  still true.
- **`JobContext.child(name)`** gives work that one job drives inside its own thread a
  label of its own, sharing the emitter and the cancellation event — so
  `AnalysisQueue` can run `AnalysisJob` and have it report as `analysis-...` while
  cancelling the queue still reaches the pass.

That reuse is why the Phase 2 background recorder ([`docs/RECORDING.md`](RECORDING.md))
needed no new widget machinery to be controllable, and why V0.4 could add the analysis queue
to the same Start without adding a third seam: the queue is a `Job` on the same
`JobBridge.runner`, so the job panel already shows it and `RecordController` already learns
when the recorder ends. The page gained labels, not threads.

## 8. Testing

- `tests/test_gui_core.py` — 40 tests, plain interpreter, no Qt: discovery, project
  round-trip (relative inside the project, absolute outside), stage states, the review
  store (machine vs human windows, field-by-field preservation, effective windows,
  reset, apply), sessions, the danmaku series adapter, interval maths, subtitle refusal
  reasons, settings and the job runner.
- `tests/test_gui_smoke.py` — 33 tests under `QT_QPA_PLATFORM=offscreen`, skipped
  automatically when PySide6 is absent. They build the real `MainWindow`, click the real
  widgets, and check what lands on disk. They caught two genuine defects: verdict radio
  buttons whose handlers all pointed at the last button created (so `selected`/`maybe`
  were silently never recorded), and the evidence panel showing `n/a` for transcript
  provenance/granularity that the package does record. Three of them cover the ASR surface
  from the page side, against a root that deliberately holds neither runtime nor checkpoint:
  the Settings card round-trips runtime/model/device and prints what those choices resolve to
  (a refusal that names the folder it searched when the runtime is missing), the Analysis card
  plans the session in the same words ("2 segment(s) to transcribe", "#0 #1", "on cpu") or
  disables its button, and a finished run re-posts the table rebuild. The job's `run` is
  replaced there because this interpreter has no torch.
- `tests/test_asr_runtime.py` — 26 tests, plain interpreter, no torch, no network, and no real
  child process. Resolution order (Settings value → `asr-runtime/` beside the app → the models
  folder in the user's home), a bare model id and a plain file both refused rather than treated
  as a checkpoint, the refusal text naming every folder it looked in plus the words "never
  downloads", the exact argv for one segment, the child environment (`HF_HUB_OFFLINE`,
  `TRANSFORMERS_OFFLINE`, the model variable, the app folder first on `PATH` for FFmpeg), the
  event sequence the job emits, one spawn per segment, a cancel mid-segment terminating that
  child, a cancel before it starts spawning nothing at all, and exit code 4 surfacing as "CUDA
  was asked for and this machine cannot provide it" instead of a silent CPU retry.
- `tests/test_session_review.py` — 41 tests, Qt-free. The session-wide table: candidates from
  several segments on one clock, per-segment transcripts lifted to that clock and keyed
  `"<segment>:<local range id>"`, text stored once per item and pointed at from each cell, the
  provenance states (`model` / `placeholder` / `mixed` / `unknown` / `absent`) reported exactly
  as the artifacts support them, a stale transcript file removed when a session is rebuilt
  without transcripts, and the one that guards the reviewer's work: transcribing adds no
  candidate row, so `candidates_sha256` is unchanged and verdicts already made survive it.
- `tests/test_gui_recording.py` — 38 tests, offscreen, and no network, FFmpeg or pipeline.
  The acceptance points the brief asked for: the page exists in the navigation, room id
  handling, preset selection, start, stop, every status label including the queue row and the
  latest segment, error display, the UI staying responsive while a job is active,
  `RecordController` being used rather than duplicated, the page's own imports knowing nothing
  about queues or pipelines, the artifacts root being wired into the controller it builds,
  reload not inventing state, and no accidental second recording. Normal widget tests inject a
  fake controller. The lifecycle tests use the **real** controller on the bridge's own runner
  with `test_recording.FakeBackend` and the **real** `AnalysisQueue` class given a fake
  analyzer: one Start runs one recording plus one queue, a second Start produces no second
  queue while a new session folder gets its own, the page shows `watching`/`working` while the
  recorder is still writing, Stop leaves the queue to drain to `drained`, and the poll stops
  only once nothing on disk can change. A controller with no artifacts folder is reported as
  recording-only instead of looking stuck.
- Player behaviour (seek on select, boundary pause, missing-media message) is proven
  against a fake engine, which proves the *widget logic* only.

Real decoding was then proven separately, against the read-only source recording
(`BLIVE_GUI_TEST_VIDEO=... BLIVE_GUI_TEST_DURATION=7216.755 BLIVE_GUI_TEST_SECONDS=4873
python -m pytest tests/test_gui_smoke.py -k real_media`): the demuxer reports
`h264 1280x720 30 fps`, duration 7216.754 s against the package's recorded 7216.755 s, a
seek to 4873 s lands exactly, and the position advances while playing. Caveats: that is
**one file on one Windows machine under the offscreen platform** — no picture output is
rendered there, and FFmpeg still prints STSC/eof warnings for this truncated recording
(it holds 7216.755 s of a 19646.561 s stream) without preventing playback. The test
stays opt-in because there is no guarantee any other environment has this file.

## 9. Limits (deliberate, not oversight)

- Cutting clips and writing a subtitle sidecar **do** happen from the GUI (V0.8, §6), and
  transcription runs from the Analysis page when a person presses it (V1.x, §6). What stays
  refused is anything the artifacts cannot support: no burned-in subtitles and no `.ass`,
  because nothing on disk carries word-level timings, and no re-ranking after transcription,
  because the reviewer already read the machine's ranks.
- No LLM reviewer and no fabricated cue timestamps from range-level transcripts.
- Choosing 设备 **cuda** only sets a flag on the child's command line. This build has never
  been run against a GPU: the CUDA route is proven by the refusal path (exit code 4 is shown
  as "CUDA was asked for and this machine cannot provide it", never as a silent CPU retry),
  not by a successful GPU run.
- The Premiere route writes an interchange file, not a project, and the media paths in it are
  the ones on the machine that exported. Importing it on another machine means relinking media.
- The danmaku strip is a compact density view; click-a-peak-to-seek and a multi-track
  timeline are later phases.
- The GUI is a single-window, single-project session; there is no project DB, no
  multi-window. The Recording page drives one recording at a time (the controller refuses a
  second, and so does the page) and **one Start also starts that session's analysis queue** —
  the page neither builds a queue nor offers a queue-only verb, so an old folder left behind by
  a run with no artifacts root still has no button that catches it up (RECORDING.md §10).
  Realtime danmaku **is** collected while recording (V1.0, §6): a Start posts that session's
  collector too, and a collector that refuses — no cookie, worker switched off, token rejected —
  is a message on the page, never a stopped recording. What is still not claimed is a
  *guaranteed* chat: the guest route is a third party's server with no contract, the volume of
  danmaku it yields differs by room (a 1.1M-online entertainment room gave 3 messages in 30 s
  where a virtual stream gave 10 in 25 s), and only two 90-second live runs exist
  (RECORDING.md §9.1) — no hour-long session, and no cookie route ever exercised from this page.
- The Recorded line is summed segment durations, i.e. **recorded media time**, not a
  wall-clock timer and not a stream offset: segments are written with
  `-reset_timestamps 1`, so nothing on disk establishes where a segment sits in the live
  stream and this page invents none.
- Offscreen validation is headless: widgets are constructed and driven, but nothing was
  visually inspected on a real display. A live stream **has** been recorded from this page
  (offscreen, real clicks, real `RecordController`, real FFmpeg, 4 real segments analyzed by
  a concurrent `AnalysisQueue` — RECORDING.md §10), but not by a person watching the window.
  That run predates V0.4, so it proves the recorder and the queue against real media while the
  *automatic* pairing, the log redaction and the manifest lock are proven by the deterministic
  suites only — no new live recording was made for V0.4, and this document claims none.

## 10. Running it

```
python -m venv .venv-gui && .venv-gui/Scripts/python.exe -m pip install PySide6
.venv-gui/Scripts/python.exe -m app.gui .                 # or: pip install -e ".[gui]"
.venv-gui/Scripts/python.exe -m pytest -q                 # full suite, GUI included
```

The pipeline and the CLI need none of this: `python -m app.cli.main --help` works with
the standard library alone.

## 11. The packaged Windows build

Built by `packaging/OrangeBliveClip.spec` (PyInstaller 6.22.3 was used for the 1.0.0 build;
`--onedir`, `console=False`, entry point `packaging/run_gui.py`) into whichever folder
`--distpath` names. Build output is not committed, so anyone else starts by running that
command. The name a person sees is
**Orange BliveClip**, and it lives in exactly one place per language: `window_title` in
`app/i18n/zh_CN.json` / `en_US.json`, which the Fluent title bar renders and
`tests/test_gui_window_layout.py` pins. The executable and the folder are `OrangeBliveClip`
without the space, because a spaced exe name has to be quoted in every shortcut and script
that touches it.

The exe alone is not the product. Transcription needs torch and a 3.81 GiB checkpoint, and the
GUI build deliberately carries neither, so the folder beside the exe holds four more things. They
are staged after the build (copying them is not PyInstaller's job), and none of
`recordings/`, `data/`, `project.json` or `.blive-gui/` is ever copied in -- a release folder
carries no session of the machine that built it:

```
OrangeBliveClip/                                38,890 files, 8.85 GiB
├─ OrangeBliveClip.exe + _internal/             the frozen GUI (364 files, 0.14 GiB)
├─ ffmpeg.exe / ffprobe.exe                     100.5 / 100.4 MiB (9.0.2 essentials)
├─ app/                                         101 .py files (103 files), UNFROZEN
├─ asr-runtime/                                 38,396 files, 4.70 GiB (+ LICENSE-Apache-2.0.txt)
│  ├─ Scripts/python.exe                        + python3.dll, python314.dll, vcruntime140*.dll
│  ├─ Lib/ DLLs/ include/ libs/                 the standard library of CPython 3.14.7
│  ├─ Lib/site-packages/                        torch + 45 companions (35,267 files, 4.62 GiB)
│  └─ LICENSE-Python.txt                        the interpreter's own licence, plus
│                                               LICENSE-Apache-2.0.txt for tokenizers
├─ models/Qwen3-ASR-1.7B-hf/                    11 files, 3.81 GiB (Apache-2.0 in LICENSE)
└─ LICENSE, THIRD_PARTY_NOTICES.md, README.md, CHANGELOG.md, CONTRIBUTING.md, SECURITY.md, docs/
```

`asr-runtime/` is **not** a copied virtualenv, and that is the one packaging fact most likely to be
re-broken. On Windows `python -m venv` leaves `Scripts/python.exe` as a 255 KB launcher stub whose
`pyvenv.cfg` records an absolute `home` -- the path of the interpreter on the machine that built it.
Copy such a venv to another disk and the stub exits 103 with `did not find executable at`, so the
GUI's 「转录语音」 button dies on the recipient's machine while working perfectly on the builder's.
The staged tree therefore carries a plain relocated interpreter: the real `python.exe` and its DLLs
in `Scripts/`, the standard library in `Lib/`, the ASR environment's packages in
`Lib/site-packages`, and no `pyvenv.cfg`. CPython then derives its prefix from the executable's own
parent folder, which is why the app's search path (`asr-runtime/Scripts/python.exe`) did not have to
change.

`app/` is the part a reader always trips over. The GUI does not implement the pipeline twice:
`SessionAsrJob` starts `<exe>/asr-runtime/Scripts/python.exe -m app.cli.main run-pipeline …`
with `cwd = <exe>`, so the CLI it runs is the unpacked source tree sitting beside the exe --
the same code the command line uses. Hence the two rules:

- The spec collects `app/**/*.py` as data, which puts them under `_internal/app/` -- **not**
  where the child looks. `app/` has to be copied to the exe's own folder as well, and
  `SessionAsrJob.run` refuses before spawning anything if `app/cli/main.py` is not there,
  naming the folder (Analysis page, §6).
- The child's `PATH` gets the exe folder first (`child_env`), which is why FFmpeg belongs
  beside the exe: the ASR stage shells out to it to pull audio out of the segment. The GUI's
  own media steps go through `media_command` (`app/gui/core/settings.py`), which hands back the
  exe-adjacent `ffmpeg.exe` whenever the setting still holds the bare default word, and the
  window starts with `prefer_bundled_tools()` (`app/gui/main.py`), which puts the exe folder
  first on *this process's* `PATH` so the in-process pipeline -- which asks for `ffmpeg` by
  name -- reaches the shipped copy too. A path someone typed in 设置 → 媒体 is never
  overridden, no machine-wide PATH is modified, and an installed FFmpeg is left alone. Before
  both of these the packaged FFmpeg was found only because a double-click happens to start the
  exe with its own folder as the working directory, and `shutil.which` searches the current
  directory on Windows.
- `child_env` also sets `PYTHONDONTWRITEBYTECODE=1`. Without it the child imports the unpacked
  `app/` tree and leaves `__pycache__` folders inside the installed package, so an installed
  copy would no longer match the tree release verification compares against the repository.

Model resolution does **not** require `models/`: the search order is the Settings value, then
`<exe>/models/Qwen3-ASR-1.7B-hf`, then `~/models/Qwen3-ASR-1.7B-hf`. The last one is what lets
a build on a machine that already holds the checkpoint run without a second 3.9 GB copy -- and
nothing ever downloads it (§6). This build carries its own copy, so the exe-adjacent one wins;
the rebuild wiped `dist/`, so `recordings/`, `data/`, `.blive-gui/` and `project.json` were
backed up first and restored after (`.scratch/bundle_sync.py`, from `.dist-data-backup/`).

What the packaged bundle has been **seen** to do, on 2026-10-06:

- It launches, and `build/OrangeBliveClip/PYZ-00.toc` contains the whole current stack:
  `app.gui.core.asr_runtime`, `app.gui.core.session_review`, `app.export.job`,
  `app.export.clipper`, `app.export.premiere`, `app.export.fcpxml`, `app.danmaku.ws`,
  `app.api.danmaku_conn_client`. (`app.cli.main` is deliberately **not** in there -- that half
  runs unpacked, in the other interpreter.)
- The bundle's own interpreter, the bundle's unpacked `app/`, the bundle's checkpoint and the
  bundle's FFmpeg transcribed the bundle's own real recording
  (`.scratch/packaged_asr_probe.py`, driven by `SessionAsrJob` itself, 43 s wall including weight
  loading): one range, 0–49.727 s, real Chinese text, `asr_status.json` saying
  `{"status":"done","backend":"qwen3-asr"}`, `device_used` cpu, and `bundled interpreter …
  torch 2.9.1+cu128 cuda False`, `ffmpeg .\ffmpeg.EXE` resolved off the exe folder.
- That transcript then produced the rest of the chain (`.scratch/packaged_srt_probe.py`,
  `.scratch/packaged_premiere_probe.py`): a session table of 2 cells with both badged and
  `provenance=model`, a human `selected` verdict, `clip_001.srt` with one range-level cue, and
  both interchange files -- a `Timeline.1` whose clip carries `available_range` = the file's true
  1807/30 s and `source_range` = the decision, and an `fcpxml 1.9` whose `<asset>` points at the
  real segment. All of it written under `.scratch`, so the user's own `data/` was not touched.

What is **not** claimed: a person pressing 转录语音 inside this frozen window (the probe calls the
same job class from a script, so the GUI's own click path is covered by tests, not by this run);
any CUDA run at all; and importing either interchange file into Premiere 26.3.0 -- the real
import is opt-in (`BLIVE_VALIDATE_PREMIERE=1`) and has never been executed here. The bundle is
unsigned, is not an installer, and hour-long sessions have not been recorded into it.

### 2026-10-09: the full release bundle, measured

`dist_release_candidate_1.0.0_fix1/OrangeBliveClip` -- 38,890 files, 8.85 GiB, the GUI exe plus the
ASR runtime, the Qwen3-ASR weights and FFmpeg staged beside it. Verified by
`.scratch`-hosted probes (`verify_release_bundle.py`, `verify_release_asr.py`,
`verify_release_relocation.py`, `verify_release_window.py`) plus one inline export run; the
workspace scripts are argv-parameterised so a new candidate never overwrites this evidence.

Proven on this bundle:

- Windows version resource on the exe: FileVersion/ProductVersion `1.0.0.0`, ProductName
  「Orange BliveClip」.
- The bundle's unfrozen `app/` is byte-identical to the repository's current source (101 `.py`
  files, same set, same hashes), and the i18n catalogs carry 527 keys per language.
- FFmpeg: with `C:\ffmpeg\bin` removed from PATH and the probe's cwd set to `%TEMP%`, both
  `ffmpeg` and `ffprobe` resolve to files inside the bundle. The running exe reports the same in
  its own `--selftest` line.
- The Review page's 生成整场表 button, clicked in the frozen window, wrote the five review files
  and produced a two-row table (「已有表」 badge on re-open). This is the path the ComboBox
  `userData` defect used to break.
- 播放 decoded real frames: the timer advanced to 00:00:02, 暂停 stopped it, and the 60.0--60.3 s
  row honestly reported `end of media` rather than a silent freeze.
- All six pages build and the 设置 round-trip writes and reads back; the exe exits 0.
- ASR: the bundle's own runtime transcribed the bundle's own recording in 40 s on CPU,
  `asr_status.json` `{"status":"done"}`, and the same runtime still imports torch after the
  `asr-runtime/` tree is renamed to another path and back. No `pyvenv.cfg` in the staged runtime.
- Export: a `selected` decision + the bundle's unfrozen `app/export/` + the bundle's `ffmpeg.exe`
  produced `clip_001.mp4` (8,283,248 bytes, h264 1280x720 + aac, 60.048 s, ffprobe exit 0) and
  `clip_001.srt` (218 bytes, one cue `00:00:00,000 --> 00:00:49,726`),
  `{"total_clips": 1, "completed_clips": 1, "state": "completed"}`.

Not claimed for this bundle: any CUDA run (every ASR number above is CPU); the player's audio ever
being heard by a person; the 1080P/cookie recording path; adjusted-window (manually edited range)
export; a real Premiere 26.3.0 import of either interchange file; a person pressing 转录语音 or
导出切片 inside the frozen window (the probes call the same job classes from scripts -- the click
paths are covered by tests); the export run above used a temp project and temp output, so it is a
program-level proof, not a button click. The exe is unsigned, is not an installer, has never been
unpacked and run on a clean machine, and the bundle is not yet distributed by anything except this
folder.

One discipline note, because the probes changed the bundle and then were reconciled: the static
probe left 11 `__pycache__` folders (46 `.pyc`) and the export run left 12 (49 `.pyc`) inside the
bundle's `app/`. Both sets were attributed by location and creation time, listed, and deleted; the
bundle was recounted to exactly 38,888 files, and `asr_runtime.child_env()` now sets
`PYTHONDONTWRITEBYTECODE=1` so the product -- and any probe that reuses it -- cannot repeat that.
The 12,706 `.pyc` under `asr-runtime/Lib/site-packages` belong to the staged interpreter and were
left untouched.

Later the same day the licence audit added two files and touched nothing else, which is why the
bundle now counts 38,890: `asr-runtime/LICENSE-Apache-2.0.txt` (tokenizers' wheel ships no licence
text of its own) and `models/Qwen3-ASR-1.7B-hf/LICENSE` (the Apache-2.0 text for the checkpoint,
whose upstream repository likewise carries none). `THIRD_PARTY_NOTICES.md` gained the GPL-3 §6b
written offer for the two FFmpeg binaries, and each of the three items now records the evidence
behind it instead of an open question.


