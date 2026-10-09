# Background recording (Phase 2, V1.0)

Scope of this document: what `app/recording/` does today, what it deliberately does not
do, and how to exercise it. It is the recording counterpart to
[`docs/GUI.md`](GUI.md); nothing here changes M1-M6 behaviour.

V0.2 built the recorder, the manifest and the control surface and proved them against a
real live stream. **V0.3 is the concurrency step: recording and analysis run as two
independent jobs over one shared state file, and a GUI Recording page drives the
recorder.** **V0.4 makes that page own the whole lifecycle: one Start records *and*
analyzes, one Stop drains, the signed stream URL never reaches `recorder.log`, and the two
writers are locked against each other.** **V0.5 adds danmaku collection: a third job runs
alongside the recorder and queue, writes evidence into `<session>/danmaku/session.jsonl`,
slices it into per-segment windows once its grace period has settled, and feeds those slices
to the analysis queue so every segment can be judged on its own content.** **V0.6 exposes the
canonical mapping API: four functions that bridge danmaku timestamps to video positions,
with boundary/gap/rollover/duplicate/out-of-order/missing coverage.** **V0.7 builds the
review timeline GUI with session-level visualization, danmaku activity bars, and click-to-seek
through the canonical mapping API.** **V0.8 enables direct clip export without Premiere Pro:
human-selected review decisions become authoritative, clips are extracted via FFmpeg using
canonical session time mapping (including multi-segment clips), and SRT subtitles are generated
from existing ASR evidence where available. Nothing is fabricated: missing media is reported,
unavailable ASR produces no subtitles, and gaps between segments are rejected rather than
guessed.** **V1.0 gives V0.5's collector a source that actually works on a live room: B站's own
chat WebSocket, addressed by room id, whose connection info comes from the official
`getDanmuInfo` when a cookie is configured on the Settings page and from the anonymous worker
route otherwise. Only `DANMU_MSG` frames are stored -- entries, gifts and rank changes are
counted and dropped -- but a stored row keeps M1's shape, which carries `actor.uid`,
`actor.name` and the raw packet, so the row shape is filled from an anonymous slot instead:
`app/danmaku/ws.py` builds each batch's actor table with `Actor(uid=0, name="")` and never
reads the uid or nickname out of the packet, so **no speaker identity lands in the session
folder**. (Earlier revisions of this document said the opposite; the code and
`tests/test_danmaku_ws.py` hold the current behaviour.)
Status:
as-built. The V0.3 path (GUI page -> recorder + queue on one runner) was
run against a real live stream on 2026-10-04; **V0.4, V0.6-V0.8 add no new live evidence and
claim none** -- their features are proven by the deterministic suites, and §11 says exactly
which tests hold what. The danmaku path is different: V1.0's collector was run against two
real live rooms on 2026-10-05 with the shipped code, and §9.1 records what those runs left on
disk.

## 1. What is built

One milestone, as specified: **room id -> resolve stream -> start recording -> split into
segments -> stop safely -> leave a manifest**, and then **analyze the segments the
recorder has finished, while it is still recording**. Since V0.4 the second half is not a
separate thing a person has to start: `RecordController.start()` posts the recorder and this
session's `AnalysisQueue`, and `stop()` ends the recording while that queue drains. Since V0.5
`start()` posts a third job when danmaku collection is asked for: the chat collector, on the
same runner, which is handed the recorder's ending and whose slices the queue waits for before
it analyzes a segment.

```
app/recording/
  manifest.py   RecordingManifest + Segment: the JSON state file (recording.json)
  backends.py   RecordingBackend (ABC) + FFmpegRecordingBackend, StreamSource
  source.py     StreamResolver (ABC) + StaticStreamResolver, ResolveError
  bilibili.py   BilibiliStreamResolver -- the verified playurl adapter
  job.py        RecordingJob -- the orchestration, on the existing Qt-free Job runner
  analysis.py   AnalysisJob + PipelineAnalyzer -- one pass over finished segments
  queue.py      AnalysisQueue -- the watching loop that keeps a live session analyzed
  control.py    RecordController + RecordStatus -- the start/stop/status surface,
                and the owner of one session's queue lifecycle
  collection.py DanmakuCollectionJob + default_source_factory -- collects danmaku into JSONL,
                slices it by segment window once evidence settles
  presets.py    10/20/30/custom segment lengths, normalized to seconds
  session.py    the session timeline: run chain, wallclock <-> session_time, segment windows
  retention.py  the storage/cleanup report that never deletes anything
app/api/
  playurl_client.py  the one endpoint that answers "what URL do I record?"
  danmaku_client.py  the archived Danmakus mirror tail, used by the M1 fetch stage
  danmaku_conn_client.py ConnInfoClient -- the chat token: Bilibili's own getDanmuInfo with a
                person's cookie first, the anonymous conn-info worker as the fallback
app/danmaku/
  models.py     the verified page/record shapes
  parser.py     parse_page -- extracts text from roomEmojiId / rawText / announce
  normalize.py  extract_text -- payloadKind-aware text extraction
  collector.py  Collector -- the archived paginate-and-store loop (M1's fetch stage)
  live.py       LiveDanmakuSource (the fetch_after seam) + SessionDanmakuStore -- one session's
                danmaku/session.jsonl, state.json and slices.json
  ws.py         BilibiliWsLiveSource -- Bilibili's chat WebSocket, addressed by room id
```

Layering is the same as the GUI's, one step at a time::

    GUI  ->  RecordController  ->  RecordingJob   ->  RecordingBackend  ->  ffmpeg
                    |                   |
                    |                   +-> DanmakuCollectionJob -> BilibiliWsLiveSource -> chat WS
                    |
                    +-> AnalysisQueue  ->  AnalysisJob  ->  run_pipeline
                    |
                    +-> StreamResolver (used by the job)

A page constructs a `RecordController` (or hands a `RecordingJob` to `JobBridge` directly);
the job talks to a `RecordingBackend` and a `StreamResolver`; only the backend knows what
FFmpeg looks like, and only `bilibili.py` knows what Bilibili looks like. The page never
constructs a queue or a collector: the controller is the only thing that creates them, for
the folder it just started recording into (§7).

## 2. The recorder

`FFmpegRecordingBackend` runs **one long-lived process** for the whole session and lets
FFmpeg's own muxer do the splitting:

```
ffmpeg -hide_banner -loglevel warning [-referer <room page>]
       -y -i <stream url> -c copy -f segment
       -segment_time <seconds> -segment_format mkv -reset_timestamps 1
       -segment_start_number <n> <out>/segment_%06d.mkv
```

* `-c copy` means no re-encode of a live stream; Matroska survives an abrupt stop for all
  but the file that was open.
* argv is a list and the process is started without a shell, so a hostile URL cannot inject
  commands. stdout/stderr go through a pipe to `recorder.log` next to the segments, **scrubbed
  line by line** -- see §2.1.
* `stop()` writes `q` to stdin, waits, then `terminate()`, then `kill()`. Whatever the
  outcome, the job never trusts a file the recorder might still be holding (see §4).
* Segments split at **keyframes**, so a real stream's GOP decides how close a segment is to
  the requested length. The test fixture forces `-g 10` for that reason.

Default segment length is `DEFAULT_SEGMENT_SECONDS = 1200.0` (20 minutes). The job takes any
number of seconds; §8 covers where those seconds come from.

### 2.1 `recorder.log`: the signed URL is scrubbed before it is stored

**A playurl is a bearer credential.** The URL `BilibiliStreamResolver` returns carries its
signature/expiry in the query string, whoever holds it can pull that stream until it expires,
and FFmpeg echoes the command line and its own connection diagnostics back to us -- so a
backend that pointed the recorder's output straight at a file would write the credential into
`recorder.log`, next to the segments, in a folder people zip and share.

So `FFmpegRecordingBackend.start()` runs the process with `stdout=PIPE,
stderr=STDOUT` and drains the pipe on a daemon reader thread, and every line goes through
`redact_signed_url(line, *urls)` before it is written. Three passes, in this order:

1. each URL this session was actually given is replaced by its own base plus `?REDACTED`, so
   the file still says which CDN path was recorded to;
2. any *other* absolute URL with a query string in the same line is cut at the `?` the same
   way, because FFmpeg re-quotes URLs (different escaping, line wrapping, `|`-delimited
   stats lines) and an exact string match is not enough;
3. every query-string *value* from the known URLs is replaced by `REDACTED` wherever it
   appears on its own, because FFmpeg prints e.g. `token=...` fragments out of its own
   context. Values shorter than `SECRET_MIN_LENGTH = 6` are left alone -- dropping `q=1`
   style noise would mangle ordinary text for no gain.

The path itself is deliberately kept: it is not the secret, and "which file on which CDN" is
the debugging information worth preserving. `redact_signed_url` is idempotent, so a scrubbed
line scrubbed again is unchanged. The reader thread is joined for up to 2 s on `stop()` so the
log is complete when the job reports its ending.

The same rule covers the manifest: the job stores `source.redacted_url` (`app/recording/job.py`)
and `RecordingManifest.to_dict()` re-applies `redact_signed_url` on every save
(`app/recording/manifest.py`), so `recording.json` reads `...flv?REDACTED` too -- see §10 for the
folders written before that, which are the ones to check by hand.

`tests/test_recording.py` covers all three passes deterministically (the requoted URL, a
query spanning a `|`, a bare token echo, an ordinary line untouched, idempotence) plus two
that use a real child process: `start()` must hand FFmpeg a pipe rather than an open file, and
the pump must drain a pipe with more than 4000 lines and write only redacted bytes.

## 3. The manifest

`<session folder>/recording.json`, `schema_version "1.0"`, written atomically through
`app.storage.fsutil.write_json` after every change.

```json
{
  "schema_version": "1.0",
  "room_id": "90000001",
  "live_id": null,
  "segment_seconds": 1200.0,
  "started_at": "2026-10-04T12:00:00+00:00",
  "status": "stopped",
  "stopped_at": "2026-10-04T13:20:00+00:00",
  "stop_reason": "stopped by the user",
  "source_url": "...",
  "segments": [
    {"index": 0, "path": "segments/segment_000000.mkv", "started_at": "...",
     "ended_at": "...", "duration_seconds": 1200.4, "size_bytes": 104857600,
     "status": "complete", "analysis_status": "analyzed",
     "analysis_notes": "90000001-seg000000: done", "notes": "closed by the segment muxer"}
  ]
}
```

Rows are keyed by **index**, not by path, so a resumed session updates rows instead of
appending duplicates. Two statuses are tracked separately on purpose:

| `status` | meaning |
| --- | --- |
| `recording` | the recorder owns this file right now |
| `complete` | the muxer moved past it, or FFmpeg exited 0 while holding it |
| `incomplete` | the process died or refused to quit while holding it -- not trusted |
| `missing` | the row exists but the file no longer does |

| `analysis_status` | meaning |
| --- | --- |
| `unanalyzed` | nobody has run M1-M6 over it |
| `analyzing` | handed to the pipeline, not finished |
| `analyzed` | done -- `segments_to_analyze()` will not offer it again |
| `failed` | attempted and failed |

`segments_to_analyze()` returns **complete + unanalyzed** rows only. That single rule is
what keeps a partially written file away from the analyzer and keeps finished files from
being processed twice.

### Two writers, one file: field ownership

**Recording persistence MUST NOT erase concurrent analysis verdicts.** `recording.json` has
exactly two writers, each holding its own in-memory copy while the other keeps working:

| writer | owns | merges in before every save |
| --- | --- | --- |
| `RecordingJob` | a row's lifecycle (`status`, `started_at`, `ended_at`, `duration_seconds`, `size_bytes`, `notes`) and the session's fate (`status`, `stopped_at`, `stop_reason`, `live_id`, `source_url`) | `adopt_analysis_state()` -- `ANALYSIS_ROW_FIELDS` |
| `AnalysisJob` / `AnalysisQueue` | the verdict (`analysis_status`, `analysis_notes`) | `adopt_recording_state()` -- `RECORDER_ROW_FIELDS` + `RECORDER_SESSION_FIELDS` |

Both go through one read-modify-write helper, `_adopt_from_disk(row_fields,
session_fields)`, which pulls in **only** the fields the other side owns, appends segment
rows it has never seen, and (on the analysis side) adopts the recorder's session fields so
a late verdict cannot reopen a stopped session. Neither side ever overwrites the whole
document from a copy it did not merge, and the two jobs stay on their own threads.

Merging is only correct if nothing else writes between the read it is based on and the
replace that publishes it, so every save holds an OS advisory lock across **both** steps:
`save_adopting_analysis()` for the recorder, `save_adopting_recording()` for the analysis
side, both wrapping `app.storage.fsutil.advisory_lock` on a `recording.json.lock` sidecar.
The lock is not decoration on top of the retry logic -- the retry is exactly why it is
needed. A replace onto a file a reader still holds is retried for up to ~0.7 s, so a write can
land three quarters of a second after the merge it was built from; by then the other side has
published something new, and the stale document turns a judged segment back into `unanalyzed`
so it gets analyzed a second time. Seen with V0.4's always-on queue, where the two writers are
busy at the same time by design: **2 segments, 3 analysis runs**. `advisory_lock` is a
byte-range/flock lock rather than a created marker because the OS drops it when the holder
dies -- a crashed writer cannot leave the manifest permanently unwritable, and there is no
stale lock to clean up. A writer that cannot get the lock inside `LOCK_TIMEOUT_SECONDS` fails
its save loudly instead of writing blind.

This is not theoretical: on 2026-10-04 a real session produced **6 analysis runs for 3
recorded segments** because every recorder poll rewrote the analysis fields from a copy
that had never read them. The regression tests
`test_a_poll_does_not_reopen_a_segment_a_concurrent_pass_just_judged` (the merge) and
`test_a_verdict_that_lands_while_a_save_is_waiting_does_not_reopen_its_segment` (the lock,
driven by stalling the replace so the interleaving is exact rather than raced) keep both
windows fixed, and the merge is covered from both directions.

One consequence of the split: `notes` is the recorder's sentence and `analysis_notes` is
the analyzer's. A shared free-text column would belong to both at once, and whichever side
wrote last would silently overwrite the other's text. `SCHEMA_VERSION` stays `"1.0"` and
`analysis_notes` is read tolerantly (`raw.get`), so sessions recorded before the split
still load -- their verdict text simply remains in `notes`, which the recorder owns nothing
in to reclaim.

Resume semantics (`load_manifest` + `RecordingJob(resume=True)`, the default):

* an existing manifest for the same room is reused; numbering continues from
  `max(index) + 1` so old files are never overwritten;
* rows still marked `recording` from an interrupted run are demoted to `incomplete` and
  logged, because the recorder that owned them is gone;
* `analysis_status` is preserved, so already-processed segments stay processed;
* a manifest belonging to a **different room** is refused rather than repurposed;
* `resume=False` refuses to touch an existing manifest at all;
* a manifest with a foreign `schema_version` raises `ManifestError` -- files are never
  silently repaired.

## 4. The job

`RecordingJob` implements the existing `Job` contract, so recording is subject to the same
rules as any other long task: it runs on a daemon worker thread, emits
`started/progress/log/finished/failed/cancelled`, and is cancelled cooperatively through
`JobHandle.cancel()`. It touches no widgets and imports no Qt.

The loop is `poll backend -> discover segment files -> close rows the muxer left -> save
manifest -> report -> wait`. The GUI can be closed or idle at any point in it; only the
manifest matters afterwards.

How each ending is recorded, and why:

| how it ended | session status | an open row becomes |
| --- | --- | --- |
| user cancelled / duration limit, recorder exited 0 | `stopped` | `complete` ("closed by a graceful stop") |
| user cancelled, recorder had to be terminated | `stopped` | `incomplete` |
| recorder died by itself with a non-zero code | `failed` | `incomplete` |
| recorder could not be started | `failed` | (no rows) |
| job cancelled before the recorder started | `stopped` | (no rows) |

A stream resolution failure happens **before** the manifest is created, so a room that
cannot be resolved leaves no half-built session behind.

`progress` is reported as `None` (indeterminate) while the job has no end, and as a real
0..1 fraction when `duration_limit` is set. An open-ended recording has no honest
percentage, and inventing one would be a lie in a progress bar.

## 5. Stream resolution: what was verified, and what the code therefore does

The playurl path was checked against the live API on 2026-10-04 for room `90000001`
(8 controlled requests, no recording started). Raw evidence, including the exact response
shapes and the field names, is kept in `.probe-playurl/endpoint-verification.json`.

What the probe established:

* `GET https://api.live.bilibili.com/room/v1/Room/get_info?room_id=` gives `live_status`
  (0 not started / 1 living / 2 replay) and `up_session`, **which is the live uuid the
  danmaku API keys on** -- empty while the room is offline.
* `GET https://api.live.bilibili.com/room/v1/Room/playUrl?cid=&platform=web&quality_option=0`
  returns `{code:0, data:{current_qn, playurl_info(=null here), durl:[{name,url,length,...}]}}`,
  and **needs no cookie and no SESSDATA**. `Referer: https://live.bilibili.com/<room>` is
  sent because the CDN is the part that checks it.
* The trap, corrected by the V0.2 live verification: `durl[].length` is **0 for an offline
  room and for a room that is genuinely broadcasting** -- a live FLV has no finite
  duration. So `length` is not an availability signal and the resolver does not read it.
  Liveness comes only from `get_info`'s `live_status`. A resolver that trusted `code: 0`
  (or a non-zero length) would start a recorder against a stream the CDN refuses.
* The CDN also keys on the request agent: FFmpeg's own default `Lavf/...` user agent got
  `403 Forbidden` on the very same URL that returned `200` with any explicit agent set, so
  `StreamSource.user_agent` exists and the source -- not the recorder -- says which agent
  the request carries.
* 2026-10-05, the same room asked at three qualities (`.scratch/probe_qn.py`):
  `quality_option` 0, 400 and 10000 each answer `code 0` with **`current_qn=250`** and the same
  two urls, and what FFmpeg wrote from that answer ffprobes to `h264 1280x720 @ 30 fps,
  1.17 Mbps`. So the anonymous ceiling is 超清 (720P) however hard the caller asks, and asking
  for more does not break the call -- which was the regression risk to rule out first.
  `PlayurlClient` therefore sends the configured target under both names the endpoints use
  (`quality_option` for the legacy one, `qn` for the newer ones; an unknown parameter is simply
  ignored) and the cookie from 设置 → B 站 Cookie when one is set, because a logged-in request is
  the only route with a chance of answering 1080P. **That it does is not claimed**: no cookie has
  ever been pasted in this environment, and some rooms gate 原画 behind B站 VIP anyway. The
  request shape that goes out -- both parameter names, cookie or none -- is pinned by
  `tests/test_bilibili_resolver.py`.
* The signed URLs carry their own expiry. An entry whose `expires`/`deadline` is already in
  the past is stale and is skipped, and an entry whose host this machine cannot
  name-resolve is unreachable and is skipped too (`durl` order is not reachability order).
  Resolution only fails when nothing is left, and the message says which rule refused
  which candidate.

`BilibiliStreamResolver` implements exactly that, and nothing beyond it: it asks
`get_info` first and refuses a room that is not broadcasting *before* requesting a playurl
(`require_live=True`, the default). Every refusal is a `ResolveError` whose message says
which rule fired. `live_id` is taken from `up_session` and is never inferred, so it reaches
the manifest as provenance rather than as a guess.

Not claimed, because the probes could not establish it (also listed in the evidence file):
the live-time shape of `playurl_info` (it was `null`, so that branch is **not parsed**),
cookie behaviour at higher qualities, HLS, and CDN redirect chains. What **is** now
established -- by recording real broadcasts on 2026-10-04, see §10 -- is that FFmpeg pulls
a live stream through this resolver and segments it.

## 6. AnalysisJob and AnalysisQueue: the segments behind the recorder

`AnalysisJob` drains `segments_to_analyze()` in one pass. It owns no analysis logic: the
default analyzer, `PipelineAnalyzer`, calls `app.pipeline.runner.run_pipeline` once per
segment, so a segment goes through the same frozen M6 stage registry, artifact reuse and
`pipeline.json` bookkeeping the CLI drives. M1-M6 are untouched.

`AnalysisQueue` (V0.3) is the loop around it -- the piece that makes "analyze while
recording" real without either job waiting for the other:

* it is itself a `Job`, so it runs on the same runner and the same event vocabulary;
* its only input is `recording.json` and its only output is that file's analysis fields, so
  it never calls into the recorder;
* `DEFAULT_POLL_SECONDS = 15.0` bounds only the tail latency of the last segment -- segments
  close on their own schedule, so the queue is not on the recorder's critical path;
* a pass starts only if there is a reason: `complete + unanalyzed` rows **or** rows an
  earlier run left on `analyzing` (recovering a stale row is the queue's job, not a bonus);
* the loop ends by itself when the session is no longer `recording` and the queue is empty
  (`state == "drained"`), so watching a finished session costs one pass instead of spinning;
* states: `idle`, `watching`, `working`, `drained`, `stopped`, `failed`; `pass_once()` is
  public so a caller can run exactly one round without a thread.

**How the queue knows the session is really over** is the subtle part, because the queue is
posted the instant the recorder is, and the folder it watches can hold state from an earlier
run:

* `expect_recording=True` (what `RecordController` builds for every session) means "this
  queue belongs to a recording that may not have written its manifest yet". Such a queue does
  not treat a `stopped` manifest as its own ending until it has actually seen that session in
  `recording` state -- otherwise a **resume** would drain against the previous run's finished
  manifest and abandon every segment the new recorder is about to close.
* `AnalysisQueue.recording_finished()` is the other half, and only the controller calls it:
  when the recorder's job reports its ending, the queue is told no more segments can appear.
  Without that signal a recording that starts and ends between two of the queue's passes --
  a short run, a stream that drops, a resume into an already-closed folder -- would leave a
  queue watching a finished session forever. It is not a cancellation: the segments the
  recording closed are still analyzed, and the queue still ends in `drained`.
* With `expect_recording=False` (the default, and what a catch-up run uses) a queue over an
  already finished session drains on its first pass, which is the point of starting one.

Nothing else starts a queue, and no button is missing any more: **the normal GUI workflow
owns this lifecycle** (§7). The snippet below is only for analyzing a session that was
recorded some other way -- a folder left behind by a run that had no `analysis_root`, or an
old session being caught up by hand:

```python
from pathlib import Path
from app.recording.queue import AnalysisQueue

queue = AnalysisQueue(Path("recordings/90000003-20261004-163635"), root=Path("data"))
print(queue.start().to_dict())      # returns at once; the loop is on a worker thread
```

`root` is the **artifacts base**: `run_pipeline` writes under `<root>/processed/<key>/`, so
`root=Path("data")` is what puts a segment's output in `data/processed/<key>/` like the CLI
does. Passing `data/processed` as the root gives a doubled `processed/processed/` tree.

Queue semantics, stated once:

| condition | what happens |
| --- | --- |
| a row is being written (`status == recording`) | never queued |
| a row closes (`complete`, `unanalyzed`) | queued on the next pass |
| a pass starts a row | `analyzing` written **before** the pipeline runs |
| the pipeline answers | `analyzed` or `failed` with the reason in `analysis_notes` |
| the pass is interrupted mid-row | row goes back to `unanalyzed`; a re-run picks it up |
| a row is `analyzed` | never reprocessed |
| a row is `failed` | stays `failed` -- only an explicit `mark_analysis(i, "unanalyzed")` retries it |
| recording continues while a pass runs | both sides keep saving; the field-owning merge (§3) keeps both sets of writes |
| recording stops while a pass runs | the verdict lands, the recorder's `stopped` session is adopted, nothing is cancelled retroactively |
| a queue is posted before its recorder has written a manifest | `watching`, and nothing is concluded from a `stopped` file it did not see go live (`expect_recording`) |
| its recorder reports its ending | `recording_finished()`: work still queued is worked through, then `drained` |
| the session ended and nothing is queued | the loop returns by itself; `runner.active` no longer holds the queue |

Three decisions define the shape:

* **One key per segment.** `segment_key()` yields `<live_id or room_id>-seg<index:06d>`, so
  a segment's artifacts land in their own `data/processed/<key>/`. Sharing the live's key
  would let segment 2 "succeed" by reading segment 1's output, and would label a live-wide
  candidate list as if it described 20 minutes.
* **The range is `analyze-danmaku .. analyze-highlights`.** `fetch` is excluded so an
  analysis run can never cause a network request. `cut-clips` and the ASR stages are
  excluded because a segment is written with `-reset_timestamps 1`: its clock restarts at 0
  while pipeline candidates are stream-relative, and no artifact on disk establishes the
  offset. Inventing one would mis-cut every clip, so the range stops before that question
  is asked. The missing piece is the danmaku slice for a segment window, which is the
  realtime-buffer work this phase deliberately does not do.
* **The verdict is stored, not implied.** Each row goes `unanalyzed -> analyzing ->
  analyzed|failed`, saved before the pipeline starts and again the moment it answers.
  A row left `analyzing` by a dead run is put back in the queue at the start of the next
  one, and `failed` is reserved for an analyzer that actually answered -- an interruption
  says so in the row's note.

The honest consequence: with no danmaku under a segment key, the pipeline reports a blocked
prerequisite (exit 2) and the row comes out `failed` with that reason on record.
`tests/test_analysis_job.py` asserts exactly that, with the real `run_pipeline`, because
"failed with a reason" is the correct answer for a segment nothing has annotated yet.

## 7. Record control: the GUI's side of the boundary

`RecordController` is the only thing a page needs to talk to:

| call | what it does |
| --- | --- |
| `start(room_id, folder=None, segment=None, resume=True, wait=False, collect_danmaku=False)` | builds a `RecordingJob`, posts it on the runner, **posts this session's `DanmakuCollectionJob` (if `collect_danmaku`) and `AnalysisQueue` on the same runner**, returns a status snapshot |
| `stop(wait=True)` | `JobHandle.cancel()` on the recorder -- the job's own stop ladder and manifest write do the rest. The queue is **not** cancelled: it drains. The collector is told its recording finished so it can close out its final pass. |
| `status()` | controller state + queue state + danmaku collector state + numbers re-read from `recording.json` and `danmaku.jsonl`, never cached |
| `active_room()` | the room being recorded, or `None` |

* One recording at a time. A second `start()` while one is running is refused with the
  folder of the first in the message; concurrent recording is a different feature with
  different questions (whose folder, whose CPU, whose stop button).
* The controller never builds an argv, holds a `Popen`, or polls a process. Stopping goes
  through cancellation only.
* **`analysis_root` is what turns recording into recording-and-analysis.** Given one (the
  artifacts *base*, i.e. `<project>/data` -- see §6) the controller builds one queue per
  session folder through `_default_queue`, on the runner it was given; without one it records
  only, which is the V0.3 behaviour and is still what a `data`-less caller gets. A queue that
  cannot start is reported as `status().queue_error` and the recording continues -- the media
  is the expensive part, and the segments stay recoverable.
* **`collect_danmaku=True` adds a third job.** The controller starts a `DanmakuCollectionJob`
  for the session folder before posting the queue, so the queue's `gate_for(folder)` sees the
  danmaku directory. A collector that cannot start is reported as `status().danmaku_error`
  and the recording continues -- danmaku is evidence, not media.
* A queue is never handed to a second owner: `_queue_factory` is the injection point tests use,
  and it is called with the session folder the controller just chose. One session, one queue,
  one collector.
* Resolution failures are not swallowed: they arrive as the job's `failed` event, so
  `status().error` carries the resolver's sentence (e.g. `room 90000001 is not
  broadcasting (replay/offline)`) and no half-built session is left on disk. The one queue
  case that must not outlive the session is exactly that: a recorder that never wrote a
  manifest is cancelled (`stopped`) rather than left watching an empty folder.
* A caller-supplied `JobRunner` is used when given one, so the GUI's `JobBridge` can show
  the same event stream in one log panel. The controller **registers itself as a listener
  on whichever runner it gets** (`runner.add_listener(self._publish)`), because a shared
  runner is the only way it learns that its own job ended -- without that it would sit in
  `recording` forever. `JobRunner` therefore supports several listeners; there is still
  exactly one runner per application. That same listener is how the queue learns its
  recording is over (§6), and how the collector learns to close out its final pass.
* `status()` carries what the analysis side is doing as well as what the recorder did:
  `analysis_counts` (per `analysis_status`), `to_analyze`, and `last_index` /
  `last_status` / `last_analysis_status` for the newest row, which is the segment being
  written while a recorder owns it. The queue's own lifecycle is
  `queue_state` / `queue_job_name` / `queue_processed` / `queue_error`, which is why a page
  can show `watching` -> `working` -> `drained` without reading the manifest itself.
  The danmaku collector's lifecycle is `danmaku_state` / `danmaku_records` /
  `danmaku_unmapped` / `danmaku_sliced` / `danmaku_error`. `job_name` lets a page filter
  the event stream to its own recording.
  `status_line()` renders a snapshot for a status bar;
  `RecordStatus.to_dict()` is JSON-ready for a page or a file.

The page that uses this is `app/gui/qt/recording_page.py` -- see [`docs/GUI.md`](GUI.md).

## 8. Segment lengths

`presets.py` is the only module that knows both languages:

| UI value | accepted spellings | seconds to the backend |
| --- | --- | --- |
| 10 minutes | `10`, `"10"`, `"10m"`, `"10 minutes"` | `600.0` |
| 20 minutes (default) | same shapes | `1200.0` |
| 30 minutes | same shapes | `1800.0` |
| Custom | any number in range | `minutes * 60` |

`choices()` returns the three presets plus `custom`. Anything invalid raises `PresetError`
before a recorder exists: non-numeric text, empty, `None`, out of the 1-240 minute range,
NaN/inf, and the bare string `"custom"` (it is a placeholder, not a length). `True` is
rejected explicitly -- `bool` is an `int` subclass, and a checkbox must not become a
one-minute segment. `RecordController` normalizes through this module, so what reaches
`RecordingJob`, the manifest and `-segment_time` is always a float in seconds.

## 9. Retention: a report, not a reaper

`retention.scan(root)` walks every `recording.json` under a tree and answers the questions a
cleanup needs, **deleting nothing** (`RetentionReport.deleted` is a constant `0` and there is
no delete path in this module):

* storage per session and in total, measured from the files that exist now;
* every segment classified safe / not safe, each with a reason sentence;
* the oldest complete segments;
* with `quota_bytes`: the overrun and the oldest candidates that would cover it -- a
  proposal list, ordered, with `render()` spelling out that it is only a proposal.

The safety line is derived from the two manifest statuses, and it is deliberately
conservative: only a `complete` file whose analysis reached a terminal state
(`analyzed`, or `failed` with the reason recorded) is a candidate. Still-recording,
incomplete, vanished (`missing`), `unanalyzed` and `analyzing` rows are all kept -- an
unanalyzed segment may be the only copy of that window. Unreadable manifests are listed
rather than skipped silently. Scope is the recordings tree; `data/processed/` artifacts are
not measured, and the report says so in its own `scope` field.

## 9.1 Danmaku collection: three jobs, one session

**A recording runs a third job alongside the recorder and the analysis queue.** The collector
writes evidence into `<session>/danmaku/session.jsonl`, slices it into per-segment files under
`<data>/processed/<segment key>/danmaku.jsonl` once its grace period has settled, and feeds
those slices to the analysis queue so every segment can be judged on its own content rather
than on an empty prerequisite.

### The source is the room's chat socket

The live source is `app/danmaku/ws.py::BilibiliWsLiveSource` (`name = "bilibili-ws"`), and it is
addressed by **`manifest.room_id`** -- the same number the resolver recorded the stream from. It
replaced a source that polled the archived Danmakus mirror by `manifest.live_id`: that live id
comes from `get_info`'s `up_session`, while the mirror keys its lives by its own uuid, so every
live session asked for a document that does not exist and collected nothing.

What the probes on a live room settled, and what `tests/test_danmaku_ws.py` pins:

* a token is **mandatory** -- a token-less Auth gets the socket closed after zero data frames;
* the Auth packet is the modern flat form (`{"uid":0,"roomid":…,"protover":…,"platform":"web",
  "type":2,"key":…,"buvid":…}`) sent as an uncompressed packet, not `{"cmd":"Join"}`;
* `protover` 2 is zlib-wrapped JSON (3 is protobuf, which this build does not decode);
* an `op=5` body is a **bundle** of further packets, and a JSON body must not be re-split as
  framing -- a silent over-eager split produced "61 frames, 0 danmaku" in an early probe;
* the clock is `info[0][4]` in epoch **milliseconds** (`info[0][5]` is a second-scale number
  that can go negative, and `info[4][0]` is not a clock at all);
* an answer that carries a non-zero `code` on `op=8` is a **refusal** and must reach the
  collector's failure budget, while a socket the server ends is ordinary life and must not.

The token comes from `app/api/danmaku_conn_client.py::ConnInfoClient`: Bilibili's own
`getDanmuInfo` with the cookie the person configured (Settings → 弹幕 Cookie) is asked first, and
the anonymous conn-info worker answers otherwise -- that call returns `-352` without a cookie. The
worker is a third-party service, so it is a switch (`recording.danmaku_worker`, default on)
rather than a certainty. **A cookie is a login credential: it is stored only in the GUI settings
file, is never written into a session artifact, and never reaches a log or an error message**
(`ConnInfo.__repr__` masks it; `official()` quotes only the code it was refused with).

The socket stays open between polls: `fetch_after(cursor)` is a **drain**, not a request, and the
cursor's only job is to keep `seq` numbering consistent with rows a resumed session already
wrote. Silence is silence -- an `ssl.SSLSocket` answers a quiet non-blocking read with
`SSLWantReadError`, which is an `OSError`, and treating it as a failure reconnects every poll and
stores nothing.

### The collector contract

| method | what it does |
| --- | --- |
| `start()` | posts the collection loop on the controller's runner; returns immediately |
| `recording_finished()` | tells the collector no more segments will appear; it runs one final pass then stops |
| `stop()` | cancels the collection loop cooperatively |
| `status()` | returns `{state, records, unmapped, sliced_indices, cursor, error, …}` |

States follow the same vocabulary as the recorder and queue: `idle` → `starting` → `collecting`
(or `degraded`, when the source is refusing but still being asked) → terminal (`finished`,
`unavailable`, `cancelled`, `failed`). A terminal state means the collector will never collect
again for this session -- even if the recording is resumed, a collector that gave up stays
unavailable.

### The evidence gate: work / wait / settled

The collector's `_round()` loop answers three questions each iteration:

0. **is there a run yet?** A schema 1.1 manifest is on disk before its first recorder run is, and
   only the run chain can date a message. Fetching inside that window would store every row with
   `session_time: None` -- and a stored row is never re-mapped, so that whole fetch would stay
   outside every slice. The round waits, and says so (`starting`, "waiting for the recorder's
   first run").
1. **work**: are there new rows at or after the cursor? If yes, append them to
   `danmaku/session.jsonl`. Deduplication is by seq number (`_seen` set), not by cursor
   arithmetic. A row is the M1 record shape plus `session_id`, `session_time`,
   `session_time_base`, `received_at` and `run_id`, which is what lets a slice be handed to the
   frozen analysis stage unmodified.
2. **wait**: which closed segments have all their evidence yet? A segment `[start, end)` is
   **settled** when the wall clock has passed `end + slice_grace` (default 5.0 s). Unsettled
   segments are skipped; the next round tries again.
3. **settled**: write the slice for every settled segment that has not been sliced yet --
   `<data>/processed/<segment key>/danmaku.jsonl`, one row per message inside
   `[start, end)`, and `slices.json` records it as complete (`status: sliced`, `rows`, `key`).

The guard `_has_rows()` prevents empty artifact fabrication: a collector that stored rows but
then became unavailable still owes those segments their slices; a collector that never got one
answer produces no artifacts.

### Terminal states and the final pass

When the recorder ends, the controller calls `recording_finished()`. The collector runs one
final pass over whatever is left:

* If the collector is already terminal (`unavailable`, `failed`), it skips the fetch entirely
  and preserves its state honestly -- a dead endpoint is not resurrected by a successful
  resume fetch.
* If there are no rows at all (`_has_rows()` is false), it writes nothing and stays in its
  current state -- refusing to fabricate evidence from an endpoint that never answered.
* Otherwise it fetches any remaining rows, slices everything that has settled, and transitions
  to `finished`.

### The queue's close-out note

The analysis queue's `_close_out()` writes `NO_EVIDENCE_NOTE` for settled segments that lack
danmaku. V0.5 adds idempotency: `needs_close_out_note(row)` checks whether the note is already
present, so a manifest rewrite loop doesn't keep appending the same sentence. The queue's
`_held()` method computes a `to_note` bucket for these rows, ensuring a single pass writes all
missing notes before the queue drains cleanly.

### Status fields exposed through RecordController

`RecordStatus` carries the collector's state alongside the queue's:

| field | meaning |
| --- | --- |
| `danmaku_state` | collector lifecycle: `idle`, `starting`, `collecting`, `degraded`, `finished`, `unavailable`, `cancelled`, `failed` |
| `danmaku_records` | total rows appended to `danmaku/session.jsonl` across all runs |
| `danmaku_unmapped` | rows whose timestamp could not be mapped to a session run (kept for diagnostics) |
| `danmaku_sliced` | list of segment indices that have been sliced so far |
| `danmaku_error` | the collector's error message, if any |

These fields are populated by `_status_of()` in `control.py`, which reads both `recording.json`
and the collector's folder on every call -- nothing is cached, so the GUI always sees the disk
truth.

### What is NOT claimed

* **No history, and no buffer of what the socket missed.** The chat socket only says what is
  said while it is open, so the collector keeps one connection between rounds and drains it on a
  timer (`DEFAULT_POLL_SECONDS = 10.0`). A message that arrives while the room is being
  reconnected -- or while the session has no run to map onto -- is gone, and is not asked for
  again.
* **No chat beyond the room's own messages.** Only `DANMU_MSG` becomes a row; an entry, a gift
  or an online-count is counted as `skipped_events` and dropped. Speaker names are not kept --
  the actor table is resolved the way M1 resolves it, and the payload a person reads is the text.
* **No keyword triggers, no filtering, no sentiment analysis.** Every message the socket carries
  is stored verbatim; slicing is purely temporal.
* **No LLM enrichment, no deduplication beyond seq numbers.** The collector is a pipe: socket →
  JSONL → slice → queue.
* **One collector per session folder.** Running two collectors on one session is not supported;
  the seq-based dedupe would prevent double-stores, but the cursor state would race.
* **The mirror is not a live source.** `DanmakusApiLiveSource` in `app/danmaku/live.py` still
  answers against the archived endpoint (and is still what M1's fetch stage uses for a finished
  live); it was never able to answer for a live that had not ended, which is why the recording
  path does not use it.

Verified on a real broadcast on 2026-10-05 (room id replaced by this repository's synthetic
stand-in 90000002; 90 s test-mode session through the
production controller): 31 rows collected over 2 segments, 29 mapped onto the session clock
(range 21.7 -- 89.3 s), 2 unmapped because they were said after the recorder's last second, and
both segments sliced (`danmaku.jsonl` of 6.8 KB and 11.0 KB under `processed/<key>/`).

## 9.2 Canonical mapping API (V0.6): danmaku → video position

**V0.6 exposes four functions that answer every downstream question about where a danmaku
message belongs in the recorded media.** All four go through
:class:`~app.recording.session.SessionTimeline`, which is the single source of truth for where
a session's media sits on its own clock. Nothing here invents an offset to broadcast time or
stream uptime: if the timeline says ``None``, the answer is ``None``, and callers must show that
rather than defaulting to zero.

The module is `app/recording/mapping.py`, and it answers these questions:

| function | what it answers |
| --- | --- |
| `danmaku_at_session_time(store, session_time)` | Which danmaku rows exist at a given session second? |
| `session_time_to_segment(timeline, session_time)` | Which segment file holds this session second? |
| `segment_time_to_session(timeline, segment_index, local_seconds)` | What session second does "N seconds into segment M" correspond to? |
| `danmaku_to_video_position(row, timeline)` | Where in the video files does a danmaku message belong? `(segment_index, local_seconds)` |

### Boundary policy: half-open intervals everywhere

A message at the exact second one segment ends and the next begins belongs to the file that
starts there. This is the same half-open rule :meth:`SegmentWindow.contains` uses:
``start <= session_time < end``. Two slices cannot both claim the same danmaku, and neither can
drop it. The inverse mapping :func:`segment_time_to_session` excludes ``local_seconds ==
window.length`` for the same reason: that second is the first of the *next* segment, not this
one.

### Gap handling

When a session is resumed after a gap, messages timestamped during the gap have
``session_time = None`` and are stored with that fact. :func:`danmaku_to_video_position` returns
``None`` for such rows, and callers must display "no segment covers this time" rather than
clamping to the nearest file. :func:`uncovered_gaps(timeline)` lists any gaps between closed
segments, which should normally be empty but appear when the recorder stopped and restarted
without writing a segment boundary.

### Duplicate and out-of-order handling

The mapping layer makes no assumptions about ordering: rows are filtered purely by their
``session_time`` field, so duplicate timestamps return multiple rows, and out-of-order storage
does not affect the result. This is tested explicitly: two messages at the same session time
are both found, and rows stored with higher seq numbers but earlier timestamps still map
correctly.

### Multi-run scenarios

A resumed session has multiple runs in its timeline, each with its own ``session_start``. A
message during the second run maps to segments in that run correctly, and a message during the
gap between runs gets ``None`` from :func:`danmaku_to_video_position`. This is covered by
`test_gap_message_has_no_segment` in the V0.6 suite.

### What is NOT claimed

* **No silent offset to broadcast time.** If the timeline has no evidence for where a session
  sat in the livestream, the offset stays ``None`` and nothing is defaulted.
* **No extrapolation past recorded media.** A session time past the last closed segment returns
  ``None`` from :func:`session_time_to_segment`; the caller shows "not yet recorded" rather
  than clamping.
* **No correction for API clock slop.** The danmaku API timestamps on its own server, which is
  a couple of seconds off the recorder's wall clock. :func:`danmaku_at_session_time` accepts a
  ``tolerance`` parameter to account for this, but the mapping itself is exact: a row's
  ``session_time`` is what was computed when it was stored, and that number is not adjusted at
  query time.

## 9.3 Direct clip export (V0.8): recording → review → export without Premiere Pro

**V0.8 enables the application to complete its workflow WITHOUT Premiere Pro.** Human-selected
review decisions become the authoritative source for clip extraction, clips are exported via
FFmpeg using canonical session time mapping, and SRT subtitles are generated from existing ASR
evidence where available. Nothing is fabricated: missing media is reported, unavailable ASR
produces no subtitles, and gaps between segments are rejected rather than guessed.

### Core principles

1. **Human review decisions are authoritative.** Only items with status `selected` or `maybe`
   are exported. The effective interval (human-adjusted if present, otherwise machine candidate)
   determines what gets cut.

2. **One logical clip = one output file**, even when spanning multiple physical segments. A
   reviewed clip from session 1170–1320s produces ONE `clip_001.mp4`, even though it may span
   two or more segment files. FFmpeg's concat demuxer handles multi-segment composition.

3. **Canonical session time mapping.** Clip start/end times are in session seconds. The
   exporter maps these through the session timeline to find which segment files and local
   in/out points to use. Gaps between recording runs cause the range to split; each continuous
   portion becomes one source entry in the final concatenated output.

4. **SRT subtitles from ASR evidence only.** Subtitles are generated from the pipeline's
   `transcripts.jsonl` file. Timestamps are converted from session time to clip-relative time
   by subtracting the clip's start second. This works correctly for multi-segment clips: all
   cues within `[start_sec, end_sec)` become `[0, duration)` in the final clip. Clips without
   ASR evidence get no subtitle file (not an empty one).

5. **Non-blocking export via JobRunner.** Export runs as an `ExportJob` on the shared
   `JobRunner`, so it is non-blocking, cancellable between clips, and reports progress through
   the same event vocabulary the rest of the application uses.

### What is exported

| component | source | notes |
| --- | --- | --- |
| Video clip | Selected/maybe review items | Effective interval mapped through session timeline |
| Multi-segment clips | Concatenated via FFmpeg | One output file per logical clip |
| SRT subtitles | `processed/<live_id>/transcripts.jsonl` | Clip-relative timestamps, only for clips with ASR |
| Burned-in subtitles | Not yet implemented | Planned for future milestone |

### Gap handling

A clip whose session range falls entirely in a gap (between recording runs) produces no
export. A clip that spans a gap splits into two portions: the part before the gap and the
part after. The final output concatenates these portions, effectively skipping the gap. This
is deterministic and explicit: no content is invented for the missing time.

### Missing media

If a segment file referenced by a clip is missing, that portion is excluded from the export
but other portions remain. If all segments are missing, no clip is produced. The job reports
the error but continues with remaining clips rather than aborting the entire batch.

### Implementation modules

* `app/export/clipper.py` — Core export logic: `ClipSpec`, `build_clip_specs()`,
  `export_clip()`, `generate_srt()`
* `app/export/job.py` — `ExportJob` running on `JobRunner`
* `app/gui/qt/pages.py` — Export page enhanced with V0.8 controls (output directory, subtitle
  mode, export button, progress display)

### Verification

* `tests/test_export_clipper.py` — 37 deterministic tests covering:
  - Single-segment clip export
  - Two-segment and three-segment clip export
  - Clip at exact segment boundary
  - Gap rejection and gap-spanning clips
  - Missing/incomplete segment files
  - Invalid ranges (negative duration, zero duration)
  - Before/after media bounds
  - Partially overlapping ranges
  - SRT generation with ASR evidence
  - Multi-segment SRT with clip-relative timestamps
  - Missing ASR evidence (no subtitle file created)
  - Output naming conventions
  - Subtitle mode storage
  - Export status initialization

All 37 tests pass.

## 9.4 Premiere Pro interchange export (V0.9): dual-format approach for maximum compatibility

**V0.9 adds optional Premiere Pro export via two interchange formats:** OpenTimelineIO (OTIO) JSON
for modern workflows and Final Cut Pro XML (FCPXML) for reliable import. This dual-format approach
ensures users can take their reviewed clips into a professional NLE for further editing while
keeping the direct MP4/SRT export path fully independent and functional.

### Format comparison

After evaluating multiple interchange formats, V0.9 implements **both OTIO and FCPXML**:

| Format | Text-Based | Premiere Import | Supports Markers | Multi-Track | Programmatic Creation | Stability |
|--------|-----------|----------------|------------------|-------------|----------------------|-----------|
| **OTIO (JSON)** | ✅ Yes | ⚠️ Beta (2024+) | ✅ Yes | ✅ Yes | ✅ Easy (JSON) | Beta |
| **FCPXML (XML)** | ✅ Yes (XML) | ✅ Stable (years) | ✅ Yes | ✅ Yes | ✅ Easy (XML) | Stable |
| AAF | ❌ Binary | ✅ Yes | ✅ Yes | ✅ Yes | ❌ Complex libs needed | Stable |
| .prproj | ❌ Binary | N/A (native) | ✅ Yes | ✅ Yes | ❌ Not possible | N/A |
| EDL | ✅ Yes (text) | ✅ Yes | ❌ No | ❌ Single track | ✅ Easy | Stable |

**Why both?** While OTIO is the future-proof industry standard, Premiere Pro's OTIO support was
still in beta as of May 2026 ([source](https://larryjordan.com/articles/opentimelineio-now-supported-on-final-cut-premiere-and-resolve/)).
FCPXML has been a stable Premiere import format for many years and provides a reliable fallback.
Users can choose which format works best for their Premiere version and workflow.

### Core principles

1. **One logical clip = one timeline item**, even when spanning multiple recording segments.
   A reviewed clip from session 1170–1320s becomes ONE timeline item in the exported sequence,
   with metadata indicating its multi-segment sources.

2. **Canonical session time mapping preserved.** Clip start/end times are in session seconds,
   mapped through the existing `SessionTimeline` to find segment files and local in/out points.
   The same mapping logic used by V0.8 MP4 export ensures consistency.

3. **Source media paths use Windows-style absolute paths.** Both OTIO's `ExternalReference.target_url`
   and FCPXML's `asset src` fields store full paths to segment files, which Premiere resolves on import.

4. **Markers indicate clip status and notes.** Each clip gets inline markers showing its review
   status (GREEN for selected, YELLOW for maybe) and any human notes.

5. **Deterministic generation without Premiere.** Both exporters generate valid interchange files
   purely from the review package and manifest. No Premiere installation or automation is required.

### What is exported

| component | source | notes |
| --- | --- | --- |
| Timeline | Selected/maybe review items | One sequence named "blive-clip-export" |
| Video track | Clips with correct source ranges | Chronological order by priority |
| Multi-segment clips | Compound clips with metadata | Single timeline item, sources listed in metadata |
| Markers | Review status and notes | GREEN/YELLOW color coding, note text in metadata |
| Marker track | Separate track for navigation | Point markers at clip starts |

### Gap handling

A clip whose session range falls entirely in a gap produces no timeline item. The exporter
logs a warning and continues with remaining clips rather than aborting the entire export.

### Missing media

If a segment file referenced by a clip is missing, that clip is excluded from the timeline but
other clips remain. The exporter logs a warning for each skipped clip.

### Implementation modules

* `app/export/premiere.py` — Core OTIO generation: `generate_otio()`, helper functions for
  building timeline structure, clips, and markers
* `app/export/premiere_job.py` — `PremiereExportJob` running on `JobRunner`
* `app/export/__init__.py` — Updated to export new symbols

### Verification

* `tests/test_export_premiere.py` — 18 deterministic tests covering:
  - Single-segment clip export
  - Two-segment and three-segment clip export
  - Clip at exact segment boundary
  - Multiple clips in chronological order by priority
  - Source in/out points correctness
  - Status markers (GREEN/YELLOW)
  - Notes in markers
  - Gap rejection (no timeline item produced)
  - Missing segment files (skipped with warning)
  - Invalid ranges (negative duration excluded)
  - No selected items error handling
  - Deterministic repeated export
  - Output naming conventions
  - Export status initialization

All 18 tests pass. Full regression suite as measured when this section was written:
**789 passed, 4 skipped**. The current whole-suite figure is the one printed in
`README.md` under Testing.

### Real Premiere validation

Real Premiere Pro 2026 import validation is pending. The generated OTIO files follow the
official OTIO schema specification and should import correctly into Premiere Pro 2025/2026,
but this has not been verified against an actual Premiere installation. The deterministic
tests validate the JSON structure, schema compliance, and semantic correctness of the
generated files.

To perform real validation:
1. Generate an OTIO file using the export job
2. Launch Premiere Pro 2026
3. Import the `.otio` file
4. Verify: project opens without errors, source media is recognized, sequence exists with
   correct clip positions/durations, markers appear with correct colors and text

## 9.5 Importing an external replay (`app/recording/import_session.py`)

A recording and a replay answer the same two questions: which media, and which wall-clock
second that media began. The recorder answers them itself; an import is handed both by a
person, and everything else it writes is the shape a recording would have written.

**The two facts it asks for.** The archive's `live_id` (the key the danmakus store files a
broadcast under -- not the room number, see §9.1's note on `liveId` semantics), and the
real-world time of the replay's first frame. The time is typed: `2026-10-05 20:00:00`
(local), an ISO stamp with an offset, a `Z` stamp or a bare epoch value all parse. A naive
stamp is read as the wall clock in front of the person, never silently shifted.

**What it writes.** A normal session folder: `recording.json` with one `complete` row per
chosen file, `session_start`/`session_end` stacked from **ffprobe answers**, `status:
stopped`, one run that opens at the typed second and closes at `typed + measured total`, and
`source_label: "imported replay"`. Then `danmaku/session.jsonl` from the archive walk, and
`processed/<key>/danmaku.jsonl` per segment through the same
`write_session_slice()` the live collector uses. The media itself is referenced by absolute
path: nothing is downloaded, copied, re-encoded or re-split.

**What it refuses.** A file nobody can measure stops the import before the timeline exists --
an assumed split would place a three-hour file at twenty minutes and mis-map every message in
it, so the folder is left `failed` and says which file. A folder that already holds a
`recording.json` is never overwritten. A message sent outside the replay's own window is
stored with `session_time: null` rather than clamped to its edges, and the run ends where the
media does, so chat after the replay simply has nowhere to land.

**What it does not invent.** `offset_to_stream_seconds` stays `None` and
`alignment_status` is `estimated`: a human read a clock and ffprobe measured the media, which
buys an estimate and nothing better (`OFFSET_POLICY`, §9.1). Frame OCR of an on-screen
broadcast clock would be the other input a person could ask for, and it is **not** built:
this application ships no OCR dependency, so the card says the time is typed by hand.

**Speakers stay out.** An archive page indexes nicknames and uids through its per-page actor
table. Every imported row passes through `without_identity()` before it is stored, exactly as
the live path does since 2026-10-06, so an imported folder carries no nickname, no `actorId`
and no `uploadAccountId`.

**The hand-off is the same.** `ReplayImporter` owns two jobs on the shared runner -- the walk,
then `analysis_queue_for(folder)` with `expect_recording=False` and the folder's own evidence
gate -- and the queue drains the folder like any stopped session. When it ends, the state is
`ready` and the Recording page emits the same `sessionReady` a recording does, so the session
table is built by the automatic hand-off rather than a special case. A walk that ends early
(cancelled, or an archive that refused) still writes a terminal collector state, because a
folder that cannot be re-imported must not sit in `waiting` forever.

**Verification status.** Covered offline by `tests/test_replay_import.py` (the archive client
and the duration probe are both injected, so no test opens a socket or launches FFmpeg) and by
the import card's tests in `tests/test_gui_recording.py`. **No import has been run against a
real archive with a real replay file yet**, so the archive API's paging behaviour on a live
`live_id` and the resulting analysis quality are unverified -- the same distinction §9.1 draws
between deterministic tests and a real run.


## 10. What is NOT built, stated plainly

* **No realtime buffer, no keyword triggers, no scheduler, no auto-restart, no HLS fallback
  flags, no deletion.**
* **The live danmaku source has no promise behind it.** With no cookie configured the token comes
  from a third party's undocumented worker, which can start refusing on any day; with a cookie it
  comes from B站 itself, and *that* route has never been exercised here because no cookie exists on
  this machine. Neither has hour-long stability evidence, and neither has evidence at a busy
  room's volume -- the two real runs were 90 seconds each (§9.1). What is built is the honest
  failure shape: a refused token becomes `degraded`, then `unavailable`, and the recording keeps
  going. The collector also does not backfill: it stores what the socket delivered while the
  session ran, and nothing from before it started or after it stopped.
* **The Recording page starts no second queue and no second recorder.** It asks one
  `RecordController` to start, stop and report; the queue is the controller's (§7). What it
  still does not do is offer a queue-only verb: there is no "analyze this old folder" button,
  and the frozen M1-M6 CLI has no recording command either. The replay import (§9.5) posts a
  queue as well, but only for the folder that same import has just written -- an existing
  session is never picked up from the screen.
* **A job killed by the OS (not by `cancel()`) cannot run its cleanup**: the FFmpeg child
  keeps writing until the stream ends, and the manifest keeps `recording` rows until the
  next resume demotes them. Documented rather than papered over.
* **Both `recorder.log` and `recording.json` are redacted at rest.** The manifest's `source_url`
  is written as `source.redacted_url` (`app/recording/job.py`) and `to_dict()` runs
  `redact_signed_url` over it again on every save (`app/recording/manifest.py`), so a saved
  session reads `https://.../live_xxx_2500.flv?REDACTED`: which CDN path and which quality were
  recorded stay readable, the expiring authorization does not. Nothing needs the query back --
  every run, resume included, asks the resolver for a fresh URL, and `source_label` /
  `source_resolver` are the fields that say where a source came from. **Folders written before
  this rule** (the 2026-10-04 verification recordings, and anything captured while the manifest
  stored the resolver's answer verbatim) do still carry signed queries; those links expire on
  their own, so the check before sharing a session folder is that folder's own `recording.json`,
  not the current code.
* **One recording at a time, one analysis queue per session folder.** No multi-room grid.
* **`AnalysisQueue` recovery is state-based, not process-based**: a row another live process
  is currently holding as `analyzing` will be re-queued if a second queue starts against
  the same folder. Running two queues on one session is not a supported configuration.
* **The lock is per document, not per row.** `advisory_lock` serializes whole saves, which is
  what the merge needs; it does not make two jobs co-own fields, and field ownership (§3) is
  still what decides *what* each side is allowed to write.

### Verified against a real live stream (2026-10-04)

Room `90000002` went naturally offline during the run: the resolver reported
`live_status=0`, one real segment was written, and the queue drained it (1 pass, 1
processed). The substitute room `90000003` produced **3 real segments**, and it was this
run that surfaced the concurrency bug §3 now prevents -- 3 segments generated 6 analysis
runs because recorder polls rewrote analysis verdicts from a stale copy. Both directions of
the merge are regression-tested; the recording itself is not repeated in the automated
suite (`tests/test_live_recording.py` is opt-in).

Note on test segments: the short real recordings used 2-minute segments so a session would
rotate inside the verification window. That is a test choice, not the default -- the
default stays 20 minutes.

**V0.3 end-to-end, driven by the GUI page (2026-10-04, room `90000002` stand-in).** The real
`MainWindow` was built offscreen, the Recording page started the recording (real
`RecordController` -> real FFmpeg), and a real `AnalysisQueue` watched the same folder on
the **same** `JobRunner` -- two jobs, two threads. 185.9 s of media in **4** real segments
(1-minute rotation, same test choice as above).

| observation | what it proves |
| --- | --- |
| queue counters: 39 passes, **4 processed** for 4 segments | the overwrite bug does not recur live (the old run made 6 runs from 3 segments) |
| rows read back with recorder fields **and** verdicts (`complete` + 62.5 s + "closed by the segment muxer" *and* `failed` + reason) | both writers' fields survive in one document |
| segments 1 and 2 rotated at ~66 s and ~126 s while earlier rows were being analyzed | the recorder never waits for analysis |
| stop at 185.1 s, then the queue analyzed rows 2 and 3 and reached `drained` | stopping the recorder does not cancel valid analysis work |
| final manifest: `stopped`, 4 complete, 0 pending, 4 failed with reasons, 0 requeued | graceful shutdown is internally consistent; failures stay failures |

The verdicts are `failed`, and that is the honest answer, not a concurrency bug:
`analyze-danmaku blocked: no danmaku data for live <key> and stage 'fetch' is not selected`
-- no danmaku is collected during recording, exactly as §6 states.

This run also found a real display defect: the page stopped polling as soon as the recording
ended, so verdicts that landed afterwards never reached the queue summary (screen said
"2 pending", disk said 0). The poll now also runs while any row is `unanalyzed` or
`analyzing`, and `test_the_page_keeps_reading_the_disk_while_a_queue_is_still_working`
holds it.

**V0.4 was not verified by a new live recording, and does not claim one.** The brief for this
version forbids repeating a real recording unless a regression needs diagnosing, so the three
V0.4 changes are proven the way everything else here is: deterministically. The automatic
queue lifecycle is the controller suite (`test_starting_a_recording_also_starts_one_analysis_queue_for_that_session`,
`test_stopping_the_recording_leaves_the_queue_to_drain_the_closed_segments`,
`test_the_controller_tells_its_queue_when_its_recording_is_over`) plus the page suite; the log
redaction is the six `test_redaction_*` cases and the two pump cases in
`tests/test_recording.py`, one of which drains a real OS pipe and asserts only redacted bytes
reach the file; the manifest lock is
`test_a_verdict_that_lands_while_a_save_is_waiting_does_not_reopen_its_segment` and the three
lock cases in `tests/test_storage_fsutil.py`, one of which kills the holding process to show
the OS releases it.

One of those tests earned its place the hard way. Duplicate analysis came back as a *flaky*
failure while the lifecycle was being wired (a segment judged twice, roughly one run in five),
and the cause was the recorder's own retry: a replace that waits out a reader finishes later,
so its merge is older by the time it lands and it rewrites a verdict that arrived in the
meantime. Retrying cannot fix that, which is why the save is locked instead. After the fix the
affected suites were run twenty times in a row with no failure; the live evidence above
predates the lock and stands as the only real-stream record in this document.

## 11. How it is verified

Deterministic suites -- no network, and no FFmpeg except where said:

* `tests/test_recording.py` (46) -- manifest semantics, argv as data, the stop escalation
  ladder, every job ending, resume/no-requeue, `JobRunner` integration, the field-owning
  adoption in both directions, the log redaction (six `test_redaction_*` rules, plus
  `test_start_pipes_the_recorder_output_instead_of_logging_it_raw` and
  `test_the_log_pump_drains_a_real_pipe_and_writes_only_redacted_bytes` -- the latter drives a
  real OS pipe and asserts the file holds no credential), and the save race a retried replace
  creates. Plus one real FFmpeg test (skipped without `ffmpeg`): a generated 6 s file with
  `-g 10` recorded through `RecordingJob` at `-segment_time 2` yields
  `segment_000000..000002.mkv`, all rows `complete`, all offered for analysis.
* `tests/test_bilibili_resolver.py` (25) -- the client's exact request params, response
  parsing and refusal paths against fixture bodies built from the verified shape; the
  live-status gate, signed-expiry and DNS-reachability candidate rules, error wrapping, and
  its wiring into `RecordingJob` (the URL the resolver returns is the element after `-i`).
* `tests/test_analysis_job.py` (27) -- queue selection, deduplication across runs, per-row
  state transitions on disk, failure/interruption/requeue behaviour, cancellation, progress,
  `JobRunner` integration, the analyzer's exact `run_pipeline` kwargs, the real-pipeline
  "fails honestly, no danmaku collected" case, and the shared-file tests: a pass must not
  publish the recorder state it read at startup, an analysis save and a recorder save both
  survive, a restart keeps `analyzed`, retries only the interrupted row and leaves an
  `incomplete` row alone, `failed` retries only when reopened on purpose, and the drain
  order is by index whatever order the rows were written in.
* `tests/test_analysis_queue.py` (21) -- the watching loop: states, `pass_once`, stale
  `analyzing` recovery, drain-on-finished-session, limits, stop, counters, the nested
  analysis reporting as its own job, and draining everything a finished real-shaped session
  left behind. Two of these are the V0.4 endings: a recording that starts and finishes
  between two passes still ends its queue (`recording_finished`), and a finished recording
  lets a queue that never found a manifest stop instead of watching an empty folder.
* `tests/test_recording_control.py` (43) -- idle snapshot, refused double start, refused
  stop-when-idle, deterministic folder naming, invalid segment rejected before a recorder is
  built, seconds reaching `-segment_time` and the manifest, status read from the manifest,
  resolve failure surfaced, stop leaves a readable manifest, event forwarding, resume
  through the controller, and a caller-supplied runner. The V0.4 lifecycle lives here: one
  queue per session folder on the controller's runner, a segment analyzed while the recorder
  keeps writing, Stop draining rather than cancelling, `analyzed` never reprocessed, `failed`
  not retried by the next queue, a controller with no `analysis_root` recording only, a queue
  that cannot start not losing the recording, a recorder that wrote no manifest leaving no
  queue behind, and the controller telling its queue that the recording is over. **V0.5 adds 6
  collector tests**: collector starts with recording, collector started before queue, failed
  collector doesn't lose recording, default collector builds correctly, stopping tells
  collector it's over, resolver failure leaves no collector.
* `tests/test_danmaku_collection.py` (39) -- the danmaku collection loop: live-source
  integration through the `fetch_after` seam (the tests script a fake source, so none of them
  touches a socket),
  deduplication by seq number, resume cursor persistence, settled-segment
  slicing, evidence gate vocabulary (`work`/`wait`/`settled`), `_has_rows()` guard against
  empty fabrication, terminal state handling (unavailable stays unavailable, finished writes
  final slices), JSONL append-only persistence, slice idempotency, and the collector's own
  job lifecycle on the shared runner. Plus two runner tests using `job.start()` +
  `job._handle` with `sleeper=time.sleep`, and the queue close-out note idempotency test.
  V1.0 added `test_a_fetch_that_beats_the_recorder_s_first_run_waits_rather_than_storing_unmapped`:
  with a manifest and no run the round must not ask the source at all (`source.calls == []`), and
  the same message maps to `10.0` once the recorder registers its run -- the deterministic form of
  the race §9.1 describes.
* `tests/test_danmaku_ws.py` (37) -- the live source and its token, with no socket and no network:
  the 16-byte framing (a bundle splits back into events, a JSON body is not re-split, a partial
  packet is handed back), the zlib failure becoming bytes rather than vanishing, the
  `info[0][4]` millisecond clock (and the plausible-looking field that is not one), only
  `DANMU_MSG` becoming a record, rows in M1's own shape, the flat Auth packet carrying the token,
  a refused token costing a counted failure while a server close is only a reconnect, the stale
  connection rotating before the server ends it, the heartbeat going out on its own interval,
  `close()` releasing the socket, and **silence on a TLS socket being a quiet room, not a dead
  connection** (`SSLWantReadError`). The rest is the conn-info client: cookie preferred with the
  worker as fallback, the official answer winning when it works, the worker switchable off with
  both refusals said, hosts falling back to the verified list, `buvid3` read out of the cookie or
  minted (a failed mint not ending collection), a non-numeric room refused before the network, and
  **the cookie appearing in neither an error message nor a repr**.
* `tests/test_recording_presets.py` (28) -- the spellings above, the inclusive range bounds,
  and each invalid input including `True`.
* `tests/test_retention.py` (14) -- the safe/unsafe line for every status pair, vanished
  files, crash leftovers, oldest-first ordering, quota proposals, unreadable manifests,
  JSON-serializability, and an explicit "scanning changed no file, size or mtime" test.
* `tests/test_storage_fsutil.py` (10) -- the atomic-write seam: a write waits out a reader
  that is about to let go, a lock that never clears is reported rather than swallowed, a
  refused write leaves no temp file, a reader releases the file before parsing, a read waits
  out a replace that is still landing, the retry budget is bounded, and a missing file is not
  retried. The last three are the advisory lock itself: a second writer is turned away until
  the first leaves, a holder that raises still gives the lock up, and a process that dies
  leaves it free (checked with a child process that is killed).
* `tests/test_gui_recording.py` (38) -- the Recording page offscreen: it is in the
  navigation, it calls the existing `RecordController` on the bridge's own runner, room id
  and preset handling, start/stop, every status label including the queue summary and the
  latest segment, refused inputs, surfaced errors, reload showing only what is on disk, the UI
  staying responsive while a real job records on the shared runner, no second recording from a
  second click, the poll staying alive while a row on disk can still change, the page wiring
  the artifacts root into the controller while knowing nothing about queues or pipelines, a
  second start producing no second queue, and one Start running one recording plus one queue
  that drains after it. The live run found the page freezing its queue summary once the
  recorder ended, which is what the polling test holds.
* `tests/test_recording_mapping.py` (29) -- V0.6 canonical mapping API: exact danmaku time
  queries, tolerance-based matching, unmapped row exclusion, segment boundary half-open
  intervals, local-to-session conversion with boundary exclusion, danmaku→video position
  mapping, inverse video→danmaku mapping, gap detection between segments, multi-run resume
  scenarios, gap-message exclusion, duplicate timestamp handling, and out-of-order row
  correctness.

`python -m compileall -q app tests` is clean (exit 0, re-checked 2026-10-09).
Whole suite on this machine, re-measured 2026-10-09 for the 1.0.0 source release:
**1063 passed, 5 skipped in about 403 s** with
`.venv-gui/Scripts/python.exe -m pytest -q -rs`. Four skips are opt-in environment gates, printed
by name rather than assumed: the gated playback test in
`tests/test_gui_smoke.py` wants `BLIVE_GUI_TEST_VIDEO=/path/to.mp4`,
`tests/test_live_recording.py` wants `BLIVE_RECORD_ROOM=<living room id>` (the real stream
path), and the two cases in `tests/test_premiere_real_validation.py` want
`BLIVE_VALIDATE_PREMIERE` because they launch Adobe Premiere Pro. The fifth skip is
`test_the_player_follows_the_system_default_output_device`, which holds until the machine exposes a
second audio output device. None is a silent failure. The two Settings-page tests that
hold the cookie (`tests/test_gui_smoke.py`: the field round-trips into
`Settings.api_settings()`, and the pasted value is found in the GUI preference file and in no
other file in the project) are counted in that total, not in the recording area's.

`tests/test_live_recording.py` (1, **opt-in and skipped by default**) is the real path: set
`BLIVE_RECORD_ROOM=<a living room id>` to run resolve -> FFmpeg -> segment -> stop -> verify
`recording.json` -> ffprobe-probe the media, recording into a temp directory that is removed
afterwards unless `BLIVE_RECORD_KEEP=1`. A skipped test is honest; a faked pass would not be.
