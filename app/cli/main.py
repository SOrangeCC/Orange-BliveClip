"""Command-line interface for the highlight pipeline (M1 collection .. M6 orchestration).

Examples
--------
Fetch a whole live (fresh):
    python main.py fetch --live-id abcdef12-... --out-dir data --page-size 2000

Continue an interrupted run:
    python main.py fetch --live-id abcdef12-... --out-dir data --resume

Start from a specific offset (e.g. after a partial run) and compute
relative times from a known live start:
    python main.py fetch --live-id abcdef12-... --out-dir data \\
        --start-offset 4000 --live-start 1786273700

Run every milestone in order, resuming from the artifacts already on disk (M6):
    python main.py run-pipeline --live-id abcdef12-... --video source-recording.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ..api.danmaku_client import DanmakuClient
from ..analysis import (
    ALL_RECORDS,
    TEXT_DANMAKU,
    CandidateParams,
    run_analysis,
)
from ..config.settings import Settings
from ..danmaku.collector import Collector

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blive-clip",
        description="Orange BliveClip command line: collect a Bilibili live's danmaku, analyse it into highlight candidates and export clips (stages M1-M6).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="collect danmaku for one live")
    fetch.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    fetch.add_argument(
        "--room-id", default=None,
        help="optional channel room id (roomId); logged for context only",
    )
    fetch.add_argument(
        "--out-dir", default="data",
        help="output root; raw/ and processed/ are created under it (default: data)",
    )
    fetch.add_argument(
        "--page-size", type=int, default=2000,
        help="records per page (default: 2000)",
    )
    fetch.add_argument(
        "--live-start", default=None,
        help="live start time (epoch seconds or ISO); enables relative_time",
    )
    fetch.add_argument(
        "--resume", action="store_true",
        help="continue from the last saved progress (no re-download)",
    )
    fetch.add_argument(
        "--start-offset", type=int, default=None,
        help="explicit offset to start from (overrides --resume math)",
    )
    fetch.add_argument(
        "--base-url", default=None,
        help="override the danmakus API base URL",
    )
    fetch.add_argument(
        "--timeout", type=float, default=30.0, help="per-request timeout seconds"
    )
    fetch.add_argument("--max-retries", type=int, default=3, help="retries per request")
    fetch.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    ana = sub.add_parser("analyze-danmaku", help="analyze danmaku for highlight candidates (M2)")
    ana.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    ana.add_argument(
        "--out-dir", default="data",
        help="output root that contains processed/ (default: data)",
    )
    ana.add_argument(
        "--window-size", type=float, default=5.0,
        help="window size (seconds) used for burst/candidate detection (default: 5)",
    )
    ana.add_argument(
        "--min-burst-score", type=float, default=0.5,
        help="normalized burst-score threshold for a window to count as a burst (default: 0.5 ~= 3x baseline)",
    )
    ana.add_argument("--merge-gap", type=float, default=5.0,
                     help="max gap (s) between bursts to still merge into one candidate")
    ana.add_argument("--min-duration", type=float, default=10.0,
                     help="drop candidates shorter than this (s)")
    ana.add_argument("--max-duration", type=float, default=300.0,
                     help="cap candidate length (s), centered on the peak")
    ana.add_argument("--padding-before", type=float, default=10.0,
                     help="extend candidate backwards (s)")
    ana.add_argument("--padding-after", type=float, default=10.0,
                     help="extend candidate forwards (s)")
    ana.add_argument(
        "--timelines", type=str, default="1,5,10",
        help="comma-separated timeline window sizes to emit (default: 1,5,10)",
    )
    ana.add_argument(
        "--no-timelines", action="store_true",
        help="skip writing the timeline_*.jsonl files (only candidates.json)",
    )
    ana.add_argument(
        "--policy", choices=["text", "all"], default="text",
        help="counting policy: 'text' (real user text danmaku, default) or 'all' (every record)",
    )
    ana.add_argument("--top", type=int, default=10,
                     help="how many top candidates to print in the summary (default: 10)")
    ana.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    # --- M3A: candidate-driven ASR infrastructure (no real model in M3A) ---
    rng = sub.add_parser(
        "build-asr-ranges",
        help="turn M2 candidates into persisted ASR ranges (no model needed)",
    )
    rng.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    rng.add_argument("--out-dir", default="data",
                     help="output root that contains processed/ (default: data)")
    rng.add_argument("--context-before", type=float, default=60.0,
                     help="seconds of audio added before each candidate (default: 60)")
    rng.add_argument("--context-after", type=float, default=60.0,
                     help="seconds of audio added after each candidate (default: 60)")
    rng.add_argument("--merge-gap", type=float, default=0.0,
                     help="max gap (s) between ranges to still merge (default: 0)")

    tr = sub.add_parser(
        "transcribe",
        help="run candidate ranges through an ASR backend (M3A: fake backend only)",
    )
    tr.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    tr.add_argument("--out-dir", default="data",
                    help="output root that contains processed/ (default: data)")
    tr.add_argument("--backend", choices=["fake"], default="fake",
                    help="ASR backend to use (M3A ships only the dependency-free 'fake'; "
                         "real backends such as 'qwen3-asr' arrive in M3B)")
    tr.add_argument("--audio-source", default=None,
                    help="opaque id/path the backend uses to locate audio (optional in M3A)")
    tr.add_argument("--context-before", type=float, default=60.0,
                    help="seconds of audio added before each candidate (default: 60)")
    tr.add_argument("--context-after", type=float, default=60.0,
                    help="seconds of audio added after each candidate (default: 60)")
    tr.add_argument("--merge-gap", type=float, default=0.0,
                    help="max gap (s) between ranges to still merge (default: 0)")
    tr.add_argument("--force", action="store_true",
                    help="reprocess every range from scratch (ignore saved state)")

    # --- M3B: candidate-range audio extraction (feeds a real ASR backend) ---
    exa = sub.add_parser(
        "extract-asr-audio",
        help="cut per-range ASR audio (WAV) from the source recording via ffmpeg",
    )
    exa.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    exa.add_argument("--out-dir", default="data",
                     help="output root that contains processed/ (default: data)")
    exa.add_argument("--video", required=True,
                     help="path to the source livestream recording (video/audio file)")
    exa.add_argument("--format", choices=["wav"], default="wav",
                     help="output audio format (M3B ships only 'wav'; PCM s16le)")
    exa.add_argument("--sample-rate", type=int, default=16000,
                     help="output sample rate Hz (default: 16000)")
    exa.add_argument("--channels", type=int, default=1,
                     help="output channel count (default: 1 = mono)")
    exa.add_argument("--force", action="store_true",
                     help="reprocess every range from scratch (ignore saved state)")
    exa.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    # --- M4: highlight scoring and ranking ---
    hl = sub.add_parser(
        "analyze-highlights",
        help="score + rank M2 candidates against ASR transcripts into highlights (M4)",
    )
    hl.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    hl.add_argument("--out-dir", default="data",
                    help="output root that contains processed/ (default: data)")
    hl.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    # --- M4: manual review of the machine-ranked candidates ---
    pr = sub.add_parser(
        "prepare-review",
        help="build the human review package (review.json + review.md) from M2/M3B/M4 artifacts (M4)",
    )
    pr.add_argument("--candidates", required=True,
                    help="path to M2 candidates.json")
    pr.add_argument("--transcripts", default=None,
                    help="path to M3B transcripts.jsonl (omit for a transcript-less package)")
    pr.add_argument("--highlights", default=None,
                    help="path to M4 highlights.json; supplies machine rank/score")
    pr.add_argument("--out-dir", required=True,
                    help="directory the review package is written to")
    pr.add_argument("--live-id", default=None,
                    help="override the live id recorded in the package")
    pr.add_argument("--provenance", default=None,
                    help="transcript provenance to record (e.g. model, placeholder)")
    pr.add_argument("--video", default=None,
                    help="source video; probed for its duration to exclude past-end-of-file candidates")
    pr.add_argument("--duration", type=float, default=None,
                    help="override source duration in seconds (skips ffprobe)")
    pr.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    ap = sub.add_parser(
        "apply-review",
        help="validate a completed review.json and write reviewed_highlights.json for M5 (M4)",
    )
    ap.add_argument("--review-file", required=True,
                    help="path to the edited review.json")
    ap.add_argument("--candidates", default=None,
                    help="candidates.json to verify the review against (detects a stale review)")
    ap.add_argument("--out", default=None,
                    help="where to write reviewed_highlights.json (default: next to review.json)")
    ap.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    # --- M5: highlight clip generation ---
    cc = sub.add_parser(
        "cut-clips",
        help="generate highlight clips from M4 candidates via ffmpeg (M5)",
    )
    cc.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    cc.add_argument("--video", required=True,
                    help="path to the source livestream recording (video/audio file)")
    cc.add_argument("--out-dir", default="data",
                    help="output root that contains processed/ (default: data)")
    cc.add_argument("--pre-roll", type=float, default=2.0,
                    help="seconds to pad before each candidate start (default: 2.0)")
    cc.add_argument("--post-roll", type=float, default=2.0,
                    help="seconds to pad after each candidate end (default: 2.0)")
    cc.add_argument("--max-clips", type=int, default=10,
                    help="maximum number of clips to extract (default: 10)")
    cc.add_argument("--min-duration", type=float, default=1.0,
                    help="minimum clip duration in seconds (default: 1.0)")
    cc.add_argument("--duration", type=float, default=None,
                    help="override source video duration (seconds)")
    cc.add_argument("--accurate", action="store_true",
                    help="re-encode for frame-accurate boundaries (slower, default is stream-copy)")
    cc.add_argument("--force", action="store_true",
                    help="re-extract clips that already exist")
    cc.add_argument("--verbose", "-v", action="store_true", help="debug logging")

    # --- M6: end-to-end orchestration ---
    from ..pipeline.runner import ASR_DEVICES
    from ..pipeline.stages import ASR_BACKENDS, STAGE_NAMES

    rp = sub.add_parser(
        "run-pipeline",
        help="orchestrate fetch -> analyze -> asr -> highlights -> cut-clips, "
             "resuming from the artifacts already on disk (M6)",
    )
    rp.add_argument("--live-id", required=True, help="the live's uuid (liveId)")
    rp.add_argument("--video", default=None,
                    help="source livestream recording; required only when the "
                         "asr-audio or cut-clips stage will run")
    rp.add_argument(
        "--out-dir", default="data",
        help="output root that contains processed/ (default: data)",
    )
    rp.add_argument("--from-stage", choices=STAGE_NAMES, default=None,
                    help="first stage to run (default: the first in the pipeline)")
    rp.add_argument("--to-stage", choices=STAGE_NAMES, default=None,
                    help="last stage to run (default: cut-clips)")
    rp.add_argument("--force", action="store_true",
                    help="regenerate the selected stages (forwards force to each stage; "
                         "never deletes unrelated artifacts)")
    rp.add_argument("--refetch", action="store_true",
                    help="re-collect danmaku from scratch -- this rewrites danmaku.jsonl")
    rp.add_argument("--dry-run", action="store_true",
                    help="print the run/skip/disable/block plan and change nothing")
    rp.add_argument("--asr-backend", choices=ASR_BACKENDS, default="none",
                    help="transcription backend (default: none = ASR stages disabled; "
                         "fake writes placeholder text, qwen3-asr needs a real model)")
    rp.add_argument("--asr-device", choices=ASR_DEVICES, default=None,
                    help="device for --asr-backend qwen3-asr; no silent CUDA->CPU fallback")
    rp.add_argument("--max-clips", type=int, default=10,
                    help="maximum number of clips to extract (default: 10)")
    rp.add_argument("--pre-roll", type=float, default=2.0,
                    help="seconds to pad before each candidate start (default: 2.0)")
    rp.add_argument("--post-roll", type=float, default=2.0,
                    help="seconds to pad after each candidate end (default: 2.0)")
    rp.add_argument("--min-duration", type=float, default=1.0,
                    help="minimum clip duration in seconds, M5 (default: 1.0)")
    rp.add_argument("--duration", type=float, default=None,
                    help="override source duration in seconds (skips ffprobe)")
    rp.add_argument("--accurate", action="store_true",
                    help="re-encode for frame-accurate boundaries (slower, default is stream-copy)")
    rp.add_argument("--window-size", type=float, default=5.0,
                    help="M2 burst window size in seconds (default: 5)")
    rp.add_argument("--min-burst-score", type=float, default=0.5,
                    help="M2 burst-score threshold for a candidate (default: 0.5)")
    rp.add_argument("--verbose", "-v", action="store_true", help="debug logging")
    return parser


def _setup_logging(out_dir: Path, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: List[logging.Handler] = [logging.StreamHandler(stream=sys.stderr)]

    log_file = out_dir / "logs" / "collector.log"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), encoding="utf-8"))
    except OSError as e:  # pragma: no cover - logging must not break the run
        print(f"warning: could not open log file {log_file}: {e}", file=sys.stderr)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _parse_live_start(value: Optional[str]) -> Optional[int]:
    """Accept epoch seconds (int) or an ISO datetime; return epoch ms or None."""
    if value is None or value == "":
        return None
    s = value.strip()
    try:
        # Numeric -> treat as epoch seconds.
        return int(float(s) * 1000)
    except ValueError:
        pass
    # Try ISO (with or without timezone).
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.astimezone()  # local timezone
        return int(dt.timestamp() * 1000)
    except ValueError as e:
        raise SystemExit(f"--live-start could not be parsed as epoch seconds or ISO: {value!r} ({e})")


def _run_fetch(args: argparse.Namespace) -> int:
    settings = Settings(
        page_size=args.page_size,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    if args.base_url:
        settings.danmaku_base_url = args.base_url.rstrip("/")

    out_dir = Path(args.out_dir)
    live_start_ms = _parse_live_start(args.live_start)

    if args.room_id:
        logger.info("roomId=%s (independent of liveId; context only)", args.room_id)

    client = DanmakuClient(settings)
    collector = Collector(
        client,
        root=out_dir,
        live_id=args.live_id,
        page_size=settings.page_size,
        live_start_ms=live_start_ms,
    )
    stats = collector.run(resume=args.resume, start_offset=args.start_offset)

    # Persist a human/run summary next to the JSONL.
    from ..storage import normalized_store
    meta = {
        "live_id": args.live_id,
        "room_id": args.room_id,
        "live_start_ms": live_start_ms,
        **stats.to_dict(),
    }
    normalized_store.write_meta(out_dir, args.live_id, meta)

    print(
        "done: fetched={fetched} reused={reused} records={records} "
        "total={total} done={done}".format(
            fetched=stats.pages_fetched,
            reused=stats.pages_reused,
            records=stats.records_written,
            total=stats.total,
            done=stats.done,
        )
    )
    return 0


def _format_clock(seconds: float) -> str:
    """Render a relative time (s) as HH:MM:SS (clamped to >= 0)."""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _run_analyze(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    policy = ALL_RECORDS if args.policy == "all" else TEXT_DANMAKU
    params = CandidateParams(
        min_score=args.min_burst_score,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        merge_gap=args.merge_gap,
        padding_before=args.padding_before,
        padding_after=args.padding_after,
    )
    window_sizes = [float(x) for x in args.timelines.split(",") if x.strip()]

    result = run_analysis(
        root=out_dir,
        live_id=args.live_id,
        window_size=args.window_size,
        params=params,
        policy=policy,
        window_sizes=window_sizes,
        write_timelines=not args.no_timelines,
    )

    # --- terminal summary ---------------------------------------------------
    print("live_id:", result.live_id)
    print("records:", result.record_count)
    print("text_danmaku:", result.text_danmaku_count)
    print(f"duration: {_format_clock(result.stream_duration)} ({result.stream_duration:.1f}s)")
    print(f"baseline: {result.baseline:.3f} windows @ {args.window_size:g}s")
    print("burst_windows:", result.burst_window_count)
    print("candidates:", result.candidate_count)

    top = sorted(result.candidates, key=lambda c: c.score, reverse=True)[: args.top]
    if top:
        print("top candidates:")
        for c in top:
            print(
                f"  {_format_clock(c.start)} - {_format_clock(c.end)}  "
                f"score={c.score:.3f}  peak={c.peak_count}  peak_ratio={c.peak_ratio:.2f}x  "
                f"total={c.total_count}  dur={c.duration:.1f}s"
            )
    else:
        print("top candidates: (none)")
    return 0


def _run_build_ranges(args: argparse.Namespace) -> int:
    """M3A: candidates -> ASR ranges artifact (no model, no audio)."""
    from ..asr import build_ranges, transcript
    from ..analysis.runner import candidates_path
    from ..storage import fsutil

    out_dir = Path(args.out_dir)
    cpath = candidates_path(out_dir, args.live_id)
    if not cpath.exists():
        print(f"error: candidates.json not found: {cpath}", file=sys.stderr)
        print("run 'analyze-danmaku' first.", file=sys.stderr)
        return 2
    payload = fsutil.read_json_dict(cpath)
    intervals = payload.get("candidates", [])
    sd = payload.get("stream_duration")
    ranges = build_ranges(
        intervals,
        None if sd is None else float(sd),
        context_before=args.context_before,
        context_after=args.context_after,
        merge_gap=args.merge_gap,
    )
    p = transcript.write_ranges(
        out_dir,
        args.live_id,
        ranges,
        meta={
            "parameters": {
                "context_before": args.context_before,
                "context_after": args.context_after,
                "merge_gap": args.merge_gap,
            },
            "candidate_count": len(intervals),
            "stream_duration": sd,
        },
    )
    total = sum(r.duration for r in ranges)
    print(f"live_id: {args.live_id}")
    print(f"candidates: {len(intervals)}")
    print(f"asr ranges: {len(ranges)}  (total {total:.1f}s of audio)")
    print(f"wrote: {p}")
    return 0


def _run_transcribe(args: argparse.Namespace) -> int:
    """M3A: run ranges through the (fake) backend and persist transcripts."""
    from ..asr import FakeASRBackend, run_asr

    out_dir = Path(args.out_dir)
    backend = {"fake": FakeASRBackend}[args.backend]()
    res = run_asr(
        out_dir,
        args.live_id,
        backend,
        context_before=args.context_before,
        context_after=args.context_after,
        merge_gap=args.merge_gap,
        audio_source=args.audio_source,
        force=args.force,
    )
    print(f"live_id: {res.live_id}")
    print(f"ranges: {res.range_count}")
    print(f"  transcribed: {res.transcribed}  skipped(done): {res.skipped_done}  "
          f"reused-raw: {res.reused_raw}  failed: {res.failed}")
    print(f"transcript segments: {res.transcript_segments}")
    if res.errors:
        print("errors:", file=sys.stderr)
        for e in res.errors:
            print(f"  {e}", file=sys.stderr)
    return 0 if res.ok else 1


def _run_extract_audio(args: argparse.Namespace) -> int:
    """M3B: cut per-range ASR audio (WAV) from the source recording via ffmpeg."""
    from ..asr import audio
    from ..asr import transcript as t

    out_dir = Path(args.out_dir)

    video = args.video
    if not Path(video).exists():
        print(f"error: source video not found: {video}", file=sys.stderr)
        return 2

    # asr_ranges.json must already exist (M3A build-asr-ranges / transcribe).
    if not t.ranges_path(out_dir, args.live_id).exists():
        print(
            f"error: asr_ranges.json not found for live {args.live_id} under {out_dir}",
            file=sys.stderr,
        )
        print("run 'build-asr-ranges' (or 'transcribe') first.", file=sys.stderr)
        return 2

    if not audio.ffmpeg_available():
        print("error: ffmpeg not found on PATH (required for audio extraction)",
              file=sys.stderr)
        return 2

    res = audio.run_extract_audio(
        out_dir,
        args.live_id,
        video,
        force=args.force,
        sample_rate=args.sample_rate,
        channels=args.channels,
        fmt=args.format,
    )
    print(f"live_id: {res.live_id}")
    print(f"ranges: {res.range_count}")
    print(f"  extracted: {res.extracted}  skipped(done): {res.skipped_done}  "
          f"failed: {res.failed}")
    print(f"audio_dir: {res.audio_dir}")
    if res.errors:
        print("errors:", file=sys.stderr)
        for e in res.errors:
            print(f"  {e}", file=sys.stderr)
    return 0 if res.ok else 1


def _run_analyze_highlights(args: argparse.Namespace) -> int:
    """M4: score and rank M2 candidates (plus ASR transcripts) into highlights."""
    from ..highlights.pipeline import run_highlights

    try:
        res = run_highlights(root=Path(args.out_dir), live_id=args.live_id)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        print("run 'analyze-danmaku' first; 'transcribe' is optional (no ASR text -> danmaku-only scoring).",
              file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as e:
        logger.error("highlight analysis failed: %s", e, exc_info=args.verbose)
        return 1

    print(f"live_id: {res['live_id']}")
    print(f"candidates: {res['candidate_count']}  "
          f"transcript_segments: {res['transcript_segments_found']}  "
          f"llm: {res['llm_used']}")
    print(f"highlights: {res['highlights_path']}")
    return 0


def _run_prepare_review(args: argparse.Namespace) -> int:
    """M4 review: write review.json + review.md for human judgement."""
    from ..highlights.review import (
        ReviewError,
        StaleReviewError,
        detect_provenance,
        prepare_review,
    )

    source_duration = args.duration
    if source_duration is None and args.video:
        from ..clips.extract import ffprobe_duration

        source_duration = ffprobe_duration(Path(args.video))
        if source_duration is None:
            print(f"warning: could not probe {args.video}; no candidate will be "
                  f"excluded as past end-of-file", file=sys.stderr)

    transcripts = Path(args.transcripts) if args.transcripts else None
    try:
        res = prepare_review(
            candidates_path=Path(args.candidates),
            out_dir=Path(args.out_dir),
            transcripts_path=transcripts,
            highlights_path=Path(args.highlights) if args.highlights else None,
            source_duration=source_duration,
            live_id=args.live_id,
            transcript_provenance=args.provenance or detect_provenance(transcripts),
        )
    except StaleReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    s = res["summary"]
    print(f'live_id: {res["source"]["live_id"]}')
    print(f'candidates: {s["total_candidates"]}  reviewable: {s["review_items"]}  '
          f'excluded_past_end_of_file: {s["excluded_beyond_source_end"]}')
    print(f'transcripts: {s["transcript_backed"]} backed, '
          f'{s["transcript_unavailable"]} unavailable, '
          f'{s["transcript_sources"]} unique sources, '
          f'provenance={s["transcript_provenance"]}, '
          f'granularity={res["transcript_granularity"]}')
    if s["review_decisions_carried_over"]:
        print(f'carried over {s["review_decisions_carried_over"]} existing review decisions')
    print(f'review json: {res["_paths"]["review_json"]}')
    print(f'review md:   {res["_paths"]["review_md"]}')
    return 0


def _run_apply_review(args: argparse.Namespace) -> int:
    """M4 review: validate the edited review.json and write the M5 handoff."""
    from ..highlights.review import ReviewError, StaleReviewError, apply_review

    try:
        res = apply_review(
            Path(args.review_file),
            candidates_path=Path(args.candidates) if args.candidates else None,
            out_path=Path(args.out) if args.out else None,
        )
    except StaleReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    s = res["summary"]
    print(f'live_id: {res["live_id"]}')
    print(f'reviewed: {s["reviewed_items"]}  selected: {s["selected"]}  '
          f'maybe: {s["maybe"]}  rejected: {s["rejected"]}  unreviewed: {s["unreviewed"]}')
    for item in res["items"]:
        # Report the interval M5 will cut, not the candidate id: a human-adjusted
        # window differs from the id the machine proposed.
        print(f'  priority {item["human_priority"]}: {item["start"]:.3f}-'
              f'{item["end"]:.3f} ({item["interval_source"]}, '
              f'machine rank {item["machine_rank"]})')
    if s["human_adjusted_intervals"]:
        print(f'  {s["human_adjusted_intervals"]} of them use a human-adjusted window')
    print(f'reviewed highlights: {res["_reviewed_path"]}')
    return 0


def _run_cut_clips(args: argparse.Namespace) -> int:
    """M5: generate highlight clips from M4 candidates via ffmpeg."""
    from ..clips.pipeline import run_clips

    out_dir = Path(args.out_dir)
    video = Path(args.video)
    if not video.exists():
        print(f"error: source video not found: {video}", file=sys.stderr)
        return 2

    try:
        res = run_clips(
            root=out_dir,
            live_id=args.live_id,
            video=video,
            pre_roll=args.pre_roll,
            post_roll=args.post_roll,
            max_clips=args.max_clips,
            min_duration=args.min_duration,
            duration=args.duration,
            accurate=args.accurate,
            force=args.force,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        print("run 'analyze-danmaku' and the M4 pipeline first.", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as e:
        logger.error("clip generation failed: %s", e, exc_info=args.verbose)
        return 1

    print(f"live_id: {res['live_id']}")
    print(f"clips: {res['clip_count']}  done: {res['done']}  "
          f"errors: {res['error']} (extraction failed: {res['failed']})  "
          f"duplicate: {res['duplicate']}  skipped: {res['skipped']}")
    print(f"manifest: {res['manifest_path']}")
    return 0 if res["failed"] == 0 else 1


def _print_stage_rows(rows: List[dict], value_key: str) -> None:
    print(f"{'stage':<20} {value_key:<10} reason")
    for row in rows:
        value = row.get(value_key) or "-"
        error_class = row.get("error_class")
        suffix = f"  [{error_class}]" if error_class else ""
        print(f"{row['stage']:<20} {value:<10} "
              f"{row.get('reason') or ''}{suffix}")


def _run_pipeline(args: argparse.Namespace) -> int:
    """M6: orchestrate the frozen M1-M5 stages over one live."""
    from ..pipeline.runner import InvalidRequest, run_pipeline

    out_dir = Path(args.out_dir)
    try:
        res = run_pipeline(
            out_dir,
            args.live_id,
            video=None if args.video is None else Path(args.video),
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            force=args.force,
            refetch=args.refetch,
            asr_backend=args.asr_backend,
            asr_device=args.asr_device,
            pre_roll=args.pre_roll,
            post_roll=args.post_roll,
            max_clips=args.max_clips,
            min_clip_duration=args.min_duration,
            duration=args.duration,
            accurate=args.accurate,
            window_size=args.window_size,
            min_burst_score=args.min_burst_score,
            dry_run=args.dry_run,
        )
    except InvalidRequest as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"live_id: {res['live_id']}")
    if res["dry_run"]:
        print("dry run -- nothing was executed or written\n")
        _print_stage_rows(res["plan"], "action")
    else:
        _print_stage_rows(res["stages"], "status")
        counts = res["counts"]
        print(f"\ncounts: ok={counts['ok']} skipped={counts['skipped']} "
              f"disabled={counts['disabled']} blocked={counts['blocked']} "
              f"failed={counts['failed']} degraded={counts['degraded']}")

    tb = res["time_base"]
    print(f"time base: {tb['canonical']}, stream={tb['stream_duration']} "
          f"file={tb['file_duration']} ({tb['duration_source']}) "
          f"coverage={tb['coverage_ratio']} alignment={tb['alignment']} "
          f"offset_seconds={tb['offset_seconds']}")
    asr = res["asr"]
    print(f"asr: backend={asr['backend']} enabled={asr['enabled']} "
          f"device_requested={asr['device_requested']} "
          f"device_used={asr['device_used']} "
          f"provenance={asr['transcript_provenance']}")
    if not res["dry_run"]:
        a = res["assurance"]
        print(f"assurance: cuda={a['cuda_validated']} asr={a['asr_validated']} "
              f"alignment={a['timeline_alignment_validated']} "
              f"quality={a['highlight_quality_validated']}")
        print(f"pipeline state: {res['state_path']}")
    for warning in res.get("warnings", ()):
        print(f"warning: {warning}", file=sys.stderr)
    print(f"status: {res['status']}")
    return int(res["exit_code"])


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "fetch":
        _setup_logging(Path(args.out_dir), args.verbose)
        try:
            return _run_fetch(args)
        except KeyboardInterrupt:
            print("\ninterrupted -- progress saved; rerun with --resume to continue", file=sys.stderr)
            return 130
        except Exception as e:  # top-level guard: log and exit non-zero
            logger.error("collection failed: %s", e, exc_info=args.verbose)
            return 1

    if args.command == "analyze-danmaku":
        _setup_logging(Path(args.out_dir), args.verbose)
        try:
            return _run_analyze(args)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            return 130
        except Exception as e:  # top-level guard: log and exit non-zero
            logger.error("analysis failed: %s", e, exc_info=args.verbose)
            return 1

    if args.command == "build-asr-ranges":
        return _run_build_ranges(args)

    if args.command == "transcribe":
        _setup_logging(Path(args.out_dir), False)
        try:
            return _run_transcribe(args)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\ninterrupted -- saved state is resumable; rerun to continue", file=sys.stderr)
            return 130
        except Exception as e:  # top-level guard: log and exit non-zero
            logger.error("transcription failed: %s", e)
            return 1

    if args.command == "extract-asr-audio":
        _setup_logging(Path(args.out_dir), args.verbose)
        try:
            return _run_extract_audio(args)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\ninterrupted -- saved state is resumable; rerun to continue", file=sys.stderr)
            return 130
        except Exception as e:  # top-level guard: log and exit non-zero
            logger.error("audio extraction failed: %s", e)
            return 1

    if args.command == "analyze-highlights":
        _setup_logging(Path(args.out_dir), args.verbose)
        return _run_analyze_highlights(args)

    if args.command == "prepare-review":
        return _run_prepare_review(args)

    if args.command == "apply-review":
        return _run_apply_review(args)

    if args.command == "cut-clips":
        _setup_logging(Path(args.out_dir), args.verbose)
        return _run_cut_clips(args)

    if args.command == "run-pipeline":
        # A dry run promises to change nothing, so it keeps stderr logging only and
        # does not even create the log file.
        if not args.dry_run:
            _setup_logging(Path(args.out_dir), args.verbose)
        try:
            return _run_pipeline(args)
        except KeyboardInterrupt:  # pragma: no cover - runner records the interrupt
            print("\ninterrupted -- pipeline.json says where to resume", file=sys.stderr)
            return 130
        except OSError as e:
            print(f"error: cannot write pipeline state under {args.out_dir}: {e}",
                  file=sys.stderr)
            return 1

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
