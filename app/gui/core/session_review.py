"""One review table for a whole recording session, assembled from the per-segment artifacts.

The analysis queue runs the pipeline **per segment file**, so every ``candidates.json`` it
writes only describes one 20-minute piece of media, and the only windows a reviewer could pick
from are the ones that machine happened to like. A person editing an episode does not think in
files: the question is "what happened around minute 47", and half the answer is the parts nobody
recommended. This module hands over the whole recording instead.

The shape:

* every closed second of the session is cut into fixed cells (default 60 s) on the
  :mod:`~app.recording.session` clock, and **each cell becomes one reviewable candidate** --
  machine-recommended or not;
* each segment's own M2/M4 artifacts are read as they are, converted onto session seconds, and
  attached to the cells they overlap as *reference badges*;
* the merged files are then handed to the untouched
  :func:`app.highlights.review.prepare_review`, so the reviewer's document, the carry-over on
  regeneration and M5's export all keep working exactly as they do for a single segment.

What is deliberately not here: no scoring rule of its own. The cell counts come from the
session's danmaku store, and the burst figures come from M2's own
:func:`~app.analysis.burst.burst_ratio` and :func:`~app.analysis.candidates.score_candidate`
applied at session scope -- the same formulas, over a wider window than one file. A cell whose
session has no danmaku store says so (``danmaku_count_known``) rather than reporting a quiet
minute that was never measured.

The conversion of segment-local machine windows onto session seconds is the one delicate part.
M2 counts from ``t0 = the first danmaku timestamp in that segment's slice``, so its candidate
times are relative to a point that no artifact names directly. The slice file
``processed/<key>/danmaku.jsonl`` carries both ``timestamp`` and ``session_time`` for every row
the collector wrote, so the anchor is *read* from those paired fields and then verified against
every other row. A segment whose rows do not fit one anchor (a recorder restart inside the
slice, or a pre-session slice with no ``session_time``) is reported as unmappable and gets no
badges: its media is still reviewable, only the machine's opinion about it cannot be placed.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...analysis.burst import burst_ratio
from ...analysis.candidates import score_candidate
from ...analysis.runner import load_record_times
from ...analysis.timeline import TEXT_DANMAKU
from ...danmaku.live import SessionDanmakuStore
from ...highlights.review import (REVIEW_JSON_NAME, StaleReviewError, candidate_id_of,
                                  load_existing_review, prepare_review, read_jsonl, sha256_file)
from ...pipeline.stages import StageContext, transcript_provenance
from ...recording.analysis import segment_key
from ...recording.manifest import MANIFEST_NAME, RecordingManifest, load_manifest
from ...recording.session import (SESSION_TOLERANCE_SECONDS, SegmentWindow, SessionTimeline,
                                  timeline_of)
from ...storage import fsutil
from .danmaku_series import TimelineSeries
from .jobs import Job, JobContext

#: Width of one reviewable cell. Chosen so a two-hour session is ~120 rows: coarse enough to
#: scan, fine enough that a clip usually starts inside one cell.
CELL_SECONDS = 60.0

#: Bin width the per-cell peak is measured on. M2's own analysis window, so a cell's burst
#: figures mean the same thing as a segment candidate's.
PEAK_SECONDS = 5.0

CANDIDATES_NAME = "session_candidates.json"
HIGHLIGHTS_NAME = "session_highlights.json"
#: The suffix a session-wide table uses as its ``live_id``: one id for the whole session, which
#: no ``processed/`` folder is written under -- the per-segment keys are. Named so the stage
#: table can tell that label apart from an artifact key.
SESSION_KEY_SUFFIX = "session"
#: The session's ASR rows, all on one clock, written next to the table when any segment has them.
TRANSCRIPTS_NAME = "session_transcripts.jsonl"

#: The folder a session's table is written into, inside the session folder itself.
REVIEW_DIRNAME = "review"


class SessionReviewError(ValueError):
    """The session folder could not be turned into one table."""


@dataclass
class Cell:
    """One fixed slice of the session, reviewable whatever the machine thought about it."""

    index: int
    start: float
    end: float
    total_count: int = 0
    peak_count: int = 0
    peak_ratio: float = 0.0
    score: float = 0.0
    #: False when the session has no danmaku store at all: then ``total_count`` 0 is "never
    #: measured", not "nobody typed".
    count_known: bool = True
    badges: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def to_candidate(self) -> Dict[str, Any]:
        """The M2-shaped row ``prepare_review`` reads, plus this module's own provenance.

        ``prepare_review`` only copies the timing and the danmaku evidence it knows about, so
        the extra keys survive in the merged candidates file for anyone who opens it, and the
        badge list is what the machine said about this stretch.
        """
        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "peak_count": self.peak_count,
            "peak_ratio": round(self.peak_ratio, 4),
            "total_count": self.total_count,
            "score": round(self.score, 4),
            "segment_index": self.index,
            "danmaku_count_known": self.count_known,
            "machine_candidates": list(self.badges),
        }


@dataclass
class SegmentEvidence:
    """What this module could read out of one segment's analysis artifacts."""

    index: int
    key: str
    folder: Path
    analyzed: bool
    #: ``session_second = m2_relative_second + anchor``; None when the slice cannot prove one.
    anchor: Optional[float] = None
    reason: str = ""
    candidates: int = 0
    ranked: int = 0
    windows: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index, "key": self.key, "folder": str(self.folder),
            "analyzed": self.analyzed, "mapped": self.anchor is not None,
            "anchor": self.anchor, "reason": self.reason,
            "m2_candidates": self.candidates, "m4_ranked": self.ranked,
            "machine_windows": len(self.windows),
        }


@dataclass
class SessionPackageResult:
    """The built table and what went into it."""

    review_json: Path
    candidates_path: Path
    highlights_path: Optional[Path]
    out_dir: Path
    live_id: str
    session_id: str
    recorded_seconds: float
    cell_seconds: float
    cells: int
    badged_cells: int
    segments: List[Dict[str, Any]]
    gaps: List[Tuple[float, float]]
    doc: Dict[str, Any]
    #: ASR rows the table carries, and the pipeline's own word for what wrote them.
    transcript_rows: int = 0
    transcript_provenance: str = "absent"
    transcripts_path: Optional[Path] = None

    @property
    def summary(self) -> str:
        mapped = sum(1 for s in self.segments if s["mapped"])
        speech = (f', {self.transcript_rows} transcript row(s) ({self.transcript_provenance})'
                  if self.transcript_rows else ", no transcript")
        return (f'{self.cells} cell(s) of {self.recorded_seconds:.0f} s session, '
                f'{self.badged_cells} with a machine recommendation, '
                f'{mapped}/{len(self.segments)} segment(s) mapped onto the session clock'
                f'{speech}')


# --- the grid -------------------------------------------------------------------

def _quantize(base: float, moment: float, step: float) -> float:
    """Start of the ``step`` bucket that ``moment`` falls in, measured from ``base``."""
    offset = math.floor((float(moment) - float(base)) / step) * step
    return round(float(base) + max(0.0, offset), 3)


def _grid(timeline: SessionTimeline, cell_seconds: float) -> List[Cell]:
    """Every closed second of the session, in cells. Empty cells included.

    Cells are cut inside one segment window each, so a cell's media is one file and its
    boundaries are the recorder's measured ones. A gap between two windows simply has no cells.
    """
    cells: List[Cell] = []
    for window in sorted(timeline.windows, key=lambda w: w.index):
        length = window.length
        count = max(1, int(math.ceil(length / cell_seconds - 1e-9)))
        for position in range(count):
            start = round(window.start + position * cell_seconds, 3)
            end = round(min(window.start + (position + 1) * cell_seconds, window.end), 3)
            if end <= start:
                continue
            cells.append(Cell(index=window.index, start=start, end=end))
    return cells


def _danmaku_counts(timeline: SessionTimeline, cells: List[Cell],
                    rows: List[Dict[str, Any]], cell_seconds: float,
                    peak_seconds: float) -> Tuple[int, float, int]:
    """Fill the cells from the session's own rows; return (outside, baseline, malformed-ish).

    Counts are taken on the session clock directly -- ``session_time`` is already a session
    second, so nothing here converts. ``peak_seconds`` bins are built per segment window, which
    is what makes the median comparable to the one M2 measured inside a file.
    """
    by_cell = {(c.index, c.start): c for c in cells}
    window_of = {w.index: w for w in timeline.windows}
    bins: Dict[Tuple[int, float], int] = {}
    outside = 0
    for row in rows:
        moment = row.get("session_time")
        if moment is None:
            outside += 1
            continue
        session_time = float(moment)
        window = timeline.segment_at(session_time)
        if window is None:
            outside += 1
            continue
        cell = by_cell.get((window.index, _quantize(window.start, session_time, cell_seconds)))
        if cell is None:
            outside += 1
            continue
        cell.total_count += 1
        key = (window.index, _quantize(window.start, session_time, peak_seconds))
        bins[key] = bins.get(key, 0) + 1

    # Every bin the media covers, empty ones included: a median over busy bins only would
    # report a quiet session as busy.
    for window in timeline.windows:
        length = window.length
        for position in range(max(1, int(math.ceil(length / peak_seconds - 1e-9)))):
            start = round(window.start + position * peak_seconds, 3)
            if start >= window.end:
                break
            bins.setdefault((window.index, start), 0)

    counts = list(bins.values())
    baseline = float(statistics.median(counts)) if counts else 0.0
    peaks: Dict[Tuple[int, float], List[int]] = {}
    for (index, start), count in bins.items():
        window = window_of[index]
        cell_key = (index, _quantize(window.start, start, cell_seconds))
        peaks.setdefault(cell_key, []).append(count)

    for cell in cells:
        inside = peaks.get((cell.index, cell.start), [])
        cell.peak_count = max(inside, default=0)
        cell.peak_ratio = burst_ratio(cell.peak_count, baseline)
    max_peak = max((cell.peak_count for cell in cells), default=0)
    for cell in cells:
        cell.score = score_candidate(cell.peak_ratio, cell.peak_count, max_peak)
    return outside, baseline, len(counts)


# --- the machine's own view, per segment ------------------------------------------

def _anchor(slice_path: Path) -> Tuple[Optional[float], str]:
    """The session second M2 called 0, read from the slice that produced it.

    Returns ``(anchor, reason)``; exactly one of the two is meaningful. The anchor is the
    ``session_time`` of the row carrying the slice's earliest counted timestamp -- the same
    ``min(timestamp)`` :func:`~app.analysis.runner.load_record_times` uses -- and then every
    other counted row has to agree with the resulting straight line. It will not if the segment
    spans two recorder runs, and refusing to place the badges is better than placing them wrong.
    """
    if not slice_path.exists():
        return None, "no slice file for this segment; the machine's times cannot be placed"
    timestamps, _total, counted = load_record_times(slice_path, TEXT_DANMAKU)
    if not timestamps:
        return None, "the slice holds no counted danmaku, so M2 had no clock to start from"
    t0 = float(min(timestamps))
    rows = [r for r in read_jsonl(slice_path) if r.get("timestamp") is not None]
    session_times = [r for r in rows if r.get("session_time") is not None]
    if not session_times:
        return None, "the slice rows carry no session_time (fetched, not recorded live)"
    anchors = [float(r["session_time"]) for r in rows if float(r["timestamp"]) == t0]
    if not anchors:
        return None, "the row that sets the slice's t0 has no session_time"
    anchor = anchors[0]
    drift = 0
    for row in session_times:
        expected = anchor + (float(row["timestamp"]) - t0) / 1000.0
        if abs(expected - float(row["session_time"])) > SESSION_TOLERANCE_SECONDS:
            drift += 1
    if drift:
        return None, (f"{drift} row(s) of the slice do not fit one clock; the segment spans "
                      f"a recorder restart")
    return anchor, "measured from the slice's own timestamp/session_time pairs"


def _segment_evidence(manifest: RecordingManifest, window: SegmentWindow,
                      artifact_root: Path) -> SegmentEvidence:
    """Read one segment's M2 candidates and M4 ranks, and try to place them on the session."""
    key = segment_key(manifest, window.index)
    folder = Path(artifact_root) / "processed" / key
    candidates_file = folder / "candidates.json"
    evidence = SegmentEvidence(index=window.index, key=key, folder=folder,
                               analyzed=candidates_file.exists())
    if not candidates_file.exists():
        evidence.reason = "not analyzed yet -- no candidates.json for this segment"
        return evidence

    doc = fsutil.read_json_dict(candidates_file)
    raw = [c for c in doc.get("candidates") or [] if isinstance(c, dict)]
    evidence.candidates = len(raw)

    ranks: Dict[str, Dict[str, Any]] = {}
    highlights_file = folder / "highlights.json"
    if highlights_file.exists():
        for row in fsutil.read_json_dict(highlights_file).get("candidates") or []:
            if isinstance(row, dict) and row.get("rank") is not None:
                ranks[candidate_id_of(row)] = row
    evidence.ranked = len(ranks)

    anchor, reason = _anchor(folder / "danmaku.jsonl")
    evidence.anchor = anchor
    evidence.reason = reason
    if anchor is None:
        return evidence

    for cand in raw:
        start = round(anchor + float(cand["start"]), 3)
        end = round(anchor + float(cand["end"]), 3)
        if end > window.end:
            end = round(window.end, 3)
        if start < window.start:
            start = round(window.start, 3)
        if end <= start:
            continue
        ranked = ranks.get(candidate_id_of(cand)) or {}
        evidence.windows.append({
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "score": round(float(cand.get("score") or 0.0), 4),
            "peak_count": int(cand.get("peak_count") or 0),
            "peak_ratio": round(float(cand.get("peak_ratio") or 0.0), 4),
            "total_count": int(cand.get("total_count") or 0),
            "rank": ranked.get("rank"),
            "score_breakdown": ranked.get("score_breakdown"),
            "segment_index": window.index,
            "segment_key": key,
        })
    return evidence


def _attach_badges(cells: List[Cell], evidences: List[SegmentEvidence]) -> None:
    """Lay each segment's machine windows over the cells they overlap."""
    for evidence in evidences:
        inside = [c for c in cells if c.index == evidence.index]
        for window in evidence.windows:
            for cell in inside:
                if window["end"] > cell.start and window["start"] < cell.end:
                    cell.badges.append(window)


# --- transcripts --------------------------------------------------------------------

def _segment_transcripts(manifest: RecordingManifest, timeline: SessionTimeline,
                         artifact_root: Path) -> Tuple[List[Dict[str, Any]], str]:
    """Every segment's ASR rows moved onto the session clock, plus what wrote them.

    ``processed/<key>/transcripts.jsonl`` counts from the start of that one media file, while the
    table counts from the start of the session, so a row is shifted by its window's own start --
    the same mapping the cutter uses to find the file holding a session second.

    The ``range_id`` is prefixed with the segment key: two segments each start a range at 0 s,
    and one shared id would tie two different pieces of text into one transcript source.

    Provenance comes from the pipeline's own classifier, run per segment against that segment's
    ``asr_status.json``, so a table never claims "model" for text the placeholder backend wrote.
    """
    rows: List[Dict[str, Any]] = []
    verdicts: set = set()
    for window in sorted(timeline.windows, key=lambda w: w.index):
        key = segment_key(manifest, window.index)
        folder = Path(artifact_root) / "processed" / key
        source = folder / "transcripts.jsonl"
        if not source.exists():
            continue
        verdict = transcript_provenance(StageContext(root=Path(artifact_root), live_id=key,
                                                     selected=()))
        if verdict != "absent":
            verdicts.add(verdict)
        for row in read_jsonl(source):
            if not isinstance(row, dict) or not str(row.get("text") or "").strip():
                continue
            try:
                start = float(row["start"])
                end = float(row["end"] if row.get("end") is not None else row["start"])
            except (KeyError, TypeError, ValueError):
                continue
            if end <= start:
                continue
            rows.append({
                "range_id": f"{key}:{row.get('range_id')}",
                "index": window.index,
                "start": round(window.start + start, 3),
                "end": round(window.start + end, 3),
                "text": str(row["text"]),
            })
    if not verdicts:
        provenance = "absent"
    elif len(verdicts) == 1:
        provenance = verdicts.pop()
    else:
        provenance = "mixed"
    return rows, provenance


def _write_transcripts(path: Path, rows: List[Dict[str, Any]]) -> Path:
    """One JSONL on the session clock, in time order, UTF-8 and readable."""
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                   for row in sorted(rows, key=lambda r: (r["start"], r["end"])))
    fsutil.atomic_write_text(path, body)
    return path


# --- the merged artifacts ---------------------------------------------------------

def _merged_payload(manifest: RecordingManifest, timeline: SessionTimeline,
                    cells: List[Cell], evidences: List[SegmentEvidence], *,
                    live_id: str, cell_seconds: float, baseline: float,
                    rows_read: int, rows_counted: int, bins: int,
                    outside: int, artifact_root: Path) -> Dict[str, Any]:
    recommended = sum(1 for c in cells if c.badges)
    return {
        "live_id": live_id,
        "session_id": manifest.session_id,
        "room_id": manifest.room_id,
        "window_size": float(cell_seconds),
        "counting_policy": "text_danmaku_only",
        "record_count": rows_read,
        "text_danmaku_count": rows_counted,
        # The review table's whole source: the media this session actually holds. prepare_review
        # reads this for its coverage ratio, and M5 cuts against the same figure.
        "stream_duration": timeline.recorded_seconds,
        "baseline": baseline,
        "peak_window_seconds": PEAK_SECONDS,
        "candidate_count": len(cells),
        "recommended_cell_count": recommended,
        "danmaku_rows_outside_closed_segments": outside,
        "peak_bin_count": bins,
        "provenance": {
            "built_from": str(manifest.path),
            "artifact_root": str(artifact_root),
            "alignment_status": manifest.alignment_status,
            "session_time_base": manifest.session_time_base,
            "note": ("Every row is one fixed cell of the recording, recommended by the machine "
                     "or not. The M2/M4 figures in machine_candidates were measured per segment "
                     "and moved onto session seconds through that segment's own slice; a "
                     "segment whose slice does not fit one clock carries no badges."),
        },
        "segments": [e.to_dict() for e in evidences],
        "candidates": [c.to_candidate() for c in cells],
    }


def _merged_highlights_payload(live_id: str, cells: List[Cell]) -> Optional[Dict[str, Any]]:
    """Rows whose identity matches a cell exactly, so ``prepare_review`` can find the rank.

    Only cells the machine actually recommended get a row, and each carries the best-ranked
    overlapping M4 candidate's own rank and score breakdown -- copied, never recalculated. A
    cell with no row is read by the review engine as "no machine verdict", which is the truth.
    """
    rows: List[Dict[str, Any]] = []
    for cell in cells:
        best = min((b for b in cell.badges if b.get("rank") is not None),
                   key=lambda b: int(b["rank"]), default=None)
        if best is None:
            continue
        rows.append({
            "start": cell.start,
            "end": cell.end,
            "duration": cell.duration,
            "peak_count": cell.peak_count,
            "peak_ratio": round(cell.peak_ratio, 4),
            "total_count": cell.total_count,
            "score": round(cell.score, 4),
            "rank": int(best["rank"]),
            "score_breakdown": best.get("score_breakdown"),
            "machine_windows": [dict(b) for b in cell.badges],
        })
    if not rows:
        return None
    return {
        "schema_version": "session-1.0",
        "live_id": live_id,
        "candidate_count": len(rows),
        "meta": {
            "note": ("Session-wide view of the per-segment M4 output: rank and score_breakdown "
                     "are that candidate's own, copied onto the review cell it overlaps. Ranks "
                     "were assigned inside one segment file, so the same rank in two segments "
                     "is not a comparison between them."),
            "scoring_formula": "unchanged -- see the per-segment highlights.json files",
        },
        "candidates": rows,
    }


# --- entry point ------------------------------------------------------------------

def _publish(out: Path, name: str, payload: Dict[str, Any], *, verify: bool = False) -> Path:
    """Write the merged table through a staging file, refusing to break a review round.

    A person may already have decided on the table that is on disk. Replacing it with a
    different grid and *then* discovering that the review package disagrees would leave the
    folder holding a candidates file nothing was reviewed against, so the fingerprint is
    checked against ``review.json`` before the swap and a mismatch is raised instead.
    """
    target = out / name
    staging = out / f"{name}.staging"
    fsutil.write_json(staging, payload)
    if verify:
        doc = load_existing_review(out / REVIEW_JSON_NAME) or {}
        recorded = (doc.get("source") or {}).get("candidates_sha256")
        if recorded and recorded != sha256_file(staging):
            staging.unlink(missing_ok=True)
            raise StaleReviewError(
                f"{out / REVIEW_JSON_NAME} carries decisions made against a different session "
                f"table; move it aside to start a new round")
    staging.replace(target)
    return target


def build_session_package(session_folder: Path, artifact_root: Path,
                          out_dir: Optional[Path] = None, *,
                          cell_seconds: float = CELL_SECONDS,
                          now: Optional[str] = None) -> SessionPackageResult:
    """Merge a session's recorded media and per-segment verdicts into one review package.

    ``session_folder`` is the recorder's own folder (the one holding ``recording.json``);
    ``artifact_root`` is the pipeline base the analysis queue wrote under; ``out_dir`` is where
    the package goes, and defaults to a ``review`` folder inside the session so a recording
    carries its own table.

    Raises :class:`SessionReviewError` when the session has no closed media to expose, and lets
    :class:`~app.highlights.review.StaleReviewError` through untouched when the folder already
    holds a review round built from a different table -- the caller decides what a person's
    finished decisions are worth, this function does not throw them away quietly.
    """
    if cell_seconds <= 0:
        raise ValueError(f"cell_seconds must be positive, got {cell_seconds}")
    folder = Path(session_folder)
    manifest = load_manifest(folder)
    timeline = timeline_of(manifest)
    if not timeline.windows:
        raise SessionReviewError(
            f"{folder} has no closed segment on its session timeline yet, so there is nothing "
            f"to put in a table")

    out = Path(out_dir) if out_dir is not None else folder / REVIEW_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    store = SessionDanmakuStore(folder, session_id=manifest.session_id)
    rows, malformed = store.read_rows()
    count_known = store.jsonl_path.exists()
    counted = [r for r in rows if r.get("payload_kind") in TEXT_DANMAKU]

    cells = _grid(timeline, float(cell_seconds))
    outside, baseline, bins = _danmaku_counts(timeline, cells, counted,
                                              float(cell_seconds), PEAK_SECONDS)
    if not count_known:
        for cell in cells:
            cell.count_known = False
            cell.score = 0.0

    evidences = [_segment_evidence(manifest, w, Path(artifact_root))
                 for w in sorted(timeline.windows, key=lambda w: w.index)]
    _attach_badges(cells, evidences)

    live_id = f"{manifest.live_id or manifest.room_id}-{SESSION_KEY_SUFFIX}"
    payload = _merged_payload(manifest, timeline, cells, evidences, live_id=live_id,
                              cell_seconds=float(cell_seconds), baseline=baseline,
                              rows_read=len(rows), rows_counted=len(counted), bins=bins,
                              outside=outside, artifact_root=Path(artifact_root))
    if malformed:
        payload["provenance"]["malformed_danmaku_lines"] = malformed
    candidates_path = _publish(out, CANDIDATES_NAME, payload, verify=True)

    highlights_payload = _merged_highlights_payload(live_id, cells)
    highlights_path: Optional[Path] = None
    if highlights_payload is not None:
        highlights_path = _publish(out, HIGHLIGHTS_NAME, highlights_payload)
    elif (out / HIGHLIGHTS_NAME).exists():
        # Nothing recommends anything in this grid; leaving the previous round's ranks next to
        # it would be a second, quieter table nobody asked for.
        (out / HIGHLIGHTS_NAME).unlink()

    transcript_rows, transcript_verdict = _segment_transcripts(manifest, timeline,
                                                               Path(artifact_root))
    transcripts_path: Optional[Path] = None
    if transcript_rows:
        transcripts_path = _write_transcripts(out / TRANSCRIPTS_NAME, transcript_rows)
    elif (out / TRANSCRIPTS_NAME).exists():
        # Same rule as the stale highlights file: a table must not sit next to a transcript
        # round it does not contain.
        (out / TRANSCRIPTS_NAME).unlink()

    doc = prepare_review(
        candidates_path=candidates_path, out_dir=out,
        highlights_path=highlights_path,
        transcripts_path=transcripts_path,
        source_duration=timeline.recorded_seconds,
        live_id=live_id,
        transcript_provenance=transcript_verdict,
        now=now,
    )
    return SessionPackageResult(
        review_json=Path(doc["_paths"]["review_json"]),
        candidates_path=candidates_path,
        highlights_path=highlights_path,
        out_dir=out,
        live_id=live_id,
        session_id=manifest.session_id,
        recorded_seconds=timeline.recorded_seconds,
        cell_seconds=float(cell_seconds),
        cells=len(cells),
        badged_cells=sum(1 for c in cells if c.badges),
        segments=payload["segments"],
        gaps=timeline.uncovered(),
        doc=doc,
        transcript_rows=len(transcript_rows),
        transcript_provenance=transcript_verdict,
        transcripts_path=transcripts_path,
    )


# --- reading a session folder back ------------------------------------------------

@dataclass(frozen=True)
class RecordedSession:
    """One recording folder, in the shape a picker can list it."""

    folder: Path
    room_id: str
    live_id: Optional[str]
    session_id: str
    status: str
    #: Closed segments, i.e. the ones with a place on the session timeline. A row still being
    #: written counts nowhere, because it has no verified end.
    segments: int
    analyzed: int
    recorded_seconds: float
    started_at: Optional[str]
    has_table: bool

    @property
    def review_json(self) -> Path:
        return self.folder / REVIEW_DIRNAME / REVIEW_JSON_NAME

    @property
    def ready(self) -> bool:
        """True when every closed segment has been through the pipeline.

        A table built before that is still a full table -- it simply has no badges for the
        segments that have not been analyzed yet, and says which in its own ``segments`` list.
        """
        return self.segments > 0 and self.analyzed == self.segments


def _session_of(folder: Path) -> Optional[RecordedSession]:
    """One folder as a session, or None when it is not a recording folder we can read."""
    manifest_file = folder / MANIFEST_NAME
    if not manifest_file.exists():
        return None
    try:
        manifest = load_manifest(manifest_file)
    except (ValueError, OSError):
        return None
    timeline = timeline_of(manifest)
    return RecordedSession(
        folder=folder, room_id=manifest.room_id, live_id=manifest.live_id,
        session_id=manifest.session_id, status=manifest.status,
        segments=len(timeline.windows),
        analyzed=sum(1 for row in manifest.segments if row.analysis_status == "analyzed"),
        recorded_seconds=timeline.recorded_seconds, started_at=manifest.started_at,
        has_table=(folder / REVIEW_DIRNAME / REVIEW_JSON_NAME).exists())


def recorded_sessions(where: Path) -> List[RecordedSession]:
    """The recording folders reachable from ``where``, newest session first.

    Read one level deep *including* the folder itself, because a person opens both shapes as a
    project: the workspace that holds ``recordings/``, and the session folder the recorder made
    when they picked it directly. A folder whose manifest cannot be read is skipped rather than
    reported as a broken session -- this list is a picker, not a health check.
    """
    root = Path(where)
    if not root.is_dir():
        return []
    candidates = [root] + sorted(path for path in root.iterdir() if path.is_dir())
    sessions = [session for session in (_session_of(folder) for folder in candidates)
                if session is not None]
    return sorted(sessions, key=lambda s: (s.started_at or "", s.folder.name), reverse=True)


def media_for(session_folder: Path, session_time: Optional[float]
              ) -> Optional[Tuple[Path, float]]:
    """The segment file holding a session second, and where that file starts on the clock.

    ``None`` means no closed segment covers that second -- a gap, or the open tail of a session
    still being written. The player has to say so: showing the neighbouring minute because its
    file was the closest one is how a reviewer ends up cutting a clip they never saw.
    """
    if session_time is None:
        return None
    timeline = timeline_of(load_manifest(Path(session_folder)))
    window = timeline.segment_at(session_time)
    if window is None:
        return None
    return window.path, window.start


def session_series(session_folder: Path,
                   *, bin_seconds: float = PEAK_SECONDS) -> Optional[TimelineSeries]:
    """The session's own danmaku density, on the session clock.

    The M2 timeline files are per segment and on that segment's clock, so a session-wide cell has
    no M2 series to slice -- but the collector's store already carries ``session_time`` for every
    row it wrote. Every bin the recorded media covers is materialized, empty ones included, so a
    quiet minute reads as quiet rather than disappearing from the chart. ``None`` when the session
    has no store: that is the same statement ``danmaku_count_known`` makes in the candidates file.
    """
    folder = Path(session_folder)
    store = SessionDanmakuStore(folder)
    if not store.jsonl_path.exists():
        return None
    timeline = timeline_of(load_manifest(folder))
    rows, _malformed = store.read_rows()
    width = max(float(bin_seconds), 0.001)

    spans: Dict[Tuple[int, float], Tuple[float, int]] = {}
    for window in timeline.windows:
        for position in range(max(1, int(math.ceil(window.length / width - 1e-9)))):
            start = round(window.start + position * width, 3)
            if start >= window.end:
                break
            spans[(window.index, start)] = (round(min(start + width, window.end), 3), 0)
    for row in rows:
        moment = row.get("session_time")
        if moment is None or row.get("payload_kind") not in TEXT_DANMAKU:
            continue
        window = timeline.segment_at(float(moment))
        if window is None:
            continue
        key = (window.index, _quantize(window.start, float(moment), width))
        if key in spans:
            end, count = spans[key]
            spans[key] = (end, count + 1)

    ordered = sorted(spans.items(), key=lambda item: item[0][1])
    return TimelineSeries(
        window_seconds=width,
        bins=[(start, end, count) for (_, start), (end, count) in ordered],
        baseline=None, source_path=str(store.jsonl_path))


# --- the job the pages post ---------------------------------------------------------

class SessionTableJob(Job):
    """Turn one recording session into its review table, off the GUI thread.

    The read is short (a manifest, one JSONL, a handful of JSON artifacts) and the write is
    atomic, so the job exists mainly to keep the window responsive and to put the work on the
    one runner that reports it. A refusal is not retried here: a folder that already holds a
    review round built from a different table raises
    :class:`~app.highlights.review.StaleReviewError` and the page shows that to the person,
    because whose decisions it would overwrite is their call, not the job's.
    """

    name = "session-table"

    def __init__(self, session_folder: Path, artifact_root: Path, *,
                 cell_seconds: float = CELL_SECONDS) -> None:
        self.session_folder = Path(session_folder)
        self.artifact_root = Path(artifact_root)
        self.cell_seconds = float(cell_seconds)

    def run(self, ctx: JobContext) -> SessionPackageResult:
        ctx.progress(0.0, f"reading what was recorded in {self.session_folder.name}")
        result = build_session_package(self.session_folder, self.artifact_root,
                                       cell_seconds=self.cell_seconds)
        ctx.check_cancelled()
        ctx.progress(1.0, result.summary)
        return result
