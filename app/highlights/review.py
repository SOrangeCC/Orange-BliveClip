"""M4 manual-first review workflow.

M4's deterministic score is machine pre-ranking plus evidence; the human is the
final judge. This module keeps the two judgements separate: ``machine`` fields
are copied from the M4/M2 artifacts and never rewritten, while ``review`` fields
are written by the reviewer and never invented by the machine.

Workflow
--------
    candidates.json + transcripts.jsonl (+ highlights.json)
        |  prepare_review()
        v
    review.json  (machine evidence + empty review fields)  +  review.md
        |  human edits review.json
        |  apply_review()
        v
    reviewed_highlights.json  (selected items only, ordered by human priority)

ReviewAdapter is the seam a future LLM reviewer is expected to plug into: it
operates on the same normalized review item and returns the same ReviewResult.
Only ManualReviewAdapter exists today -- no model, no API, no call.

Transcript text is range-level: one ASR segment covers a whole silence-delimited
range, so many candidates legitimately share a single transcript source. Because
of that the text is stored **once** in ``transcript_sources`` and each item only
carries a ``transcript_ref`` to it -- see :func:`transcript_identity`. Ids are
derived from the source-range identity (never random), ordered chronologically,
and stable across reruns of the same inputs.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..storage import fsutil
from .scorer import _transcript_in_range

SCHEMA_VERSION = "1.2"
MODE_MANUAL = "manual"

# review.json 1.0 embedded the full transcript in every item. It is not
# reinterpreted: the reviewer regenerates the package, which carries the human
# decisions across, and apply-review then works on the current schema.
LEGACY_SCHEMA_VERSION = "1.0"

# 1.1 -> 1.2 only adds the optional human-adjusted interval (``review.window``).
# A 1.1 package has no such edit to lose, so it stays valid as-is.
SUPPORTED_SCHEMA_VERSIONS = ("1.1", SCHEMA_VERSION)

INTERVAL_MACHINE = "machine"
INTERVAL_HUMAN_ADJUSTED = "human_adjusted"

REVIEW_STATUSES = ("unreviewed", "selected", "maybe", "rejected")
SELECTED = "selected"

TRANSCRIPT_GRANULARITY = "range-level"
CANONICAL_TIMEBASE = "stream_relative_seconds"
ALIGNMENT_UNVERIFIED_PARTIAL = "unverified_partial"

# Vocabulary used by M6's transcript classifier; ``absent`` is what this module
# records when no segment overlaps a candidate.
TRANSCRIPT_PROVENANCES = ("absent", "placeholder", "mixed", "synthetic", "model",
                          "unknown")

REVIEW_JSON_NAME = "review.json"
REVIEW_MD_NAME = "review.md"
REVIEWED_JSON_NAME = "reviewed_highlights.json"

SEPARATOR = "-" * 60


class ReviewError(ValueError):
    """Raised for malformed or stale review input. Never auto-repaired."""


class StaleReviewError(ReviewError):
    """The review package no longer matches the candidate source it was built from."""


# --- identity ---------------------------------------------------------------

def sha256_file(path: Optional[Path]) -> Optional[str]:
    """Content fingerprint of ``path``, or None when there is no such file."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def candidate_id_of(cand: Dict[str, Any]) -> str:
    """Stable candidate identity derived from its timing.

    M2 windows are unique by (start, end) in practice; the check that guards a
    collision lives in :func:`build_items`, because a collision means the
    candidate file changed shape and the reviewer must know.
    """
    return f'{float(cand["start"]):.3f}-{float(cand["end"]):.3f}'


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_clock(seconds: float) -> str:
    """Stream-relative seconds as HH:MM:SS, the form a reviewer scans."""
    total = int(round(float(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# --- adapter interface ------------------------------------------------------

def normalize_window(raw: Optional[Any]) -> Optional[Dict[str, Any]]:
    """Validate a human-adjusted interval and return the form stored in review.json.

    The machine candidate window is never rewritten: an edit lives beside it, in
    ``review.window``, so regeneration, carry-over and stale detection keep
    working on the original candidate identity.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ReviewError("review.window must be an object or null")
    try:
        start = float(raw["start"])
        end = float(raw["end"])
    except (KeyError, TypeError, ValueError):
        raise ReviewError("review.window needs numeric 'start' and 'end'") from None
    if start < 0:
        raise ReviewError(f"review.window start is negative: {start}")
    if end <= start:
        raise ReviewError(f"review.window end {end} is not after start {start}")
    edited_at = raw.get("edited_at")
    return {"start": round(start, 3), "end": round(end, 3),
            "edited_at": edited_at if isinstance(edited_at, str) else None}


def effective_interval(item: Dict[str, Any]) -> Dict[str, Any]:
    """The interval to cut: the human window when set, otherwise the machine one.

    Both are always reported so a consumer can tell an edited window from the
    machine candidate without guessing.
    """
    cand = item["candidate"]
    machine_start = float(cand["start"])
    machine_end = float(cand["end"])
    window = normalize_window((item.get("review") or {}).get("window"))
    if window is None:
        return {
            "start": machine_start,
            "end": machine_end,
            "duration": float(cand["duration"]),
            "machine_start": machine_start,
            "machine_end": machine_end,
            "interval_source": INTERVAL_MACHINE,
            "edited_at": None,
        }
    return {
        "start": window["start"],
        "end": window["end"],
        "duration": round(window["end"] - window["start"], 3),
        "machine_start": machine_start,
        "machine_end": machine_end,
        "interval_source": INTERVAL_HUMAN_ADJUSTED,
        "edited_at": window["edited_at"],
    }


@dataclass(frozen=True)
class ReviewResult:
    """Normalized verdict for one review item, from any reviewer implementation."""

    status: str
    priority: Optional[int] = None
    notes: str = ""
    window: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.status not in REVIEW_STATUSES:
            raise ReviewError(f"unknown review status: {self.status!r}")
        if self.priority is not None and (not isinstance(self.priority, int)
                                          or isinstance(self.priority, bool)
                                          or self.priority < 1):
            raise ReviewError(f"review priority must be a positive int or null, "
                              f"got {self.priority!r}")
        object.__setattr__(self, "window", normalize_window(self.window))

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "status": self.status,
            "priority": self.priority,
            "notes": self.notes,
        }
        # Absent unless the reviewer actually moved the window, so an untouched
        # package keeps the plain 1.1 review block shape.
        if self.window is not None:
            out["window"] = dict(self.window)
        return out

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "ReviewResult":
        if not isinstance(raw, dict):
            raise ReviewError(f"review block must be an object, got {type(raw).__name__}")
        try:
            status = raw["status"]
        except KeyError:
            raise ReviewError("review block is missing 'status'") from None
        return ReviewResult(
            status=status,
            priority=raw.get("priority"),
            notes=raw.get("notes", "") or "",
            window=raw.get("window"),
        )


class ReviewAdapter(ABC):
    """Contract every reviewer (human or, later, model) implements.

    ``review`` receives one normalized review item -- the same structure written
    to review.json -- and returns a ReviewResult. An adapter must not mutate the
    item and must not touch its ``machine`` block.
    """

    name: str = "abstract"

    @abstractmethod
    def review(self, item: Dict[str, Any]) -> ReviewResult:
        raise NotImplementedError


class ManualReviewAdapter(ReviewAdapter):
    """Default reviewer: the verdict already written by the human in review.json."""

    name = MODE_MANUAL

    def review(self, item: Dict[str, Any]) -> ReviewResult:
        return ReviewResult.from_dict(item.get("review") or {"status": "unreviewed"})


def build_review_adapter(name: str = MODE_MANUAL) -> ReviewAdapter:
    """Resolve a reviewer name. ``manual`` is the only implementation."""
    if name == MODE_MANUAL:
        return ManualReviewAdapter()
    raise ValueError(f"unknown review adapter: {name!r} (only 'manual' is implemented)")


def detect_provenance(transcripts_path: Optional[Path]) -> str:
    """Classify transcript text with M6's own classifier when the layout allows.

    ``processed/<live_id>/transcripts.jsonl`` is the project's standard layout, so
    the root and live id are readable from the path. Anything else is reported as
    ``unknown`` rather than guessed at. The import is local because M6 already
    imports M4.
    """
    if not transcripts_path:
        return "absent"
    path = Path(transcripts_path)
    if not path.exists():
        raise ReviewError(f"transcript file not found: {path}")
    if path.parent.parent.name != "processed":
        return "unknown"
    from ..pipeline.stages import StageContext, transcript_provenance
    ctx = StageContext(root=path.parent.parent.parent, live_id=path.parent.name,
                       selected=())
    return transcript_provenance(ctx)


# --- item construction ------------------------------------------------------

def _overlapping_segments(start: float, end: float,
                          segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Segments that touch [start, end], using the scorer's own overlap rule."""
    hit = []
    for seg in segments:
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", 0.0))
        if seg_end < start or seg_start > end:
            continue
        if seg.get("text"):
            hit.append(seg)
    return hit


def _danmaku_evidence(cand: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "burst_score": round(float(cand.get("score", 0.0)), 4),
        "peak_count": int(cand.get("peak_count", 0)),
        "peak_ratio": round(float(cand.get("peak_ratio", 0.0)), 4),
        "total_count": int(cand.get("total_count", 0)),
    }


def _source_ranges(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The ASR ranges that contributed text, in transcript-file order."""
    return [
        {
            "range_id": seg.get("range_id"),
            "start": round(float(seg.get("start", 0.0)), 3),
            "end": round(float(seg.get("end", 0.0)), 3),
        }
        for seg in hits
    ]


def transcript_identity(provenance: str, ranges: List[Dict[str, Any]]) -> Tuple:
    """Deterministic key for one transcript source.

    Identity comes from the ASR source relationship -- the exact ordered set of
    ranges that produced the text -- plus provenance, so two different ranges
    holding accidentally identical text stay separate sources. It is derived, not
    random, so the same source yields the same ``transcript_id`` on every rerun.
    """
    return (
        provenance,
        tuple((r.get("range_id"), r.get("start"), r.get("end")) for r in ranges),
    )


def _source_order(source: Dict[str, Any]) -> Tuple:
    """Stable transcript ordering: by source range in stream time, then by ids.

    Chronological rather than first-candidate-appearance order, so the ids do not
    move when the machine ranking changes and the transcript section of review.md
    can be read top-to-bottom as the timeline of the stream.
    """
    ranges = source["source_ranges"]
    first = ranges[0]["start"] if ranges else float("inf")
    last = max((r["end"] for r in ranges), default=0.0)
    return (first, last, tuple(str(r["range_id"]) for r in ranges),
            str(source["provenance"]))


def _transcript_source_fields(machine_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Machine text stats, recorded once per source instead of once per item."""
    if machine_row is None:
        return {}
    breakdown = machine_row.get("score_breakdown") or {}
    return {
        "word_count": int(machine_row.get("word_count", 0)),
        "unique_word_count": int(machine_row.get("unique_word_count", 0)),
        "machine_density": round(float(breakdown.get("transcript", 0.0)), 4),
        "machine_concentration": round(float(breakdown.get("concentration", 0.0)), 4),
    }


def _transcript_reference(available: bool,
                          key: Optional[Tuple]) -> Dict[str, Any]:
    """Item-level evidence: a pointer, never the text itself.

    §10 of the review contract: an uncovered candidate says ``unavailable`` and
    gets no reference, and no empty transcript record is created for it.
    """
    if not available:
        return {"available": False, "provenance": "absent", "transcript_ref": None}
    return {"available": True, "transcript_ref": key}


def build_items(
    candidates: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    machine_rows: Optional[List[Dict[str, Any]]],
    provenance: str,
    source_duration: Optional[float],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]],
               Dict[str, Any]]:
    """Split candidates into reviewable items, exclusions and transcript sources.

    Returns ``(items, excluded, transcript_sources, stats)``. Items are ordered by
    machine rank ascending, falling back to the M2 burst score when no M4 run
    exists; that order is presentation only and says nothing about human priority.
    Sources are ordered by their source range, so the transcript sections read in
    stream time regardless of candidate rank.
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    if machine_rows:
        for row in machine_rows:
            by_id[candidate_id_of(row)] = row

    sources: Dict[Tuple, Dict[str, Any]] = {}
    items: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for cand in candidates:
        cid = candidate_id_of(cand)
        if cid in seen_ids:
            raise ReviewError(f"duplicate candidate id {cid!r} in the candidate source")
        seen_ids.add(cid)
        row = by_id.get(cid)
        start = float(cand["start"])
        end = float(cand["end"])
        within = True if source_duration is None else start < float(source_duration)
        hits = _overlapping_segments(start, end, segments)
        # Keep the scorer's own concatenation so the stored text is the text that
        # produced the machine evidence.
        text = _transcript_in_range(start, end, segments) if hits else None
        key: Optional[Tuple] = None
        if text:
            key = transcript_identity(provenance, _source_ranges(hits))
            source = sources.get(key)
            if source is None:
                sources[key] = {
                    "transcript_id": None,   # assigned after ordering
                    "provenance": provenance,
                    "granularity": TRANSCRIPT_GRANULARITY,
                    "source_ranges": _source_ranges(hits),
                    "text": text,
                    **_transcript_source_fields(row),
                }
        base = {
            "candidate_id": cid,
            "candidate": {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(float(cand["duration"]), 3),
            },
            "machine": {
                "rank": row.get("rank") if row else None,
                "score": round(float(row["score_breakdown"]["total"]), 4)
                         if row and row.get("score_breakdown") else None,
                "rank_source": "m4_highlights" if row else "m2_burst_score",
                "score_breakdown": row.get("score_breakdown") if row else None,
            },
            "evidence": {
                "danmaku": _danmaku_evidence(cand),
                "transcript": _transcript_reference(bool(text), key),
            },
            "media": {
                "within_source": within,
                "source_duration": (round(float(source_duration), 3)
                                    if source_duration is not None else None),
            },
        }
        if within:
            items.append(base)
        else:
            excluded.append({
                "candidate_id": cid,
                "start": base["candidate"]["start"],
                "end": base["candidate"]["end"],
                "reason": "beyond_source_end",
                "machine_rank": base["machine"]["rank"],
            })

    items.sort(key=lambda it: (
        it["machine"]["rank"] if it["machine"]["rank"] is not None
        else float("inf"),
        -it["evidence"]["danmaku"]["burst_score"],
        it["candidate"]["start"],
    ))
    for index, item in enumerate(items, start=1):
        item["review_id"] = f"R{index:03d}"
        item["review"] = ReviewResult(status="unreviewed").to_dict()
        items[index - 1] = {
            "review_id": item["review_id"],
            "candidate_id": item["candidate_id"],
            **{k: v for k, v in item.items()
               if k not in ("review_id", "candidate_id")},
        }

    ordered = sorted(sources.values(), key=_source_order)
    source_list: List[Dict[str, Any]] = []
    ids_by_key: Dict[Tuple, str] = {}
    for index, source in enumerate(ordered, start=1):
        source["transcript_id"] = f"T{index:03d}"
        ids_by_key[transcript_identity(source["provenance"],
                                       source["source_ranges"])] = source["transcript_id"]
        source_list.append(source)
    for item in items:
        ref = item["evidence"]["transcript"].get("transcript_ref")
        if ref is not None:
            item["evidence"]["transcript"]["transcript_ref"] = ids_by_key[ref]

    stats = {
        "total_candidates": len(candidates),
        "review_items": len(items),
        "excluded_beyond_source_end": len(excluded),
        "transcript_backed": sum(1 for it in items
                                 if it["evidence"]["transcript"]["available"]),
        "transcript_unavailable": sum(1 for it in items
                                      if not it["evidence"]["transcript"]["available"]),
        "transcript_sources": len(source_list),
    }
    return items, excluded, source_list, stats


# --- document assembly ------------------------------------------------------

def review_paths(out_dir: Path) -> Dict[str, Path]:
    out = Path(out_dir)
    return {
        "review_json": out / REVIEW_JSON_NAME,
        "review_md": out / REVIEW_MD_NAME,
        "reviewed_json": out / REVIEWED_JSON_NAME,
    }


def _source_block(candidates_path: Path, transcripts_path: Optional[Path],
                  highlights_path: Optional[Path], live_id: str) -> Dict[str, Any]:
    return {
        "live_id": live_id,
        "candidates": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "transcripts": str(transcripts_path) if transcripts_path else None,
        "transcripts_sha256": sha256_file(transcripts_path),
        "highlights": str(highlights_path) if highlights_path else None,
        "highlights_sha256": sha256_file(highlights_path),
    }


def _timebase_block(source_duration: Optional[float],
                    stream_duration: Optional[float]) -> Dict[str, Any]:
    coverage = None
    if source_duration and stream_duration:
        coverage = round(min(1.0, float(source_duration) / float(stream_duration)), 4)
    return {
        "canonical": CANONICAL_TIMEBASE,
        "offset_seconds": None,
        "alignment": ALIGNMENT_UNVERIFIED_PARTIAL,
        "source_duration": (round(float(source_duration), 3)
                            if source_duration is not None else None),
        "stream_duration": (round(float(stream_duration), 3)
                            if stream_duration is not None else None),
        "coverage_ratio": coverage,
        "note": ("Candidate and transcript times are stream-relative seconds. "
                 "No stream/file offset has been established, so nothing here is "
                 "synchronized finer than the ASR source range."),
    }


def load_existing_review(review_json_path: Path) -> Optional[Dict[str, Any]]:
    path = Path(review_json_path)
    if not path.exists():
        return None
    doc = fsutil.read_json_dict(path)
    return doc or None


def carry_over_reviews(new_items: List[Dict[str, Any]],
                       existing: Dict[str, Any]) -> int:
    """Copy human review blocks across a regeneration, matched by candidate id.

    The caller has already confirmed the candidate fingerprint is unchanged, so
    ids refer to the same windows; anything unknown to the reviewer is reset.
    The whole human block moves, including an edited ``window`` -- which stays
    attached to the same candidate id because the machine window is untouched.
    """
    previous = {it["candidate_id"]: it.get("review") for it in existing.get("items", [])}
    carried = 0
    for item in new_items:
        raw = previous.get(item["candidate_id"])
        if raw is None:
            continue
        result = ReviewResult.from_dict(raw)
        item["review"] = result.to_dict()
        carried += 1
    return carried


def prepare_review(*, candidates_path: Path, out_dir: Path,
                   transcripts_path: Optional[Path] = None,
                   highlights_path: Optional[Path] = None,
                   source_duration: Optional[float] = None,
                   live_id: Optional[str] = None,
                   transcript_provenance: Optional[str] = None,
                   now: Optional[str] = None) -> Dict[str, Any]:
    """Build (or refresh) the manual review package in ``out_dir``.

    Regenerating with an unchanged candidate file preserves the reviewer's
    status/priority/notes; a changed candidate file raises StaleReviewError
    instead of quietly reusing verdicts written for different windows.
    """
    candidates_path = Path(candidates_path)
    obj = fsutil.read_json_dict(candidates_path)
    candidates = obj.get("candidates", [])
    if not candidates:
        raise ReviewError(f"no candidates found in {candidates_path}")

    segments = read_jsonl(Path(transcripts_path)) if transcripts_path else []
    machine_rows = None
    if highlights_path:
        machine_rows = fsutil.read_json_dict(Path(highlights_path)).get("candidates", [])

    if transcript_provenance is None:
        transcript_provenance = "absent" if not segments else "unknown"

    items, excluded, transcript_sources, stats = build_items(
        candidates, segments, machine_rows, transcript_provenance, source_duration)

    paths = review_paths(Path(out_dir))
    existing = load_existing_review(paths["review_json"])
    carried = 0
    fingerprint = sha256_file(candidates_path)
    if existing is not None:
        old_fp = ((existing.get("source") or {}).get("candidates_sha256"))
        if old_fp != fingerprint:
            raise StaleReviewError(
                f"{paths['review_json']} was generated from a different candidate "
                f"file (fingerprint {old_fp!r} != {fingerprint!r}); move or delete it "
                f"to start a new review round")
        carried = carry_over_reviews(items, existing)

    doc = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE_MANUAL,
        "generated_at": now or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": _source_block(candidates_path, transcripts_path, highlights_path,
                                live_id or str(obj.get("live_id", ""))),
        "timebase": _timebase_block(source_duration, obj.get("stream_duration")),
        "transcript_granularity": TRANSCRIPT_GRANULARITY,
        "summary": {**stats, "review_decisions_carried_over": carried,
                    "transcript_provenance": transcript_provenance},
        "status_values": list(REVIEW_STATUSES),
        "transcript_sources": transcript_sources,
        "items": items,
        "excluded": excluded,
    }

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fsutil.write_json(paths["review_json"], doc)
    fsutil.atomic_write_text(paths["review_md"], render_markdown(doc))
    doc["_paths"] = {k: str(v) for k, v in paths.items()}
    return doc


# --- markdown ---------------------------------------------------------------

def _range_label(ranges: List[Dict[str, Any]]) -> str:
    return ", ".join(f'{r["range_id"]} {r["start"]:.1f}-{r["end"]:.1f}s'
                     for r in ranges) or "unknown"


def _source_usage(doc: Dict[str, Any]) -> Dict[str, List[str]]:
    """transcript_id -> review_ids that reference it, in item (machine-rank) order."""
    usage: Dict[str, List[str]] = {}
    for item in doc["items"]:
        ref = item["evidence"]["transcript"].get("transcript_ref")
        if ref:
            usage.setdefault(ref, []).append(item["review_id"])
    return usage


def _count(n: int, word: str) -> str:
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


def _md_transcript_section(doc: Dict[str, Any]) -> List[str]:
    sources = doc.get("transcript_sources") or []
    if not sources:
        return []
    usage = _source_usage(doc)
    shared_by = sum(len(v) for v in usage.values())
    lines = [
        SEPARATOR,
        "# Transcript sources",
        "",
        f'{_count(len(sources), "unique ASR transcript")} serve '
        f'{_count(shared_by, "candidate")} -- each is printed in full exactly once, '
        "in source-range (stream time) order, and referenced by id below.",
        "",
    ]
    for source in sources:
        tid = source["transcript_id"]
        users = usage.get(tid, [])
        lines += [
            SEPARATOR,
            f'## Transcript {tid}',
            "",
            f'Source range:   {_range_label(source["source_ranges"])}',
            f'Provenance:     {source["provenance"]}',
            f'Granularity:    {source["granularity"]} -- this text covers the entire '
            f'source range above, not any single candidate window inside it',
        ]
        if "word_count" in source:
            lines.append(f'Machine text stats: {source["word_count"]} units, '
                         f'{source.get("unique_word_count", 0)} unique, '
                         f'density {source.get("machine_density", 0.0)}, '
                         f'concentration {source.get("machine_concentration", 0.0)}')
        lines += [
            f'Used by:        {_count(len(users), "candidate")} '
            f'({", ".join(users) if users else "none in this package"})',
            "",
            # One blockquote per paragraph, never sliced: breaking Chinese text at
            # a fixed character count cuts sentences in half and slows the reader.
            f'> {(source.get("text") or "").strip()}',
            "",
        ]
    return lines


def _md_item(item: Dict[str, Any], sources: Dict[str, Dict[str, Any]],
             usage: Dict[str, List[str]]) -> List[str]:
    ev = item["evidence"]
    tx = ev["transcript"]
    dm = ev["danmaku"]
    machine = item["machine"]
    cand = item["candidate"]
    window = (item.get("review") or {}).get("window")
    lines = [
        SEPARATOR,
        f'## {item["review_id"]}   {format_clock(cand["start"])} -> '
        f'{format_clock(cand["end"])}   ({cand["duration"]:.0f} s)',
        "",
        f'Candidate:    {item["candidate_id"]}',
        f'Machine window: {cand["start"]:.1f} -> {cand["end"]:.1f} s '
        f'(stream-relative, {cand["duration"]:.1f} s)',
    ]
    if window:
        lines.append(
            f'Human window: {window["start"]:.3f} -> {window["end"]:.3f} s '
            f'({window["end"] - window["start"]:.1f} s, edited '
            f'{window.get("edited_at") or "time unknown"}) -- this is what M5 cuts; '
            f'the machine window above is kept unchanged')
    lines += [
        f'Machine rank: {machine["rank"] if machine["rank"] is not None else "n/a"}'
        f'   (order source: {machine["rank_source"]})',
        f'Machine score: {machine["score"] if machine["score"] is not None else "n/a"}',
        "",
        f'Danmaku:      burst {dm["burst_score"]:.4f}   peak {dm["peak_count"]} '
        f'(x{dm["peak_ratio"]:.2f})   total {dm["total_count"]}',
    ]
    ref = tx.get("transcript_ref")
    if ref:
        source = sources[ref]
        shared = len(usage.get(ref, []))
        lines += [
            f'Transcript:   {ref} ({source["provenance"]}, shared by '
            f'{_count(shared, "candidate")}) -- full text is in '
            f'"Transcript sources" above',
            f'ASR source range: {_range_label(source["source_ranges"])}',
            f'Transcript granularity: {source["granularity"]} -- the text covers the '
            f'whole ASR range above, not only the candidate window',
        ]
        other = [u for u in usage.get(ref, []) if u != item["review_id"]]
        if other:
            lines.append(f'Also shared with: {", ".join(other)}')
    else:
        lines.append("Transcript:   unavailable")
    lines += [
        "",
        "Human decision: [ ] unreviewed   [ ] selected   [ ] maybe   [ ] rejected",
        "Human priority: ____   (1 = highest; independent of machine rank)",
        "Human notes:    ______________________________",
        "",
    ]
    return lines


def render_markdown(doc: Dict[str, Any]) -> str:
    s = doc["summary"]
    tb = doc["timebase"]
    sources = {src["transcript_id"]: src
               for src in doc.get("transcript_sources") or []}
    usage = _source_usage(doc)
    n_sources = len(doc.get("transcript_sources") or [])
    lines = [
        "# M4 manual review",
        "",
        f'Live: {doc["source"]["live_id"]}    Schema: {doc["schema_version"]}    '
        f'Mode: {doc["mode"]}',
        f'Generated: {doc["generated_at"]}',
        "",
        "Machine rank and score are evidence, not a verdict. Read the transcript, "
        "decide what actually happened, then set decision/priority/notes.",
        "",
        "How to use this file:",
        "",
        "1. Edit the machine-readable copy, review.json -- the `review` block of an item.",
        "2. `status` is one of: " + ", ".join(REVIEW_STATUSES) + ".",
        "3. `priority` is an integer, 1 = highest, or null. It is independent of "
        "machine rank: a rank-30 window may be priority 1.",
        "4. `transcript_sources` is read-only evidence. Only `review` is edited.",
        "5. `window` is optional: a human-adjusted interval (`start`, `end`, "
        "`edited_at`) that overrides the machine candidate window for the cut. The "
        "machine window itself is never overwritten.",
        "6. Finish with `apply-review`, which writes reviewed_highlights.json for M5.",
        "",
        f'Candidates: {s["total_candidates"]} total, {s["review_items"]} reviewable, '
        f'{s["excluded_beyond_source_end"]} beyond the available video, '
        f'{s["transcript_backed"]} with ASR text, '
        f'{s["transcript_unavailable"]} without.',
        f'Transcript sources: {n_sources} unique ASR ranges back those '
        f'{s["transcript_backed"]} candidates, so each transcript is printed once '
        f'and referenced by id.',
        f'Transcript provenance: {s["transcript_provenance"]}. '
        f'Granularity: {doc["transcript_granularity"]}.',
        f'Timebase: {tb["canonical"]}, offset_seconds={_json_null(tb["offset_seconds"])}, '
        f'alignment={tb["alignment"]}, '
        f'available video = {_json_null(tb["source_duration"])} s of a '
        f'{_json_null(tb["stream_duration"])} s stream.',
        "",
        "Ordering: transcripts are listed by source range in stream time; candidates "
        "are listed in machine-rank order for convenience only.",
        "",
    ]
    lines += _md_transcript_section(doc)
    lines += [
        SEPARATOR,
        "# Review candidates",
        "",
    ]
    for item in doc["items"]:
        lines += _md_item(item, sources, usage)
    if doc.get("excluded"):
        lines += [
            SEPARATOR,
            "## Not reviewable",
            "",
            f'{len(doc["excluded"])} candidate windows start after the end of the '
            f'available video file, so no clip could be cut from them:',
            "",
        ]
        for ex in doc["excluded"]:
            lines.append(f'- {ex["candidate_id"]}  (machine rank '
                         f'{_json_null(ex["machine_rank"])})')
    lines.append(SEPARATOR)
    return "\n".join(lines) + "\n"


def _json_null(value: Any) -> str:
    return "null" if value is None else str(value)


# --- apply ------------------------------------------------------------------

def _validate_transcript_sources(doc: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]],
                                                                List[str]]:
    """Check the shared evidence table; returns (id -> source, errors).

    Identity is re-derived rather than trusted from the file: two sources built
    from the same ranges and provenance would mean the reviewer's text was
    duplicated, which is what the deduplicated schema exists to prevent.
    """
    errors: List[str] = []
    sources: Dict[str, Dict[str, Any]] = {}
    seen_keys: Dict[Tuple, str] = {}
    for src in doc.get("transcript_sources") or []:
        tid = src.get("transcript_id")
        if not tid:
            errors.append("transcript source is missing transcript_id")
            continue
        if tid in sources:
            errors.append(f"duplicate transcript_id {tid!r}")
            continue
        provenance = src.get("provenance")
        if provenance not in TRANSCRIPT_PROVENANCES:
            errors.append(f"{tid}: unknown transcript provenance {provenance!r}")
        if not (src.get("text") or "").strip():
            errors.append(f"{tid}: transcript source carries no text")
        key = transcript_identity(str(provenance), src.get("source_ranges") or [])
        if key in seen_keys:
            errors.append(f"{tid}: same source ranges as {seen_keys[key]!r}; "
                          f"a transcript must be stored once")
        else:
            seen_keys[key] = tid
        sources[tid] = src
    return sources, errors


def _resolve_transcript(item: Dict[str, Any],
                        sources: Dict[str, Dict[str, Any]]) -> List[str]:
    """Validate one item's reference and swap in a text-free evidence summary.

    The reviewer never edits transcript evidence, so a broken reference is a
    malformed package and reported, not repaired.
    """
    errors: List[str] = []
    evidence = item.get("evidence")
    if not isinstance(evidence, dict):
        return [f'{item.get("candidate_id")}: evidence block is missing']
    tx = evidence.get("transcript")
    if not isinstance(tx, dict):
        return [f'{item.get("candidate_id")}: evidence.transcript is missing']
    if tx.get("text") is not None:
        return [f'{item.get("candidate_id")}: transcript text is embedded in the item; '
                f'this schema stores it once in transcript_sources']
    if tx.get("transcript_ref") is None:
        if tx.get("available"):
            errors.append(f'{item.get("candidate_id")}: available transcript has no '
                          f'transcript_ref')
        return errors
    tid = tx["transcript_ref"]
    source = sources.get(tid)
    if source is None:
        errors.append(f'{item.get("candidate_id")}: transcript_ref {tid!r} is not a '
                      f'known transcript source')
        return errors
    if not tx.get("available"):
        errors.append(f'{item.get("candidate_id")}: marked unavailable but references '
                      f'{tid!r}')
    summary = {
        "available": True,
        "transcript_ref": tid,
        "provenance": source.get("provenance"),
        "granularity": source.get("granularity"),
        "source_ranges": source.get("source_ranges") or [],
    }
    for field in ("word_count", "unique_word_count", "machine_density",
                  "machine_concentration"):
        if field in source:
            summary[field] = source[field]
    summary["text_in"] = "review.json:transcript_sources"
    item["evidence"]["transcript"] = summary
    return errors


def _validate_item(item: Dict[str, Any], seen_ids: set, seen_priority: set,
                   source_duration: Optional[float] = None) -> List[str]:
    errors: List[str] = []
    cid = item.get("candidate_id")
    rid = item.get("review_id")
    if not cid or not rid:
        errors.append("item is missing review_id or candidate_id")
        return errors
    if cid in seen_ids:
        errors.append(f"duplicate candidate_id {cid!r}")
    seen_ids.add(cid)

    cand = item.get("candidate") or {}
    try:
        start, end, duration = (float(cand["start"]), float(cand["end"]),
                                float(cand["duration"]))
    except (KeyError, TypeError, ValueError):
        errors.append(f"{cid}: candidate timing is missing or not numeric")
        return errors
    if end <= start:
        errors.append(f"{cid}: candidate end {end} is not after start {start}")
    if abs(duration - (end - start)) > 0.01:
        errors.append(f"{cid}: duration {duration} does not match end-start")

    try:
        result = ReviewResult.from_dict(item.get("review") or {})
    except ReviewError as e:
        errors.append(f"{cid}: {e}")
        return errors
    if result.status == SELECTED:
        if result.priority is None:
            errors.append(f"{cid}: selected items need a human priority to be ordered")
        if item.get("media", {}).get("within_source") is False:
            errors.append(f"{cid}: selected but starts after the available video ends")
    if result.window is not None and source_duration is not None:
        if result.window["end"] > source_duration:
            errors.append(f'{cid}: human window ends at {result.window["end"]}, '
                          f'beyond the available video ({source_duration} s)')
    if result.priority is not None:
        if result.priority in seen_priority:
            errors.append(f"duplicate human priority {result.priority}")
        seen_priority.add(result.priority)
    return errors


def apply_review(review_path: Path, *, candidates_path: Optional[Path] = None,
                 out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Validate a completed review.json and emit reviewed_highlights.json.

    Machine fields are copied, never recalculated. Invalid or stale input raises
    ReviewError; nothing is silently repaired.
    """
    review_path = Path(review_path)
    doc = fsutil.read_json_dict(review_path)
    version = doc.get("schema_version")
    if version == LEGACY_SCHEMA_VERSION:
        raise ReviewError(
            f"review.json uses schema {LEGACY_SCHEMA_VERSION}, which embeds the full "
            f"transcript in every item; run prepare-review on this --out-dir to "
            f"regenerate it as schema {SCHEMA_VERSION} (existing status/priority/notes "
            f"are carried over)")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ReviewError(f"unsupported schema_version {version!r} "
                          f"(expected one of {', '.join(SUPPORTED_SCHEMA_VERSIONS)})")
    if doc.get("mode") != MODE_MANUAL:
        raise ReviewError(f"unsupported review mode {doc.get('mode')!r}")
    if candidates_path is not None:
        expected = (doc.get("source") or {}).get("candidates_sha256")
        actual = sha256_file(Path(candidates_path))
        if expected != actual:
            raise StaleReviewError(
                f"review.json was written for a different candidate file "
                f"({expected!r} != {actual!r})")

    items = doc.get("items")
    if not isinstance(items, list):
        raise ReviewError("review.json has no items list")

    seen_ids: set = set()
    seen_priority: set = set()
    source_duration = (doc.get("timebase") or {}).get("source_duration")
    sources, errors = _validate_transcript_sources(doc)
    for item in items:
        if not isinstance(item, dict):
            errors.append("item is not an object")
            continue
        if not item.get("candidate_id"):
            errors.append("item is missing review_id or candidate_id")
            continue
        errors += _validate_item(item, seen_ids, seen_priority, source_duration)
        errors += _resolve_transcript(item, sources)

    known = {it["candidate_id"]: it for it in items if it.get("candidate_id")}
    if candidates_path is not None:
        source_ids = {candidate_id_of(c)
                      for c in fsutil.read_json_dict(Path(candidates_path))
                                .get("candidates", [])}
        for cid in sorted(set(known) - source_ids):
            errors.append(f"{cid}: not present in the candidate source")

    excluded_ids = {ex.get("candidate_id") for ex in doc.get("excluded", [])}
    for cid in sorted(excluded_ids & set(known)):
        errors.append(f"{cid}: appears both as reviewable and excluded")

    if errors:
        raise ReviewError("review.json is not applicable:\n- " + "\n- ".join(errors))

    adapter = build_review_adapter(MODE_MANUAL)
    selected = []
    for item in items:
        verdict = adapter.review(item)
        if verdict.status != SELECTED:
            continue
        interval = effective_interval(item)
        selected.append({
            "review_id": item["review_id"],
            "candidate_id": item["candidate_id"],
            "start": interval["start"],
            "end": interval["end"],
            "duration": interval["duration"],
            "interval_source": interval["interval_source"],
            "machine_start": interval["machine_start"],
            "machine_end": interval["machine_end"],
            "edited_at": interval["edited_at"],
            "human_priority": verdict.priority,
            "human_status": verdict.status,
            "human_notes": verdict.notes,
            "machine_rank": item["machine"]["rank"],
            "machine_score": item["machine"]["score"],
            "evidence": item["evidence"],
            "source": doc["source"],
            "timebase": doc["timebase"],
        })
    selected.sort(key=lambda row: (row["human_priority"], row["candidate_id"]))

    counts = {status: 0 for status in REVIEW_STATUSES}
    for item in items:
        counts[(item.get("review") or {}).get("status", "unreviewed")] += 1

    result = {
        "schema_version": version,
        "mode": MODE_MANUAL,
        "live_id": doc["source"]["live_id"],
        "review_file": str(review_path),
        "summary": {
            "reviewed_items": len(items),
            "selected": counts[SELECTED],
            "maybe": counts["maybe"],
            "rejected": counts["rejected"],
            "unreviewed": counts["unreviewed"],
            "human_adjusted_intervals": sum(
                1 for row in selected
                if row["interval_source"] == INTERVAL_HUMAN_ADJUSTED),
        },
        "timebase": doc["timebase"],
        "items": selected,
    }

    out_path = Path(out_path) if out_path else (
        review_path.parent / REVIEWED_JSON_NAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fsutil.write_json(out_path, result)
    result["_reviewed_path"] = str(out_path)
    return result
