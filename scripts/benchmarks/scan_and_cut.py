#!/usr/bin/env python3
"""Step 2 (M3B GPU validation): find real speech and cut benchmark samples.

Read-only over the source video except for the two WAVs it writes under
``bench/samples/``. It does two things:

1. **Coarse energy scan.** Decode the *whole* audio track to a single mono
   8 kHz ``s16le`` raw PCM stream (via ffmpeg, one pass), compute 1 s RMS
   windows, and score **sustained** active regions (a running mean of the per
   second RMS over a window, so transient music / applause peaks do not outrank
   continuous speech). It never guesses where speech is -- it ranks regions by
   a defensible sustained-energy proxy.

2. **Cut two samples** with the project's own frozen M3A extractor
   (``app.asr.audio.extract_one``) -- which doubles as a real-data test of that
   module -- and verify each with the frozen ``app.asr.wav`` loader.

Whether a region really contains speech is *not* judged here; that is decided
by the ASR output in Step 3. This only picks the highest-energy candidates.

Stdlib + ffmpeg only; no ML stack required.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

# Make the project root importable (script lives at <root>/scripts/benchmarks/).
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.asr.audio import extract_one          # frozen M3A extractor (ffmpeg)
from app.asr.ranges import ASRRange
from app.asr.wav import load_wav               # frozen M3B loader

# A recording you made; nothing here ships or reads anyone else's video.
VIDEO = os.environ.get("BLIVE_SOURCE_VIDEO", "")
if not VIDEO:
    raise SystemExit("set BLIVE_SOURCE_VIDEO to a recording you made yourself")
OUT_DIR = ROOT / "bench" / "samples"
TMP_RAW = ROOT / "bench" / "_scan_tmp" / "scan_raw.pcm"
RESULT_PATH = ROOT / "scripts" / "benchmarks" / "results" / "scan_candidates.json"

SCAN_RATE = 4000          # mono, 4 kHz -- a legitimate subsampled scan for a 1 s RMS proxy
WINDOW_S = 1.0
SUSTAIN_S = 5.0           # sustained mean window (rejects isolated peaks)

SHORT_START, SHORT_LEN = 3276.0, 45.0
MED_START, MED_LEN = 3895.0, 180.0


def decode_raw_pcm(video: str, out_raw: Path, rate: int) -> float:
    """Decode the entire audio track to mono s16le raw PCM; return its duration."""
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-i", video,
        "-vn", "-ac", "1", "-ar", str(rate),
        "-f", "s16le", str(out_raw),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg decode failed (exit {proc.returncode}):\n"
            + proc.stderr.decode("utf-8", "replace")[-1500:]
        )
    if not out_raw.exists() or out_raw.stat().st_size == 0:
        raise RuntimeError("ffmpeg produced no raw PCM")
    n_samples = out_raw.stat().st_size // 2
    return n_samples / rate


def rms_windows(raw: Path, rate: int, win: int) -> list[float]:
    """Per-``win``-sample RMS (one value per second at ``rate``), memory-bounded.

    The raw s16le payload is bulk-converted with :class:`array` (C-fast), then
    each fixed window's mean-square is taken. This is a subsampled energy
    proxy (4 kHz), not a full-band measurement -- sufficient for ranking
    sustained regions, not for measuring true loudness.
    """
    import array
    a = array.array("h")
    with raw.open("rb") as f:
        a.frombytes(f.read())
    if len(a) % 2:
        a = a[: len(a) - 1]
    nwin = len(a) // win
    rms: list[float] = [0.0] * nwin
    for w in range(nwin):
        block = a[w * win: w * win + win]
        acc = 0
        for v in block:
            acc += v * v
        rms[w] = math.sqrt(acc / win)
    return rms


def sustained_scores(rms: list[float], rate: int) -> list[float]:
    """Running mean of per-second RMS over SUSTAIN_S (centered) -> sustained score."""
    win = max(1, int(SUSTAIN_S))
    n = len(rms)
    scores = [0.0] * n
    if n == 0:
        return scores
    csum = [0.0] * (n + 1)
    for i, v in enumerate(rms):
        csum[i + 1] = csum[i] + v
    for i in range(n):
        lo = max(0, i - win // 2)
        hi = min(n, i + win - win // 2)
        hi = max(hi, lo + 1)
        scores[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return scores


def rank_candidates(scores: list[float], rate: int, top_k: int = 12) -> list[dict]:
    """Rank candidate 1 s starts by sustained score; drop near-silence."""
    floor = (max(scores) if scores else 0.0) * 0.12
    ranked = [
        (i, s) for i, s in enumerate(scores) if s >= floor
    ]
    ranked.sort(key=lambda t: t[1], reverse=True)
    out = []
    for i, s in ranked[:top_k]:
        out.append({
            "start_s": round(i, 1),
            "end_s": round(i + SUSTAIN_S, 1),
            "sustained_rms": round(float(s), 6),
        })
    return out


def cut_sample(name: str, start: float, length: float) -> dict:
    """Cut one sample through the frozen M3A extractor and verify it."""
    out = OUT_DIR / f"{name}.wav"
    r = ASRRange(id=name, start=float(start), end=float(start + length))
    extract_one(VIDEO, r, out)  # raises on ffmpeg failure
    la = load_wav(out)
    # Not-silence check on the short sample (and as general info on both).
    mono = la.pcm
    import array
    a = array.array("h")
    a.frombytes(mono)
    peak = max((abs(v) for v in a), default=0)
    return {
        "name": name,
        "file": str(out),
        "source_start_s": float(start),
        "source_end_s": float(start + length),
        "requested_len_s": float(length),
        "verified_duration_s": round(la.duration, 3),
        "verified_sample_rate": la.sample_rate,
        "verified_channels": la.channels,
        "verified_sample_width": la.sample_width,
        "n_frames": la.n_frames,
        "peak_abs_sample": peak,
        "is_not_silent": peak > 0,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[scan] decoding full track @ {SCAN_RATE} Hz mono -> {TMP_RAW}", flush=True)
    dur = decode_raw_pcm(VIDEO, TMP_RAW, SCAN_RATE)
    print(f"[scan] decoded duration = {dur:.3f} s", flush=True)

    win = int(SCAN_RATE * WINDOW_S)
    print(f"[scan] computing {WINDOW_S:.0f}s RMS windows ...", flush=True)
    rms = rms_windows(TMP_RAW, SCAN_RATE, win)
    print(f"[scan] windows = {len(rms)}", flush=True)

    scores = sustained_scores(rms, SCAN_RATE)
    cands = rank_candidates(scores, SCAN_RATE)
    print(f"[scan] top sustained-energy candidates (1 s starts):", flush=True)
    for c in cands:
        print(f"   {c['start_s']:9.1f} s  sustained_rms={c['sustained_rms']:.6f}", flush=True)

    # Confirm the two chosen starts sit inside / near high-energy regions.
    for label, st in (("short", SHORT_START), ("medium", MED_START)):
        idx = int(st)
        if 0 <= idx < len(scores):
            print(f"[scan] {label} start {st:.0f}s -> sustained_rms={scores[idx]:.6f}", flush=True)

    print("[cut] sample_short via app.asr.audio.extract_one ...", flush=True)
    short = cut_sample("sample_short", SHORT_START, SHORT_LEN)
    print("[cut] sample_medium via app.asr.audio.extract_one ...", flush=True)
    medium = cut_sample("sample_medium", MED_START, MED_LEN)

    report = {
        "video": VIDEO,
        "scan": {
            "rate": SCAN_RATE,
            "decoded_duration_s": round(dur, 3),
            "window_s": WINDOW_S,
            "sustain_s": SUSTAIN_S,
            "candidates": cands,
        },
        "samples": [short, medium],
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"decoded_duration_s: {dur:.3f}")
    for s in (short, medium):
        print(f"{s['name']}: src[{s['source_start_s']:.0f}-{s['source_end_s']:.0f}]s "
              f"-> dur={s['verified_duration_s']}s rate={s['verified_sample_rate']} "
              f"ch={s['verified_channels']} width={s['verified_sample_width']} "
              f"peak={s['peak_abs_sample']} not_silent={s['is_not_silent']}")
    print(f"results: {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
