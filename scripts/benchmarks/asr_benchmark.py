#!/usr/bin/env python3
"""Step 3 (M3B GPU validation): time Qwen3-ASR on the cut speech samples.

Loads the real Qwen3-ASR model (local checkpoint) onto the GPU **once**, then
transcribes the two benchmark WAVs cut in Step 2 and records:

* model load wall time + peak GPU memory (allocated / reserved);
* per-sample transcribe wall time after a warm-up pass;
* **real-time factor** (RTF = audio seconds / wall seconds) -- the headline
  number for "does this fit a live-clip budget";
* the actual transcription text + detected language, which *also* proves the
  Step-2 samples contain real, transcribable speech (not just high energy).

Runs under the dedicated ML venv (``.venv-asr``); the plain project env does not
need torch. Writes a JSON report under ``scripts/benchmarks/results/``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Make the project root importable (script lives at <root>/scripts/benchmarks/).
ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.asr.backend import AudioRef
from app.asr.qwen_backend import Qwen3ASRBackend

# The checkpoint is not part of this repository; point this at your own copy.
MODEL_ID = os.environ.get("BLIVE_ASR_MODEL", "")
if not MODEL_ID:
    raise SystemExit("set BLIVE_ASR_MODEL to your own Qwen3-ASR checkpoint folder")
SAMPLES = [
    ("sample_short", ROOT / "bench" / "samples" / "sample_short.wav"),
    ("sample_medium", ROOT / "bench" / "samples" / "sample_medium.wav"),
]
RESULT_PATH = ROOT / "scripts" / "benchmarks" / "results" / "asr_bench.json"


def gpu_mb() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6, 1),
    }


def main() -> int:
    import torch

    print(f"[bench] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'}",
          flush=True)
    print(f"[bench] model={MODEL_ID}", flush=True)

    # Build AudioRefs + matching ASRRange index entries from each WAV's own
    # duration so the benchmark is self-contained (no asr_ranges.json needed).
    # The backend maps AudioRef -> WAV via (round(start,3), round(end,3)), so the
    # range's start/end must equal the AudioRef's after that rounding.
    from app.asr.wav import load_wav
    from app.asr.ranges import ASRRange
    refs = []
    ranges = []
    for name, path in SAMPLES:
        la = load_wav(path)
        end = round(la.duration, 3)
        refs.append((name, path, la, AudioRef(source=str(path), start=0.0, end=end)))
        ranges.append(ASRRange(id=name, start=0.0, end=end))

    backend = Qwen3ASRBackend(
        ROOT, "bench",
        model=MODEL_ID,
        audio_dir=ROOT / "bench" / "samples",
        ranges=ranges,
        device="cuda" if torch.cuda.is_available() else "cpu",
        # model default is do_sample=False (greedy) -> already deterministic;
        # max_new_tokens defaults to 2048, a safe cap for the 180 s clip.
    )

    # --- model load (timed) -------------------------------------------------
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    processor, model = backend._load()
    load_s = time.perf_counter() - t0
    print(f"[bench] model load wall = {load_s:.2f} s", flush=True)
    mem_after_load = gpu_mb()

    # Build AudioRefs that match each WAV's own duration (already done above).
    def transcribe_timed(name: str, ref: AudioRef) -> dict:
        t0 = time.perf_counter()
        raw = backend.transcribe(ref)
        wall = time.perf_counter() - t0
        norm = backend.normalize(raw)
        audio_s = ref.end - ref.start
        rtf = (wall / audio_s) if audio_s > 0 else 0.0
        text = raw.get("transcription", "")
        return {
            "name": name,
            "audio_s": round(audio_s, 3),
            "wall_s": round(wall, 3),
            "rtf": round(rtf, 4),
            "language": raw.get("language"),
            "n_norm_segments": len(norm),
            "text_len_chars": len(text),
            "text": text,
        }

    # --- warm-up (compile / CUDA kernel cache; not counted) -----------------
    print("[bench] warm-up on sample_short (not counted) ...", flush=True)
    _, _, _, warm_ref = refs[0]
    backend.transcribe(warm_ref)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    print("[bench] warm-up done", flush=True)

    # --- measured runs ------------------------------------------------------
    results = []
    for name, path, la, ref in refs:
        print(f"[bench] transcribing {name} ({la.duration:.1f} s audio) ...", flush=True)
        r = transcribe_timed(name, ref)
        results.append(r)
        print(f"[bench]   wall={r['wall_s']}s rtf={r['rtf']} lang={r['language']} "
              f"chars={r['text_len_chars']}", flush=True)
        print(f"[bench]   text[{name}] = {r['text']!r}", flush=True)

    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "model": MODEL_ID,
        "dtype": "float16" if str(model.dtype).startswith("torch.float16") else str(model.dtype),
        "load_wall_s": round(load_s, 3),
        "gpu_after_load": mem_after_load,
        "gpu_final": gpu_mb(),
        "samples": results,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ASR BENCHMARK SUMMARY ===")
    print(f"device: {report['device']}  dtype: {report['dtype']}")
    print(f"model load: {load_s:.2f} s  peak_alloc={mem_after_load.get('max_allocated_mb')} MB")
    for r in results:
        print(f"{r['name']}: audio={r['audio_s']}s wall={r['wall_s']}s RTF={r['rtf']} "
              f"lang={r['language']}")
        print(f"   {r['text'][:160]!r}")
    print(f"results: {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
