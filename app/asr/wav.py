"""WAV loading adapter for the ASR stage (M3B).

A thin, stdlib-only bridge between the on-disk audio M3A writes
(``processed/<live_id>/audio/<range_id>.wav``, PCM s16le / 16 kHz / mono) and
anything that wants to *consume the samples* -- today the reference
:class:`~app.asr.reference_backend.ReferenceWavBackend`, later a real ASR engine.

Design notes
------------
* **Model-agnostic.** This module knows nothing about :class:`ASRBackend`; it
  only turns a WAV file into a :class:`LoadedAudio` (raw interleaved PCM) and,
  on request, a list of mono float samples in ``[-1.0, 1.0]``.
* **Stdlib only.** Decoding is done with the :mod:`wave` module. M3A emits
  ``pcm_s16le`` (16-bit little-endian PCM); :func:`to_mono_float` accepts that
  width and rejects anything else, so the adapter's contract matches exactly
  what the pipeline produces.
* **Failure is a raised exception.** A missing file raises ``FileNotFoundError``
  and a corrupt / non-WAVE file raises ``wave.Error`` / ``EOFError``. Callers in
  the pipeline (the frozen ``run_asr``) already catch per-range exceptions and
  record an ``error`` status, so this plugs straight into the resume pattern.
"""

from __future__ import annotations

import array
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class LoadedAudio:
    """A decoded WAV file: metadata plus the raw interleaved PCM payload.

    ``pcm`` is the raw bytes exactly as stored in the ``data`` chunk (signed
    little-endian, interleaved across channels). ``sample_width`` is in bytes
    per sample (2 == 16-bit PCM).
    """

    path: Path
    sample_rate: int
    channels: int
    sample_width: int
    n_frames: int
    pcm: bytes

    @property
    def duration(self) -> float:
        """Audio duration in seconds (0.0 if the file has no samples)."""
        if self.sample_rate <= 0:
            return 0.0
        return self.n_frames / self.sample_rate


def load_wav(path) -> LoadedAudio:
    """Open a WAV file and return its metadata + raw PCM payload.

    Validates the RIFF/WAVE header (via :mod:`wave`). A missing file raises
    ``FileNotFoundError``; a corrupt or non-WAVE file raises ``wave.Error`` or
    ``EOFError``.
    """
    path = Path(path)
    with wave.open(str(path), "rb") as w:
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        sample_width = w.getsampwidth()
        n_frames = w.getnframes()
        pcm = w.readframes(n_frames)
    return LoadedAudio(
        path=path,
        sample_rate=int(sample_rate),
        channels=int(channels),
        sample_width=int(sample_width),
        n_frames=int(n_frames),
        pcm=pcm,
    )


def to_mono_float(la: LoadedAudio) -> List[float]:
    """Decode a 16-bit PCM WAV into mono float samples in ``[-1.0, 1.0]``.

    Multi-channel input is mixed down by averaging the channels per sample.
    Only 16-bit PCM (``sample_width == 2``) is supported -- the M3A
    ``pcm_s16le`` contract -- and the bytes are interpreted as little-endian
    (native on the x86/ARM targets this pipeline runs on). Anything else
    raises :class:`ValueError` so a mismatched artifact is loud, not silent.
    """
    if la.sample_width != 2:
        raise ValueError(
            f"unsupported sample width {la.sample_width} bytes; "
            "only 16-bit PCM (2) is supported"
        )
    samples = array.array("h")  # signed 16-bit, native (little-endian) byte order
    samples.frombytes(la.pcm)

    channels = max(1, la.channels)
    n = len(samples) // channels
    out: List[float] = []
    if channels == 1:
        for v in samples:
            out.append(v / 32768.0)
    else:
        for k in range(n):
            acc = 0
            for c in range(channels):
                acc += samples[k * channels + c]
            out.append((acc / channels) / 32768.0)
    return out
