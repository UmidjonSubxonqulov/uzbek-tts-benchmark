"""System outputs as judge input: 16 kHz mono float32, with the failure rules of PREREG 4 and fixed padding.

`load_clip(path)` returns a `Clip`:
- `failure` is set (and `wave` is None) for a missing file (`missing`), an unreadable one (`unreadable`), zero
  samples (`empty`), any non-finite sample (`nonfinite`), or the PCM trace of a non-finite output
  (`nonfinite_pcm`, below). PREREG 4: "an empty or non-finite output counts as CER 1.0": no judge runs on such a
  clip; every judge's hypothesis is "" (all deletions, CER 1.0 exactly).
- `synth_failure_clip(uid, path, reason)` is the same for an output the synthesiser declared failed in its
  `synth.json` and did not write (VITS / F5 do this for empty or non-finite audio; eval.score reads it):
  `failure = "synth_failed"`, flag `synth_reason=<reason>` (reason reduced to [a-z0-9_], never text).
- Otherwise `wave` is float32 at 16 kHz. Flags record what was done:
  `downmixed` (multi-channel -> mean), `resampled_from_<sr>` (soxr VHQ, as the synthesis code; D-004 says every
  output is 16 kHz already), `silent` (all samples 0; still transcribed), `padded` (zeros appended up to
  MIN_SECONDS = 0.5 s, identically for every judge: GigaAM's MelSpectrogram needs >= 320 samples and wav2vec2's
  conv stack >= 400), `loudness_normalized` / `loudness_skipped` (only with `lufs=`; off by default, PREREG is silent
  on loudness, see eval/README.md "Decisions to record"), `long` (> 30 s: the navai Whisper judge decodes it with
  the sequential long-form path instead of truncating it to 30 s).
`duration_s` is the length before padding.

`nonfinite_pcm`. A recipe that writes NaN audio to an integer PCM file without checking it leaves no NaN in the file:
soundfile / libsndfile 1.2.2 (clipping conversion) stores every NaN sample as the most negative integer (int16
-32768, read back as exactly -1.0), and soxr spreads one NaN sample of the 22.05 kHz signal to at least ~144
consecutive 16 kHz samples (measured over 1200 lengths and positions; usually 1213-2426). Speech never holds the
negative rail that long (a clipped half wave of a 100 Hz voice lasts < 80 samples), so a run of at least
NAN_RUN_SAMPLES = 128 samples at exactly -1.0 in a PCM file is read as a non-finite output. This is only a guard:
libsndfile builds may differ (another platform could store NaN as 0), so recipes must check `np.isfinite` before
writing and record the id in synth.json (VITS and F5 do; see eval/README.md section 6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import SR

MIN_SECONDS = 0.5
MIN_SAMPLES = int(round(MIN_SECONDS * SR))
WHISPER_MAX_SECONDS = 30.0
NAN_RUN_SAMPLES = 128
FAILURES = ("missing", "unreadable", "empty", "nonfinite", "nonfinite_pcm", "synth_failed")


@dataclass
class Clip:
    uid: str
    path: str
    wave: np.ndarray | None
    duration_s: float
    failure: str | None = None
    flags: list[str] = field(default_factory=list)

    def info(self) -> dict[str, Any]:
        return {"duration_s": round(self.duration_s, 4), "audio_failure": self.failure, "audio_flags": self.flags}


def safe_reason(reason: Any) -> str:
    """A synthesiser's failure reason reduced to a short [a-z0-9_] label (the part before any ':'), so no text or
    character detail from the recipe's message ends up in score rows."""
    head = str(reason if reason is not None else "unknown").split(":", 1)[0].strip().lower()
    label = re.sub(r"[^a-z0-9]+", "_", head).strip("_")[:40]
    return label or "unknown"


def synth_failure_clip(uid: str, path: Path, reason: Any) -> Clip:
    return Clip(uid, str(path), None, 0.0, "synth_failed", [f"synth_reason={safe_reason(reason)}"])


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True in a 1-D boolean array."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0
    edges = np.diff(np.concatenate(([False], m, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max())


def loudness_normalize(wave: np.ndarray, sr: int, lufs: float) -> tuple[np.ndarray, str]:
    """Gain to `lufs` integrated loudness (ITU-R BS.1770, pyloudnorm), no clipping (float input to the judges)."""
    import pyloudnorm as pyln

    if len(wave) < int(0.4 * sr) + 1:
        return wave, "loudness_skipped"            # shorter than one 400 ms gating block
    meter = pyln.Meter(sr)
    with np.errstate(divide="ignore"):
        loud = float(meter.integrated_loudness(wave.astype(np.float64)))
    if not np.isfinite(loud):
        return wave, "loudness_skipped"
    gain = 10.0 ** ((float(lufs) - loud) / 20.0)
    return (wave * gain).astype(np.float32), "loudness_normalized"


def load_clip(path: Path, uid: str | None = None, *, lufs: float | None = None, pad: bool = True) -> Clip:
    import soundfile as sf

    path = Path(path)
    uid = uid if uid is not None else path.stem
    if not path.is_file():
        return Clip(uid, str(path), None, 0.0, "missing")
    try:
        with sf.SoundFile(str(path)) as f:
            sr = int(f.samplerate)
            subtype = str(f.subtype)
            data = f.read(dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - any decoder error is the system's failure to produce a readable file
        return Clip(uid, str(path), None, 0.0, "unreadable")
    flags: list[str] = []
    if data.shape[0] == 0:
        return Clip(uid, str(path), None, 0.0, "empty")
    if not np.all(np.isfinite(data)):
        return Clip(uid, str(path), None, data.shape[0] / float(sr), "nonfinite")
    if subtype.startswith("PCM_"):
        run = max(longest_run(data[:, c] == -1.0) for c in range(data.shape[1]))
        if run >= NAN_RUN_SAMPLES:
            return Clip(uid, str(path), None, data.shape[0] / float(sr), "nonfinite_pcm",
                        [f"negative_rail_run={run}"])
    if data.shape[1] > 1:
        wave = data.mean(axis=1).astype(np.float32)
        flags.append("downmixed")
    else:
        wave = np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if sr != SR:
        import soxr

        wave = soxr.resample(wave, sr, SR, quality="VHQ").astype(np.float32)
        flags.append(f"resampled_from_{sr}")
        if wave.shape[0] == 0:
            return Clip(uid, str(path), None, 0.0, "empty", flags)
    duration = wave.shape[0] / float(SR)
    if not np.any(wave):
        flags.append("silent")
    elif lufs is not None:
        wave, flag = loudness_normalize(wave, SR, lufs)
        flags.append(flag)
    if duration > WHISPER_MAX_SECONDS:
        flags.append("long")
    if pad and wave.shape[0] < MIN_SAMPLES:
        wave = np.concatenate([wave, np.zeros(MIN_SAMPLES - wave.shape[0], dtype=np.float32)])
        flags.append("padded")
    return Clip(uid, str(path), wave, duration, None, flags)
