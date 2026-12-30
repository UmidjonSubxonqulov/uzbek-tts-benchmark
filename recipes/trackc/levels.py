"""`levels`: a descriptive loudness / level audit of a wav folder (README "Loudness", item 4). Numbers only.

    nice -n 10 env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 envs/eval/.venv/bin/python -m recipes.trackc.run levels \
        --wavs experiments/trackc_omnivoice_design/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl \
        --write experiments/trackc/levels/trackc_omnivoice_design_tts_eval.json

Per file (mono = channel mean, at the file's own rate): integrated loudness (ITU-R BS.1770, pyloudnorm, the meter
eval.audio uses for `--lufs`); a clip shorter than one 400 ms gating block or with -inf loudness is counted in
`n_loudness_skipped` (the same rule as eval.audio.loudness_normalize); peak and RMS in dBFS; a file is "clipped"
when more than 0.1 % of its samples are at >= 0.999 full scale. With `--refs` only the ids of that JSONL file are
read (missing wavs are counted); without it every `*.wav` of the folder. Only the `id` field of --refs is read.
It changes nothing and decides nothing: the loudness rule of the scoring is fixed before (README "Loudness").
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, utc_now

CLIP_LEVEL = 0.999
CLIP_FRAC = 0.001
_TMP_RE = re.compile(r"^.+\.tmp\d+\.wav$")


def _ids_of(refs: Path) -> list[str]:
    refs = Path(refs)
    ids: list[str] = []
    for line in refs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if refs.suffix == ".jsonl":
            ids.append(str(json.loads(line)["id"]))
        else:
            ids.append(line.split("\t", 1)[0].strip())
    return ids


def _stat(values: list[float], q: float) -> float | None:
    import numpy as np

    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 3) if values else None


def levels(wavs: Path, refs: Path | None = None, root: Path = REPO_ROOT) -> dict[str, Any]:
    import numpy as np
    import pyloudnorm as pyln
    import soundfile as sf

    from recipes.trackc.common import rel

    wavs = Path(wavs)
    if refs is not None:
        paths = [(uid, wavs / f"{uid}.wav") for uid in _ids_of(Path(refs))]
    else:
        paths = [(p.stem, p) for p in sorted(wavs.glob("*.wav")) if not _TMP_RE.match(p.name)]
    meters: dict[int, Any] = {}
    lufs: list[float] = []
    peaks: list[float] = []
    rms: list[float] = []
    srs: Counter[str] = Counter()
    n = n_missing = n_unusable = n_skipped = n_clipped = n_silent = 0
    for _uid, p in paths:
        if not p.is_file():
            n_missing += 1
            continue
        try:
            data, sr = sf.read(str(p), dtype="float64", always_2d=True)
        except Exception:  # noqa: BLE001 - an unreadable file is counted, not described
            n_unusable += 1
            continue
        n += 1
        srs[str(sr)] += 1
        x = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        if x.size == 0 or not np.isfinite(x).all():
            n_unusable += 1
            continue
        mag = np.abs(x)
        peak = float(mag.max())
        if peak <= 0.0:
            n_silent += 1
            n_skipped += 1
            continue
        peaks.append(20.0 * np.log10(peak))
        rms.append(20.0 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-12)))
        if float(np.mean(mag >= CLIP_LEVEL)) > CLIP_FRAC:
            n_clipped += 1
        if x.size < int(0.4 * sr) + 1:
            n_skipped += 1
            continue
        meter = meters.setdefault(int(sr), pyln.Meter(int(sr)))
        with np.errstate(divide="ignore"):
            loud = float(meter.integrated_loudness(x))
        if not np.isfinite(loud):
            n_skipped += 1
            continue
        lufs.append(loud)
    return {"kind": "trackc_levels", "wavs": rel(wavs, root), "refs": rel(Path(refs), root) if refs else None,
            "n_expected": len(paths), "n": n, "n_missing": n_missing, "n_unusable": n_unusable,
            "sample_rates": dict(srs), "n_loudness": len(lufs), "n_loudness_skipped": n_skipped,
            "n_silent": n_silent, "lufs_median": _stat(lufs, 50), "lufs_p5": _stat(lufs, 5),
            "lufs_p95": _stat(lufs, 95), "peak_dbfs_median": _stat(peaks, 50),
            "peak_dbfs_max": round(max(peaks), 3) if peaks else None, "n_files_clipped": n_clipped,
            "clip_rule": f"> {CLIP_FRAC:.1%} of samples at >= {CLIP_LEVEL} full scale",
            "rms_dbfs_median": _stat(rms, 50), "computed_at": utc_now()}
