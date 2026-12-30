"""WORLD-based PREREG 5.4 metrics of eval.metrics54 (FeruzaSpeech test only): MCD-DTW, log-F0 RMSE, V/UV error.

One synthesised utterance is compared with the processed ground-truth recording of the same id. Both sides go
through the same analysis (`world_features`), decision W1 (eval/README.md section 7):

    x  = wave.astype(float64) * 32768                                  # int16 scale, as ESPnet / VERSA
    f0, t = pyworld.harvest(x, 16000, f0_floor=71.0, f0_ceil=800.0, frame_period=5.0)
    sp = pyworld.cheaptrick(x, f0, t, 16000, fft_size=1024)             # WORLD's own fft size for a 71 Hz floor
    mc = pysptk.sp2mc(sp, order=24, alpha=0.42)                        # (T, 25); c0 = mc[:, 0] is not used

No VAD and no trimming: the frames of both files are aligned by an EXACT dynamic time warping (`dtw`) over the
mel-cepstra c1..c24 (c0, the gain term, is excluded, so the loudness of a system does not enter; Kubichek 1993):
local cost c[a, b] = ||X_a - Y_b||_2 (float64), steps (1, 0), (0, 1), (1, 1) with unit weights, start (0, 0), end
(N-1, M-1). This is fastdtw's objective solved exactly (no radius approximation). The accumulated cost D is filled
one row at a time (`dtw_cost_matrix_rows`):

    D[0, :] = cumsum(c[0, :])
    i >= 1:  a[0] = D[i-1, 0];  a[j] = min(D[i-1, j], D[i-1, j-1])
             S = cumsum(c[i, :]);  S_prev = [0, S[:-1]];  D[i, :] = S + minimum.accumulate(a - S_prev)

and the path walks back from (N-1, M-1): at i = 0 left, at j = 0 up, otherwise the predecessor with the smallest
D, ties broken diagonal > up > left. `dtw` keeps only two rows of D and stores that step choice per cell as one
uint8 (N x M bytes; `backtrack(dtw_cost_matrix_rows(...))`, the full float64 D, is the reference it equals and is
used by the tests only). An utterance pair with N * M > MAX_DTW_CELLS (64 M cells = 64 MB of steps, about 4-5 s per
pair on one core; 40 s x 40 s, or a 20 s FeruzaSpeech test recording against an 80 s output, at 5 ms: a T s clip has
200 T + 1 frames) gets null values and the flag `too_long_for_dtw`.

Per utterance on the path P (`compare`), decisions W1 / W2:
- `mcd_db = MCD_CONST * mean_P c[a, b]`, MCD_CONST = 10 / ln 10 * sqrt(2) dB per unit cepstral distance;
- `logf0_rmse = sqrt(mean over pairs voiced on both sides of (ln f0_syn[a] - ln f0_gt[b])^2)`, also in cents
  (CENTS = 1200 / ln 2); null with the flag `no_voiced_overlap` when no pair is voiced on both sides;
- `vuv_error` = share of path pairs whose voicing (f0 > 0) differs;
- the sums for pooled corpus values: `n_path`, `sum_dist`, `n_both_voiced`, `sum_sq_dlogf0`, `n_vuv_mismatch`, and
  `n_frames` [N, M], `n_voiced` [syn, gt].
An exception from the WORLD / SPTK backend on one utterance gives null values and the flag
`world_error=<ExceptionClassName>` (no message text).

The numbers are not directly comparable with ESPnet / VERSA MCD (those include c0, use fastdtw and other frame
settings). The backend (`Backend`: harvest, cheaptrick, sp2mc, versions) is injectable for tests; the default one
imports pyworld and pysptk lazily. Module import is standard library + numpy only (spawned pool workers stay light).
"""

from __future__ import annotations

import importlib
import math
import signal
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

SR = 16000
MCD_CONST = 10.0 / math.log(10.0) * math.sqrt(2.0)      # 6.141851463713754 dB per unit Euclidean distance
CENTS = 1200.0 / math.log(2.0)                          # 1731.2340490667560 cents per natural-log unit
MAX_DTW_CELLS = 64_000_000                              # uint8 steps: 64 MB per pair (see `dtw`)
DTW_DESCRIPTION = "exact; steps (1,0),(0,1),(1,1); unit weights; euclidean on c1..c24; ties diag>up>left"
VALUE_FIELDS = ("mcd_db", "logf0_rmse", "logf0_rmse_cents", "vuv_error")
COUNT_FIELDS = ("n_frames", "n_path", "n_both_voiced", "n_vuv_mismatch", "n_voiced", "sum_dist", "sum_sq_dlogf0")
DEFAULT_BACKEND = "eval.metrics54_world:default_backend"


@dataclass(frozen=True)
class WorldSettings:
    """Analysis settings of the WORLD unit (recorded in config.json; a rerun with other settings is refused)."""

    sr: int = SR
    f0_floor: float = 71.0
    f0_ceil: float = 800.0
    frame_period_ms: float = 5.0
    fft_size: int = 1024
    mcep_order: int = 24
    mcep_alpha: float = 0.42
    exclude_c0: bool = True
    int16_scale: float = 32768.0
    f0_estimator: str = "harvest"
    envelope: str = "cheaptrick"
    mcep: str = "pysptk.sp2mc"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WorldSettings":
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in names})


def unit_settings(s: WorldSettings | None = None, max_cells: int = MAX_DTW_CELLS) -> dict[str, Any]:
    """The `world` unit settings as written into config.json."""
    return {**(s or WorldSettings()).to_dict(), "max_dtw_cells": int(max_cells), "dtw": DTW_DESCRIPTION}


# --------------------------------------------------------------------------------------------- backend

@dataclass(frozen=True)
class Backend:
    """The three analysis calls and the library versions; `default_backend()` binds pyworld / pysptk."""

    harvest: Callable[..., Any]
    cheaptrick: Callable[..., Any]
    sp2mc: Callable[..., Any]
    versions: Callable[[], dict[str, Any]]
    fft_size_for: Callable[[int, float], int] | None = None


def default_backend() -> Backend:
    import pyworld
    import pysptk

    def versions() -> dict[str, Any]:
        import scipy

        return {"pyworld": getattr(pyworld, "__version__", "?"), "pysptk": getattr(pysptk, "__version__", "?"),
                "numpy": np.__version__, "scipy": scipy.__version__}

    return Backend(harvest=pyworld.harvest, cheaptrick=pyworld.cheaptrick, sp2mc=pysptk.sp2mc, versions=versions,
                   fft_size_for=pyworld.get_cheaptrick_fft_size)


_BACKENDS: dict[str, Backend] = {}


def resolve_ref(ref: str) -> Any:
    """`"package.module:attr"` -> the attribute (used to pass functions to spawned processes by name)."""
    mod, _, attr = str(ref).partition(":")
    if not mod or not attr:
        raise ValueError(f"expected 'module:attribute', got {ref!r}")
    return getattr(importlib.import_module(mod), attr)


def backend_from_ref(ref: str = DEFAULT_BACKEND) -> Backend:
    """The backend built by the factory `ref`, cached per process."""
    if ref not in _BACKENDS:
        _BACKENDS[ref] = resolve_ref(ref)()
    return _BACKENDS[ref]


def world_features(wave: np.ndarray, s: WorldSettings, backend: Backend) -> tuple[np.ndarray, np.ndarray]:
    """(f0 (T,), mel-cepstrum (T, order + 1)) of a 16 kHz float waveform, both float64 (see the module docstring)."""
    if backend.fft_size_for is not None:
        want = int(backend.fft_size_for(s.sr, s.f0_floor))
        if want != s.fft_size:
            raise ValueError(f"CheapTrick fft size for {s.f0_floor} Hz at {s.sr} Hz is {want}, settings say "
                             f"{s.fft_size}")
    x = np.ascontiguousarray(np.asarray(wave, dtype=np.float64) * s.int16_scale)
    f0, t = backend.harvest(x, s.sr, f0_floor=s.f0_floor, f0_ceil=s.f0_ceil, frame_period=s.frame_period_ms)
    f0 = np.ascontiguousarray(f0, dtype=np.float64)
    sp = backend.cheaptrick(x, f0, np.ascontiguousarray(t, dtype=np.float64), s.sr, fft_size=s.fft_size)
    mc = np.asarray(backend.sp2mc(np.ascontiguousarray(sp, dtype=np.float64), order=s.mcep_order,
                                  alpha=s.mcep_alpha), dtype=np.float64)
    if mc.ndim != 2 or mc.shape[0] != f0.shape[0] or mc.shape[1] != s.mcep_order + 1:
        raise ValueError(f"feature shapes do not match: f0 {f0.shape}, mcep {mc.shape}")
    return f0, mc


# --------------------------------------------------------------------------------------------- DTW

def _row_cost(X: np.ndarray, Y: np.ndarray, i: int) -> np.ndarray:
    d = Y - X[i]
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def dtw_cost_matrix_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(N, M) accumulated cost D of the exact DTW of X (N, d) against Y (M, d) (recurrence in the module docstring).

    Reference implementation (8 bytes per cell); the metric uses `dtw`, which gives the same values and path."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError(f"X and Y must be (N, d) and (M, d), got {X.shape} and {Y.shape}")
    n, m = X.shape[0], Y.shape[0]
    if n == 0 or m == 0:
        raise ValueError("empty feature sequence")
    D = np.empty((n, m), dtype=np.float64)
    D[0] = np.cumsum(_row_cost(X, Y, 0))
    a = np.empty(m, dtype=np.float64)
    s_prev = np.empty(m, dtype=np.float64)
    for i in range(1, n):
        prev = D[i - 1]
        a[0] = prev[0]
        if m > 1:
            np.minimum(prev[1:], prev[:-1], out=a[1:])
        s = np.cumsum(_row_cost(X, Y, i))
        s_prev[0] = 0.0
        s_prev[1:] = s[:-1]
        D[i] = s + np.minimum.accumulate(a - s_prev)
    return D


def backtrack(D: np.ndarray) -> np.ndarray:
    """(K, 2) int64 path from (0, 0) to (N-1, M-1) through D; ties diagonal > up > left."""
    i, j = D.shape[0] - 1, D.shape[1] - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            diag, up, left = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
            if diag <= up and diag <= left:
                i, j = i - 1, j - 1
            elif up <= left:
                i -= 1
            else:
                j -= 1
        path.append((i, j))
    return np.asarray(path[::-1], dtype=np.int64)


STEP_DIAG, STEP_UP, STEP_LEFT = 0, 1, 2


def dtw(X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray]:
    """(accumulated cost D[N-1, M-1], path (K, 2)) of the exact DTW of X against Y.

    Same recurrence, values and path as `backtrack(dtw_cost_matrix_rows(X, Y))`, but only two rows of D (float64)
    and an (N, M) uint8 matrix of backtracking steps are kept: each step is decided from exactly the D values
    `backtrack` compares (D[i-1, j-1], D[i-1, j], D[i, j-1]; ties diagonal > up > left), so the path is identical,
    at one byte per cell instead of eight (a 20 s recording against a 45 s output: 36 MB, not 288 MB)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError(f"X and Y must be (N, d) and (M, d), got {X.shape} and {Y.shape}")
    n, m = X.shape[0], Y.shape[0]
    if n == 0 or m == 0:
        raise ValueError("empty feature sequence")
    steps = np.empty((n, m), dtype=np.uint8)
    steps[0, :] = STEP_LEFT
    prev = np.cumsum(_row_cost(X, Y, 0))
    a = np.empty(m, dtype=np.float64)
    s_prev = np.empty(m, dtype=np.float64)
    for i in range(1, n):
        a[0] = prev[0]
        if m > 1:
            np.minimum(prev[1:], prev[:-1], out=a[1:])
        s = np.cumsum(_row_cost(X, Y, i))
        s_prev[0] = 0.0
        s_prev[1:] = s[:-1]
        cur = s + np.minimum.accumulate(a - s_prev)
        row = steps[i]
        row[0] = STEP_UP
        if m > 1:
            diag, up, left = prev[:-1], prev[1:], cur[:-1]
            is_diag = (diag <= up) & (diag <= left)
            row[1:] = np.where(is_diag, STEP_DIAG, np.where(up <= left, STEP_UP, STEP_LEFT))
        prev = cur
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        step = steps[i, j] if i > 0 and j > 0 else (STEP_LEFT if i == 0 else STEP_UP)
        if step == STEP_DIAG:
            i, j = i - 1, j - 1
        elif step == STEP_UP:
            i -= 1
        else:
            j -= 1
        path.append((i, j))
    return float(prev[-1]), np.asarray(path[::-1], dtype=np.int64)


def path_cost(X: np.ndarray, Y: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Local costs ||X_a - Y_b|| along a path (recomputed exactly)."""
    d = np.asarray(X, dtype=np.float64)[path[:, 0]] - np.asarray(Y, dtype=np.float64)[path[:, 1]]
    return np.sqrt(np.einsum("ij,ij->i", d, d))


# --------------------------------------------------------------------------------------------- comparison

def null_values(flags: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {k: None for k in VALUE_FIELDS + COUNT_FIELDS}
    out.update(extra)
    out["flags"] = list(flags or [])
    return out


def compare(f0_s: np.ndarray, mc_s: np.ndarray, f0_g: np.ndarray, mc_g: np.ndarray, s: WorldSettings | None = None,
            max_cells: int = MAX_DTW_CELLS) -> dict[str, Any]:
    """Row values of one synthesised (s) / ground-truth (g) pair from their WORLD features (module docstring)."""
    s = s or WorldSettings()
    f0_s = np.asarray(f0_s, dtype=np.float64)
    f0_g = np.asarray(f0_g, dtype=np.float64)
    X = np.asarray(mc_s, dtype=np.float64)
    Y = np.asarray(mc_g, dtype=np.float64)
    if s.exclude_c0:
        X, Y = X[:, 1:], Y[:, 1:]
    n, m = int(X.shape[0]), int(Y.shape[0])
    base = {"n_frames": [n, m], "n_voiced": [int(np.count_nonzero(f0_s > 0)), int(np.count_nonzero(f0_g > 0))]}
    if n * m > int(max_cells):
        return null_values(["too_long_for_dtw"], **base)
    if n == 0 or m == 0:
        return null_values(["no_frames"], **base)
    _, path = dtw(X, Y)
    a, b = path[:, 0], path[:, 1]
    dist = path_cost(X, Y, path)
    n_path = int(path.shape[0])
    sum_dist = float(dist.sum())
    vs, vg = f0_s[a] > 0, f0_g[b] > 0
    both = vs & vg
    n_both = int(np.count_nonzero(both))
    n_mis = int(np.count_nonzero(vs != vg))
    flags: list[str] = []
    if n_both:
        dl = np.log(f0_s[a][both]) - np.log(f0_g[b][both])
        ssq = float(np.dot(dl, dl))
        rmse: float | None = math.sqrt(ssq / n_both)
        cents: float | None = CENTS * rmse
    else:
        ssq, rmse, cents = 0.0, None, None
        flags.append("no_voiced_overlap")
    return {"mcd_db": MCD_CONST * sum_dist / n_path, "logf0_rmse": rmse, "logf0_rmse_cents": cents,
            "vuv_error": n_mis / n_path, **base, "n_path": n_path, "n_both_voiced": n_both,
            "n_vuv_mismatch": n_mis, "sum_dist": sum_dist, "sum_sq_dlogf0": ssq, "flags": flags}


def compare_waves(syn: np.ndarray, gt: np.ndarray, s: WorldSettings, backend: Backend,
                  max_cells: int = MAX_DTW_CELLS) -> dict[str, Any]:
    """`compare` on two waveforms; a backend exception gives null values and `world_error=<Class>`."""
    try:
        f0_s, mc_s = world_features(syn, s, backend)
        f0_g, mc_g = world_features(gt, s, backend)
    except Exception as e:  # noqa: BLE001 - one odd utterance must not stop the unit; it is flagged and counted
        return null_values([f"world_error={type(e).__name__}"])
    return compare(f0_s, mc_s, f0_g, mc_g, s, max_cells)


# --------------------------------------------------------------------------------------------- workers

def world_worker_init() -> None:
    """Initializer of the spawned WORLD pool: ignore SIGTERM (the main process saves and shuts the pool down)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def pair_task(task: tuple[str, str, str, float | None, dict[str, Any], str, int]) -> dict[str, Any]:
    """One (id, syn path, gt path, lufs, settings dict, backend ref, max cells) -> row values; runs in a pool worker
    (or in-process with --workers 0). Both wavs are read here with eval.audio.load_clip (16 kHz, no padding)."""
    from eval.audio import load_clip

    uid, syn_path, gt_path, lufs, settings, backend_ref, max_cells = task
    syn = load_clip(syn_path, uid, lufs=lufs, pad=False)
    gt = load_clip(gt_path, uid, lufs=lufs, pad=False)
    if syn.failure or gt.failure or syn.wave is None or gt.wave is None:
        # the main process only sends ids whose audio it has read; a file that changed meanwhile is flagged
        return null_values([f"audio_changed={syn.failure or gt.failure}"])
    return compare_waves(syn.wave, gt.wave, WorldSettings.from_dict(settings), backend_from_ref(backend_ref),
                         int(max_cells))
