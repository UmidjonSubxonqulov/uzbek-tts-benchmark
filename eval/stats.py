# Copied from the authors' CTC ASR code base: src/eval/stats.py
#   source sha256: 30303a20eac30d1b4325fffdfaa70de40b9a6a73168c4809eb950e82d9c3a5de
# Unchanged apart from this provenance header (PREREG v1.0 section 5.2): every byte after the line
# '# --- end of provenance header ---' is the source file. The docstrings speak of WER; the maths is unit-agnostic
# and is used here for corpus CER (character errors / reference characters). Thin wrappers for the PREREG 5.3
# decision rules live in eval/decision.py, not here. tests/test_eval_stats.py checks the sha256 of the body.
# --- end of provenance header ---
"""Paired bootstrap, Holm correction and the H1–H3 decision rules of stage 8 (PLAN.md P8.4, P8.4a; D-036).

Pure numpy (no scipy), so the statistics run on the cluster and the laptop alike from the main `.venv`. Every rate is
a corpus-level WER *fraction* (0.157 = 15.7 %); a contrast is ``diff = first - second``, so a negative diff means
the first unit has the lower WER (is better).

Resampling (why it is paired)
-----------------------------
All M models are scored on the SAME n test utterances. One bootstrap replicate draws one weight vector over the
utterances and applies it to every model (`resample_rates`), so a contrast between two models only reflects how
they disagree on the resampled utterances, not test-set composition noise they share. Utterance level:
``w = multinomial(n, [1/n] * n)`` (classic with-replacement resample, ``sum(w) == n``). Cluster level (speakers for
USC/CV, sentences for FLEURS): ``C`` clusters are drawn with replacement, ``multinomial(C, [1/C] * C)``, and every
utterance of a drawn cluster gets that cluster's draw count, so clusters stay intact and ``E[sum(w)] == n``.
The replicate rate is ``(w @ errors) / (w @ ref)``. Counts are validated to be non-negative integers and the
products are summed in int64, so the totals are exact and independent of BLAS threading; only the final division is
float64.

Memory and determinism: weights are drawn ``chunk`` replicates at a time (default 500), so the peak extra memory is
about ``chunk * n * 8`` bytes (49 MB for n = 12 275) whatever ``B`` is. For a fixed (rng state, B, chunk) the output
is bit-for-bit reproducible; the seed of every analysis comes from a stable key via `rng_for`. Only the fixed-chunk
case is part of the contract. (With numpy 2.5 `Generator.multinomial` draws rows sequentially, so a different chunk
size happens to give the same samples, but nothing relies on it.)

Two-level bootstrap (seeds, then utterances): `two_level_contrast` takes a matrix from `resample_rates` (utterance
level, all seeds' models resampled with the same weights) and, per replicate, additionally draws the k seed positions
with replacement; seed k of unit A is paired with seed k of unit B. With 3 seeds the seed level is coarse; this is a
stated limitation, not hidden.

Confidence interval (percentile)
--------------------------------
``[ci_low, ci_high]`` = the ``alpha/2`` and ``1 - alpha/2`` quantiles of the B bootstrap contrasts, computed with
``np.quantile(..., method="linear")`` (Hyndman–Fan type 7). It is the plain percentile interval: no bias correction,
no BCa. The reported ``diff`` is the point contrast on the full test set, not the bootstrap mean.

p-value convention
------------------
With samples ``s_1..s_B`` of the contrast:

* ``p_less = (1 + #{s_b >= 0}) / (B + 1)`` — one-sided, evidence for ``diff < 0`` (H1: SYL − CHAR < 0);
* ``p_greater = (1 + #{s_b <= 0}) / (B + 1)`` — one-sided, evidence for ``diff > 0``;
* ``p_two = min(1, 2 * min(p_less, p_greater))``.

The add-one form never returns 0 (the smallest attainable p is ``1/(B+1)``: 1e-4 for the B = 10 000 decision runs,
so Holm over 6 tests at alpha 0.05 is reachable) and keeps the test valid for a finite B. A sample exactly equal to 0
counts against BOTH one-sided alternatives, so identical models give ``p_less == p_greater == p_two == 1``.

Multiple comparisons and equivalence
------------------------------------
`holm` is the Holm (1979) step-down adjustment (sorted p times ``m - rank``, made monotone, capped at 1). "No
difference" (H2) is declared only by TOST at level 0.05, which is equivalent to the 90 % percentile interval lying
inside ``[-margin, margin]`` (`equivalent`; margin 0.005 = 0.5 WER points absolute).

Decision rules (P8.4a; the verdict strings are Uzbek and go verbatim into reports/08_eval.md)
------------------------------------------------------------------------------------------------
* H1 (SYL − CHAR < 0, one-sided): "tasdiqlandi" if Holm-adjusted ``p_less`` < alpha and the two-level 95 % CI and
  every seed's 95 % CI lie below 0; "rad etildi" for the mirrored case (``p_greater``, all intervals above 0);
  otherwise "aniqlab bo‘lmadi".
* H2 (SYL − BPE, two-sided): "farq bor: SYL yaxshiroq" / "farq bor: SYL yomonroq" if Holm-adjusted ``p_two`` < alpha
  and the two-level 95 % CI and every seed's 95 % CI exclude 0 on the same side; else "farq yo‘q (ekvivalent, ±0.5
  punkt)" if the two-level 90 % CI is inside ±margin; else "aniqlab bo‘lmadi".
* H3: ``D = Δ(10 h) − Δ(full)`` with ``Δ = WER_X − WER_SYL``; "tasdiqlandi" if the CI is above 0 and ``D`` exceeds
  the CORE seed spread of Δ; "rad etildi" if the CI is below 0 and ``-D`` exceeds the spread; else "aniqlab bo‘lmadi".
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

BASE_SEED = 20261124
DEFAULT_CHUNK = 500

CONFIRMED = "tasdiqlandi"
REJECTED = "rad etildi"
UNDETERMINED = "aniqlab bo‘lmadi"
H2_SYL_BETTER = "farq bor: SYL yaxshiroq"
H2_SYL_WORSE = "farq bor: SYL yomonroq"

_INT64_SAFE = 2**62  # headroom below the int64 limit for exact weighted sums


def rng_for(key: str) -> np.random.Generator:
    """A generator seeded from a stable analysis key, so every bootstrap row can be re-derived from its `rng_key`.

    crc32 (not Python's salted `hash`) keeps the seed identical across processes, machines and Python versions.
    """
    if not isinstance(key, str):
        raise TypeError(f"rng key must be a str, got {type(key).__name__}")
    return np.random.default_rng(BASE_SEED + zlib.crc32(key.encode("utf-8")) % 2**31)


def h2_equivalent_label(margin: float = 0.005) -> str:
    """The H2 "no difference" verdict; the margin is printed in WER points so the text always matches the rule."""
    return f"farq yo‘q (ekvivalent, ±{margin * 100:g} punkt)"


# --------------------------------------------------------------------------------------------------------------------
# input validation

def _as_count_array(values: Any, name: str) -> np.ndarray:
    """Validate per-utterance counts and return them as int64 (exact sums; see the module docstring)."""
    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.int64)
    if arr.size and not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains nan/inf")
        if not np.array_equal(arr, np.rint(arr)):
            raise ValueError(f"{name} must hold integer counts")
    arr = arr.astype(np.int64, copy=False)
    if arr.size and arr.min() < 0:
        raise ValueError(f"{name} contains negative counts")
    return arr


def _count_table(errors: Any, ref: Any) -> np.ndarray:
    """(n, M + 1) int64 table: the M error columns followed by the reference-word column.

    Stacking `ref` as one more column lets a single matmul give numerators and denominators of every model at once.
    A 1-D `errors` is treated as a single model (M = 1).
    """
    err = _as_count_array(errors, "errors")
    if err.ndim == 1:
        err = err[:, None]
    if err.ndim != 2:
        raise ValueError(f"errors must be (n, M), got shape {err.shape}")
    ref_arr = _as_count_array(ref, "ref")
    if ref_arr.ndim != 1:
        raise ValueError(f"ref must be (n,), got shape {ref_arr.shape}")
    n, m = err.shape
    if n == 0 or m == 0:
        raise ValueError(f"need at least one utterance and one model, got errors shape {err.shape}")
    if ref_arr.shape[0] != n:
        raise ValueError(f"errors has {n} utterances but ref has {ref_arr.shape[0]}")
    table = np.empty((n, m + 1), dtype=np.int64)
    table[:, :m] = err
    table[:, m] = ref_arr
    return table


def _n_clusters(clusters: Any, n: int) -> tuple[np.ndarray, int]:
    """Validate cluster ids (0..C-1, every id used) and return them as intp plus C.

    An unused id would be a cluster with no utterances that still takes draws, silently shrinking the resampled
    test set, so gaps are an error (use `cluster_index` to build contiguous ids).
    """
    arr = np.asarray(clusters)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"clusters must be ({n},), got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"clusters must be integer ids, got dtype {arr.dtype}")
    if arr.min() < 0:
        raise ValueError("cluster ids must be >= 0")
    c = int(arr.max()) + 1
    if np.unique(arr).shape[0] != c:
        raise ValueError(f"cluster ids must cover 0..{c - 1} without gaps")
    return arr.astype(np.intp, copy=False), c


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def cluster_index(labels: Sequence[Hashable]) -> np.ndarray:
    """Map cluster labels (speaker ids, sentence texts) to contiguous int ids 0..C-1 in sorted label order.

    Sorting makes the ids, and therefore the bootstrap samples, independent of row order quirks between processes.
    None is refused: unknown speakers must not be merged into one giant cluster.
    """
    if any(label is None for label in labels):
        raise ValueError("cluster labels must not be None")
    ids = {label: i for i, label in enumerate(sorted(set(labels)))}
    return np.fromiter((ids[label] for label in labels), dtype=np.int64, count=len(labels))


# --------------------------------------------------------------------------------------------------------------------
# resampling

def _draw_counts(k: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """(size, k) int64 with-replacement draw counts of k units, each row summing to k."""
    return rng.multinomial(k, np.full(k, 1.0 / k), size=size)


def resample_weights(n: int, size: int, rng: np.random.Generator, clusters: np.ndarray | None = None) -> np.ndarray:
    """(size, n) utterance weights of `size` bootstrap replicates, drawn exactly as `resample_rates` draws them.

    Exposed so tests (and readers) can check the scheme: utterance rows sum to n; cluster rows are constant within a
    cluster and sum to n in expectation. `resample_rates` consumes the rng identically but, at cluster level,
    multiplies cluster draws with per-cluster totals instead of materializing these weights.
    """
    n = _positive_int(n, "n")
    size = _positive_int(size, "size")
    if clusters is None:
        return _draw_counts(n, size, rng)
    ids, c = _n_clusters(clusters, n)
    return _draw_counts(c, size, rng)[:, ids]


def resample_rates(errors: np.ndarray, ref: np.ndarray, B: int, rng: np.random.Generator,
                   clusters: np.ndarray | None = None, chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    """(B, M) bootstrap corpus WERs of M models on the same n utterances, with weights shared across models.

    errors: (n, M) per-utterance word errors (S + D + I); ref: (n,) reference words; clusters: optional (n,) ids
    0..C-1 for the cluster bootstrap. Weights are drawn `chunk` replicates at a time to bound memory; for clusters the
    per-cluster totals are summed once, so a replicate costs C (not n) multiply-adds per model. A replicate whose
    resampled reference total is 0 gets nan (cannot happen when every reference has a word).
    """
    table = _count_table(errors, ref)
    n, m = table.shape[0], table.shape[1] - 1
    B = _positive_int(B, "B")
    chunk = min(_positive_int(chunk, "chunk"), B)
    if clusters is None:
        k = n
    else:
        ids, k = _n_clusters(clusters, n)
        per_cluster = np.zeros((k, m + 1), dtype=np.int64)
        np.add.at(per_cluster, ids, table)
        table = per_cluster
    # every weighted total is <= n * (largest column total); guard the exact int64 arithmetic
    if n * int(table.sum(axis=0).max()) >= _INT64_SAFE:
        raise ValueError("counts too large for exact int64 bootstrap sums")
    out = np.empty((B, m), dtype=np.float64)
    for start in range(0, B, chunk):
        size = min(chunk, B - start)
        totals = _draw_counts(k, size, rng) @ table  # (size, M + 1) exact int64
        num = totals[:, :m].astype(np.float64)
        den = totals[:, m].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = num / den[:, None]
        rates[den == 0] = np.nan
        out[start:start + size] = rates
    return out


def point_rates(errors: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(M,) corpus WER of every model on the full set: the point estimates the bootstrap intervals belong to."""
    table = _count_table(errors, ref)
    totals = table.sum(axis=0)
    den = float(totals[-1])
    if den == 0:
        return np.full(table.shape[1] - 1, np.nan)
    return totals[:-1].astype(np.float64) / den


# --------------------------------------------------------------------------------------------------------------------
# contrasts

def _cols(cols: Sequence[int], name: str) -> list[int]:
    out = [int(c) for c in cols]
    if not out:
        raise ValueError(f"{name} must name at least one column")
    return out


def contrast(R: np.ndarray, a: int, b: int) -> np.ndarray:
    """(B,) samples of WER(model a) − WER(model b) from one shared resample matrix (paired)."""
    R = np.asarray(R, dtype=np.float64)
    return R[:, a] - R[:, b]


def seed_mean_contrast(R: np.ndarray, a_cols: Sequence[int], b_cols: Sequence[int]) -> np.ndarray:
    """(B,) samples of mean_seeds WER(A) − mean_seeds WER(B): the utterance-level "seed_mean" contrast."""
    R = np.asarray(R, dtype=np.float64)
    a = _cols(a_cols, "a_cols")
    b = _cols(b_cols, "b_cols")
    return R[:, a].mean(axis=1) - R[:, b].mean(axis=1)


def two_level_contrast(R: np.ndarray, a_cols: Sequence[int], b_cols: Sequence[int],
                       rng: np.random.Generator) -> np.ndarray:
    """(B,) two-level samples: per replicate, k seed positions drawn with replacement on top of the utterance draw.

    a_cols[j] and b_cols[j] are the same seed j of the two units (paired by position). R must come from
    `resample_rates` at utterance level with all seeds' models in one matrix, so both levels are resampled.
    """
    R = np.asarray(R, dtype=np.float64)
    a = _cols(a_cols, "a_cols")
    b = _cols(b_cols, "b_cols")
    if len(a) != len(b):
        raise ValueError(f"seed columns must pair up: {len(a)} vs {len(b)}")
    if R.ndim != 2:
        raise ValueError(f"R must be (B, M), got shape {R.shape}")
    k = len(a)
    per_seed = R[:, a] - R[:, b]  # (B, k)
    picks = rng.integers(0, k, size=(R.shape[0], k))
    return np.take_along_axis(per_seed, picks, axis=1).mean(axis=1)


def stratified_mean(Rs: Sequence[np.ndarray]) -> np.ndarray:
    """Elementwise mean of independently resampled (B, M) matrices: the "macro3" samples of the unweighted mean.

    Each main test is resampled on its own (strata never mix), and replicate b of the macro is the mean of
    replicate b of every test.
    """
    if not Rs:
        raise ValueError("need at least one matrix")
    arrays = [np.asarray(r, dtype=np.float64) for r in Rs]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"all matrices must have one shape, got {sorted(shapes)}")
    return np.mean(np.stack(arrays), axis=0)


# --------------------------------------------------------------------------------------------------------------------
# summaries, Holm, equivalence

def summarize(samples: np.ndarray, point: float, alpha: float = 0.05) -> dict[str, Any]:
    """Point contrast, percentile CI and add-one bootstrap p-values (conventions in the module docstring)."""
    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError(f"samples must be a non-empty 1-D array, got shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("bootstrap samples contain nan/inf")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    B = int(s.size)
    low, high = np.quantile(s, [alpha / 2, 1 - alpha / 2], method="linear")
    p_less = (1 + int(np.count_nonzero(s >= 0))) / (B + 1)
    p_greater = (1 + int(np.count_nonzero(s <= 0))) / (B + 1)
    return {"diff": float(point), "ci_low": float(low), "ci_high": float(high), "p_less": p_less,
            "p_greater": p_greater, "p_two": min(1.0, 2 * min(p_less, p_greater)), "B": B}


def holm(p: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, same keys and order as the input; monotone in the raw p, capped at 1.

    Ties are broken by key so the result never depends on dict order (tied raw p get the same adjusted value anyway).
    """
    items = [(key, float(value)) for key, value in p.items()]
    for key, value in items:
        if math.isnan(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"p-value for {key!r} must be in [0, 1], got {value}")
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, value) in enumerate(sorted(items, key=lambda kv: (kv[1], kv[0]))):
        running = max(running, min(1.0, (m - rank) * value))
        adjusted[key] = running
    return {key: adjusted[key] for key, _ in items}


def equivalent(ci_low: float, ci_high: float, margin: float) -> bool:
    """TOST via the 90 % CI: equivalence iff the whole interval is within [-margin, margin] (nan -> False)."""
    return bool(-margin <= ci_low and ci_high <= margin)


# --------------------------------------------------------------------------------------------------------------------
# verdicts (P8.4a)

def _need_seeds(seeds: Sequence[Mapping[str, Any]]) -> None:
    # all() over an empty list is True: a missing seed list must not pass the "every seed agrees" rule vacuously
    if not seeds:
        raise ValueError("the per-seed summaries are required")


def verdict_h1(two_level: Mapping[str, Any], seeds: Sequence[Mapping[str, Any]], p_holm_less: float,
               p_holm_greater: float, alpha: float = 0.05) -> str:
    """H1 (SYL − CHAR < 0): significant only if the Holm p, the two-level CI and every seed CI agree."""
    _need_seeds(seeds)
    if (p_holm_less < alpha and two_level["ci_high"] < 0
            and all(s["ci_high"] < 0 for s in seeds)):
        return CONFIRMED
    if (p_holm_greater < alpha and two_level["ci_low"] > 0
            and all(s["ci_low"] > 0 for s in seeds)):
        return REJECTED
    return UNDETERMINED


def verdict_h2(two_level: Mapping[str, Any], two_level_90: Mapping[str, Any], seeds: Sequence[Mapping[str, Any]],
               p_holm_two: float, margin: float = 0.005, alpha: float = 0.05) -> str:
    """H2 (SYL − BPE, two-sided): a difference needs every interval on one side; "no difference" needs TOST."""
    _need_seeds(seeds)
    if p_holm_two < alpha:
        if two_level["ci_high"] < 0 and all(s["ci_high"] < 0 for s in seeds):
            return H2_SYL_BETTER
        if two_level["ci_low"] > 0 and all(s["ci_low"] > 0 for s in seeds):
            return H2_SYL_WORSE
    if equivalent(two_level_90["ci_low"], two_level_90["ci_high"], margin):
        return h2_equivalent_label(margin)
    return UNDETERMINED


def verdict_h3(summary: Mapping[str, Any], spread: float) -> str:
    """H3 (SYL's advantage grows with less data): the CI must exclude 0 AND |D| must beat the CORE seed spread."""
    d = summary["diff"]
    if summary["ci_low"] > 0 and d > spread:
        return CONFIRMED
    if summary["ci_high"] < 0 and -d > spread:
        return REJECTED
    return UNDETERMINED
