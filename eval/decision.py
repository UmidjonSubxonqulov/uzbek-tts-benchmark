"""Thin wrappers over `eval.stats` (the verbatim ASR copy) for the PREREG v1.0 5.1-5.3 decision rules.

Data model. Every column is one (judge, system, seed) scored on the SAME n sentences against the SAME score_norm
references, so the reference character count `ref` (n,) is shared by all columns. `counts[(judge, system, seed)]`
is the (n,) int64 per-sentence character error count (eval.metrics `char_errors`, in one sentence order).

- `resample`: one `stats.resample_rates` call over all columns (sentence weights shared by every column = paired).
- Macro CER over judges: because every column has the same denominator, the corpus macro CER of (system, seed) in a
  replicate is exactly the mean of its judge columns in that replicate (sum of errors / (J * sum of ref chars)).
- `contrast` (H3 and every secondary pairwise contrast): Delta = CER(a) - CER(b) of the macro CER, mean over seeds;
  two-level bootstrap = `stats.two_level_contrast` on the macro matrix (seed k of a paired with seed k of b, seed
  positions drawn with replacement per replicate); 95 % percentile CI (superiority: excludes 0), 90 % CI inside
  +-margin (TOST, margin 0.005), the per-judge Delta (same sentence weights, own seed draws), the 2-of-3 sign rule,
  per-seed values and the relative change. The verdict:
    * "a lower" / "a higher": the 95 % CI excludes 0 AND the per-judge point Delta has the same sign in at least
      2 of the 3 judges (PREREG 5.1);
    * else "equivalent": the 90 % CI lies inside [-margin, margin];
    * else "undetermined".
  `also_equivalent` reports a directional result whose 90 % CI is also inside the margin.
- `interaction` (H4): D = (a1 - b1) - (a2 - b2) of the macro CER (e.g. (C - B at 2 h) - (C - B at full)), from one
  shared resample; the two-level step pairs seed position k of the first contrast with seed position k of the
  second (a recorded implementation choice; the ASR project had no seed-level precedent).
- `holm_family`: Holm within one family (PREREG 5.3 "Secondary hypotheses"), on the two-sided bootstrap p.
- `load_counts`: builds `counts` and `ref` from eval.score output folders and refuses columns that are not
  comparable (other references, scoring code, loudness rule, judge weights / device / effective precision / batch,
  incomplete rows, or a per-id reference length that differs between columns). Use it instead of assembling the
  arrays by hand.
Every bootstrap stream comes from `stats.rng_for(key)`; `B` = 10 000 (PREREG 5.2).
"""

from __future__ import annotations

import os
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval import stats as S
from eval.common import EvalError, read_json

JUDGES = ("gigaam", "navai", "core_char")       # PREREG 5.1
B_DEFAULT = 10_000
MARGIN = 0.005
ALPHA = 0.05            # superiority: 95 % CI
ALPHA_TOST = 0.10       # equivalence: 90 % CI (TOST at 0.05)

Col = tuple[str, str, int]


def _cols_for(judges: Sequence[str], systems: Sequence[str], seeds: Sequence[int]) -> list[Col]:
    return [(j, s, k) for j in judges for s in systems for k in seeds]


def resample(counts: Mapping[Col, Any], ref: Any, cols: Sequence[Col], B: int, key: str) -> tuple[np.ndarray,
                                                                                                    np.ndarray]:
    """(R (B, M), point (M,)) of the columns `cols`, from one shared sentence resample (rng key `key`)."""
    missing = [c for c in cols if c not in counts]
    if missing:
        raise KeyError(f"no counts for {missing[:3]}{' ...' if len(missing) > 3 else ''}")
    errors = np.stack([np.asarray(counts[c], dtype=np.int64) for c in cols], axis=1)
    ref_arr = np.asarray(ref, dtype=np.int64)
    R = S.resample_rates(errors, ref_arr, B, S.rng_for(key))
    return R, S.point_rates(errors, ref_arr)


def _macro(R: np.ndarray, point: np.ndarray, cols: Sequence[Col], judges: Sequence[str],
           groups: Sequence[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Macro (mean over judges) columns, one per (system, seed) in `groups` order."""
    idx = {c: i for i, c in enumerate(cols)}
    mR = np.stack([R[:, [idx[(j, s, k)] for j in judges]].mean(axis=1) for s, k in groups], axis=1)
    mp = np.array([point[[idx[(j, s, k)] for j in judges]].mean() for s, k in groups])
    return mR, mp


def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def _summ(samples: np.ndarray, point: float) -> dict[str, Any]:
    s95 = S.summarize(samples, point, alpha=ALPHA)
    s90 = S.summarize(samples, point, alpha=ALPHA_TOST)
    return {"delta": float(point), "ci95": [s95["ci_low"], s95["ci_high"]], "ci90": [s90["ci_low"], s90["ci_high"]],
            "p_less": s95["p_less"], "p_greater": s95["p_greater"], "p_two": s95["p_two"], "B": s95["B"]}


def contrast(counts: Mapping[Col, Any], ref: Any, *, a: str, b: str, seeds: Sequence[int] = (1, 2, 3),
             judges: Sequence[str] = JUDGES, B: int = B_DEFAULT, key: str, margin: float = MARGIN,
             min_agree: int = 2) -> dict[str, Any]:
    """PREREG 5.2 / 5.3 contrast Delta = CER(a) - CER(b) (macro over judges, paired by sentence and seed)."""
    seeds = [int(k) for k in seeds]
    if len(seeds) < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct and non-empty")
    cols = _cols_for(judges, (a, b), seeds)
    R, point = resample(counts, ref, cols, B, key)
    groups = [(a, k) for k in seeds] + [(b, k) for k in seeds]
    mR, mp = _macro(R, point, cols, judges, groups)
    na = len(seeds)
    a_cols, b_cols = list(range(na)), list(range(na, 2 * na))
    delta = float(np.mean(mp[a_cols] - mp[b_cols]))
    main = _summ(S.two_level_contrast(mR, a_cols, b_cols, S.rng_for(f"{key}|{a}-{b}")), delta)

    idx = {c: i for i, c in enumerate(cols)}
    per_judge: dict[str, Any] = {}
    for j in judges:
        ja = [idx[(j, a, k)] for k in seeds]
        jb = [idx[(j, b, k)] for k in seeds]
        d_j = float(np.mean(point[ja] - point[jb]))
        per_judge[j] = {**_summ(S.two_level_contrast(R, ja, jb, S.rng_for(f"{key}|{j}|{a}-{b}")), d_j),
                        "cer_a": float(np.mean(point[ja])), "cer_b": float(np.mean(point[jb])), "sign": _sign(d_j)}
    per_seed = {str(k): {"cer_a": float(mp[i]), "cer_b": float(mp[na + i]), "delta": float(mp[i] - mp[na + i]),
                         "per_judge": {j: {"cer_a": float(point[idx[(j, a, k)]]),
                                           "cer_b": float(point[idx[(j, b, k)]])} for j in judges}}
                for i, k in enumerate(seeds)}
    cer_a, cer_b = float(np.mean(mp[a_cols])), float(np.mean(mp[b_cols]))
    lo95, hi95 = main["ci95"]
    lo90, hi90 = main["ci90"]
    direction = -1 if hi95 < 0 else (1 if lo95 > 0 else 0)
    agree = sum(1 for j in judges if per_judge[j]["sign"] == direction) if direction else 0
    directional = bool(direction) and agree >= min_agree
    equivalent = S.equivalent(lo90, hi90, margin)
    if directional:
        verdict = "a lower" if direction < 0 else "a higher"
    elif equivalent:
        verdict = "equivalent"
    else:
        verdict = "undetermined"
    return {
        "a": a, "b": b, "seeds": seeds, "judges": list(judges), "n_sentences": int(np.asarray(ref).shape[0]),
        "rng_key": key, **main,
        "cer_a": cer_a, "cer_b": cer_b, "relative_change": (delta / cer_b) if cer_b else float("nan"),
        "superiority": {"ci95_excludes_0": bool(direction), "direction": direction,
                        "judges_agreeing": agree, "min_agree": min_agree, "holds": directional},
        "equivalence": {"margin": margin, "holds": bool(equivalent)},
        "verdict": verdict, "also_equivalent": bool(directional and equivalent),
        "per_judge": per_judge, "per_seed": per_seed,
    }


def interaction(counts: Mapping[Col, Any], ref: Any, *, a1: str, b1: str, a2: str, b2: str,
                seeds: Sequence[int] = (1, 2, 3), judges: Sequence[str] = JUDGES, B: int = B_DEFAULT,
                key: str) -> dict[str, Any]:
    """H4: D = (CER(a1) - CER(b1)) - (CER(a2) - CER(b2)) of the macro CER, two-level bootstrap (see module doc)."""
    seeds = [int(k) for k in seeds]
    systems = [a1, b1, a2, b2]
    if len(set(systems)) != 4:
        raise ValueError("the four systems of an interaction must be distinct")
    cols = _cols_for(judges, systems, seeds)
    R, point = resample(counts, ref, cols, B, key)
    groups = [(s, k) for s in systems for k in seeds]
    mR, mp = _macro(R, point, cols, judges, groups)
    n = len(seeds)
    blk = {s: list(range(i * n, (i + 1) * n)) for i, s in enumerate(systems)}
    X = mR[:, blk[a1]] - mR[:, blk[b1]]
    Y = mR[:, blk[a2]] - mR[:, blk[b2]]
    xp = mp[blk[a1]] - mp[blk[b1]]
    yp = mp[blk[a2]] - mp[blk[b2]]
    d = float(np.mean(xp) - np.mean(yp))
    samples = S.two_level_contrast(np.concatenate([X, Y], axis=1), list(range(n)), list(range(n, 2 * n)),
                                   S.rng_for(f"{key}|({a1}-{b1})-({a2}-{b2})"))
    out = _summ(samples, d)
    lo95, hi95 = out["ci95"]
    return {"a1": a1, "b1": b1, "a2": a2, "b2": b2, "seeds": seeds, "judges": list(judges), "rng_key": key, **out,
            "delta_1": float(np.mean(xp)), "delta_2": float(np.mean(yp)),
            "ci95_excludes_0": bool(hi95 < 0 or lo95 > 0)}


def holm_family(results: Mapping[str, Mapping[str, Any]], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Holm over the two-sided p of every member of ONE family; adds `p_holm` and `significant_holm`."""
    adj = S.holm({k: float(v["p_two"]) for k, v in results.items()})
    return {k: {**dict(v), "p_holm": adj[k], "significant_holm": bool(adj[k] < alpha)} for k, v in results.items()}


SAME_CONFIG = ("refs_sha256", "ref_field", "scoring_version", "scoring_files_sha256", "lufs", "min_seconds",
               "missing")
REF_FIELD = {"char_errors": "ref_chars", "word_errors": "ref_words", "syl_errors": "ref_syls"}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """utterances.jsonl without modifying it (a torn or corrupt line is an error here: score first)."""
    import json

    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise EvalError(f"{path}:{n}: corrupt row (rerun eval.score on that folder first)") from None
    return rows


def load_counts(dirs: Mapping[tuple[str, int], str | os.PathLike], *, judges: Sequence[str] = JUDGES,
                ids: Sequence[str] | None = None, field: str = "char_errors",
                form: str = "primary") -> tuple[dict[Col, np.ndarray], np.ndarray, list[str]]:
    """(counts, ref, ids) for `contrast` / `interaction` from eval.score output folders.

    `dirs` maps (system, seed) to an `eval.score --out` folder. `counts[(judge, system, seed)]` is the (n,) int64
    `field` (char_errors | word_errors | syl_errors) per sentence and `ref` the (n,) reference lengths, in one id
    order: `ids` if given, else the sorted ids of the rows. `form` "primary" (score_norm) or "strict"
    (score_norm_strict, the sensitivity analysis). Raises EvalError unless all folders agree on SAME_CONFIG, each
    judge has the same settings (batch, precision, batch policy) and identity (weights, device type, effective
    precision) in every folder, every (id, judge) has a row, and every column has the same per-id reference
    length."""
    if field not in REF_FIELD:
        raise EvalError(f"field must be one of {sorted(REF_FIELD)}")
    if form not in ("primary", "strict"):
        raise EvalError("form must be 'primary' or 'strict'")
    if not dirs or not judges:
        raise EvalError("no score folders or no judges")
    ref_field = REF_FIELD[field]
    first_cfg: dict[str, Any] | None = None
    first_dir: Path | None = None
    judge_cfg: dict[str, dict[str, Any]] = {}
    per_dir: dict[tuple[str, int], dict[tuple[str, str], dict[str, Any]]] = {}
    for key, d in dirs.items():
        d = Path(d)
        cfg = read_json(d / "config.json", default=None)
        if not cfg or not (d / "utterances.jsonl").is_file():
            raise EvalError(f"{d}: not an eval.score output folder (config.json / utterances.jsonl missing)")
        if first_cfg is None:
            first_cfg, first_dir = cfg, d
        for k in SAME_CONFIG:
            if cfg.get(k) != first_cfg.get(k):
                raise EvalError(f"{d} and {first_dir} differ in {k}: not comparable")
        for j in judges:
            jc = (cfg.get("judges") or {}).get(j)
            if not jc or jc.get("identity") is None:
                raise EvalError(f"{d}: judge {j} has no recorded settings / identity")
            if j in judge_cfg and jc != judge_cfg[j]:
                raise EvalError(f"{d}: judge {j} ran as {jc}, elsewhere as {judge_cfg[j]}: not comparable")
            judge_cfg.setdefault(j, jc)
        per_dir[key] = {(r["judge"], r["id"]): r for r in _read_rows(d / "utterances.jsonl") if r["judge"] in judges}
    if ids is None:
        ids = sorted({uid for rows in per_dir.values() for (_j, uid) in rows})
    ids = list(ids)
    counts: dict[Col, np.ndarray] = {}
    ref: np.ndarray | None = None
    ref_src = ""
    for (system, seed), rows in per_dir.items():
        for j in judges:
            missing = [i for i in ids if (j, i) not in rows]
            if missing:
                raise EvalError(f"{dirs[(system, seed)]}: judge {j} has no row for {len(missing)} ids (first: "
                                f"{missing[0]})")
            src = [rows[(j, i)] if form == "primary" else rows[(j, i)].get("strict") for i in ids]
            if any(s is None for s in src):
                raise EvalError(f"{dirs[(system, seed)]}: rows without the strict form (scoring version < 2)")
            r_arr = np.fromiter((int(s[ref_field]) for s in src), dtype=np.int64, count=len(ids))
            if ref is None:
                ref, ref_src = r_arr, f"{dirs[(system, seed)]} ({j})"
            elif not np.array_equal(ref, r_arr):
                bad = int(np.flatnonzero(ref != r_arr)[0])
                raise EvalError(f"{dirs[(system, seed)]} ({j}): {ref_field} of id {ids[bad]} differs from {ref_src}")
            counts[(j, system, int(seed))] = np.fromiter((int(s[field]) for s in src), dtype=np.int64,
                                                         count=len(ids))
    if ref is None:
        raise EvalError("no counts")
    return counts, ref, ids


def corpus_cer_table(counts: Mapping[Col, Any], ref: Any) -> dict[Hashable, float]:
    """Point corpus CER of every column (for reports)."""
    ref_total = int(np.asarray(ref, dtype=np.int64).sum())
    return {c: (int(np.asarray(v, dtype=np.int64).sum()) / ref_total if ref_total else float("nan"))
            for c, v in counts.items()}
