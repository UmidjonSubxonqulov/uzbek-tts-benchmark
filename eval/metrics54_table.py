"""PREREG 5.4 tables across systems from eval.metrics54 folders (cluster login node; numbers and id hashes only).

    OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -m eval.metrics54_table \
        [--out results/metrics54/metrics54_table.json] [--systems NAME ...] [--allow-incomplete] [--no-contrasts] \
        [--per-category] [--rate-ref experiments/metrics54/speaking_rate_feruza_train.json] \
        [--tts-eval data/tts_eval/tts_eval_v1.jsonl] [--B 10000]

Inputs: every `experiments/*/eval/{tts_eval,feruza_test}_metrics54` folder and
`experiments/reference_audio/feruza_test_metrics54` (the ground truth); per folder `config.json`, `rows.jsonl`,
`summary.json` and, next to it, the eval.score folder `<set>_scores` (`summary.json`, and the integer counts of
`utterances.jsonl`; no hypothesis is copied). The rate reference (`eval.metrics54 rate-ref`) and, for the
per-category tables, the `id` / `category` fields of the TTS-Eval file.

System names (D-039 section 7): `^(?P<base>.+?)_s(?P<seed>\\d+)(?P<tail>(_.+)?)$`, base = base + tail
(`m4_matcha_B_2h_s2_init-usc` -> (`m4_matcha_B_2h_init-usc`, 2), `m6_f5_A_s1` -> (`m6_f5_A`, 1)); a name without
a seed (Track C, `ground_truth`) is its own base with seed None.

Comparability (refused, as eval.decision.load_counts does): within one set every folder must agree on
metrics54_version, code_files_sha256, scoring_files_sha256, refs_sha256 and, for every unit, its settings and
identity, and (FeruzaSpeech test) on the ground-truth audio fingerprint. `lufs` may differ only between groups
that are never contrasted (`comparability.lufs_groups`). A unit whose rows do not cover every id (UTMOS: every
configured fold) is refused unless `--allow-incomplete` (recorded).

Per system and set: id counts and failures; duration statistics recomputed from the rows and the rate reference
(authoritative; the folder summaries may predate the rate reference), the ground-truth ratios; UTMOS mean / sd /
median / per-fold means; WORLD and ECAPA statistics; the eval.score macro and per-judge CER / WER / SylER /
failure rate (and the strict macro CER); a 95 % sentence-bootstrap CI of every metric (B = 10 000,
`eval.stats.resample_weights` in chunks of 500, rng `eval.stats.rng_for("metrics54|ci|<set>|<metric>|<system>")`;
a mean is W @ x / n, a duration ratio W @ d / W @ e). Per base system: the mean over seeds and the per-seed values.
`common_ids`: per set the ids valid for UTMOS and durations in EVERY system (on TTS-Eval this drops the F5
`too_long` ids), with UTMOS and duration statistics on them. `checks.duration_mismatch`: rows whose duration
differs from the eval.score row by more than 1e-4 s (must be 0).

Descriptive contrasts (unregistered, no decision rule; `--no-contrasts` skips them): rq3 C_full - B_full, h3a
B_full - A_full, rq3_10h, rq3_2h, h3f5 m6_f5_Asyl - m6_f5_A (one seed: sentence level only) and the h4 interaction
(C_2h - B_2h) - (C_full - B_full); seed k paired with seed k (`eval.stats.two_level_contrast`), rng
`rng_for(f"metrics54|<analysis>|<set>|<metric>|<a>-<b>")`; metrics utmos, dur_ratio_rate_chars and on FeruzaSpeech
test also dur_ratio_gt, mcd_db, logf0_rmse_cents, vuv_error, ecapa_cos_same, over the ids valid in every column.
`--per-category` (TTS-Eval, exploratory): per system and category the UTMOS mean, the rate ratio and the macro CER
(sum of char errors / sum of reference characters per judge, mean over the three PREREG judges).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import (REPO_ROOT, EvalError, iter_jsonl, log, read_json, rel, sha256_file, sha256_text, utc_now,
                         write_json)

SEED_RE = re.compile(r"^(?P<base>.+?)_s(?P<seed>\d+)(?P<tail>(_.+)?)$")
SETS = ("tts_eval", "feruza_test")
REFERENCE = "experiments/reference_audio"
SAME_KEYS = ("metrics54_version", "code_files_sha256", "scoring_files_sha256", "refs_sha256")
B_DEFAULT = 10_000
CHUNK = 500
CONTRASTS = {
    "rq3": ("m4_matcha_C_full", "m4_matcha_B_full"),
    "h3a": ("m4_matcha_B_full", "m4_matcha_A_full"),
    "rq3_10h": ("m4_matcha_C_10h", "m4_matcha_B_10h"),
    "rq3_2h": ("m4_matcha_C_2h", "m4_matcha_B_2h"),
    "h3f5": ("m6_f5_Asyl", "m6_f5_A"),
}
INTERACTIONS = {"h4": (("m4_matcha_C_2h", "m4_matcha_B_2h"), ("m4_matcha_C_full", "m4_matcha_B_full"))}
METRICS = {"tts_eval": ("utmos", "dur_ratio_rate_chars"),
           "feruza_test": ("utmos", "dur_ratio_rate_chars", "dur_ratio_gt", "mcd_db", "logf0_rmse_cents",
                           "vuv_error", "ecapa_cos_same")}
CI_METRICS = {"tts_eval": ("utmos", "dur_ratio_rate_chars", "dur_ratio_rate_syls"),
              "feruza_test": ("utmos", "dur_ratio_rate_chars", "dur_ratio_rate_syls", "dur_ratio_gt", "mcd_db",
                              "logf0_rmse_cents", "vuv_error", "ecapa_cos_same", "ecapa_cos_cyclic",
                              "ecapa_cos_centroid_loo")}
METRIC_UNIT = {"utmos": "utmos", "dur_ratio_rate_chars": "dur", "dur_ratio_rate_syls": "dur", "dur_ratio_gt": "dur",
               "mcd_db": "world", "logf0_rmse_cents": "world", "vuv_error": "world", "ecapa_cos_same": "ecapa",
               "ecapa_cos_cyclic": "ecapa", "ecapa_cos_centroid_loo": "ecapa"}


def parse_system(name: str) -> tuple[str, int | None]:
    """(base, seed) of a D-039 system name; (name, None) without a seed."""
    m = SEED_RE.match(name)
    if not m:
        return name, None
    return m.group("base") + (m.group("tail") or ""), int(m.group("seed"))


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise EvalError(f"{path}:{n}: corrupt row (rerun that eval.metrics54 line first)") from None
    return rows


def ids_sha256(ids: Sequence[str]) -> str:
    return sha256_text("".join(f"{i}\n" for i in ids))


# --------------------------------------------------------------------------------------------- folders

@dataclass
class Folder:
    system: str
    set_name: str
    path: Path
    cfg: dict[str, Any]
    rows: dict[tuple[str, str], dict[str, Any]]
    summary: dict[str, Any]
    scores_summary: dict[str, Any] | None
    score_rows: dict[str, dict[str, dict[str, Any]]]          # id -> judge -> {char_errors, ref_chars, duration_s}
    ids: list[str] = field(default_factory=list)

    @property
    def base(self) -> str:
        return parse_system(self.system)[0]

    @property
    def seed(self) -> int | None:
        return parse_system(self.system)[1]

    def unit_complete(self, unit: str) -> bool:
        n = int(self.cfg.get("n_ids") or 0)
        if unit == "utmos":
            folds = (self.cfg["units"]["utmos"].get("settings") or {}).get("folds") or []
            return all(sum(1 for (m, _u) in self.rows if m == f"utmos_f{f}") == n for f in folds)
        return sum(1 for (m, _u) in self.rows if m == unit) == n


def load_folder(path: Path, system: str | None = None) -> Folder:
    path = Path(path)
    cfg = read_json(path / "config.json", default=None)
    if not cfg or not (path / "rows.jsonl").is_file():
        raise EvalError(f"{path}: not an eval.metrics54 output folder")
    rows = {(r["metric"], r["id"]): r for r in _read_rows(path / "rows.jsonl")}
    summary = read_json(path / "summary.json", default={}) or {}
    set_name = cfg.get("set")
    sdir = path.parent / f"{set_name}_scores"
    scores_summary = read_json(sdir / "summary.json", default=None)
    score_rows: dict[str, dict[str, dict[str, Any]]] = {}
    if (sdir / "utterances.jsonl").is_file():
        for r in _read_rows(sdir / "utterances.jsonl"):
            score_rows.setdefault(r["id"], {})[r["judge"]] = {"char_errors": int(r["char_errors"]),
                                                              "ref_chars": int(r["ref_chars"]),
                                                              "duration_s": r.get("duration_s")}
    ids = sorted({u for (_m, u) in rows})
    return Folder(system or cfg.get("system") or path.parent.parent.name, set_name, path, cfg, rows, summary,
                  scores_summary, score_rows, ids)


def discover(root: Path, systems: Sequence[str] | None = None) -> list[Folder]:
    root = Path(root)
    found: list[Folder] = []
    for s in SETS:
        for d in sorted((root / "experiments").glob(f"*/eval/{s}_metrics54")):
            if (d / "config.json").is_file():
                found.append(load_folder(d, d.parent.parent.name))
    ref = root / REFERENCE / "feruza_test_metrics54"
    if (ref / "config.json").is_file():
        found.append(load_folder(ref, "ground_truth"))
    if systems:
        want = set(systems)
        found = [f for f in found if f.system in want]
    return found


def check_comparable(folders: Sequence[Folder], allow_incomplete: bool) -> dict[str, Any]:
    """Refuse folders of one set that are not comparable (see the module docstring); returns the record."""
    out: dict[str, Any] = {"same_keys": list(SAME_KEYS), "lufs_groups": {}, "incomplete": [],
                           "allow_incomplete": bool(allow_incomplete)}
    if not folders:
        return out
    first = folders[0]
    units_seen: dict[str, tuple[Folder, dict[str, Any]]] = {}
    for f in folders:
        for k in SAME_KEYS:
            if f.cfg.get(k) != first.cfg.get(k):
                raise EvalError(f"{f.path} and {first.path} differ in {k}: not comparable")
        for unit, u in (f.cfg.get("units") or {}).items():
            prev = units_seen.get(unit)
            if prev is None:
                units_seen[unit] = (f, u)
                continue
            for part in ("settings", "identity"):
                if u.get(part) != prev[1].get(part):
                    raise EvalError(f"{f.path} and {prev[0].path}: unit {unit} differs in {part}: not comparable")
            if u.get("identity") is None:
                raise EvalError(f"{f.path}: unit {unit} has no recorded identity")
        for unit in (f.cfg.get("units") or {}):
            if not f.unit_complete(unit):
                out["incomplete"].append({"system": f.system, "unit": unit})
        out["lufs_groups"].setdefault(json.dumps(f.cfg.get("lufs")), []).append(f.system)
    gts = {f.cfg.get("gt_audio_fingerprint") for f in folders} - {None}
    if len(gts) > 1:
        raise EvalError(f"{first.path}: the folders of set {first.set_name} were measured against different "
                        "ground-truth audio (gt_audio_fingerprint): not comparable")
    if out["incomplete"] and not allow_incomplete:
        first_bad = out["incomplete"][0]
        raise EvalError(f"{len(out['incomplete'])} incomplete units (first: {first_bad['system']} "
                        f"{first_bad['unit']}); finish the queue lines or pass --allow-incomplete")
    return out


# --------------------------------------------------------------------------------------------- per-id values

def _valid(row: Mapping[str, Any] | None) -> bool:
    return row is not None and not row.get("audio_failure")


def metric_values(f: Folder, metric: str, rate_ref: Mapping[str, Any] | None) -> dict[str, tuple[float, float]]:
    """{id: (numerator, denominator)} of one metric over the folder's valid ids; the statistic of a set of ids is
    sum(num) / sum(den) (a mean has den 1; a duration ratio is sum of durations over sum of expected durations)."""
    out: dict[str, tuple[float, float]] = {}
    units = f.cfg.get("units") or {}
    if METRIC_UNIT.get(metric) not in units:
        return out
    if metric == "utmos":
        folds = units["utmos"]["settings"]["folds"]
        for u in f.ids:
            rs = [f.rows.get((f"utmos_f{k}", u)) for k in folds]
            if all(_valid(r) and r.get("mos") is not None for r in rs):
                out[u] = (sum(float(r["mos"]) for r in rs) / len(rs), 1.0)   # type: ignore[index]
        return out
    if metric.startswith("dur_ratio"):
        if metric == "dur_ratio_gt" and (f.cfg.get("is_reference") or f.set_name != "feruza_test"):
            return out
        if metric.startswith("dur_ratio_rate") and not rate_ref:
            return out
        for u in f.ids:
            r = f.rows.get(("dur", u))
            if not _valid(r) or r.get("duration_trim_s") is None:
                continue
            d = float(r["duration_trim_s"])
            if metric == "dur_ratio_rate_chars":
                out[u] = (d, int(r["ref_chars"]) / float(rate_ref["chars_per_s"]))       # type: ignore[index]
            elif metric == "dur_ratio_rate_syls":
                out[u] = (d, int(r["ref_syls"]) / float(rate_ref["syls_per_s"]))         # type: ignore[index]
            elif r.get("gt_duration_trim_s"):
                out[u] = (d, float(r["gt_duration_trim_s"]))
        return out
    key = {"mcd_db": ("world", "mcd_db"), "logf0_rmse_cents": ("world", "logf0_rmse_cents"),
           "vuv_error": ("world", "vuv_error"), "ecapa_cos_same": ("ecapa", "cos_same"),
           "ecapa_cos_cyclic": ("ecapa", "cos_cyclic"), "ecapa_cos_centroid_loo": ("ecapa", "cos_centroid_loo")}
    unit, fld = key[metric]
    for u in f.ids:
        r = f.rows.get((unit, u))
        if _valid(r) and r.get(fld) is not None:                                         # type: ignore[union-attr]
            out[u] = (float(r[fld]), 1.0)                                                # type: ignore[index]
    return out


def _arrays(vals: Mapping[str, tuple[float, float]], ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    num = np.fromiter((vals[i][0] for i in ids), dtype=np.float64, count=len(ids))
    den = np.fromiter((vals[i][1] for i in ids), dtype=np.float64, count=len(ids))
    return num, den


def resample_stat(num: np.ndarray, den: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, M) bootstrap statistics sum(w num) / sum(w den) of M columns with sentence weights shared by columns."""
    from eval import stats as S

    num = num.reshape(-1, 1) if num.ndim == 1 else num
    den = den.reshape(-1, 1) if den.ndim == 1 else den
    n = num.shape[0]
    out = np.empty((B, num.shape[1]), dtype=np.float64)
    for start in range(0, B, CHUNK):
        size = min(CHUNK, B - start)
        W = S.resample_weights(n, size, rng).astype(np.float64)
        out[start:start + size] = (W @ num) / (W @ den)
    return out


def ci95(num: np.ndarray, den: np.ndarray, key: str, B: int) -> dict[str, Any] | None:
    from eval import stats as S

    if num.size == 0:
        return None
    samples = resample_stat(num, den, B, S.rng_for(key))[:, 0]
    lo, hi = np.quantile(samples, [0.025, 0.975], method="linear")
    return {"point": float(num.sum() / den.sum()), "ci95": [float(lo), float(hi)], "B": int(B), "n": int(num.size),
            "rng_key": key}


# --------------------------------------------------------------------------------------------- per system

def _stats(v: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(list(v), dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None}
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None,
            "median": float(np.median(a))}


def system_table(f: Folder, rate_ref: Mapping[str, Any] | None, B: int) -> dict[str, Any]:
    from eval.metrics54 import duration_summary, ecapa_summary, utmos_summary, world_summary

    units = f.cfg.get("units") or {}
    out: dict[str, Any] = {"folder": rel(f.path), "base": f.base, "seed": f.seed, "lufs": f.cfg.get("lufs"),
                           "is_reference": bool(f.cfg.get("is_reference")), "n_ids": int(f.cfg.get("n_ids") or 0)}
    first: dict[str, Mapping[str, Any]] = {}
    for (_m, u), r in sorted(f.rows.items()):
        first.setdefault(u, r)
    out["failures"] = dict(Counter(r["audio_failure"] for r in first.values() if r.get("audio_failure")))
    out["n_valid"] = {}
    if "dur" in units:
        dur_rows = [f.rows[("dur", u)] for u in f.ids if ("dur", u) in f.rows]
        out["duration"] = duration_summary(dur_rows, gt_ratio=f.set_name == "feruza_test"
                                           and not f.cfg.get("is_reference") and f.cfg.get("gt_wavs") is not None,
                                           rate_ref=rate_ref)
        out["n_valid"]["dur"] = out["duration"]["n_valid"]
    if "utmos" in units:
        s = units["utmos"]["settings"]
        out["utmos"] = utmos_summary(f.rows, f.ids, s["folds"], s["reps"])
        out["n_valid"]["utmos"] = out["utmos"]["n_valid"]
    if "world" in units:
        out["world"] = world_summary([f.rows[("world", u)] for u in f.ids if ("world", u) in f.rows], len(f.ids))
        out["n_valid"]["world"] = out["world"]["n_valid"]
    if "ecapa" in units:
        out["ecapa"] = ecapa_summary([f.rows[("ecapa", u)] for u in f.ids if ("ecapa", u) in f.rows], len(f.ids))
        out["n_valid"]["ecapa"] = out["ecapa"]["n_valid"]
    out["ci"] = {}
    for metric in CI_METRICS[f.set_name]:
        vals = metric_values(f, metric, rate_ref)
        if vals:
            ids = sorted(vals)
            out["ci"][metric] = ci95(*_arrays(vals, ids), f"metrics54|ci|{f.set_name}|{metric}|{f.system}", B)
    out["scores"] = scores_table(f.scores_summary)
    return out


def scores_table(s: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not s:
        return None
    keys = ("cer", "wer", "syler", "failure_rate")
    macro = s.get("macro") or {}
    return {"macro": {k: macro.get(k) for k in keys}, "macro_complete": macro.get("complete"),
            "macro_strict": dict(macro.get("strict") or {}) or None,
            "judges": {j: {k: v.get(k) for k in keys} for j, v in (s.get("judges") or {}).items()}}


def headline(t: Mapping[str, Any]) -> dict[str, Any]:
    """Flat per-system statistics (for the base means over seeds)."""
    d = t.get("duration") or {}
    u = t.get("utmos") or {}
    w = t.get("world") or {}
    e = t.get("ecapa") or {}
    sc = t.get("scores") or {}
    out: dict[str, Any] = {"utmos_mean": u.get("mean"), "utmos_median": u.get("median")}
    for k in ("ratio_rate_chars", "ratio_rate_syls", "ratio_gt", "ratio_gt_raw"):
        out[f"dur_{k}"] = (d.get(k) or {}).get("corpus")
    out["chars_per_s"] = (d.get("rate") or {}).get("chars_per_s")
    for k in ("mcd_db", "logf0_rmse_cents", "vuv_error"):
        out[f"{k}_mean"] = (w.get(k) or {}).get("mean")
        out[f"{k}_pooled"] = (w.get(k) or {}).get("pooled")
    for k in ("cos_same", "cos_cyclic", "cos_centroid_loo"):
        out[f"ecapa_{k}_mean"] = (e.get(k) or {}).get("mean")
    for k in ("cer", "wer", "syler", "failure_rate"):
        out[f"{k}_macro"] = (sc.get("macro") or {}).get(k)
    out["cer_macro_strict"] = (sc.get("macro_strict") or {}).get("cer")
    return out


def base_table(systems: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[tuple[int | None, str]]] = {}
    for name, t in systems.items():
        groups.setdefault(t["base"], []).append((t["seed"], name))
    out: dict[str, Any] = {}
    for base, members in sorted(groups.items()):
        members.sort(key=lambda m: (m[0] is None, m[0] or 0))
        per_seed = {str(seed): headline(systems[name]) for seed, name in members}
        keys = list(next(iter(per_seed.values())))
        mean = {}
        for k in keys:
            vals = [v[k] for v in per_seed.values() if v.get(k) is not None]
            mean[k] = float(np.mean(vals)) if vals and len(vals) == len(per_seed) else None
        out[base] = {"systems": [m[1] for m in members], "seeds": [m[0] for m in members], "mean": mean,
                     "per_seed": per_seed}
    return out


# --------------------------------------------------------------------------------------------- contrasts

def _by_seed(folders: Sequence[Folder], base: str) -> dict[int | None, Folder]:
    return {f.seed: f for f in folders if f.base == base}


def contrast(fa: Sequence[Folder], fb: Sequence[Folder], metric: str, key: str, a: str, b: str,
             rate_ref: Mapping[str, Any] | None, B: int) -> dict[str, Any]:
    """Delta = stat(a) - stat(b), mean over paired seeds; two-level bootstrap when there is more than one seed."""
    from eval import stats as S

    cols = list(fa) + list(fb)
    vals = [metric_values(f, metric, rate_ref) for f in cols]
    ids = sorted(set.intersection(*[set(v) for v in vals])) if vals else []
    if not ids:
        return {"a": a, "b": b, "skipped": "no id is valid in every column"}
    num = np.stack([_arrays(v, ids)[0] for v in vals], axis=1)
    den = np.stack([_arrays(v, ids)[1] for v in vals], axis=1)
    rng = S.rng_for(f"{key}|{a}-{b}")
    R = resample_stat(num, den, B, rng)
    point = num.sum(axis=0) / den.sum(axis=0)
    k = len(fa)
    a_cols, b_cols = list(range(k)), list(range(k, 2 * k))
    samples = S.two_level_contrast(R, a_cols, b_cols, rng) if k > 1 else R[:, 0] - R[:, 1]
    delta = float(np.mean(point[a_cols] - point[b_cols]))
    summ = S.summarize(samples, delta, 0.05)
    vb = float(np.mean(point[b_cols]))
    return {"a": a, "b": b, "seeds": [f.seed for f in fa], "level": "two_level" if k > 1 else "sentence",
            "n": len(ids), "ids_sha256": ids_sha256(ids), "rng_key": f"{key}|{a}-{b}", "delta": delta,
            "ci95": [summ["ci_low"], summ["ci_high"]], "p_two": summ["p_two"], "B": int(B),
            "value_a": float(np.mean(point[a_cols])), "value_b": vb,
            "relative_change": delta / vb if vb else None,
            "per_seed": {str(fa[i].seed): {"a": float(point[i]), "b": float(point[k + i]),
                                           "delta": float(point[i] - point[k + i])} for i in range(k)}}


def interaction(groups: Sequence[Sequence[Folder]], names: Sequence[str], metric: str, key: str,
                rate_ref: Mapping[str, Any] | None, B: int) -> dict[str, Any]:
    """D = (a1 - b1) - (a2 - b2); seed position k paired across all four (D-039 section 6)."""
    from eval import stats as S

    a1, b1, a2, b2 = names
    cols = [f for g in groups for f in g]
    vals = [metric_values(f, metric, rate_ref) for f in cols]
    ids = sorted(set.intersection(*[set(v) for v in vals])) if vals else []
    tag = f"({a1}-{b1})-({a2}-{b2})"
    if not ids:
        return {"terms": list(names), "skipped": "no id is valid in every column"}
    num = np.stack([_arrays(v, ids)[0] for v in vals], axis=1)
    den = np.stack([_arrays(v, ids)[1] for v in vals], axis=1)
    rng = S.rng_for(f"{key}|{tag}")
    R = resample_stat(num, den, B, rng)
    point = num.sum(axis=0) / den.sum(axis=0)
    k = len(groups[0])
    blk = [list(range(i * k, (i + 1) * k)) for i in range(4)]
    X = R[:, blk[0]] - R[:, blk[1]]
    Y = R[:, blk[2]] - R[:, blk[3]]
    xp = point[blk[0]] - point[blk[1]]
    yp = point[blk[2]] - point[blk[3]]
    d = float(np.mean(xp) - np.mean(yp))
    samples = S.two_level_contrast(np.concatenate([X, Y], axis=1), list(range(k)), list(range(k, 2 * k)), rng) \
        if k > 1 else X[:, 0] - Y[:, 0]
    summ = S.summarize(samples, d, 0.05)
    return {"terms": list(names), "seeds": [f.seed for f in groups[0]], "n": len(ids), "ids_sha256": ids_sha256(ids),
            "rng_key": f"{key}|{tag}", "delta": d, "ci95": [summ["ci_low"], summ["ci_high"]],
            "p_two": summ["p_two"], "B": int(B), "delta_1": float(np.mean(xp)), "delta_2": float(np.mean(yp)),
            "per_seed": {str(groups[0][i].seed): {"delta_1": float(xp[i]), "delta_2": float(yp[i])}
                         for i in range(k)}}


def _paired(folders: Sequence[Folder], bases: Sequence[str]) -> tuple[list[list[Folder]], list[int | None]] | str:
    maps = [_by_seed(folders, b) for b in bases]
    if any(not m for m in maps):
        return "a base system is not in the table"
    lufs = {json.dumps(f.cfg.get("lufs")) for m in maps for f in m.values()}
    if len(lufs) > 1:
        return "the systems are in different loudness groups"
    seeds = sorted(set.intersection(*[set(m) for m in maps]), key=lambda s: (s is None, s or 0))
    if not seeds:
        return "no common seed"
    return [[m[s] for s in seeds] for m in maps], seeds


def contrasts_table(folders: Sequence[Folder], set_name: str, rate_ref: Mapping[str, Any] | None,
                    B: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (a, b) in CONTRASTS.items():
        p = _paired(folders, (a, b))
        res: dict[str, Any] = {}
        for metric in METRICS[set_name]:
            key = f"metrics54|{name}|{set_name}|{metric}"
            if isinstance(p, str):
                res[metric] = {"a": a, "b": b, "skipped": p}
                continue
            (fa, fb), _seeds = p
            if not all(metric_values(f, metric, rate_ref) for f in fa + fb):
                res[metric] = {"a": a, "b": b, "skipped": "metric not available in every column"}
                continue
            res[metric] = contrast(fa, fb, metric, key, a, b, rate_ref, B)
        out[name] = res
    for name, ((a1, b1), (a2, b2)) in INTERACTIONS.items():
        p = _paired(folders, (a1, b1, a2, b2))
        res = {}
        for metric in METRICS[set_name]:
            key = f"metrics54|{name}|{set_name}|{metric}"
            if isinstance(p, str):
                res[metric] = {"terms": [a1, b1, a2, b2], "skipped": p}
                continue
            groups, _seeds = p
            if not all(metric_values(f, metric, rate_ref) for g in groups for f in g):
                res[metric] = {"terms": [a1, b1, a2, b2], "skipped": "metric not available in every column"}
                continue
            res[metric] = interaction(groups, (a1, b1, a2, b2), metric, key, rate_ref, B)
        out[name] = res
    return out


# --------------------------------------------------------------------------------------------- common ids, categories

def common_ids_table(folders: Sequence[Folder], rate_ref: Mapping[str, Any] | None) -> dict[str, Any]:
    systems = [f for f in folders if not f.cfg.get("is_reference")] or list(folders)
    sets = []
    for f in systems:
        v = set(metric_values(f, "utmos", rate_ref)) if "utmos" in f.cfg["units"] else set(f.ids)
        if "dur" in f.cfg["units"]:
            v &= {u for u in f.ids if _valid(f.rows.get(("dur", u)))}
        sets.append(v)
    ids = sorted(set.intersection(*sets)) if sets else []
    per: dict[str, Any] = {}
    for f in folders:
        row: dict[str, Any] = {}
        for metric in ("utmos", "dur_ratio_rate_chars", "dur_ratio_rate_syls", "dur_ratio_gt"):
            vals = metric_values(f, metric, rate_ref)
            if vals and all(u in vals for u in ids):
                num, den = _arrays(vals, ids)
                row[metric] = float(num.sum() / den.sum()) if ids else None
        per[f.system] = row
    return {"n": len(ids), "sha256": ids_sha256(ids), "systems": per}


def per_category(folders: Sequence[Folder], tts_eval: Path, rate_ref: Mapping[str, Any] | None) -> dict[str, Any]:
    from eval.decision import JUDGES

    cats: dict[str, list[str]] = {}
    for rec in iter_jsonl(tts_eval):
        cats.setdefault(str(rec.get("category")), []).append(str(rec["id"]))
    out: dict[str, Any] = {}
    for f in folders:
        utm = metric_values(f, "utmos", rate_ref)
        dur = metric_values(f, "dur_ratio_rate_chars", rate_ref)
        rows: dict[str, Any] = {}
        for cat, cids in sorted(cats.items()):
            cids = sorted(c for c in cids if c in set(f.ids))
            u = [utm[i][0] for i in cids if i in utm]
            d_ids = [i for i in cids if i in dur]
            cer = []
            for j in JUDGES:
                rs = [f.score_rows.get(i, {}).get(j) for i in cids]
                if rs and all(r is not None for r in rs):
                    ref = sum(r["ref_chars"] for r in rs)                         # type: ignore[index]
                    cer.append(sum(r["char_errors"] for r in rs) / ref if ref else None)   # type: ignore[index]
            rows[cat] = {"n": len(cids), "utmos_mean": float(np.mean(u)) if u else None, "n_utmos": len(u),
                         "dur_ratio_rate_chars": (sum(dur[i][0] for i in d_ids) / sum(dur[i][1] for i in d_ids))
                         if d_ids else None,
                         "cer_macro": float(np.mean(cer)) if len(cer) == len(JUDGES) and None not in cer else None}
        out[f.system] = rows
    return out


def duration_mismatch(folders: Sequence[Folder]) -> dict[str, Any]:
    bad: dict[str, int] = {}
    checked = 0
    for f in folders:
        n = 0
        for u in f.ids:
            r = f.rows.get(("dur", u))
            judges = f.score_rows.get(u) or {}
            if r is None or r.get("duration_s") is None or not judges:
                continue
            sd = next(iter(judges.values())).get("duration_s")
            if sd is None:
                continue
            checked += 1
            if abs(float(r["duration_s"]) - float(sd)) > 1e-4:
                n += 1
        if n:
            bad[f"{f.set_name}/{f.system}"] = n
    return {"rows_checked": checked, "mismatch": sum(bad.values()), "by_folder": bad}


# --------------------------------------------------------------------------------------------- table

def build_table(root: Path = REPO_ROOT, *, systems: Sequence[str] | None = None, rate_ref: Path | None = None,
                tts_eval: Path | None = None, allow_incomplete: bool = False, contrasts: bool = True,
                categories: bool = False, B: int = B_DEFAULT) -> dict[str, Any]:
    from eval.metrics54 import read_rate_ref

    root = Path(root)
    folders = discover(root, systems)
    if not folders:
        raise EvalError(f"no eval.metrics54 folders under {root / 'experiments'}")
    rr = read_rate_ref(rate_ref)
    table: dict[str, Any] = {
        "generated_at": utc_now(), "tool": {"file": "eval/metrics54_table.py", "sha256": sha256_file(Path(__file__))},
        "options": {"B": int(B), "allow_incomplete": bool(allow_incomplete), "contrasts": bool(contrasts),
                    "per_category": bool(categories), "systems": list(systems) if systems else None},
        "inputs": {rel(f.path): {"summary_sha256": sha256_file(f.path / "summary.json")
                                 if (f.path / "summary.json").is_file() else None,
                                 "rows_sha256": sha256_file(f.path / "rows.jsonl")} for f in folders},
        "rate_ref": rr, "comparability": {}, "checks": {}, "sets": {}}
    if rr is None:
        table["rate_ref_note"] = "no rate-ref file: rate-normalised duration ratios are null"
    for s in SETS:
        fs = [f for f in folders if f.set_name == s]
        if not fs:
            continue
        table["comparability"][s] = check_comparable(fs, allow_incomplete)
        systems_t = {f.system: system_table(f, rr, B) for f in fs}
        entry: dict[str, Any] = {"systems": systems_t, "bases": base_table(systems_t),
                                 "common_ids": common_ids_table(fs, rr)}
        if contrasts:
            entry["contrasts"] = contrasts_table(fs, s, rr, B)
        if categories and s == "tts_eval" and tts_eval is not None and Path(tts_eval).is_file():
            entry["per_category"] = per_category(fs, Path(tts_eval), rr)
        table["sets"][s] = entry
        table["checks"][f"duration_mismatch_{s}"] = duration_mismatch(fs)
    table["checks"]["duration_mismatch"] = sum(v["mismatch"] for k, v in table["checks"].items()
                                               if k.startswith("duration_mismatch_"))
    return table


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.metrics54_table", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="repo root (default: the current directory)")
    ap.add_argument("--out", default="results/metrics54/metrics54_table.json")
    ap.add_argument("--systems", nargs="+", default=None)
    ap.add_argument("--rate-ref", default="experiments/metrics54/speaking_rate_feruza_train.json")
    ap.add_argument("--tts-eval", default="data/tts_eval/tts_eval_v1.jsonl")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--no-contrasts", action="store_true")
    ap.add_argument("--per-category", action="store_true")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()

    def at(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else root / q

    try:
        table = build_table(root, systems=args.systems, rate_ref=at(args.rate_ref), tts_eval=at(args.tts_eval),
                            allow_incomplete=args.allow_incomplete, contrasts=not args.no_contrasts,
                            categories=args.per_category, B=args.B)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1
    write_json(at(args.out), table)
    n = sum(len(v["systems"]) for v in table["sets"].values())
    log(f"metrics54 table: {n} system x set entries -> {at(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
