"""PREREG 5.4 table for the train2 systems (D-046 line "H2 va H4b tizimlari tayyor bo'lgach ..."; eval2, job 3995).
Descriptive only: no registered test, no decision rule, no Holm. Numbers and id hashes only.

Run on the cluster login node from the repo root:
  OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -I tools/analysis/metrics54_train2.py \
      [--out results/train2/metrics54_train2.json] [--B 10000]

Systems (raw form only, D-048 section 7: `<set>_metrics54` paired with `<set>_scores`, lufs null):
- RQ2: m3_vits_scratch_s1, m5_mms_ft_s1 and the equal-steps M3 (experiments/m3_vits_scratch_s1/eval_eqsteps, system
  name m3_vits_scratch_eqsteps_s1; D-044 section 2 item 2);
- RQ4b: the 12 fine-tunes m4_matcha_<V>_<size>_s<k>_init-usc;
- anchors: their 12 train1 scratch twins m4_matcha_<V>_<size>_s<k> (already in the D-048 table) and the ground truth
  (FeruzaSpeech test only).
Per system and set: eval.metrics54_table.system_table (D-048 rng keys `metrics54|ci|<set>|<metric>|<system>`), the seed
means (base_table) and the common-id values (common_ids_table).

Descriptive pairwise contrasts (unregistered; defined here, mirroring the CER keys of D-044 section 3 and D-045
section 3, before any train2 PREREG 5.4 value was looked at): eval.metrics54_table.contrast with key
`metrics54|<analysis>|<set>|<metric>` (rng `<key>|<a>-<b>`), over the ids valid in every column, metrics
eval.metrics54_table.METRICS[<set>]:
- h2: a = m5_mms_ft, b = m3_vits_scratch (one run each: sentence level only);
- h2_eqsteps: a = m5_mms_ft, b = m3_vits_scratch_eqsteps (sentence level only);
- h4b_<V>_<size>: a = m4_matcha_<V>_<size>_init-usc, b = m4_matcha_<V>_<size>, seed k paired with seed k (two level);
- rq3_<size>_usc: a = m4_matcha_C_<size>_init-usc, b = m4_matcha_B_<size>_init-usc (two level).
Delta = a - b, 95 % CI, uncorrected bootstrap p (descriptive). No verdict field.

Checks (the file is written only if all pass):
- pairing: config system, set, lufs null on both sides, audio_fingerprint and refs_sha256 equal to the score folder,
  the run's own scores_check.dir, is_reference only for the ground truth;
- comparability within each set (eval.metrics54_table.check_comparable; one lufs group, no incomplete unit), which
  also ties the train2 folders to the D-048 anchors (same metrics54 version, code, scoring files, unit settings and
  identities, ground-truth audio);
- duration_mismatch 0 with 27000 (TTS-Eval, 27 x 1000) and 5600 (test, 28 x 200) rows checked; common ids 1000 on
  TTS-Eval and 200 (d82a2367..., as in D-048) on test;
- the anchor and ground-truth entries reproduce the D-048 table (results/metrics54/metrics54_table.json, sha
  4e949098...) to 1e-12 (NaN-safe), and the D-048 table is unchanged by the run;
- the macro CER of every paired score folder equals results/train2/train2_stats.json (D-051) to 1e-12.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import metrics54_table as T  # noqa: E402
from eval.common import read_json, rel, sha256_file, utc_now, write_json  # noqa: E402
from eval.metrics54 import read_rate_ref  # noqa: E402

OUT = "results/train2/metrics54_train2.json"
D048_TABLE = "results/metrics54/metrics54_table.json"
D048_SHA_PREFIX = "4e949098a8f096bd"
TRAIN2_STATS = "results/train2/train2_stats.json"
TEST_IDS_SHA_PREFIX = "d82a2367748c039f"
COMMON_N = {"tts_eval": 1000, "feruza_test": 200}
RATE_REF = "experiments/metrics54/speaking_rate_feruza_train.json"
REFS = {"tts_eval": "data/tts_eval/tts_eval_v1.jsonl", "feruza_test": "data/manifests/feruza_test.jsonl"}
SETS = ("tts_eval", "feruza_test")
GT = "ground_truth"
EQ = "m3_vits_scratch_eqsteps_s1"
VITS = ("m3_vits_scratch_s1", "m5_mms_ft_s1", EQ)
H4B = [(v, size) for v in "BC" for size in ("2h", "10h")]
USC_FT = tuple(f"m4_matcha_{v}_{size}_s{k}_init-usc" for v, size in H4B for k in (1, 2, 3))
ANCHORS = tuple(f"m4_matcha_{v}_{size}_s{k}" for v, size in H4B for k in (1, 2, 3))
ROWS_CHECKED = {"tts_eval": 27000, "feruza_test": 5600}
CONTRASTS = {"h2": ("m5_mms_ft", "m3_vits_scratch"), "h2_eqsteps": ("m5_mms_ft", "m3_vits_scratch_eqsteps"),
             **{f"h4b_{v}_{size}": (f"m4_matcha_{v}_{size}_init-usc", f"m4_matcha_{v}_{size}") for v, size in H4B},
             **{f"rq3_{size}_usc": (f"m4_matcha_C_{size}_init-usc", f"m4_matcha_B_{size}_init-usc")
                for size in ("2h", "10h")}}
TOL = 1e-12


def systems_for(set_name):
    return list(VITS) + list(USC_FT) + list(ANCHORS) + ([GT] if set_name == "feruza_test" else [])


def folder_paths(system, set_name):
    if system == GT:
        base = ROOT / "experiments/reference_audio"
    elif system == EQ:
        base = ROOT / "experiments/m3_vits_scratch_s1/eval_eqsteps"
    else:
        base = ROOT / f"experiments/{system}/eval"
    return base / f"{set_name}_metrics54", base / f"{set_name}_scores"


def load(system, set_name, fails):
    mdir, sdir = folder_paths(system, set_name)
    f = T.load_folder(mdir, system)
    scfg = read_json(sdir / "config.json")
    tag = f"{set_name}/{system}"
    if f.set_name != set_name:
        fails.append(f"{tag}: set {f.set_name}")
    if f.cfg.get("system") != system:
        fails.append(f"{tag}: config system {f.cfg.get('system')}")
    if f.cfg.get("lufs") is not None or scfg.get("lufs") is not None:
        fails.append(f"{tag}: lufs metrics54 {f.cfg.get('lufs')} scores {scfg.get('lufs')} (expected null)")
    for k in ("audio_fingerprint", "refs_sha256"):
        if scfg.get(k) != f.cfg.get(k):
            fails.append(f"{tag}: {k} differs between the metrics54 and score folders")
    if (f.cfg.get("scores_check") or {}).get("dir") != rel(sdir):
        fails.append(f"{tag}: scores_check.dir {(f.cfg.get('scores_check') or {}).get('dir')} != {rel(sdir)}")
    if bool(f.cfg.get("is_reference")) != (system == GT):
        fails.append(f"{tag}: is_reference {f.cfg.get('is_reference')}")
    inputs = {"metrics54": rel(mdir), "scores": rel(sdir)}
    for name, p in (("m54_config", mdir / "config.json"), ("m54_rows", mdir / "rows.jsonl"),
                    ("m54_summary", mdir / "summary.json"), ("scores_config", sdir / "config.json"),
                    ("scores_summary", sdir / "summary.json"), ("scores_utterances", sdir / "utterances.jsonl")):
        inputs[f"{name}_sha256"] = sha256_file(p)
    return f, inputs


def compare(a, b, path, diffs, tol=TOL):
    """Max abs difference over numeric leaves; any structural or non-numeric difference is listed."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs["mismatch"].append(f"{path}: keys {sorted(map(str, set(a) ^ set(b)))}")
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}.{k}", diffs, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs["mismatch"].append(f"{path}: length")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", diffs, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = 0.0 if a == b else abs(float(a) - float(b))
        diffs["n"] += 1
        if not d <= tol:                               # also catches NaN against anything
            diffs["mismatch"].append(f"{path}: {d:.3e}")
        else:
            diffs["max_abs"] = max(diffs["max_abs"], d)
    elif a != b:
        diffs["mismatch"].append(f"{path}: value")


def contrasts(fs, set_name, rr, B):
    out = {}
    for name, (a, b) in CONTRASTS.items():
        p = T._paired(fs, (a, b))
        res = {}
        for metric in T.METRICS[set_name]:
            key = f"metrics54|{name}|{set_name}|{metric}"
            if isinstance(p, str):
                res[metric] = {"a": a, "b": b, "skipped": p}
                continue
            (fa, fb), _seeds = p
            if not all(T.metric_values(f, metric, rr) for f in fa + fb):
                res[metric] = {"a": a, "b": b, "skipped": "metric not available in every column"}
                continue
            res[metric] = T.contrast(fa, fb, metric, key, a, b, rr, B)
        out[name] = res
    return out


def expected_cer(stats, set_name, system):
    R = stats["sets"][set_name]
    base, seed = T.parse_system(system)
    if system in VITS:
        return R["vits_macro_cer"][base]
    if system in USC_FT or system in ANCHORS:
        return R["matcha_macro_cer_per_seed"][f"{base}|s{seed}"]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--B", type=int, default=T.B_DEFAULT)
    args = ap.parse_args(argv)
    out_path = (ROOT / args.out).resolve()
    if out_path.parent == (ROOT / D048_TABLE).parent.resolve():
        sys.exit("refusing to write into results/metrics54 (the D-048 table must stay unchanged)")
    d048_sha = sha256_file(ROOT / D048_TABLE)
    fails = []
    if not d048_sha.startswith(D048_SHA_PREFIX):
        fails.append(f"D-048 table sha {d048_sha[:16]} != {D048_SHA_PREFIX}")
    d048 = json.loads((ROOT / D048_TABLE).read_text(encoding="utf-8"))
    stats = json.loads((ROOT / TRAIN2_STATS).read_text(encoding="utf-8"))
    rr = read_rate_ref(ROOT / RATE_REF)
    table = {"generated_at": utc_now(),
             "tool": {"file": "tools/analysis/metrics54_train2.py", "sha256": sha256_file(Path(__file__).resolve()),
                      "metrics54_table_sha256": sha256_file(Path(T.__file__))},
             "options": {"B": int(args.B)}, "form": "raw (lufs null), D-048 section 7",
             "rate_ref": rr, "rate_ref_sha256": sha256_file(ROOT / RATE_REF),
             "refs_sha256": {s: sha256_file(ROOT / p) for s, p in REFS.items()},
             "d048_table_sha256": d048_sha, "train2_stats_sha256": sha256_file(ROOT / TRAIN2_STATS),
             "contrast_keys": {k: {"a": a, "b": b} for k, (a, b) in CONTRASTS.items()},
             "notes": ["descriptive only: no registered test, no decision rule, no Holm, no verdict",
                       "VITS rows are one run each: CIs cover sentence resampling only (shu run'lar orasida)",
                       "h4b / rq3_usc contrasts pair seed k with seed k; 3 seeds is not seed-level evidence",
                       "init-usc systems were pretrained on USC (one run per variant, D-045); the train1 scratch "
                       "twins are the D-048 rows"],
             "inputs": {}, "comparability": {}, "checks": {}, "sets": {}}
    for s in SETS:
        fs = []
        for sysname in systems_for(s):
            f, inputs = load(sysname, s, fails)
            fs.append(f)
            table["inputs"][f"{s}/{sysname}"] = inputs
        comp = T.check_comparable(fs, allow_incomplete=False)
        table["comparability"][s] = comp
        if list(comp["lufs_groups"]) != ["null"]:
            fails.append(f"{s}: lufs groups {list(comp['lufs_groups'])}")
        systems_t = {f.system: T.system_table(f, rr, args.B) for f in fs}
        bases = T.base_table(systems_t)
        common = T.common_ids_table(fs, rr)
        if common["n"] != COMMON_N[s] or (s == "feruza_test" and not common["sha256"].startswith(TEST_IDS_SHA_PREFIX)):
            fails.append(f"{s}: common ids n {common['n']} sha {common['sha256'][:16]}")
        dm = T.duration_mismatch(fs)
        table["checks"][f"duration_mismatch|{s}"] = dm
        if dm["mismatch"] or dm["rows_checked"] != ROWS_CHECKED[s]:
            fails.append(f"{s}: duration_mismatch {dm['mismatch']} rows_checked {dm['rows_checked']}")
        table["sets"][s] = {"systems": systems_t, "bases": bases, "common_ids": common,
                            "contrasts": contrasts(fs, s, rr, args.B)}
        # macro CER of the paired score folders == results/train2/train2_stats.json
        for n, t in systems_t.items():
            want = expected_cer(stats, s, n)
            if want is None:
                continue
            mine = ((t.get("scores") or {}).get("macro") or {}).get("cer")
            d = abs(mine - want) if mine is not None else float("inf")
            table["checks"][f"cer_vs_train2_stats|{s}|{n}"] = d
            if not d <= TOL:
                fails.append(f"{s}/{n}: macro CER differs from train2_stats by {d:.3e}")
        # the anchors and the ground truth reproduce the D-048 table
        for a in list(ANCHORS) + ([GT] if s == "feruza_test" else []):
            diffs = {"max_abs": 0.0, "n": 0, "mismatch": []}
            compare(systems_t[a], d048["sets"][s]["systems"][a], f"{s}/{a}", diffs)
            table["checks"][f"d048_reproduced|{s}|{a}"] = {"numeric_leaves": diffs["n"], "max_abs_diff": diffs["max_abs"],
                                                          "mismatch": diffs["mismatch"][:5]}
            if diffs["mismatch"]:
                fails.append(f"{s}/{a}: differs from D-048 ({len(diffs['mismatch'])}; {diffs['mismatch'][0]})")
    if sha256_file(ROOT / D048_TABLE) != d048_sha:
        fails.append("the D-048 table changed during the run")
    table["checks"]["failures"] = fails
    if fails:
        for m in fails:
            print("FAIL", m)
        return 1
    write_json(out_path, table)
    n = sum(len(v["systems"]) for v in table["sets"].values())
    print(f"metrics54_train2: {n} system x set entries, checks ok -> {rel(out_path)} sha256 {sha256_file(out_path)[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
