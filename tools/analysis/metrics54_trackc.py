"""Track C PREREG 5.4 table (D-049 section 5; D-046 sections 3-5; recipes/trackc/README.md D7 and section 4).
Descriptive only: no registered test, no decision rule, no Holm, no new contrast. Numbers and id hashes only.

Run on the cluster login node from the repo root:
  OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -I tools/analysis/metrics54_trackc.py \
      [--out results/trackc/metrics54_trackc.json] [--B 10000]

Systems: the three Track C systems, the anchors m4_matcha_B_full_s1..s3, m6_f5_A_s1, m6_f5_Asyl_s1 and the ground
truth (FeruzaSpeech test only). Two forms, each folder paired with the eval.score folder of the same loudness:
- raw (primary, D-048 section 7 global UTMOS rule): `<set>_metrics54` with `<set>_scores` (lufs null);
- lufs23 (sensitivity, D-049 section 4): `<set>_metrics54_lufs23` with `<set>_scores_lufs23` (lufs -23; the ground
  truth side is normalised too, so the lufs23 reference metrics use the lufs23 ground-truth folder).
eval.metrics54_table.load_folder always pairs with `<set>_scores`; here the score summary and rows are re-read from
the form's own score folder, and the pairing (lufs, audio_fingerprint, refs_sha256) is asserted.

Per system, set and form: eval.metrics54_table.system_table (UTMOS, durations, WORLD, ECAPA, 95 % sentence-bootstrap
CIs with B = 10 000 and the D-048 rng keys `metrics54|ci|<set>|<metric>|<system>`), the seed means of the Matcha base
(base_table) and the common-id values (common_ids_table; on TTS-Eval the 991 ids, sha c70d637b..., D-048 section 6).
The raw and lufs23 forms share each CI's rng key on purpose (common random numbers: the same sentence weights).

Speaker rules:
- D7: on FeruzaSpeech test the reference metrics (MCD-DTW, log-F0 RMSE, V/UV, ECAPA) of the P0 rows
  (trackc_mms_zeroshot, trackc_omnivoice_design) are computed and flagged `speaker_mismatched=true`; no cross-system
  conclusion is drawn from them.
- P1 (trackc_omnivoice_fzref): its ECAPA values are reported only as `prompt_cloning_similarity`, in their own column,
  never ranked against trained systems (README section 4). Its outputs stay on the cluster; this file holds numbers only.
- The table has no ranking and no "best" field. Every table is an uncontrolled comparison (D-046 section 4).

lufs_shift: per system, set and metric, lufs23 minus raw on the ids valid in both forms, with a paired 95 % sentence
bootstrap CI (rng key `metrics54_trackc|lufs_shift|<set>|<metric>|<system>`). It describes the measurement's loudness
sensitivity, not a system difference.

Checks (the file is written only if all pass):
- pairing: lufs, audio_fingerprint, refs_sha256 and the run's own `scores_check.dir` match the form's score folder;
  config system and is_reference as expected;
- comparability within each set and form, and across the two forms of a set (lufs groups exactly null and -23.0),
  via eval.metrics54_table.check_comparable; no incomplete unit;
- duration_mismatch 0 with 7982 (TTS-Eval) and 1800 (test) rows checked; common ids 991 (c70d637b...) on TTS-Eval and
  200 (d82a2367..., as in D-048) on test;
- D7: exactly MMS and P0 flagged on test, on all six reference metrics, in systems and report cells; P1 ECAPA only
  in its unranked report column;
- the raw anchor and ground-truth entries reproduce the D-048 table (results/metrics54/metrics54_table.json,
  sha 4e949098...) to 1e-12 (NaN-safe), and the D-048 table is unchanged by the run;
- the macro CER of every paired score folder (Track C, F5, ground truth; the Matcha seed mean) equals
  results/trackc/trackc_stats.json to 1e-12.
The ground-truth ecapa_cos_same (1.0 by definition) is left out of lufs_shift.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import metrics54_table as T  # noqa: E402
from eval import stats as S  # noqa: E402
from eval.common import read_json, rel, sha256_file, utc_now, write_json  # noqa: E402
from eval.metrics54 import read_rate_ref  # noqa: E402

OUT = "results/trackc/metrics54_trackc.json"
D048_TABLE = "results/metrics54/metrics54_table.json"
D048_SHA_PREFIX = "4e949098a8f096bd"
TRACKC_STATS = "results/trackc/trackc_stats.json"
LE30_SHA_PREFIX = "c70d637b56614d21"
TEST_IDS_SHA_PREFIX = "d82a2367748c039f"            # the 200 FeruzaSpeech test ids, as in the D-048 table
COMMON_N = {"tts_eval": (991, LE30_SHA_PREFIX), "feruza_test": (200, TEST_IDS_SHA_PREFIX)}
ROWS_CHECKED = {"tts_eval": 7982, "feruza_test": 1800}   # duration_mismatch rows: 8 x 1000 - 2 x 9 F5 too_long; 9 x 200
RATE_REF = "experiments/metrics54/speaking_rate_feruza_train.json"
REFS = {"tts_eval": "data/tts_eval/tts_eval_v1.jsonl", "feruza_test": "data/manifests/feruza_test.jsonl"}
TRACKC = ("trackc_mms_zeroshot", "trackc_omnivoice_design", "trackc_omnivoice_fzref")
ANCHORS = ("m4_matcha_B_full_s1", "m4_matcha_B_full_s2", "m4_matcha_B_full_s3", "m6_f5_A_s1", "m6_f5_Asyl_s1")
GT = "ground_truth"
FORMS = {"raw": ("_metrics54", "_scores", None), "lufs23": ("_metrics54_lufs23", "_scores_lufs23", -23.0)}
SETS = ("tts_eval", "feruza_test")
CONDITION = {"trackc_mms_zeroshot": "P0 (MMS single voice; not the FeruzaSpeech speaker)",
             "trackc_omnivoice_design": "P0 (voice design instruct=female; not the FeruzaSpeech speaker)",
             "trackc_omnivoice_fzref": "P1 exploratory (prompt clone of the FeruzaSpeech train clip D-F5-6)",
             GT: "reference recordings"}
MISMATCHED = ("trackc_mms_zeroshot", "trackc_omnivoice_design")
PROMPT_CLONE = "trackc_omnivoice_fzref"
REF_METRICS = ("mcd_db", "logf0_rmse_cents", "vuv_error", "ecapa_cos_same", "ecapa_cos_cyclic",
               "ecapa_cos_centroid_loo")
ECAPA = ("ecapa_cos_same", "ecapa_cos_cyclic", "ecapa_cos_centroid_loo")
STATS_NAME = {"trackc_mms_zeroshot": "trackc_mms_zeroshot", "trackc_omnivoice_design": "trackc_omnivoice_design",
              "trackc_omnivoice_fzref": "trackc_omnivoice_fzref", "m6_f5_A_s1": "m6_f5_A",
              "m6_f5_Asyl_s1": "m6_f5_Asyl", GT: GT}
MATCHA_SEEDS = ("m4_matcha_B_full_s1", "m4_matcha_B_full_s2", "m4_matcha_B_full_s3")
TOL = 1e-12


def condition(system):
    return CONDITION.get(system, "trained on FeruzaSpeech (the test speaker)")


def systems_for(set_name):
    return list(TRACKC) + list(ANCHORS) + ([GT] if set_name == "feruza_test" else [])


def folder_paths(system, set_name, form):
    msuf, ssuf, _ = FORMS[form]
    base = ROOT / ("experiments/reference_audio" if system == GT else f"experiments/{system}/eval")
    return base / f"{set_name}{msuf}", base / f"{set_name}{ssuf}"


def load_pair(system, set_name, form, fails):
    """eval.metrics54 folder re-paired with the eval.score folder of the same form."""
    mdir, sdir = folder_paths(system, set_name, form)
    f = T.load_folder(mdir, system)
    f.scores_summary = read_json(sdir / "summary.json", default=None)
    f.score_rows = {}
    for r in T._read_rows(sdir / "utterances.jsonl"):
        f.score_rows.setdefault(r["id"], {})[r["judge"]] = {"char_errors": int(r["char_errors"]),
                                                          "ref_chars": int(r["ref_chars"]),
                                                          "duration_s": r.get("duration_s")}
    scfg = read_json(sdir / "config.json")
    lufs = FORMS[form][2]
    tag = f"{set_name}/{form}/{system}"
    if f.set_name != set_name:
        fails.append(f"{tag}: set {f.set_name}")
    if f.cfg.get("system") != system:
        fails.append(f"{tag}: config system {f.cfg.get('system')}")
    if f.cfg.get("lufs") != lufs or scfg.get("lufs") != lufs:
        fails.append(f"{tag}: lufs metrics54 {f.cfg.get('lufs')} scores {scfg.get('lufs')} expected {lufs}")
    for k in ("audio_fingerprint", "refs_sha256"):
        if scfg.get(k) != f.cfg.get(k):
            fails.append(f"{tag}: {k} differs between the metrics54 and score folders")
    # audio_fingerprint is the same in both forms, so also require the run's own record of its score folder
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


def annotate(t, f):
    t["speaker_condition"] = condition(f.system)
    if f.set_name == "feruza_test":
        mism = f.system in MISMATCHED
        t["speaker_mismatched"] = mism
        t["speaker_mismatched_metrics"] = [m for m in REF_METRICS if m in t["ci"]] if mism else []
        if f.system == PROMPT_CLONE:
            t["prompt_cloning_similarity"] = {"ranked": False, **{m: t["ci"][m] for m in ECAPA if m in t["ci"]}}
    return t


def cell(t, metric):
    c = (t.get("ci") or {}).get(metric)
    return None if c is None else {"point": c["point"], "ci95": c["ci95"], "n": c["n"]}


def report_rows(set_name, systems_t, bases, common):
    """Flat rows for the paper table: no ranking; flagged cells keep their values with speaker_mismatched=true;
    P1 ECAPA only in prompt_cloning_similarity; the ground truth carries its ECAPA baselines (cyclic, centroid LOO)."""
    metrics = T.CI_METRICS[set_name]
    rows = []
    for s, t in systems_t.items():
        row = {"system": s, "speaker_condition": t["speaker_condition"], "lufs": t["lufs"]}
        for m in metrics:
            if m in ECAPA and (s == PROMPT_CLONE or (s == GT and m == "ecapa_cos_same")):
                continue
            c = cell(t, m)
            if c is not None and s in MISMATCHED and m in REF_METRICS:
                c["speaker_mismatched"] = True
            row[m] = c
        if s == PROMPT_CLONE and set_name == "feruza_test":
            row["prompt_cloning_similarity"] = {"ranked": False, **{m: cell(t, m) for m in ECAPA}}
        row["common_ids"] = common["systems"].get(s)
        rows.append(row)
    matcha = bases.get("m4_matcha_B_full")
    base_row = None
    if matcha:
        base_row = {"system": "m4_matcha_B_full (mean of seeds)", "seeds": matcha["seeds"], "mean": matcha["mean"],
                    "per_seed": matcha["per_seed"]}
    return {"rows": rows, "matcha_seed_mean": base_row, "common_ids": {"n": common["n"], "sha256": common["sha256"]},
            "ranking": None,
            "notes": ["uncontrolled comparison (D-046 section 4); no ranking; no 'best Uzbek TTS' claim",
                      "each Track C and F5 row is one run: CIs cover sentence resampling only (shu run'lar orasida)",
                      "P0 rows: the reference metrics are speaker-mismatched (D7) and carry no cross-system reading",
                      "P1 ECAPA = prompt-cloning similarity, never ranked against trained systems",
                      "TTS-Eval comparisons with an F5 row use the 991 common ids (common_ids)"]}


def lufs_shift(fr, fl, set_name, rr, B):
    out = {}
    for m in T.CI_METRICS[set_name]:
        if fr.system == GT and m == "ecapa_cos_same":
            continue                                   # 1.0 by definition (the recording against itself)
        vr, vl = T.metric_values(fr, m, rr), T.metric_values(fl, m, rr)
        ids = sorted(set(vr) & set(vl))
        if not ids:
            continue
        nr, dr = T._arrays(vr, ids)
        nl, dl = T._arrays(vl, ids)
        key = f"metrics54_trackc|lufs_shift|{set_name}|{m}|{fr.system}"
        R = T.resample_stat(np.stack([nr, nl], axis=1), np.stack([dr, dl], axis=1), B, S.rng_for(key))
        pr, pl = float(nr.sum() / dr.sum()), float(nl.sum() / dl.sum())
        lo, hi = np.quantile(R[:, 1] - R[:, 0], [0.025, 0.975], method="linear")
        out[m] = {"raw": pr, "lufs23": pl, "delta": pl - pr, "ci95": [float(lo), float(hi)], "n": len(ids),
                  "n_raw": len(vr), "n_lufs23": len(vl), "B": int(B), "rng_key": key}
    return out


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--B", type=int, default=T.B_DEFAULT)
    args = ap.parse_args(argv)
    out_path = (ROOT / args.out).resolve()
    if out_path == (ROOT / D048_TABLE).resolve() or out_path.parent == (ROOT / D048_TABLE).parent.resolve():
        sys.exit("refusing to write into results/metrics54 (the D-048 table must stay unchanged)")
    d048_sha = sha256_file(ROOT / D048_TABLE)
    fails = []
    if not d048_sha.startswith(D048_SHA_PREFIX):
        fails.append(f"D-048 table sha {d048_sha[:16]} != {D048_SHA_PREFIX}")
    d048 = json.loads((ROOT / D048_TABLE).read_text(encoding="utf-8"))
    stats = json.loads((ROOT / TRACKC_STATS).read_text(encoding="utf-8"))
    rr = read_rate_ref(ROOT / RATE_REF)
    table = {"generated_at": utc_now(),
             "tool": {"file": "tools/analysis/metrics54_trackc.py", "sha256": sha256_file(Path(__file__).resolve()),
                      "metrics54_table_sha256": sha256_file(Path(T.__file__))},
             "options": {"B": int(args.B)}, "decision": "D-049 section 5",
             "rate_ref": rr, "rate_ref_sha256": sha256_file(ROOT / RATE_REF),
             "refs_sha256": {s: sha256_file(ROOT / p) for s, p in REFS.items()},
             "d048_table_sha256": d048_sha, "inputs": {}, "comparability": {}, "checks": {}, "sets": {}}
    folders = {}
    for s in SETS:
        table["sets"][s] = {}
        for form in FORMS:
            fs = []
            for sysname in systems_for(s):
                f, inputs = load_pair(sysname, s, form, fails)
                fs.append(f)
                folders[(s, form, sysname)] = f
                table["inputs"][f"{s}/{form}/{sysname}"] = inputs
            comp = T.check_comparable(fs, allow_incomplete=False)
            table["comparability"][f"{s}/{form}"] = comp
            if len(comp["lufs_groups"]) != 1:
                fails.append(f"{s}/{form}: lufs groups {list(comp['lufs_groups'])}")
            systems_t = {f.system: annotate(T.system_table(f, rr, args.B), f) for f in fs}
            bases = T.base_table(systems_t)
            common = T.common_ids_table(fs, rr)
            n_exp, sha_exp = COMMON_N[s]
            if not (common["n"] == n_exp and common["sha256"].startswith(sha_exp)):
                fails.append(f"{s}/{form}: common ids n {common['n']} sha {common['sha256'][:16]}")
            dm = T.duration_mismatch(fs)
            table["checks"][f"duration_mismatch|{s}|{form}"] = dm
            if dm["mismatch"] or dm["rows_checked"] != ROWS_CHECKED[s]:
                fails.append(f"{s}/{form}: duration_mismatch {dm['mismatch']} rows_checked {dm['rows_checked']}")
            report = report_rows(s, systems_t, bases, common)
            table["sets"][s][form] = {"systems": systems_t, "bases": bases, "common_ids": common, "report": report}
            # D7: exactly MMS and P0 are flagged on the test set, on all six reference metrics, in systems and report
            if s == "feruza_test":
                flagged = {n for n, t in systems_t.items() if t.get("speaker_mismatched")}
                if flagged != set(MISMATCHED):
                    fails.append(f"{s}/{form}: speaker_mismatched set {sorted(flagged)}")
                for n in MISMATCHED:
                    if systems_t[n]["speaker_mismatched_metrics"] != list(REF_METRICS):
                        fails.append(f"{s}/{form}/{n}: flagged metrics {systems_t[n]['speaker_mismatched_metrics']}")
                for row in report["rows"]:
                    for m in REF_METRICS:
                        c = row.get(m)
                        if c is not None and bool(c.get("speaker_mismatched")) != (row["system"] in MISMATCHED):
                            fails.append(f"{s}/{form}/{row['system']}: report cell {m} flag")
                p1 = next(r for r in report["rows"] if r["system"] == PROMPT_CLONE)
                if any(m in p1 for m in ECAPA) or p1["prompt_cloning_similarity"].get("ranked") is not False:
                    fails.append(f"{s}/{form}: P1 ECAPA outside prompt_cloning_similarity")
            # macro CER of the paired score folders == results/trackc/trackc_stats.json (D-049), every system
            checks = [(n, (systems_t[n]["scores"] or {}).get("macro", {}).get("cer"), stats_name)
                      for n, stats_name in STATS_NAME.items() if n in systems_t]
            seeds = [(systems_t[n]["scores"] or {}).get("macro", {}).get("cer") for n in MATCHA_SEEDS]
            checks.append(("m4_matcha_B_full (mean of seeds)",
                           None if None in seeds else float(np.mean(seeds)), "m4_matcha_B_full"))
            for n, mine, stats_name in checks:
                theirs = stats["sets"][s][form]["systems"][stats_name]["cer"]
                d = abs(mine - theirs) if mine is not None else float("inf")
                table["checks"][f"cer_vs_trackc_stats|{s}|{form}|{n}"] = d
                if not d <= TOL:
                    fails.append(f"{s}/{form}/{n}: macro CER differs from trackc_stats by {d:.3e}")
            # raw anchors and ground truth reproduce the D-048 table
            if form == "raw":
                for a in [x for x in systems_for(s) if x not in TRACKC]:
                    diffs = {"max_abs": 0.0, "n": 0, "mismatch": []}
                    ref_entry = d048["sets"][s]["systems"][a]
                    added = {"speaker_condition", "speaker_mismatched", "speaker_mismatched_metrics"}
                    mine = {k: v for k, v in systems_t[a].items() if k not in added}
                    compare(mine, ref_entry, f"{s}/{a}", diffs)
                    table["checks"][f"d048_reproduced|{s}|{a}"] = {"numeric_leaves": diffs["n"],
                                                                  "max_abs_diff": diffs["max_abs"],
                                                                  "mismatch": diffs["mismatch"][:5]}
                    if diffs["mismatch"]:
                        fails.append(f"{s}/{a}: differs from D-048 ({len(diffs['mismatch'])}; {diffs['mismatch'][0]})")
        # lufs_shift pairs the two forms: they must be comparable apart from lufs (null vs -23.0)
        both = T.check_comparable([folders[(s, f, n)] for f in FORMS for n in systems_for(s)], allow_incomplete=False)
        table["comparability"][f"{s}/raw+lufs23"] = both
        if set(both["lufs_groups"]) != {"null", "-23.0"}:
            fails.append(f"{s}: cross-form lufs groups {list(both['lufs_groups'])}")
        table["sets"][s]["lufs_shift"] = {
            sysname: lufs_shift(folders[(s, "raw", sysname)], folders[(s, "lufs23", sysname)], s, rr, args.B)
            for sysname in systems_for(s)}
    if sha256_file(ROOT / D048_TABLE) != d048_sha:
        fails.append("the D-048 table changed during the run")
    table["checks"]["failures"] = fails
    if fails:
        for m in fails:
            print("FAIL", m)
        return 1
    write_json(out_path, table)
    n = sum(len(v[f]["systems"]) for v in table["sets"].values() for f in FORMS)
    print(f"metrics54_trackc: {n} system x set x form entries, checks ok -> {rel(out_path)} "
          f"sha256 {sha256_file(out_path)[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
