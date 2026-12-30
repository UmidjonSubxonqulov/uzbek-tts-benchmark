"""Track C statistics exactly as fixed before the job in recipes/trackc/README.md section 13 and D-046 section 4
(descriptive only: no registered test, no decision rule, no Holm). Numbers only; no text, no utterance ids.

Run on the cluster login node from the repo root:
  OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_trackc.py
Writes results/trackc/trackc_stats.json and prints a compact summary.

Keys (D-046 section 4):
- per system s, set X in {tts_eval, tts_eval_le30, feruza_test} and form F in {lufs23 (primary), raw}: macro CER over
  the 3 judges with a sentence-bootstrap 95 % CI (B = 10 000, rng key `trackc|<X>|cer|<F>|<s>`, seeds (1,)), the
  per-judge CER, macro WER and SylER, the failure rate (CER > 0.5), synthesis failures, the counts of
  duration_s > 25 and of `long` (> 30 s) clips;
- the descriptive paired contrast `trackc|<X>|cer|lufs23`, a = trackc_omnivoice_fzref, b = trackc_omnivoice_design
  (the prompt effect), via eval.decision.contrast with seeds (1,) on both sides (sentence-paired).
- The F5-uz contrast of README section 13 is not computed: F5-uz was excluded by D-046 section 1.
- Anchors (ground truth on the test set, m4_matcha_B_full s1..s3, m6_f5_A_s1, m6_f5_Asyl_s1) appear as per-system rows
  only. Matcha (3 seeds): per-seed rows and their mean; its CI uses one shared sentence resample of all three seeds
  (seed variance is not in it; the per-seed rows show it). This reading of the per-system key for the one 3-seed row
  was fixed after the job; the literal seeds (1,) CI of seed 1 is given next to it (`seed1`, rng key
  `trackc|<X>|cer|<F>|m4_matcha_B_full_s1`). There is no Track C vs anchor contrast.
- Every CI covers sentence resampling only: each Track C and F5 row is one run, so run-to-run variance is not measured.
- The levels audit (README section 7 item 4) is copied next to the tables (numbers only).
Reporting rules (D-046 section 4): every table is an uncontrolled comparison; no "best Uzbek TTS" claim; P0 rows carry
the voice-mismatch caveat on FeruzaSpeech-test numbers; comparisons that involve an F5-family row use tts_eval_le30.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import decision as D  # noqa: E402
from eval import stats as S  # noqa: E402
from eval.common import read_json  # noqa: E402

B = D.B_DEFAULT
LE30_SHA_PREFIX = "c70d637b56614d21"   # D-041 section 7
TRACKC = ("trackc_mms_zeroshot", "trackc_omnivoice_design", "trackc_omnivoice_fzref")
PROMPT = {"trackc_mms_zeroshot": "none (single voice)", "trackc_omnivoice_design": "P0", "trackc_omnivoice_fzref": "P1"}
MATCHA = "m4_matcha_B_full"
F5 = ("m6_f5_A", "m6_f5_Asyl")
FORMS = {"lufs23": "_scores_lufs23", "raw": "_scores"}
SETS = ("tts_eval", "tts_eval_le30", "feruza_test")
CONTRAST = ("trackc_omnivoice_fzref", "trackc_omnivoice_design")


def le30_ids():
    d = json.loads((ROOT / "experiments/m6_f5_durations/tts_eval.json").read_text(encoding="utf-8"))
    ids = sorted(i for i, v in d["items"].items() if v["total_frames"] * d["hop_length"] / d["sample_rate"] <= 30)
    h = hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()
    assert h.startswith(LE30_SHA_PREFIX), h
    return ids, h


def base_set(x):
    return "tts_eval" if x == "tts_eval_le30" else x


def system_dirs(x, form):
    """{(system, seed): score folder} of every system that has set x."""
    s, suf = base_set(x), FORMS[form]
    dirs = {(t, 1): f"experiments/{t}/eval/{s}{suf}" for t in TRACKC}
    dirs.update({(MATCHA, k): f"experiments/{MATCHA}_s{k}/eval/{s}{suf}" for k in (1, 2, 3)})
    dirs.update({(f, 1): f"experiments/{f}_s1/eval/{s}{suf}" for f in F5})
    if s == "feruza_test":
        dirs[("ground_truth", 1)] = f"experiments/reference_audio/feruza_test{suf}"
    return dirs


def seeds_of(dirs, system):
    return sorted(k for (t, k) in dirs if t == system)


def macro_ci(counts, ref, system, seeds, key):
    """Macro CER over judges (and seeds) with a sentence-bootstrap 95 % CI from one shared resample."""
    cols = [(j, system, k) for j in D.JUDGES for k in seeds]
    R, point = D.resample(counts, ref, cols, B, key)
    s = S.summarize(R.mean(axis=1), float(point.mean()), alpha=0.05)
    return {"cer": s["diff"], "ci95": [s["ci_low"], s["ci_high"]], "B": s["B"], "rng_key": key, "seeds": list(seeds)}


def corpus_rate(counts, ref, system, seeds, judges=D.JUDGES):
    r = int(np.asarray(ref, dtype=np.int64).sum())
    return float(np.mean([[int(np.asarray(counts[(j, system, k)]).sum()) / r for j in judges] for k in seeds]))


def row_facts(folder, ids):
    """Failure rate (CER > 0.5) per judge, synthesis failures, duration_s > 25, `long` clips, loudness flags."""
    want = set(ids)
    fail = {j: 0 for j in D.JUDGES}
    rows = {j: 0 for j in D.JUDGES}
    seen = {}
    for line in (ROOT / folder / "utterances.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["id"] not in want or r["judge"] not in fail:
            continue
        rows[r["judge"]] += 1
        fail[r["judge"]] += int(bool(r["failure"]))
        seen.setdefault(r["id"], (r.get("audio_failure"), float(r.get("duration_s") or 0.0),
                                  tuple(r.get("audio_flags") or ())))
    n = len(want)
    assert len(seen) == n and all(v == n for v in rows.values()), (folder, len(seen), n, rows)
    return {"n": n,
            "failure_rate_per_judge": {j: fail[j] / n for j in D.JUDGES},
            "failure_rate_macro": float(np.mean([fail[j] / n for j in D.JUDGES])),
            "synth_failed": sum(1 for a, _, _ in seen.values() if a == "synth_failed"),
            "audio_failure_other": sum(1 for a, _, _ in seen.values() if a and a != "synth_failed"),
            "dur_gt25": sum(1 for _, d, _ in seen.values() if d > 25),
            "long_gt30": sum(1 for _, _, f in seen.values() if "long" in f),
            "loudness_skipped": sum(1 for _, _, f in seen.values() if "loudness_skipped" in f),
            "silent": sum(1 for _, _, f in seen.values() if "silent" in f)}


def set_block(x, form, ids):
    dirs = system_dirs(x, form)
    want_lufs = -23.0 if form == "lufs23" else None
    for d in dirs.values():
        assert read_json(ROOT / d / "config.json")["lufs"] == want_lufs, (d, form)
    cnt, ref, got = D.load_counts(dirs, ids=ids)
    cw, rw, _ = D.load_counts(dirs, ids=got, field="word_errors")
    cs, rs, _ = D.load_counts(dirs, ids=got, field="syl_errors")
    out = {"n_sentences": len(got), "systems": {}}
    for system in sorted({t for t, _ in dirs}):
        seeds = seeds_of(dirs, system)
        row = macro_ci(cnt, ref, system, seeds, f"trackc|{x}|cer|{form}|{system}")
        row["per_judge_cer"] = {j: corpus_rate(cnt, ref, system, seeds, (j,)) for j in D.JUDGES}
        row["wer"] = corpus_rate(cw, rw, system, seeds)
        row["syler"] = corpus_rate(cs, rs, system, seeds)
        if len(seeds) > 1:
            row["per_seed_cer"] = {str(k): corpus_rate(cnt, ref, system, (k,)) for k in seeds}
            row["ci_note"] = ("one shared sentence resample of all seeds; seed variance not included; this reading of "
                              "the per-system key for the 3-seed anchor was fixed after the job")
            row["seed1"] = macro_ci(cnt, ref, system, (1,), f"trackc|{x}|cer|{form}|{system}_s1")
        else:
            row["runs"] = 1
        facts = [row_facts(dirs[(system, k)], got) for k in seeds]
        row["rows"] = facts[0] if len(facts) == 1 else {"per_seed": {str(k): f for k, f in zip(seeds, facts)}}
        if system in PROMPT:
            row["prompt"] = PROMPT[system]
            row["voice_mismatch_caveat"] = bool(base_set(x) == "feruza_test" and PROMPT[system] != "P1")
        out["systems"][system] = row
    if form == "lufs23":
        a, b = CONTRAST
        out["contrast_prompt"] = slim(D.contrast(cnt, ref, a=a, b=b, seeds=(1,), key=f"trackc|{x}|cer|lufs23"))
        out["contrast_prompt"]["runs_per_side"] = 1
        out["contrast_prompt"]["voice_mismatch_caveat"] = base_set(x) == "feruza_test"
        out["contrast_prompt"]["note"] = ("P1 clones the Feruza voice and P0 does not: judge familiarity with that "
                                          "voice is part of this delta (D-007, D-039 section 8)")
    return out


def slim(r):
    keep = ("a", "b", "rng_key", "delta", "ci95", "cer_a", "cer_b", "relative_change", "n_sentences")
    out = {k: r[k] for k in keep if k in r}
    out["per_judge"] = {j: {k: v for k, v in d.items() if k in ("delta", "ci95", "cer_a", "cer_b")}
                        for j, d in r["per_judge"].items()}
    return out


def levels():
    out = {}
    keep = ("n", "n_missing", "n_unusable", "n_loudness_skipped", "n_silent", "lufs_median", "lufs_p5", "lufs_p95",
            "peak_dbfs_median", "peak_dbfs_max", "n_files_clipped", "rms_dbfs_median")
    for p in sorted((ROOT / "experiments/trackc/levels").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = {k: d.get(k) for k in keep}
    return out


def main():
    ids30, h30 = le30_ids()
    res = {"registered_in": "recipes/trackc/README.md section 13; D-046 section 4 (descriptive)", "B": B,
           "judges": list(D.JUDGES), "label": "uncontrolled comparison",
           "le30": {"n": len(ids30), "ids_sha256": h30}, "sets": {}}
    for x in SETS:
        ids = ids30 if x == "tts_eval_le30" else None
        res["sets"][x] = {form: set_block(x, form, ids) for form in FORMS}
    res["levels"] = levels()
    out = ROOT / "results/trackc/trackc_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    def pc(v):
        return f"{100 * v:.2f}"
    for x in SETS:
        for form in FORMS:
            blk = res["sets"][x][form]
            print(f"=== {x} {form} (n={blk['n_sentences']})")
            for system, r in blk["systems"].items():
                fs = r["rows"]["per_seed"] if "per_seed" in r["rows"] else {"1": r["rows"]}
                facts = " ".join(f"s{k}: fail>0.5 {pc(f['failure_rate_macro'])} synth_failed {f['synth_failed']} "
                                 f">25s {f['dur_gt25']} long {f['long_gt30']} silent {f['silent']}"
                                 for k, f in fs.items())
                s1 = f"  seed1 {pc(r['seed1']['cer'])} [{pc(r['seed1']['ci95'][0])}, {pc(r['seed1']['ci95'][1])}]"                     if "seed1" in r else ""
                print(f"  {system:26s} CER {pc(r['cer'])} [{pc(r['ci95'][0])}, {pc(r['ci95'][1])}]  WER {pc(r['wer'])}"
                      f"  SylER {pc(r['syler'])}{s1} | {facts}")
            if "contrast_prompt" in blk:
                c = blk["contrast_prompt"]
                print(f"  contrast P1-P0 delta {100 * c['delta']:+.3f} pp ci95 [{100 * c['ci95'][0]:+.3f}, "
                      f"{100 * c['ci95'][1]:+.3f}] rel {100 * c['relative_change']:+.1f}% judges "
                      + " ".join(f"{j}:{100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]"
                                 for j, d in c["per_judge"].items()))
    print("levels lufs_median:", {k: v["lufs_median"] for k, v in res["levels"].items()})


if __name__ == "__main__":
    main()
