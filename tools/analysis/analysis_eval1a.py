"""eval1a statistics exactly as registered in D-039 section 7 (keys, labels, defaults). Numbers only; no text.

Run on the cluster login node from the repo root:  envs/eval/.venv/bin/python -I experiments/analysis/analysis_eval1a.py
Writes experiments/analysis/eval1a_stats.json and prints a compact summary.
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import decision as D  # noqa: E402

SEEDS = (1, 2, 3)
SETS = ("tts_eval", "feruza_test")


def label(v, size):
    return f"m4_matcha_{v}_{size}"


def dirs_for(systems, s):
    out = {}
    for v, size in systems:
        for k in SEEDS:
            out[(label(v, size), k)] = f"experiments/m4_matcha_{v}_{size}_s{k}/eval/{s}_scores"
    return out


ALL = [(v, size) for v in "ABC" for size in ("full",)] + [(v, size) for v in "BC" for size in ("10h", "2h")]


def slim(r):
    keep = ("a", "b", "a1", "b1", "a2", "b2", "rng_key", "delta", "ci95", "ci90", "p_two", "cer_a", "cer_b",
            "relative_change", "verdict", "also_equivalent", "superiority", "equivalence", "delta_1", "delta_2",
            "ci95_excludes_0", "p_holm", "significant_holm")
    out = {k: r[k] for k in keep if k in r}
    if "per_judge" in r:
        out["per_judge"] = {j: {k: v for k, v in d.items() if k in ("delta", "ci95", "sign", "cer_a", "cer_b")}
                            for j, d in r["per_judge"].items()}
    if "per_seed" in r:
        out["per_seed"] = {k: {"cer_a": d["cer_a"], "cer_b": d["cer_b"], "delta": d["delta"]} for k, d in r["per_seed"].items()}
    return out


def capped(counts, ref):
    ref = np.asarray(ref, dtype=np.int64)
    return {c: np.minimum(np.asarray(v, dtype=np.int64), ref) for c, v in counts.items()}


def diagnostics(s):
    """Per judge x system x seed: rows with char_errors > ref_chars, hyp > 2 x ref chars, duration > 25 s, > 30 s."""
    out = {}
    for v, size in ALL:
        for k in SEEDS:
            p = ROOT / f"experiments/m4_matcha_{v}_{size}_s{k}/eval/{s}_scores/utterances.jsonl"
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                key = f"{label(v, size)}_s{k}|{r['judge']}"
                d = out.setdefault(key, {"n": 0, "err_gt_ref": 0, "hyp_gt_2ref": 0, "dur_gt25": 0, "dur_gt30": 0,
                                         "long_flag": 0})
                d["n"] += 1
                rc = int(r["ref_chars"])
                d["err_gt_ref"] += int(int(r["char_errors"]) > rc)
                d["hyp_gt_2ref"] += int(int(r["hyp_chars"]) > 2 * rc)
                d["long_flag"] += int("long" in (r.get("audio_flags") or []) or "long" in (r.get("judge_flags") or []))
                dur = float(r.get("duration_s") or 0.0)
                d["dur_gt25"] += int(dur > 25.0)
                d["dur_gt30"] += int(dur > 30.0)
    return out


def main():
    res = {"registered_in": "D-039 section 7", "B": D.B_DEFAULT, "judges": list(D.JUDGES), "seeds": list(SEEDS), "sets": {}}
    for s in SETS:
        R = {}
        cnt, ref, ids = D.load_counts(dirs_for(ALL, s))
        cnt_s, ref_s, ids_s = D.load_counts(dirs_for(ALL, s), form="strict")
        assert ids == ids_s
        cap = capped(cnt, ref)
        R["n_sentences"] = len(ids)
        R["corpus_cer"] = {f"{j}|{sy}|s{k}": v for (j, sy, k), v in D.corpus_cer_table(cnt, ref).items()}
        for form, (c, r) in {"two_level": (cnt, ref), "strict": (cnt_s, ref_s), "capped": (cap, ref)}.items():
            R[f"rq3|{form}"] = slim(D.contrast(c, r, a=label("C", "full"), b=label("B", "full"), key=f"rq3|{s}|cer|{form}"))
            h3a = D.contrast(c, r, a=label("B", "full"), b=label("A", "full"), key=f"h3a|{s}|cer|{form}")
            R[f"h3a|{form}"] = slim(D.holm_family({"h3a": h3a})["h3a"])
            h4 = D.interaction(c, r, a1=label("C", "2h"), b1=label("B", "2h"), a2=label("C", "full"), b2=label("B", "full"),
                               key=f"h4|{s}|cer|{form}")
            R[f"h4|{form}"] = slim(D.holm_family({"h4": h4})["h4"])
            R[f"rq3_10h|{form}"] = slim(D.contrast(c, r, a=label("C", "10h"), b=label("B", "10h"), key=f"rq3_10h|{s}|cer|{form}"))
            R[f"rq3_2h|{form}"] = slim(D.contrast(c, r, a=label("C", "2h"), b=label("B", "2h"), key=f"rq3_2h|{s}|cer|{form}"))
        for field, metric in (("word_errors", "wer"), ("syl_errors", "syler")):
            cw, rw, _ = D.load_counts(dirs_for([("B", "full"), ("C", "full")], s), field=field)
            R[f"rq3|{metric}"] = slim(D.contrast(cw, rw, a=label("C", "full"), b=label("B", "full"), key=f"rq3|{s}|{metric}|two_level"))
        R["diagnostics"] = diagnostics(s)
        res["sets"][s] = R
    gt = json.loads((ROOT / "experiments/reference_audio/feruza_test_scores/summary.json").read_text(encoding="utf-8"))
    res["ground_truth_feruza_test"] = {j: {k: gt["judges"][j][k] for k in ("cer", "wer", "syler", "failure_rate")} for j in D.JUDGES}
    out = ROOT / "experiments/analysis/eval1a_stats.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    def pp(x):
        return f"{100 * x:+.3f} pp"
    for s in SETS:
        R = res["sets"][s]
        print(f"=== {s} (n={R['n_sentences']})")
        for name in ("rq3|two_level", "rq3|strict", "rq3|capped", "rq3|wer", "rq3|syler", "h3a|two_level", "h3a|strict",
                     "h3a|capped", "h4|two_level", "h4|strict", "h4|capped", "rq3_10h|two_level", "rq3_2h|two_level"):
            r = R[name]
            ci95 = ", ".join(pp(v) for v in r["ci95"]); ci90 = ", ".join(pp(v) for v in r["ci90"])
            extra = ""
            if "cer_a" in r:
                extra = f" cer_a {100 * r['cer_a']:.3f}% cer_b {100 * r['cer_b']:.3f}% rel {100 * r['relative_change']:+.1f}%"
                extra += f" | {r['verdict']}" + (" (+equiv)" if r.get("also_equivalent") else "")
                extra += " | judges " + " ".join(f"{j}:{pp(d['delta'])}" for j, d in r["per_judge"].items())
            else:
                extra = f" d1 {pp(r['delta_1'])} d2 {pp(r['delta_2'])} excl0 {r['ci95_excludes_0']}"
            if "p_holm" in r:
                extra += f" | p {r.get('p_two', float('nan')):.4f} p_holm {r['p_holm']:.4f}"
            print(f"{name:18s} delta {pp(r['delta'])} ci95 [{ci95}] ci90 [{ci90}]{extra}")
        dg = R["diagnostics"]
        tot = {k: sum(d[k] for d in dg.values()) for k in ("err_gt_ref", "hyp_gt_2ref", "dur_gt25", "dur_gt30")}
        per_j = {}
        for key, d in dg.items():
            j = key.split("|")[1]
            per_j.setdefault(j, {"err_gt_ref": 0, "hyp_gt_2ref": 0})
            per_j[j]["err_gt_ref"] += d["err_gt_ref"]; per_j[j]["hyp_gt_2ref"] += d["hyp_gt_2ref"]
        print("diagnostics totals:", tot, "| per judge:", per_j)
    print("ground truth (feruza_test):", {j: round(100 * v["cer"], 3) for j, v in res["ground_truth_feruza_test"].items()})


if __name__ == "__main__":
    main()
