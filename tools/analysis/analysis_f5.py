"""H3-F5 statistics exactly as registered in D-041 section 7 (keys, labels, defaults). Numbers only; no text.

Run on the cluster login node from the repo root:
  OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_f5.py
Writes experiments/analysis/f5_stats.json and prints a compact summary.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import decision as D  # noqa: E402

SETS = ("tts_eval", "feruza_test")
A, ASYL = "m6_f5_A", "m6_f5_Asyl"
LE30_SHA_PREFIX = "c70d637b56614d21"   # D-041 section 7


def f5_dirs(s):
    return {(A, 1): f"experiments/m6_f5_A_s1/eval/{s}_scores", (ASYL, 1): f"experiments/m6_f5_Asyl_s1/eval/{s}_scores"}


def matcha_dirs(s, systems=(("B", "full"), ("C", "full"), ("A", "full"))):
    return {(f"m4_matcha_{v}_{z}", k): f"experiments/m4_matcha_{v}_{z}_s{k}/eval/{s}_scores" for v, z in systems for k in (1, 2, 3)}


def le30_ids():
    d = json.loads((ROOT / "experiments/m6_f5_durations/tts_eval.json").read_text(encoding="utf-8"))
    ids = sorted(i for i, v in d["items"].items() if v["total_frames"] * d["hop_length"] / d["sample_rate"] <= 30)
    h = hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()
    assert h.startswith(LE30_SHA_PREFIX), h
    return ids, h


def slim(r):
    keep = ("a", "b", "rng_key", "delta", "ci95", "ci90", "p_two", "cer_a", "cer_b", "relative_change", "verdict",
            "also_equivalent", "superiority", "equivalence", "p_holm", "significant_holm", "n_sentences")
    out = {k: r[k] for k in keep if k in r}
    out["per_judge"] = {j: {k: v for k, v in d.items() if k in ("delta", "ci95", "sign", "cer_a", "cer_b")} for j, d in r["per_judge"].items()}
    return out


def capped(counts, ref):
    ref = np.asarray(ref, dtype=np.int64)
    return {c: np.minimum(np.asarray(v, dtype=np.int64), ref) for c, v in counts.items()}


def macro(counts, ref, system, seeds):
    r = np.asarray(ref, dtype=np.int64).sum()
    return float(np.mean([np.mean([np.asarray(counts[(j, system, k)]).sum() / r for j in D.JUDGES]) for k in seeds]))


def unit_rows(s):
    """Per system x judge: failure rate (CER > 0.5), rows err > ref, hyp > 2 ref; per system unique outputs > 25 / 30 s."""
    out = {}
    for v in ("A", "Asyl"):
        seen = {}
        for line in (ROOT / f"experiments/m6_f5_{v}_s1/eval/{s}_scores/utterances.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            d = out.setdefault(f"m6_f5_{v}|{r['judge']}", {"n": 0, "failure": 0, "synth_failed": 0, "err_gt_ref": 0, "hyp_gt_2ref": 0})
            d["n"] += 1
            d["failure"] += int(bool(r["failure"]))
            d["synth_failed"] += int(r.get("audio_failure") == "synth_failed")
            d["err_gt_ref"] += int(int(r["char_errors"]) > int(r["ref_chars"]))
            d["hyp_gt_2ref"] += int(int(r["hyp_chars"]) > 2 * int(r["ref_chars"]))
            seen[r["id"]] = float(r.get("duration_s") or 0.0)
        out[f"m6_f5_{v}|outputs"] = {"n": len(seen), "dur_gt25": sum(x > 25 for x in seen.values()), "dur_gt30": sum(x > 30 for x in seen.values())}
    return out


def main():
    res = {"registered_in": "D-041 section 7", "B": D.B_DEFAULT, "judges": list(D.JUDGES), "seeds": [1], "sets": {}}
    ids30, h30 = le30_ids()
    res["le30"] = {"n": len(ids30), "ids_sha256": h30}
    for s in SETS:
        R = {}
        cnt, ref, ids = D.load_counts(f5_dirs(s))
        cnt_s, ref_s, _ = D.load_counts(f5_dirs(s), form="strict")
        cap = capped(cnt, ref)
        R["n_sentences"] = len(ids)
        R["n_capped_rows"] = int(sum(int((np.asarray(v) > np.asarray(ref)).sum()) for v in cnt.values()))
        R["corpus_cer"] = {f"{j}|{sy}|s{k}": v for (j, sy, k), v in D.corpus_cer_table(cnt, ref).items()}
        for form, (c, r) in {"two_level": (cnt, ref), "strict": (cnt_s, ref_s), "capped": (cap, ref)}.items():
            R[f"rq3f5|{form}"] = slim(D.holm_family({"h": D.contrast(c, r, a=ASYL, b=A, seeds=(1,), key=f"rq3f5|{s}|cer|{form}")})["h"])
        for field, metric in (("word_errors", "wer"), ("syl_errors", "syler")):
            cw, rw, _ = D.load_counts(f5_dirs(s), field=field)
            R[f"rq3f5|{metric}"] = slim(D.contrast(cw, rw, a=ASYL, b=A, seeds=(1,), key=f"rq3f5|{s}|{metric}|two_level"))
        R["rows"] = unit_rows(s)
        res["sets"][s] = R
    # descriptive 991-sentence subset (D-041 section 7), plus Matcha on the same ids (absolute comparison only here)
    c30, r30, i30 = D.load_counts(f5_dirs("tts_eval"), ids=ids30)
    assert len(i30) == len(ids30)
    res["le30"]["rq3f5|two_level"] = slim(D.contrast(c30, r30, a=ASYL, b=A, seeds=(1,), key="rq3f5|tts_eval_le30|cer|two_level"))
    m30, mr30, _ = D.load_counts(matcha_dirs("tts_eval"), ids=ids30)
    res["le30"]["macro_cer"] = {A: macro(c30, r30, A, (1,)), ASYL: macro(c30, r30, ASYL, (1,)),
                                **{f"m4_matcha_{v}_full": macro(m30, mr30, f"m4_matcha_{v}_full", (1, 2, 3)) for v in "ABC"}}
    mt, mrt, _ = D.load_counts(matcha_dirs("feruza_test"))
    ft, frt, _ = D.load_counts(f5_dirs("feruza_test"))
    gt = json.loads((ROOT / "experiments/reference_audio/feruza_test_scores/summary.json").read_text(encoding="utf-8"))
    res["feruza_test_macro_cer"] = {A: macro(ft, frt, A, (1,)), ASYL: macro(ft, frt, ASYL, (1,)),
                                    **{f"m4_matcha_{v}_full": macro(mt, mrt, f"m4_matcha_{v}_full", (1, 2, 3)) for v in "ABC"},
                                    "ground_truth": float(np.mean([gt["judges"][j]["cer"] for j in D.JUDGES]))}
    out = ROOT / "experiments/analysis/f5_stats.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    def pp(x):
        return f"{100 * x:+.3f} pp"
    for s in SETS:
        R = res["sets"][s]
        print(f"=== {s} (n={R['n_sentences']}, capped rows {R['n_capped_rows']})")
        for name in ("rq3f5|two_level", "rq3f5|strict", "rq3f5|capped", "rq3f5|wer", "rq3f5|syler"):
            r = R[name]
            print(f"{name:16s} delta {pp(r['delta'])} ci95 [{', '.join(pp(v) for v in r['ci95'])}] ci90 [{', '.join(pp(v) for v in r['ci90'])}]"
                  f" cer_a {100 * r['cer_a']:.3f}% cer_b {100 * r['cer_b']:.3f}% rel {100 * r['relative_change']:+.1f}% | {r['verdict']}"
                  + (" (+equiv)" if r.get("also_equivalent") else "") + f" | p {r.get('p_two', float('nan')):.4f}"
                  + " | judges " + " ".join(f"{j}:{pp(d['delta'])}" for j, d in r["per_judge"].items()))
        rows = R["rows"]
        print("rows:", {k: v for k, v in rows.items()})
    r = res["le30"]["rq3f5|two_level"]
    print(f"=== tts_eval_le30 (n={res['le30']['n']}) delta {pp(r['delta'])} ci95 [{', '.join(pp(v) for v in r['ci95'])}] ci90 [{', '.join(pp(v) for v in r['ci90'])}]"
          f" cer_a {100 * r['cer_a']:.3f}% cer_b {100 * r['cer_b']:.3f}% rel {100 * r['relative_change']:+.1f}% | {r['verdict']}"
          + " | judges " + " ".join(f"{j}:{pp(d['delta'])}" for j, d in r["per_judge"].items()))
    print("le30 macro CER %:", {k: round(100 * v, 3) for k, v in res["le30"]["macro_cer"].items()})
    print("feruza_test macro CER %:", {k: round(100 * v, 3) for k, v in res["feruza_test_macro_cer"].items()})


if __name__ == "__main__":
    main()
