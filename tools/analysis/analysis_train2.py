"""RQ2 (H2) and RQ4b (H4b) statistics exactly as registered in D-044 section 3 and D-045 sections 2-3 (keys, labels,
defaults). Numbers only; no text, no utterance ids.

Run on the cluster login node from the repo root (CPU only):
  OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_train2.py
Writes results/train2/train2_stats.json and prints a compact summary.

- H2 (D-044 section 3): key `h2|<set>|<metric>|<form>`, a = m5_mms_ft, b = m3_vits_scratch (Delta = fine-tune - from
  scratch), seeds (1,), B 10 000, judges gigaam / navai / core_char, margin 0.005, min_agree 2; its own Holm family of
  one test (p_holm = p_two). Equal steps (descriptive, no Holm): `h2_eqsteps|<set>|cer|two_level`, b =
  m3_vits_scratch_eqsteps (experiments/m3_vits_scratch_s1/eval_eqsteps); written only once those folders exist.
- H4b (D-045 section 3): key `h4b_<V>_<size>|<set>|<metric>|<form>`, a = m4_matcha_<V>_<size>_init-usc, b =
  m4_matcha_<V>_<size>, seeds (1, 2, 3); Holm over the four `tts_eval|cer|two_level` results (registered); the same
  Holm over the four of every other (set, form) is given as sensitivity. Directional only if superiority.holds AND
  significant_holm (D-045 section 2); else "equivalent" if the 90 % CI is inside +-0.005 (per contrast, no Holm),
  else "undetermined". The `verdict` field of contrast() is not used for H4b.
- Descriptive (no Holm): `rq3_<size>_usc|<set>|cer|two_level`, a = m4_matcha_C_<size>_init-usc, b =
  m4_matcha_B_<size>_init-usc.
- WER / SylER: Delta and CI only (D-040 section 3). Forms: two_level (primary), strict, capped (D-039 section 7).
  Only the H2 CER entries keep contrast()'s `verdict`; H4b keeps `h4b_verdict`; descriptive and WER / SylER entries
  carry no verdict label. `p_at_floor` marks p_two == 2 / (B + 1), the smallest two-sided bootstrap p (eval/stats.py).
- Exploratory, not registered (labelled so in the JSON): the H2 and H4b contrasts without CORE (judges gigaam, navai;
  rng key `explore_nocore|<registered key>`), and for H4b a seed-level one-sample t test of the 3 per-seed macro Deltas
  (df 2, closed form p = 1 - |t| / sqrt(t^2 + 2)) with Holm over the four.
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from eval import decision as D  # noqa: E402
from eval import stats as S  # noqa: E402

SETS = ("tts_eval", "feruza_test")
FORMS = ("two_level", "strict", "capped")
M3, M5, M3EQ = "m3_vits_scratch", "m5_mms_ft", "m3_vits_scratch_eqsteps"
H4B = [(v, size) for v in "BC" for size in ("2h", "10h")]
SEEDS = (1, 2, 3)


def usc(v, size):
    return f"m4_matcha_{v}_{size}_init-usc"


def scratch(v, size):
    return f"m4_matcha_{v}_{size}"


def vits_dirs(s, eqsteps):
    out = {(M5, 1): f"experiments/m5_mms_ft_s1/eval/{s}_scores", (M3, 1): f"experiments/m3_vits_scratch_s1/eval/{s}_scores"}
    if eqsteps:
        out[(M3EQ, 1)] = f"experiments/m3_vits_scratch_s1/eval_eqsteps/{s}_scores"
    return out


def matcha_dirs(s):
    out = {}
    for v, size in H4B:
        for k in SEEDS:
            out[(usc(v, size), k)] = f"experiments/m4_matcha_{v}_{size}_s{k}_init-usc/eval/{s}_scores"
            out[(scratch(v, size), k)] = f"experiments/m4_matcha_{v}_{size}_s{k}/eval/{s}_scores"
    return out


P_FLOOR = 2.0 / (D.B_DEFAULT + 1)   # smallest two-sided bootstrap p_two (eval/stats.py: 2 * 1 / (B + 1))


def slim(r, verdict=False):
    keep = ("a", "b", "seeds", "judges", "rng_key", "delta", "ci95", "ci90", "p_two", "cer_a", "cer_b",
            "relative_change", "superiority", "equivalence", "p_holm", "significant_holm", "n_sentences")
    keep += ("verdict", "also_equivalent") if verdict else ()
    out = {k: r[k] for k in keep if k in r}
    out["p_at_floor"] = bool(abs(r["p_two"] - P_FLOOR) < 1e-12)
    out["per_judge"] = {j: {k: v for k, v in d.items() if k in ("delta", "ci95", "sign", "cer_a", "cer_b")}
                        for j, d in r["per_judge"].items()}
    out["per_seed"] = {k: {"cer_a": d["cer_a"], "cer_b": d["cer_b"], "delta": d["delta"]} for k, d in r["per_seed"].items()}
    return out


def seed_t(r):
    """Exploratory one-sample t test of the per-seed macro Deltas (df = n - 1; closed form for df 2)."""
    d = np.array([v["delta"] for v in r["per_seed"].values()], dtype=float)
    n = len(d)
    sd = float(d.std(ddof=1))
    t = float(d.mean() / (sd / np.sqrt(n))) if sd > 0 else float("inf")
    assert n == 3, "closed form below is for df = 2"
    p = 1.0 - abs(t) / np.sqrt(t * t + 2.0) if np.isfinite(t) else 0.0
    return {"n_seeds": n, "mean": float(d.mean()), "sd": sd, "t": t, "df": n - 1, "p_two": float(p)}


def nocore(c, r, a, b, seeds, key):
    x = D.contrast(c, r, a=a, b=b, seeds=seeds, judges=("gigaam", "navai"), key=f"explore_nocore|{key}")
    out = {k: x[k] for k in ("a", "b", "judges", "rng_key", "delta", "ci95", "ci90", "cer_a", "cer_b")}
    return {"exploratory": True, "registered": False, **out}


def h4b_verdict(r):
    """D-045 section 2: directional only with both superiority.holds and significant_holm."""
    if r["superiority"]["holds"] and r["significant_holm"]:
        return "a lower" if r["superiority"]["direction"] < 0 else "a higher"
    return "equivalent" if r["equivalence"]["holds"] else "undetermined"


def capped(counts, ref):
    ref = np.asarray(ref, dtype=np.int64)
    return {c: np.minimum(np.asarray(v, dtype=np.int64), ref) for c, v in counts.items()}


def forms(dirs):
    cnt, ref, ids = D.load_counts(dirs)
    cnt_s, ref_s, ids_s = D.load_counts(dirs, form="strict")
    assert ids == ids_s
    return {"two_level": (cnt, ref), "strict": (cnt_s, ref_s), "capped": (capped(cnt, ref), ref)}, ids


def diagnostics(dirs):
    """Per system x seed x judge: judge rows with failure (CER > 0.5), audio failure, char_errors > ref_chars, hyp > 2 x
    ref chars; per system x seed: unique outputs longer than 25 / 30 s (one count per id, not per judge row)."""
    out = {}
    for (system, k), d in dirs.items():
        dur = {}
        for line in (ROOT / d / "utterances.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            key = f"{system}_s{k}|{r['judge']}"
            x = out.setdefault(key, {"n": 0, "failure": 0, "audio_failure": 0, "err_gt_ref": 0, "hyp_gt_2ref": 0})
            rc = int(r["ref_chars"])
            x["n"] += 1
            x["failure"] += int(bool(r.get("failure")))
            x["audio_failure"] += int(bool(r.get("audio_failure")))
            x["err_gt_ref"] += int(int(r["char_errors"]) > rc)
            x["hyp_gt_2ref"] += int(int(r["hyp_chars"]) > 2 * rc)
            dur[r["id"]] = float(r.get("duration_s") or 0.0)
        out[f"{system}_s{k}|outputs"] = {"n": len(dur), "dur_gt25": sum(v > 25.0 for v in dur.values()),
                                         "dur_gt30": sum(v > 30.0 for v in dur.values())}
    return out


def n_capped_rows(cnt, ref):
    ref = np.asarray(ref, dtype=np.int64)
    return int(sum(int((np.asarray(v, dtype=np.int64) > ref).sum()) for v in cnt.values()))


def macro_table(cnt, ref):
    """Macro (mean over judges) corpus CER per (system, seed), and the seed mean per system."""
    t = D.corpus_cer_table(cnt, ref)
    per = {}
    for (j, sy, k), v in t.items():
        per.setdefault((sy, k), []).append(v)
    ms = {f"{sy}|s{k}": float(np.mean(v)) for (sy, k), v in per.items()}
    sysm = {}
    for (sy, k), v in per.items():
        sysm.setdefault(sy, []).append(float(np.mean(v)))
    return ms, {sy: float(np.mean(v)) for sy, v in sysm.items()}


def main():
    eq_ready = all((ROOT / f"experiments/m3_vits_scratch_s1/eval_eqsteps/{s}_scores/config.json").is_file() for s in SETS)
    res = {"registered_in": ["D-044 section 3", "D-045 sections 2-3"], "B": D.B_DEFAULT, "judges": list(D.JUDGES),
           "margin": D.MARGIN, "p_floor_two_sided": P_FLOOR, "h2_eqsteps_included": eq_ready, "sets": {}}
    for s in SETS:
        R = {}
        # ---- RQ2 / H2
        vd = vits_dirs(s, eq_ready)
        F, ids = forms(vd)
        R["n_sentences"] = len(ids)
        R["vits_n_capped_rows"] = n_capped_rows(*F["two_level"])
        R["vits_corpus_cer"] = {f"{j}|{sy}|s{k}": v for (j, sy, k), v in D.corpus_cer_table(*F["two_level"]).items()}
        R["vits_macro_cer"] = macro_table(*F["two_level"])[1]
        for form, (c, r) in F.items():
            R[f"h2|{form}"] = slim(D.holm_family({"h2": D.contrast(c, r, a=M5, b=M3, seeds=(1,), key=f"h2|{s}|cer|{form}")})["h2"],
                                   verdict=True)
        for field, metric in (("word_errors", "wer"), ("syl_errors", "syler")):
            cw, rw, _ = D.load_counts(vd, field=field)
            R[f"h2|{metric}"] = slim(D.contrast(cw, rw, a=M5, b=M3, seeds=(1,), key=f"h2|{s}|{metric}|two_level"))
        if eq_ready:
            c, r = F["two_level"]
            R["h2_eqsteps|two_level"] = slim(D.contrast(c, r, a=M5, b=M3EQ, seeds=(1,), key=f"h2_eqsteps|{s}|cer|two_level"))
        c, r = F["two_level"]
        R["explore_nocore|h2|two_level"] = nocore(c, r, M5, M3, (1,), f"h2|{s}|cer|two_level")
        R["vits_diagnostics"] = diagnostics(vd)
        # ---- RQ4b / H4b
        md = matcha_dirs(s)
        G, ids_m = forms(md)
        assert ids_m == ids, "TTS sets differ between the RQ2 and RQ4b folders"
        R["matcha_n_capped_rows"] = n_capped_rows(*G["two_level"])
        R["matcha_corpus_cer"] = {f"{j}|{sy}|s{k}": v for (j, sy, k), v in D.corpus_cer_table(*G["two_level"]).items()}
        R["matcha_macro_cer_per_seed"], R["matcha_macro_cer"] = macro_table(*G["two_level"])
        for form, (c, r) in G.items():
            fam = D.holm_family({f"h4b_{v}_{size}": D.contrast(c, r, a=usc(v, size), b=scratch(v, size), seeds=SEEDS,
                                                               key=f"h4b_{v}_{size}|{s}|cer|{form}") for v, size in H4B})
            for name, r_ in fam.items():
                out = slim(r_)
                out["h4b_verdict"] = h4b_verdict(r_)
                out["holm_registered"] = (s == "tts_eval" and form == "two_level")
                R[f"{name}|{form}"] = out
            if form == "two_level":
                for size in ("2h", "10h"):
                    R[f"rq3_{size}_usc|two_level"] = slim(D.contrast(c, r, a=usc("C", size), b=usc("B", size), seeds=SEEDS,
                                                                    key=f"rq3_{size}_usc|{s}|cer|two_level"))
                ts = {f"h4b_{v}_{size}": seed_t(R[f"h4b_{v}_{size}|two_level"]) for v, size in H4B}
                adj = S.holm({k: x["p_two"] for k, x in ts.items()})
                R["explore_seed_t|h4b|two_level"] = {"exploratory": True, "registered": False,
                                                     **{k: {**x, "p_holm": adj[k]} for k, x in ts.items()}}
                for v, size in H4B:
                    R[f"explore_nocore|h4b_{v}_{size}|two_level"] = nocore(c, r, usc(v, size), scratch(v, size), SEEDS,
                                                                          f"h4b_{v}_{size}|{s}|cer|two_level")
        for field, metric in (("word_errors", "wer"), ("syl_errors", "syler")):
            cw, rw, _ = D.load_counts(md, field=field)
            for v, size in H4B:
                R[f"h4b_{v}_{size}|{metric}"] = slim(D.contrast(cw, rw, a=usc(v, size), b=scratch(v, size), seeds=SEEDS,
                                                               key=f"h4b_{v}_{size}|{s}|{metric}|two_level"))
        R["matcha_diagnostics"] = diagnostics({k: v for k, v in md.items() if k[0].endswith("_init-usc")})
        res["sets"][s] = R
    gt = json.loads((ROOT / "experiments/reference_audio/feruza_test_scores/summary.json").read_text(encoding="utf-8"))
    res["ground_truth_feruza_test_macro_cer"] = float(np.mean([gt["judges"][j]["cer"] for j in D.JUDGES]))
    out = ROOT / "results/train2/train2_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    def pp(x):
        return f"{100 * x:+.3f} pp"

    def pv(r):
        return "<=0.0002 (floor)" if r.get("p_at_floor") else f"{r['p_two']:.4f}"

    def line(name, r):
        ci95 = ", ".join(pp(v) for v in r["ci95"])
        ci90 = ", ".join(pp(v) for v in r["ci90"])
        extra = f" cer_a {100 * r['cer_a']:.3f}% cer_b {100 * r['cer_b']:.3f}%"
        if "p_two" in r:
            extra += f" rel {100 * r['relative_change']:+.1f}% | sup {r['superiority']['holds']} eq {r['equivalence']['holds']}"
            extra += f" | p {pv(r)}" + (f" p_holm {r['p_holm']:.4f}" if "p_holm" in r else "")
        if "h4b_verdict" in r:
            extra += f" | H4b: {r['h4b_verdict']}" + (" [registered Holm]" if r["holm_registered"] else " [sensitivity]")
        elif "verdict" in r:
            extra += f" | H2: {r['verdict']}"
        if "per_judge" in r:
            extra += " | judges " + " ".join(f"{j}:{pp(d['delta'])}" for j, d in r["per_judge"].items())
        if "per_seed" in r and len(r["per_seed"]) > 1:
            extra += " | seeds " + " ".join(pp(d["delta"]) for d in r["per_seed"].values())
        print(f"{name:34s} delta {pp(r['delta'])} ci95 [{ci95}] ci90 [{ci90}]{extra}")

    for s in SETS:
        R = res["sets"][s]
        print(f"=== {s} (n={R['n_sentences']}; capped rows vits {R['vits_n_capped_rows']} matcha {R['matcha_n_capped_rows']})")
        print("VITS macro CER %:", {k: round(100 * v, 3) for k, v in R["vits_macro_cer"].items()})
        print("Matcha macro CER %:", {k: round(100 * v, 3) for k, v in sorted(R["matcha_macro_cer"].items())})
        for name in [k for k in R if k.startswith(("h2", "h4b", "rq3_", "explore_nocore"))]:
            line(name, R[name])
        print("explore_seed_t:", {k: {"t": round(x["t"], 3), "p": round(x["p_two"], 4), "p_holm": round(x["p_holm"], 4)}
                                  for k, x in R["explore_seed_t|h4b|two_level"].items() if isinstance(x, dict)})
        for tag in ("vits_diagnostics", "matcha_diagnostics"):
            rows = {k: v for k, v in R[tag].items() if not k.endswith("|outputs")}
            outs = {k: v for k, v in R[tag].items() if k.endswith("|outputs")}
            tot = {k: sum(d[k] for d in rows.values()) for k in ("failure", "audio_failure", "err_gt_ref", "hyp_gt_2ref")}
            print(tag, "judge-row totals:", tot, "| unique outputs >25 s:", sum(d["dur_gt25"] for d in outs.values()),
                  ">30 s:", sum(d["dur_gt30"] for d in outs.values()))
    print("ground truth (feruza_test) macro CER %:", round(100 * res["ground_truth_feruza_test_macro_cer"], 3))


if __name__ == "__main__":
    main()
