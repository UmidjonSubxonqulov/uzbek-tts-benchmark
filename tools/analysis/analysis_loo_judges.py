"""Exploratory leave-one-judge-out sensitivity of the registered CER contrasts (D-056). Numbers only; no text.

NOT registered: written and run on 2026-12-23, after all results were known, in answer to an external review of the
article draft. It changes no registered result and attaches no verdict.

For every registered contrast (H3, H3a, H4, H3-F5, H2, H4b x 4) the macro contrast is recomputed over each pair of
judges (one judge left out) with the registered code (`eval.decision.contrast` / `interaction`), B = 10 000 and the
rng key `explore_no<judge>|<registered key>`. For the pair without CORE this is the key `explore_nocore|...` that
D-044/D-045 already used, so those rows reproduce the values in results/train2/train2_stats.json.

Self-check: the three-judge contrast is recomputed first with its registered key and must equal the stored result
(results/eval1a, results/f5, results/train2: delta, ci95, ci90). This shows that the local score folders are the
evaluated ones; the script stops if any value differs.

Run from the repo root (any Python with numpy):  python -I -B tools/analysis/analysis_loo_judges.py
Writes results/loo/loo_judges_stats.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from eval import decision as D  # noqa: E402

SETS = ("tts_eval", "feruza_test")
SEEDS = (1, 2, 3)
SHORT = {"gigaam": "gigaam", "navai": "navai", "core_char": "core"}      # rng-key names (D-044: explore_nocore)
M3, M5, F5A, F5S = "m3_vits_scratch", "m5_mms_ft", "m6_f5_A", "m6_f5_Asyl"
TOL = 1e-12


def matcha(v, size, usc=False):
    return f"m4_matcha_{v}_{size}" + ("_init-usc" if usc else "")


def matcha_dirs(s, systems, usc=False):
    return {(matcha(v, size, usc), k): f"experiments/m4_matcha_{v}_{size}_s{k}{'_init-usc' if usc else ''}/eval/{s}_scores"
            for v, size in systems for k in SEEDS}


def groups(s):
    """(name of the data group, score folders, stored registered results, contrasts)."""
    e = json.loads((ROOT / "results/eval1a/eval1a_stats.json").read_text(encoding="utf-8"))["sets"][s]
    f = json.loads((ROOT / "results/f5/f5_stats.json").read_text(encoding="utf-8"))["sets"][s]
    t = json.loads((ROOT / "results/train2/train2_stats.json").read_text(encoding="utf-8"))["sets"][s]
    scratch = [(v, "full") for v in "ABC"] + [(v, size) for v in "BC" for size in ("10h", "2h")]
    h4b = [(v, size) for v in "BC" for size in ("2h", "10h")]
    yield ("matcha", matcha_dirs(s, scratch), [
        ("h3", "contrast", dict(a=matcha("C", "full"), b=matcha("B", "full"), seeds=SEEDS), f"rq3|{s}|cer|two_level",
         e["rq3|two_level"]),
        ("h3a", "contrast", dict(a=matcha("B", "full"), b=matcha("A", "full"), seeds=SEEDS), f"h3a|{s}|cer|two_level",
         e["h3a|two_level"]),
        ("h4", "interaction", dict(a1=matcha("C", "2h"), b1=matcha("B", "2h"), a2=matcha("C", "full"),
                                   b2=matcha("B", "full"), seeds=SEEDS), f"h4|{s}|cer|two_level", e["h4|two_level"]),
    ])
    yield ("f5", {(F5A, 1): f"experiments/m6_f5_A_s1/eval/{s}_scores", (F5S, 1): f"experiments/m6_f5_Asyl_s1/eval/{s}_scores"}, [
        ("h3f5", "contrast", dict(a=F5S, b=F5A, seeds=(1,)), f"rq3f5|{s}|cer|two_level", f["rq3f5|two_level"]),
    ])
    yield ("vits", {(M5, 1): f"experiments/m5_mms_ft_s1/eval/{s}_scores", (M3, 1): f"experiments/m3_vits_scratch_s1/eval/{s}_scores"}, [
        ("h2", "contrast", dict(a=M5, b=M3, seeds=(1,)), f"h2|{s}|cer|two_level", t["h2|two_level"]),
    ])
    usc_dirs = {**matcha_dirs(s, h4b, usc=True), **matcha_dirs(s, h4b)}
    yield ("h4b", usc_dirs, [
        (f"h4b_{v}_{size}", "contrast", dict(a=matcha(v, size, True), b=matcha(v, size), seeds=SEEDS),
         f"h4b_{v}_{size}|{s}|cer|two_level", t[f"h4b_{v}_{size}|two_level"]) for v, size in h4b
    ])


def run(kind, c, r, kw, judges, key):
    fn = D.contrast if kind == "contrast" else D.interaction
    return fn(c, r, judges=judges, key=key, **kw)


def slim(x, judges):
    lo90, hi90 = x["ci90"]
    lo95, hi95 = x["ci95"]
    return {"judges": list(judges), "rng_key": x["rng_key"], "delta": x["delta"], "ci95": list(x["ci95"]),
            "ci90": list(x["ci90"]), "ci95_excludes_0": bool(lo95 > 0 or hi95 < 0),
            "ci90_within_margin": bool(-D.MARGIN < lo90 and hi90 < D.MARGIN)}


def main():
    res = {"registered": False, "exploratory": True, "decision": "D-056", "B": D.B_DEFAULT, "margin": D.MARGIN,
           "judges": list(D.JUDGES), "sets": {}}
    checked = 0
    for s in SETS:
        R = {}
        for _name, dirs, contrasts in groups(s):
            c, r, ids = D.load_counts(dirs)
            R.setdefault("n_sentences", len(ids))
            assert R["n_sentences"] == len(ids)
            for name, kind, kw, key, stored in contrasts:
                full = run(kind, c, r, kw, D.JUDGES, key)
                for fld in ("delta",):
                    assert abs(full[fld] - stored[fld]) <= TOL, (s, name, fld, full[fld], stored[fld])
                for fld in ("ci95", "ci90"):
                    assert all(abs(a - b) <= TOL for a, b in zip(full[fld], stored[fld])), (s, name, fld)
                checked += 1
                out = {"registered_key": key, "all_judges": slim(full, D.JUDGES)}
                for left in D.JUDGES:
                    pair = tuple(j for j in D.JUDGES if j != left)
                    x = run(kind, c, r, kw, pair, f"explore_no{SHORT[left]}|{key}")
                    out[f"without_{left}"] = slim(x, pair)
                R[name] = out
        res["sets"][s] = R
    res["self_check"] = {"registered_contrasts_reproduced": checked, "tolerance": TOL}
    out = ROOT / "results/loo/loo_judges_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    def pp(v):
        return f"{100 * v:+.3f}"
    for s in SETS:
        print(f"=== {s} (n={res['sets'][s]['n_sentences']})")
        for name, d in res["sets"][s].items():
            if name == "n_sentences":
                continue
            for lab, x in d.items():
                if lab == "registered_key":
                    continue
                print(f"{name:10s} {lab:18s} delta {pp(x['delta'])} ci95 [{pp(x['ci95'][0])}, {pp(x['ci95'][1])}] "
                      f"ci90 [{pp(x['ci90'][0])}, {pp(x['ci90'][1])}] excl0 {x['ci95_excludes_0']} "
                      f"in_margin {x['ci90_within_margin']}")
    print(f"self-check: {checked} registered contrasts reproduced within {TOL}")


if __name__ == "__main__":
    main()
