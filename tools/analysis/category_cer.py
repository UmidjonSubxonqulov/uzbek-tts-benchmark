"""Per-category CER and SylER on TTS-Eval (descriptive; D-054 section 2).

Reads only existing score folders (`<system>/eval/tts_eval_scores/utterances.jsonl`; Track C: the -23 LUFS
folder, its primary form, D-046) and writes one JSON. No new statistical test, no decision rule.

Definition (the same as `summary.json` `macro`): per judge, corpus CER = sum(char_errors) / sum(ref_chars) over the
category's rows; macro = mean over the three judges; a seed group is the mean of its seeds' macro values. SylER the
same with syl_errors / ref_syls. Declared synthesis failures stay in, scored as eval.score scored them (CER 1.0).
Check: the sum over all categories reproduces every system's summary.json macro CER and SylER (|diff| <= 1e-12),
otherwise the script stops.

Contrasts are differences of seed-group means per category; next to each the min-max over the paired seeds
(seed s of one group minus seed s of the other; 3 seeds, not a CI). Category = the id without its trailing _NNN.

usage (cluster, login node): nice -n 10 envs/eval/.venv/bin/python tools/analysis/category_cer.py \
    --out results/categories/category_cer.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JUDGES = ("gigaam", "navai", "core_char")
SEEDS = (1, 2, 3)


def groups() -> dict[str, list[str]]:
    g: dict[str, list[str]] = {}
    for v in "ABC":
        g[f"matcha_{v}_full"] = [f"m4_matcha_{v}_full_s{s}" for s in SEEDS]
    for v in "BC":
        for size in ("10h", "2h"):
            g[f"matcha_{v}_{size}"] = [f"m4_matcha_{v}_{size}_s{s}" for s in SEEDS]
            g[f"matcha_{v}_{size}_init-usc"] = [f"m4_matcha_{v}_{size}_s{s}_init-usc" for s in SEEDS]
    g["f5_A"] = ["m6_f5_A_s1"]
    g["f5_Asyl"] = ["m6_f5_Asyl_s1"]
    g["vits_m3_scratch"] = ["m3_vits_scratch_s1"]
    g["vits_m3_scratch_eqsteps"] = ["m3_vits_scratch_s1@eqsteps"]
    g["vits_m5_mms_ft"] = ["m5_mms_ft_s1"]
    g["trackc_mms_zeroshot"] = ["trackc_mms_zeroshot@lufs23"]
    g["trackc_omnivoice_P0"] = ["trackc_omnivoice_design@lufs23"]
    return g


CONTRASTS = [
    ("h3_C_minus_B_full", "matcha_C_full", "matcha_B_full"),
    ("h3a_B_minus_A_full", "matcha_B_full", "matcha_A_full"),
    ("C_minus_B_10h", "matcha_C_10h", "matcha_B_10h"),
    ("C_minus_B_2h", "matcha_C_2h", "matcha_B_2h"),
    ("h3f5_Asyl_minus_A", "f5_Asyl", "f5_A"),
]


def score_dir(sysname: str) -> Path:
    name, _, form = sysname.partition("@")
    if form == "eqsteps":
        return ROOT / "experiments" / name / "eval_eqsteps" / "tts_eval_scores"
    if form == "lufs23":
        return ROOT / "experiments" / name / "eval" / "tts_eval_scores_lufs23"
    return ROOT / "experiments" / name / "eval" / "tts_eval_scores"


def category(uid: str) -> str:
    m = re.match(r"^tse_(.+)_\d{3}$", uid)
    if not m:
        raise SystemExit(f"unexpected id {uid}")
    return m.group(1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def system_table(sysname: str) -> tuple[dict, dict, dict]:
    d = score_dir(sysname)
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # cat -> judge -> [ce, rc, se, rs]
    n_ids = defaultdict(set)
    with open(d / "utterances.jsonl") as f:
        for line in f:
            r = json.loads(line)
            j = r["judge"]
            if j not in JUDGES:
                raise SystemExit(f"{sysname}: unknown judge {j}")
            c = category(r["id"])
            a = acc[c][j]
            a[0] += r["char_errors"]; a[1] += r["ref_chars"]; a[2] += r["syl_errors"]; a[3] += r["ref_syls"]
            n_ids[c].add(r["id"])
    per_cat = {}
    tot = {j: [0, 0, 0, 0] for j in JUDGES}
    for c in sorted(acc):
        cer = [acc[c][j][0] / acc[c][j][1] for j in JUDGES]
        syl = [acc[c][j][2] / acc[c][j][3] for j in JUDGES]
        per_cat[c] = {"n": len(n_ids[c]), "cer": sum(cer) / 3, "syler": sum(syl) / 3,
                      "cer_by_judge": dict(zip(JUDGES, cer))}
        for j in JUDGES:
            for k in range(4):
                tot[j][k] += acc[c][j][k]
    overall = {"cer": sum(tot[j][0] / tot[j][1] for j in JUDGES) / 3,
               "syler": sum(tot[j][2] / tot[j][3] for j in JUDGES) / 3}
    summ = json.load(open(d / "summary.json"))["macro"]
    for k in ("cer", "syler"):
        if abs(overall[k] - summ[k]) > 1e-12:
            raise SystemExit(f"{sysname}: {k} {overall[k]} != summary {summ[k]}")
    src = {"dir": str(d.relative_to(ROOT)), "utterances_sha256": sha256(d / "utterances.jsonl")}
    return per_cat, overall, src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out: dict = {"kind": "category_cer", "decision": "D-054 section 2 (descriptive)",
                 "definition": __doc__.split("\n\n")[1].replace("\n", " "), "groups": {}, "systems": {},
                 "contrasts": {}}
    sys_tabs = {}
    for g, members in groups().items():
        for s in members:
            per_cat, overall, src = system_table(s)
            sys_tabs[s] = per_cat
            out["systems"][s] = {"overall": overall, "source": src, "per_category": per_cat}
        cats = sorted(sys_tabs[members[0]])
        out["groups"][g] = {
            "members": members,
            "overall": {k: sum(out["systems"][s]["overall"][k] for s in members) / len(members)
                        for k in ("cer", "syler")},
            "per_category": {c: {k: sum(sys_tabs[s][c][k] for s in members) / len(members) for k in ("cer", "syler")}
                             | {"n": sys_tabs[members[0]][c]["n"]} for c in cats},
        }
    for name, a, b in CONTRASTS:
        ga, gb = out["groups"][a], out["groups"][b]
        res = {}
        for c in sorted(ga["per_category"]):
            delta = ga["per_category"][c]["cer"] - gb["per_category"][c]["cer"]
            pairs = [sys_tabs[sa][c]["cer"] - sys_tabs[sb][c]["cer"] for sa, sb in zip(ga["members"], gb["members"])]
            res[c] = {"delta_cer": delta, "seed_min": min(pairs), "seed_max": max(pairs), "n_seeds": len(pairs)}
        res["_overall"] = {"delta_cer": ga["overall"]["cer"] - gb["overall"]["cer"]}
        out["contrasts"][name] = {"a": a, "b": b, "per_category": res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    # compact print: group x category CER in percent
    cats = sorted(next(iter(out["groups"].values()))["per_category"])
    print("group", *cats, "ALL", sep="\t")
    for g, v in out["groups"].items():
        print(g, *[f"{100 * v['per_category'][c]['cer']:.2f}" for c in cats], f"{100 * v['overall']['cer']:.2f}", sep="\t")
    for name, v in out["contrasts"].items():
        print(name, *[f"{100 * v['per_category'][c]['delta_cer']:+.2f}" for c in cats],
              f"{100 * v['per_category']['_overall']['delta_cer']:+.2f}", sep="\t")
    return 0


if __name__ == "__main__":
    sys.exit(main())
