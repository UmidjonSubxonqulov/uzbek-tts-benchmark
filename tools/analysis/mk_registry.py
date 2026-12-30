"""Build experiments/registry.csv from experiments/*/run.json and selection.json (read-only; prints CSV to stdout).

usage (cluster, repo root): envs/eval/.venv/bin/python tools/analysis/mk_registry.py > experiments/registry.csv
Init paths under the repo root are written relative to it (D-055)."""
import csv
import glob
import json
import os
import sys

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
os.chdir(ROOT)


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def kind_of(rid):
    if rid.startswith("smoke"):
        return "smoke"
    if rid.startswith("probe"):
        return "probe"
    if rid.endswith("_usc_s1"):
        return "pretrain"
    return "main"


def manifest_sha(d):
    if d.get("train_manifest_sha256"):
        return d["train_manifest_sha256"]
    m = d.get("manifests") or {}
    if isinstance(m, dict) and isinstance(m.get("train"), dict):
        return m["train"].get("sha256", "")
    ei = d.get("export_info") or {}
    # F5 runs: export_info.manifest_sha256 is the FeruzaSpeech train manifest (ids_sha256 only hashes the id list)
    return ei.get("manifest_sha256") or ei.get("ids_sha256", "")


cols = ["run_id", "kind", "model", "track", "variant", "subset", "init", "init_sha256", "seed", "max_steps", "steps",
        "status", "gpu_hours", "train_items", "train_hours", "train_data_sha256", "config_hash", "chosen_step",
        "chosen_ckpt_sha256", "chosen_val50_cer", "decided_by", "equal_steps_step", "equal_steps_ckpt_sha256",
        "git_commit", "torch", "gpu", "created_at"]
w = csv.DictWriter(sys.stdout, fieldnames=cols, lineterminator="\n")
w.writeheader()
for p in sorted(glob.glob("experiments/*/run.json")):
    d = load(p)
    if not d:
        continue
    rid = d.get("run_id") or os.path.basename(os.path.dirname(p))
    sel = load(os.path.join(os.path.dirname(p), "selection.json")) or {}
    ch = sel.get("chosen") or {}
    eq = load(os.path.join(os.path.dirname(p), "selection_equal_steps.json")) or {}
    eqc = eq.get("chosen") or {}
    init = d.get("init")
    if isinstance(init, str) and "/uzbek-tts-benchmark/" in init:
        init = init.split("/uzbek-tts-benchmark/", 1)[1]  # cluster absolute path -> repo-relative, on any host
    if rid.startswith("m6_f5"):
        init = d.get("pretrained", "")
    if rid == "voc_hifigan_ft":
        init = "models/hifigan/universal_v1/g_02500000"
    init_sha = d.get("init_sha256") or d.get("init_weights_sha256") or d.get("pretrained_sha256") or d.get("init_g_sha256") or ""
    subset = d.get("subset") or ("full" if d.get("train_hours") and d.get("train_hours") > 30 else "")
    row = {
        "run_id": rid, "kind": kind_of(rid), "model": d.get("model", ""), "track": d.get("track", ""),
        "variant": d.get("variant", d.get("vocab_variant", "")), "subset": subset,
        "init": init if init else "scratch", "init_sha256": init_sha, "seed": d.get("seed", ""),
        "max_steps": d.get("max_steps", ""), "steps": d.get("steps", ""), "status": d.get("status", ""),
        "gpu_hours": d.get("gpu_hours", ""), "train_items": d.get("train_items", ""),
        "train_hours": d.get("train_hours", ""), "train_data_sha256": manifest_sha(d),
        "config_hash": d.get("config_hash", ""), "chosen_step": sel.get("chosen_step", ch.get("step", "")),
        "chosen_ckpt_sha256": ch.get("ckpt_sha256", ""), "chosen_val50_cer": ch.get("cer", ""),
        "decided_by": sel.get("decided_by", ""),
        "equal_steps_step": eq.get("chosen_step", eqc.get("step", "")) if eq else "",
        "equal_steps_ckpt_sha256": eqc.get("ckpt_sha256", "") if eq else "",
        "git_commit": (d.get("git") or {}).get("commit", ""), "torch": d.get("torch", ""), "gpu": d.get("gpu", ""),
        "created_at": d.get("created_at", ""),
    }
    w.writerow(row)
