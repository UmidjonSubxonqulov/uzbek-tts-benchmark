"""Post-job checks of train2 (job 3880): D-044 section 2.12 (RQ2, VITS) and D-045 sections 1 and 4 (RQ4b, Matcha USC
pretraining + fine-tunes), the D-039 section 1 selection checks, the D-039 section 2 code pins and the judge identity
of every score folder; with --eqsteps also the RQ2 equal-steps evaluation of eval2 (job 3995, D-044 section 2 item 2).
Numbers, hashes and booleans only: no text, no utterance ids, no audio leave this script.

Run on the cluster login node from the repo root (CPU only; it hashes the chosen checkpoints and reads the mel
normalisation buffers of the Matcha checkpoints in an envs/matcha subprocess, our own files, torch.load on CPU):

    OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/postcheck_train2.py \
        --write results/train2/postcheck.json [--eqsteps]

Checks (exit status 0 only if every check passes):
- RQ2 runs m3_vits_scratch_s1 / m5_mms_ft_s1: run.json status completed, steps == max_steps, one session (no resume),
  seed 1, workers 0, ckpt_every 2500, init, the init weights file re-hashed now (scratch 782f193d / mms 3b01dcb4),
  init_rule vits for scratch, model config / train index / val index / vocab sha256 (D-044 section 2.12), mas cython,
  the D-044 section 2 item 3 training values, layerdrop 0, 165 steps per epoch, the same config_hash in both runs;
  the grid checkpoints (65 / 9, every 2500 steps, each with model.safetensors) are exactly the selection candidates;
  the LR of both runs is equal at every logged step <= 22500 (D-044 section 2.2); no non-finite loss at the logged
  steps (every log_every-th step) of metrics.jsonl;
- RQ4b: the USC runs (B, C) completed at 65000 in one session with the D-045 filelists and USC statistics; each of the
  12 fine-tunes completed at its D-025 budget in one session, init_sha256 == sha256 of its variant's final USC
  checkpoint (hashed now), init_info (init step 65000 and path); the mel_mean / mel_std buffers read from the USC
  final checkpoints (USC statistics) and from the 12 chosen fine-tune checkpoints (their own FeruzaSpeech subset
  statistics, D-045 section 1); the D-045 section 2 pairing with the train1 scratch twin: same seed, variant, subset,
  filelists, manifests, vocab, data statistics, budget, config_hash and data.num_workers=0 on both sides, and the twin
  also ran in one session without resume;
- every selection (14 runs, plus the M3 equal-steps selection): run_state completed, candidates == the checkpoint grid,
  frozen selection set (same ids as a train1 selection), the D-039 selection ASR identity in selection.json and in
  every step's score folder, each candidate's char_errors / ref_chars recomputed from its score folder, the PREREG 4
  rule re-applied (chosen step and decided_by), no chosen-step sentence with CER > 0.5, every step's synthesis record
  (sha256 as recorded, the checkpoint sha256, 50 wavs, no failure, the evaluation settings, the vocoder for Matcha),
  chosen.ckpt_sha256 == the chosen file hashed now; the equal-steps rows equal the main selection rows;
- every evaluation synthesis (14 runs x 2 sets): the chosen checkpoint and its sha256, settings (VITS: D-044 section 2
  item 9; Matcha: equal to the eval1a twin's params and Matcha build, vocoder g_00200000), n_written == n_items, no
  failures, the wav count, no tmp wavs, texts sha256;
- every score folder (14 x 2): lufs null (D-039 section 4), wavs, system, n_ids, refs / judges / scoring files equal to
  a D-040 folder (m4_matcha_A_full_s1), 3 judges x n_ids utterance lines;
- file modes 444: every USC checkpoint (D-045 section 4), the selection files and the chosen weights (D-039 section 1);
- the code pins of D-039 section 2 and D-044 section 2.12 (current files on the cluster).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.common import REPO_ROOT, read_ids, read_json, sha256_file, write_json  # noqa: E402

SETS = {"tts_eval": ("data/tts_eval/tts_eval_v1.jsonl", 1000), "feruza_test": ("data/manifests/feruza_test.jsonl", 200)}
JUDGE_REFERENCE = {"tts_eval": "experiments/m4_matcha_A_full_s1/eval/tts_eval_scores",
                   "feruza_test": "experiments/m4_matcha_A_full_s1/eval/feruza_test_scores"}
SELECTION_REFERENCE = "experiments/m4_matcha_B_2h_s1/selection.json"   # a train1 selection accepted in D-039
SELECTION_IDS = "data/manifests/selection_val50_ids.txt"
SEL_ASR, SEL_SCORE_DIR = "large_char", "score_large_char"   # eval/select.py ASR, SCORE_DIR
VOCODER = "experiments/voc_hifigan_ft/checkpoints/g_00200000"
VOCODER_SHA = "c0e975e65b5974f0a6d480d17c5e6b3c6904c3962c339a3509071303a613dd48"   # D-039 section 1
SELECTION_ASR_SHA = "e28e2d526f1114ec31c904ee21b9b5a55d52173d27f62001b38f88fb903c4845"   # D-039 section 1

# D-044 section 2.12 (prefixes as recorded there)
VITS_RUNS = {
    "m3_vits_scratch_s1": {"init": "scratch", "max_steps": 162500, "n_grid": 65, "init_sha": "782f193d"},
    "m5_mms_ft_s1": {"init": "mms", "max_steps": 22500, "n_grid": 9, "init_sha": "3b01dcb4"},
}
VITS_PINS = {"model_config_sha256": "022d7a43", "train_index_sha256": "4fd6d10c", "val_index_sha256": "2dcc2ef2",
             "vocab_sha256": "90a9d8df"}
VITS_GRID = 2500
EQUAL_LR_UNTIL = 22500
EQ_RUN, EQ_FILE, EQ_SYSTEM = "m3_vits_scratch_s1", "selection_equal_steps.json", "m3_vits_scratch_eqsteps_s1"
EQ_GRID = [2500 * k for k in range(1, 10)]   # D-044 section 2 item 2
VITS_SYNTH = {"noise_scale": 0.667, "noise_scale_duration": 0.8, "speaking_rate": 1.0, "seed": 1234, "batch_size": 1,
              "sr": 16000, "oov": "error"}   # D-044 section 2 item 9
VITS_TRAIN = {"learning_rate": 2e-4, "adam_beta1": 0.8, "adam_beta2": 0.99, "adam_epsilon": 1e-9, "weight_decay": 0.01,
              "lr_decay": 0.999875, "batch_size": 64, "fp16": True, "max_grad_norm": None, "weight_mel": 45.0,
              "weight_kl": 1.0, "weight_disc": 1.0, "min_duration_s": 0.9, "max_duration_s": 20.5, "max_tokens": 1000,
              "val_every": 2000}   # D-044 section 2 item 3
VITS_STEPS_PER_EPOCH = 165

# D-045 section 1
USC = {"B": {"filelist": "346208e9"}, "C": {"filelist": "ac85403d"}}
USC_STEPS = 65000
USC_STATS = (-5.5876, 2.2056)
FT = {"2h": {"max_steps": 13000, "ckpt_every": 1000, "stats": (-6.0129, 2.2874)},
      "10h": {"max_steps": 35000, "ckpt_every": 2500, "stats": (-6.0179, 2.2851)}}
SEEDS = (1, 2, 3)
PAIR_FIELDS = ("seed", "variant", "subset", "train_filelist_sha256", "train_manifest_sha256", "vocab_sha256",
               "val_filelist_sha256", "val_manifest_sha256", "data_statistics", "ckpt_every", "max_steps",
               "config_hash")

# D-039 section 2 and D-044 section 2.12: sha256 prefixes of the evaluation code
CODE_PINS = {
    "eval/score.py": "523b6eca", "eval/judges.py": "376f0779", "eval/audio.py": "d81d2800",
    "eval/metrics.py": "ff2002e5", "eval/textnorm.py": "bf38ce4d", "eval/decision.py": "b4c78e7a",
    "eval/stats.py": "90866138", "eval/select.py": "82be91c0", "eval/common.py": "bcd847c6",
    "recipes/m4_matcha/synth.py": "cf653066", "recipes/m3m5_vits/synth.py": "b53ab932",
    "frontend/translit.py": "9eb697b4", "frontend/normalize.py": "071ac015", "frontend/syllables.py": "c735f27f",
    "frontend/bogin_ajratish.py": "51ec03e9", "third_party/asr_ctc/normalize.py": "d2cb2757",
}
TMP_RE = re.compile(r".*\.tmp\d+(\.wav)?$")   # synth write_wav: <stem>.tmp<pid>.wav; atomic json: <name>.tmp<pid>

# Reads mel_mean / mel_std / global_step of Lightning checkpoints (our own files) in envs/matcha, where the pickled
# hyper-parameters can be loaded; prints one JSON object {path: [mel_mean, mel_std, global_step]}.
MEL_CODE = r"""
import json, sys, torch
out = {}
for p in sys.argv[1:]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    out[p] = [float(sd["mel_mean"]), float(sd["mel_std"]), ck.get("global_step")]
print(json.dumps(out))
"""


def _check(out: dict[str, Any], key: str, ok: bool, value: Any = None) -> None:
    out["checks"][key] = {"ok": bool(ok)} | ({"value": value} if value is not None else {})


def _sha(path: Path, cache: dict[Path, str]) -> str:
    path = path.resolve()
    if path not in cache:
        cache[path] = sha256_file(path)
    return cache[path]


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _wav_counts(folder: Path) -> tuple[int, int]:
    names = [p.name for p in folder.iterdir() if p.is_file()]
    tmps = [n for n in names if TMP_RE.match(n)]
    wavs = [n for n in names if n.endswith(".wav") and n not in tmps]
    return len(wavs), len(tmps)


def _same_path(a: Any, b: Path) -> bool:
    if not a:
        return False
    p = Path(str(a))
    return (p if p.is_absolute() else REPO_ROOT / p).resolve() == b.resolve()


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mel_buffers(paths: list[Path]) -> dict[str, list[Any]]:
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    res = subprocess.run([str(REPO_ROOT / "envs/matcha/.venv/bin/python"), "-I", "-c", MEL_CODE,
                          *[str(p.resolve()) for p in paths]], capture_output=True, text=True, check=True,
                         cwd=REPO_ROOT, env=env)
    return json.loads(res.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------------------------------------- code
def check_code(out: dict[str, Any]) -> None:
    for f, prefix in CODE_PINS.items():
        sha = sha256_file(REPO_ROOT / f)
        _check(out, f"code|{f}", sha.startswith(prefix), sha[:16])


# ------------------------------------------------------------------------------------------------------- selection
def _rule(rows: list[dict[str, Any]]) -> tuple[int, str]:
    """PREREG 4, written out again: lowest char_errors, then lower finite val_loss, then the later step."""
    def vl(r: dict[str, Any]) -> float:
        v = r.get("val_loss")
        return float(v) if v is not None and math.isfinite(float(v)) else math.inf

    best = min(int(r["char_errors"]) for r in rows)
    tied = [r for r in rows if int(r["char_errors"]) == best]
    if len(tied) == 1:
        return int(tied[0]["step"]), "cer"
    best_vl = min(vl(r) for r in tied)
    tied_vl = [r for r in tied if vl(r) == best_vl]
    return max(int(r["step"]) for r in tied_vl), ("val_loss" if len(tied_vl) == 1 else "step")


def check_selection(out: dict[str, Any], run: str, grid: list[int], max_steps: int,
                    chosen_files: Callable[[dict[str, Any]], list[Path]], cache: dict[Path, str],
                    synth_params: dict[str, Any], matcha: bool, sel_file: str = "selection.json") -> dict[str, Any]:
    """`chosen_files(sel)` -> the chosen weights file(s); the first one's sha256 is chosen.ckpt_sha256."""
    sel_path = REPO_ROOT / "experiments" / run / sel_file
    sel = read_json(sel_path)
    ref = read_json(REPO_ROOT / SELECTION_REFERENCE)
    tag = f"{run}|{sel_file.removesuffix('.json')}"
    rs = sel.get("run_state") or {}
    _check(out, f"{tag}|run_state", rs.get("status") == "completed" and rs.get("steps") == rs.get("max_steps")
           == max_steps, rs)
    rows = sel.get("checkpoints") or []
    steps = sorted(int(r["step"]) for r in rows)
    _check(out, f"{tag}|candidates_eq_grid", steps == grid, {"n": len(steps), "n_grid": len(grid)})
    _check(out, f"{tag}|candidate_sha_present", all(r.get("ckpt_sha256") for r in rows))
    ss = sel.get("selection_set") or {}
    rss = ref.get("selection_set") or {}
    _check(out, f"{tag}|frozen_set", ss.get("frozen") is True and ss.get("allow_unfrozen") is False
           and not ss.get("problems") and ss.get("ids_file_sha256") == rss.get("ids_file_sha256")
           and ss.get("manifest_sha256") == rss.get("manifest_sha256") and sel.get("ids_sha256") == ref.get(
               "ids_sha256") and sel.get("n_sentences") == 50)
    _check(out, f"{tag}|not_incomplete", sel.get("allow_incomplete") is False)
    ident = sel.get("selection_asr_identity") or {}
    _check(out, f"{tag}|asr_identity", ident == ref.get("selection_asr_identity") and ident.get(
        "model_sha256") == SELECTION_ASR_SHA and ident.get("device_type") == "cuda" and ident.get(
        "effective_precision") == "bf16")
    # every candidate: recompute from its score folder, its synthesis record, one ASR identity
    ids = read_ids(REPO_ROOT / SELECTION_IDS)
    bad_counts, bad_ident, bad_rec, chosen_over_half = [], [], [], None
    ch = sel.get("chosen") or {}
    for r in rows:
        d = REPO_ROOT / r["synth_dir"]
        by_id = {x["id"]: x for x in _rows(d / SEL_SCORE_DIR / "utterances.jsonl") if x.get("judge") == SEL_ASR}
        sel_rows = [by_id.get(i) for i in ids]
        if any(x is None for x in sel_rows):
            bad_counts.append(r["step"])
            continue
        errs, refs = sum(int(x["char_errors"]) for x in sel_rows), sum(int(x["ref_chars"]) for x in sel_rows)
        if (errs, refs) != (int(r["char_errors"]), int(r["ref_chars"])):
            bad_counts.append(r["step"])
        cfg = read_json(d / SEL_SCORE_DIR / "config.json", default={}) or {}
        if ((cfg.get("judges") or {}).get(SEL_ASR) or {}).get("identity") != ident:
            bad_ident.append(r["step"])
        rec_path = d / str(r.get("synth_record"))
        rec = read_json(rec_path, default=None) or {}
        fails = len(rec.get("failed_ids") or []) + len(rec.get("failures") or []) + len(rec.get("missing_ids") or [])
        rec_ok = (rec_path.is_file() and sha256_file(rec_path) == r.get("synth_record_sha256")
                  and rec.get("ckpt_sha256") == r.get("ckpt_sha256") and rec.get("n_wavs") == 50 and fails == 0
                  and rec.get("params") == synth_params and int(rec.get("step", -1)) == int(r["step"]))
        if matcha:
            rec_ok = rec_ok and rec.get("vocoder_sha256") == VOCODER_SHA
        if not rec_ok:
            bad_rec.append(r["step"])
        if int(r["step"]) == int(ch.get("step", -1)):
            chosen_over_half = sum(1 for x in sel_rows if int(x["char_errors"]) > 0.5 * int(x["ref_chars"]))
    _check(out, f"{tag}|candidate_counts_recomputed", not bad_counts, bad_counts or None)
    _check(out, f"{tag}|step_asr_identity", not bad_ident, bad_ident or None)
    _check(out, f"{tag}|synth_records", not bad_rec, bad_rec or None)
    _check(out, f"{tag}|chosen_no_sentence_cer_gt_half", chosen_over_half == 0, chosen_over_half)
    if rows:
        step, decided = _rule(rows)
        _check(out, f"{tag}|rule_reapplied", step == ch.get("step") == sel.get("chosen_step")
               and decided == sel.get("decided_by"), [step, decided])
    files = chosen_files(sel)
    sha = _sha(files[0], cache) if files and files[0].is_file() else None
    _check(out, f"{tag}|chosen_sha_eq_file", bool(sha) and sha == ch.get("ckpt_sha256"), (sha or "")[:16])
    _check(out, f"{tag}|chosen_in_grid", ch.get("step") in grid and sel.get("chosen_step") == ch.get("step"))
    _check(out, f"{tag}|chosen_no_failures", ch.get("failures") == 0 and ch.get("audio_failures") == 0,
           {"failures": ch.get("failures"), "audio_failures": ch.get("audio_failures")})
    modes = sorted({oct(_mode(p)) for p in [sel_path, *files]})
    _check(out, f"{tag}|mode_444", modes == ["0o444"] and bool(files), modes)
    out["facts"][f"{tag}|chosen_step"] = ch.get("step")
    out["facts"][f"{tag}|chosen_char_errors_of_ref_chars"] = [ch.get("char_errors"), ch.get("ref_chars")]
    out["facts"][f"{tag}|decided_by"] = sel.get("decided_by")
    out["facts"][f"{tag}|final_step_chosen"] = ch.get("step") == max_steps
    return sel


# ---------------------------------------------------------------------------------------------------------- scores
def check_scores(out: dict[str, Any], base: str, set_name: str, system: str) -> None:
    """`base` = experiments/<run>/eval (or eval_eqsteps); the folder is <base>/<set>_scores."""
    path = REPO_ROOT / base / f"{set_name}_scores"
    cfg = read_json(path / "config.json")
    ref = read_json(REPO_ROOT / JUDGE_REFERENCE[set_name] / "config.json")
    n = SETS[set_name][1]
    tag = f"{base}|{set_name}|scores"
    _check(out, f"{tag}|lufs_null", "lufs" in cfg and cfg.get("lufs") is None, cfg.get("lufs"))
    _check(out, f"{tag}|wavs", cfg.get("wavs") == f"{base}/{set_name}", cfg.get("wavs"))
    _check(out, f"{tag}|system", cfg.get("system") == system)
    _check(out, f"{tag}|n_ids", cfg.get("n_ids") == n, cfg.get("n_ids"))
    _check(out, f"{tag}|refs_sha256_eq_reference", cfg.get("refs_sha256") == ref.get("refs_sha256"))
    _check(out, f"{tag}|judges_eq_reference", cfg.get("judges") == ref.get("judges"))
    _check(out, f"{tag}|scoring_eq_reference", cfg.get("scoring_version") == ref.get("scoring_version")
           and cfg.get("scoring_files_sha256") == ref.get("scoring_files_sha256"))
    n_j = len(cfg.get("judges") or {})
    n_lines = _count_lines(path / "utterances.jsonl")
    _check(out, f"{tag}|utterance_lines", n_j == 3 and n_lines == 3 * n, n_lines)


def _synth_common(out: dict[str, Any], tag: str, sj: dict[str, Any], folder: Path, set_name: str) -> None:
    texts, n = SETS[set_name]
    n_fail = len(sj.get("failures") or [])
    n_wav, n_tmp = _wav_counts(folder)
    _check(out, f"{tag}|n_items", sj.get("n_items") == n, sj.get("n_items"))
    _check(out, f"{tag}|n_written", sj.get("n_written") == n and not sj.get("n_skipped"),
           [sj.get("n_written"), sj.get("n_skipped")])
    _check(out, f"{tag}|no_failures", n_fail == 0, n_fail)
    _check(out, f"{tag}|wav_count", n_wav == n, n_wav)
    _check(out, f"{tag}|no_tmp", n_tmp == 0, n_tmp)
    _check(out, f"{tag}|texts_sha256", sj.get("texts_sha256") == sha256_file(REPO_ROOT / texts))
    _check(out, f"{tag}|finished", bool(sj.get("finished_at")))


def check_vits_eval(out: dict[str, Any], run: str, sel: dict[str, Any], base: str, system: str) -> dict[str, Any]:
    params0: dict[str, Any] = {}
    for set_name in SETS:
        folder = REPO_ROOT / base / set_name
        sj = read_json(folder / "synth.json")
        stag = f"{base}|{set_name}|synth"
        _check(out, f"{stag}|weights_eq_chosen", sj.get("weights_sha256") == sel["chosen"]["ckpt_sha256"]
               and sj.get("global_step") == sel["chosen"]["step"] and _same_path(sj.get("ckpt"), REPO_ROOT / sel[
                   "chosen"]["ckpt"]))
        params = sj.get("params") or {}
        _check(out, f"{stag}|settings_item9", all(params.get(k) == v for k, v in VITS_SYNTH.items()),
               sorted(k for k, v in VITS_SYNTH.items() if params.get(k) != v) or None)
        _check(out, f"{stag}|vocab", str(sj.get("vocab_sha256", "")).startswith(VITS_PINS["vocab_sha256"]))
        _check(out, f"{stag}|source", sj.get("source") == "training_checkpoint" and sj.get("run_id") == run)
        _synth_common(out, stag, sj, folder, set_name)
        check_scores(out, base, set_name, system)
        params0 = params0 or params
    return params0


# ------------------------------------------------------------------------------------------------------------- RQ2
def _vits_metrics(out: dict[str, Any], run: str, log_every: Any) -> dict[int, float]:
    path = REPO_ROOT / "experiments" / run / "metrics.jsonl"
    rows = _rows(path)
    nonfinite: dict[str, int] = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and not math.isfinite(v):
                nonfinite[k] = nonfinite.get(k, 0) + 1
    loss_bad = {k: v for k, v in nonfinite.items() if k.startswith(("loss", "val"))}
    _check(out, f"{run}|metrics|losses_finite_at_logged_steps", not loss_bad, loss_bad or None)
    out["facts"][f"{run}|metrics|log_every"] = log_every
    out["facts"][f"{run}|metrics|rows"] = len(rows)
    out["facts"][f"{run}|metrics|train_rows"] = sum(1 for r in rows if "loss_duration" in r)
    out["facts"][f"{run}|metrics|last_step"] = max((r.get("step", 0) for r in rows), default=None)
    out["facts"][f"{run}|metrics|nonfinite_by_key"] = nonfinite
    train = [r for r in rows if "loss_duration" in r and "step" in r]

    def window(rs: list[dict[str, Any]], key: str) -> float | None:
        vals = [r[key] for r in rs if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
        return round(sum(vals) / len(vals), 4) if vals else None

    for key in ("loss_duration", "loss_mel", "loss_kl"):
        out["facts"][f"{run}|metrics|{key}_first10_last10"] = [window(train[:10], key), window(train[-10:], key)]
    scales = [r["scale"] for r in rows if isinstance(r.get("scale"), (int, float))]
    out["facts"][f"{run}|metrics|grad_scale_min_last"] = [min(scales), scales[-1]] if scales else None
    out["facts"][f"{run}|metrics|val_keys"] = sorted({k for r in rows for k in r if k.startswith("val")})
    return {int(r["step"]): float(r["lr"]) for r in rows if "lr" in r and "step" in r}


def check_rq2(out: dict[str, Any], cache: dict[Path, str], eqsteps: bool) -> None:
    hashes, lrs = {}, {}
    sels: dict[str, dict[str, Any]] = {}
    for run, spec in VITS_RUNS.items():
        rj = read_json(REPO_ROOT / "experiments" / run / "run.json")
        tag = f"{run}|run"
        sess = rj.get("sessions") or []
        _check(out, f"{tag}|status", rj.get("status") == "completed" and rj.get("steps") == rj.get("max_steps")
               == spec["max_steps"], [rj.get("status"), rj.get("steps")])
        _check(out, f"{tag}|one_session", len(sess) == 1 and sess[0].get("start_step") == 0
               and sess[0].get("resumed_from") is None and sess[0].get("status") == "completed", len(sess))
        _check(out, f"{tag}|settings", rj.get("seed") == 1 and rj.get("ckpt_every") == VITS_GRID
               and rj.get("num_workers") == 0 and rj.get("val_workers") == 0 and rj.get("init") == spec["init"])
        init_file = REPO_ROOT / str(rj.get("init_dir")) / "model.safetensors"
        init_sha = _sha(init_file, cache) if init_file.is_file() else ""
        _check(out, f"{tag}|init_weights_rehashed", init_sha.startswith(spec["init_sha"])
               and init_sha == rj.get("init_weights_sha256"), init_sha[:16])
        ii = rj.get("init_info") or {}
        if spec["init"] == "scratch":
            _check(out, f"{tag}|init_rule_vits", ii.get("init_rule") == "vits" and ii.get("seed") == 1)
        for k, prefix in VITS_PINS.items():
            _check(out, f"{tag}|{k}", str(rj.get(k, "")).startswith(prefix), str(rj.get(k))[:16])
        _check(out, f"{tag}|mas_cython", rj.get("mas_impl") == "cython")
        _check(out, f"{tag}|fp16_active", rj.get("fp16_active") is True)
        tc = rj.get("train_config") or {}
        _check(out, f"{tag}|train_config_item3", all(tc.get(k) == v for k, v in VITS_TRAIN.items()),
               sorted(k for k, v in VITS_TRAIN.items() if tc.get(k) != v) or None)
        _check(out, f"{tag}|layerdrop_0_epoch_165", (rj.get("model_config") or {}).get("layerdrop") == 0.0
               and rj.get("steps_per_epoch") == VITS_STEPS_PER_EPOCH,
               [(rj.get("model_config") or {}).get("layerdrop"), rj.get("steps_per_epoch")])
        hashes[run] = rj.get("config_hash")
        out["facts"][f"{tag}|gpu_hours"] = rj.get("gpu_hours")
        out["facts"][f"{tag}|git_dirty"] = (rj.get("git") or {}).get("dirty")
        ck = REPO_ROOT / "experiments" / run / "checkpoints"
        grid_dirs = sorted(int(p.name.split("-")[1]) for p in ck.iterdir() if re.fullmatch(r"checkpoint-\d+", p.name))
        want = [VITS_GRID * k for k in range(1, spec["n_grid"] + 1)]
        _check(out, f"{run}|grid_checkpoints", grid_dirs == want and all(
            (ck / f"checkpoint-{s}" / "model.safetensors").is_file() for s in want), len(grid_dirs))
        eval_params = read_json(REPO_ROOT / "experiments" / run / "eval" / "tts_eval" / "synth.json").get("params")

        def files(sel: dict[str, Any]) -> list[Path]:
            d = REPO_ROOT / sel["chosen"]["ckpt"]
            return [d / "model.safetensors", *sorted(p for p in d.iterdir() if p.is_file()
                                                     and p.name != "model.safetensors")]

        sel = check_selection(out, run, want, spec["max_steps"], files, cache, eval_params, matcha=False)
        sels[run] = sel
        check_vits_eval(out, run, sel, f"experiments/{run}/eval", run)
        lrs[run] = _vits_metrics(out, run, tc.get("log_every"))
    _check(out, "rq2|config_hash_equal", len(set(hashes.values())) == 1 and None not in hashes.values(),
           {k: (v or "")[:16] for k, v in hashes.items()})
    a, b = lrs["m3_vits_scratch_s1"], lrs["m5_mms_ft_s1"]
    common = sorted(s for s in set(a) & set(b) if s <= EQUAL_LR_UNTIL)
    _check(out, "rq2|lr_equal_until_22500", bool(common) and all(a[s] == b[s] for s in common),
           {"n_steps_compared": len(common), "max_abs_diff": max((abs(a[s] - b[s]) for s in common), default=None)})
    # D-044 section 2 item 2: the equal-steps selection (written after the job), its rows equal the main selection's
    eval_params = read_json(REPO_ROOT / "experiments" / EQ_RUN / "eval" / "tts_eval" / "synth.json").get("params")

    def eq_files(sel: dict[str, Any]) -> list[Path]:
        d = REPO_ROOT / sel["chosen"]["ckpt"]
        return [d / "model.safetensors", *sorted(p for p in d.iterdir() if p.is_file() and p.name != "model.safetensors")]

    eq = check_selection(out, EQ_RUN, EQ_GRID, VITS_RUNS[EQ_RUN]["max_steps"], eq_files, cache, eval_params,
                         matcha=False, sel_file=EQ_FILE)
    main_rows = {int(r["step"]): r for r in sels[EQ_RUN]["checkpoints"]}
    keys = ("char_errors", "ref_chars", "val_loss", "val_loss_step", "ckpt", "ckpt_sha256", "synth_dir",
            "synth_record_sha256")
    diff = [int(r["step"]) for r in eq.get("checkpoints") or []
            if any(r.get(k) != main_rows.get(int(r["step"]), {}).get(k) for k in keys)]
    _check(out, f"{EQ_RUN}|selection_equal_steps|rows_eq_main_selection", not diff, diff or None)
    _check(out, f"{EQ_RUN}|selection_equal_steps|same_frame_as_main", all(
        eq.get(k) == sels[EQ_RUN].get(k) for k in ("selection_asr_identity", "ids_sha256", "selection_set",
                                                    "allow_incomplete", "run_state", "layout", "val_loss_tag")))
    if eqsteps:
        check_vits_eval(out, EQ_RUN, eq, f"experiments/{EQ_RUN}/eval_eqsteps", EQ_SYSTEM)


# ------------------------------------------------------------------------------------------------------------ RQ4b
def check_rq4b(out: dict[str, Any], cache: dict[Path, str]) -> None:
    mel_targets: dict[str, tuple[Path, tuple[float, float], dict[str, Any] | None]] = {}
    for v, spec in USC.items():
        run = f"m4_matcha_{v}_usc_s1"
        rj = read_json(REPO_ROOT / "experiments" / run / "run.json")
        tag = f"{run}|run"
        ckdir = REPO_ROOT / "experiments" / run / "checkpoints"
        final = ckdir / f"step={USC_STEPS:08d}.ckpt"
        _check(out, f"{tag}|status", rj.get("status") == "completed" and rj.get("steps") == rj.get("max_steps")
               == USC_STEPS and final.is_file(), [rj.get("status"), rj.get("steps")])
        sess = rj.get("sessions") or []
        _check(out, f"{tag}|one_session", len(sess) == 1 and sess[0].get("start_step") == 0
               and sess[0].get("resumed_from") is None, len(sess))
        _check(out, f"{tag}|filelist", str(rj.get("train_filelist_sha256", "")).startswith(spec["filelist"])
               and rj.get("subset") == "usc" and rj.get("variant") == v and rj.get("seed") == 1)
        ds = rj.get("data_statistics") or {}
        _check(out, f"{tag}|usc_statistics", round(ds.get("mel_mean", 0), 4) == USC_STATS[0]
               and round(ds.get("mel_std", 0), 4) == USC_STATS[1], [ds.get("mel_mean"), ds.get("mel_std")])
        usc_ckpts = sorted(ckdir.glob("*.ckpt"))
        modes = sorted({oct(_mode(p)) for p in usc_ckpts})
        _check(out, f"{tag}|checkpoints_mode_444", modes == ["0o444"] and len(usc_ckpts) == USC_STEPS // 5000 + 1,
               {"n": len(usc_ckpts), "modes": modes})
        usc_sha = _sha(final, cache)
        mel_targets[f"{run}|final"] = (final, USC_STATS, None)
        out["facts"][f"{tag}|final_ckpt_sha256"] = usc_sha
        out["facts"][f"{tag}|gpu_hours"] = rj.get("gpu_hours")
        for size, fs in FT.items():
            grid = list(range(fs["ckpt_every"], fs["max_steps"] + 1, fs["ckpt_every"]))
            for k in SEEDS:
                run_ft = f"m4_matcha_{v}_{size}_s{k}_init-usc"
                twin = f"m4_matcha_{v}_{size}_s{k}"
                rf = read_json(REPO_ROOT / "experiments" / run_ft / "run.json")
                rt = read_json(REPO_ROOT / "experiments" / twin / "run.json")
                t = f"{run_ft}|run"
                _check(out, f"{t}|status", rf.get("status") == "completed" and rf.get("steps") == rf.get(
                    "max_steps") == fs["max_steps"] and rf.get("ckpt_every") == fs["ckpt_every"],
                    [rf.get("status"), rf.get("steps")])
                sess = rf.get("sessions") or []
                _check(out, f"{t}|one_session", len(sess) == 1 and sess[0].get("start_step") == 0
                       and sess[0].get("resumed_from") is None and sess[0].get("status") == "completed", len(sess))
                _check(out, f"{t}|init_sha256_eq_usc_final", rf.get("init_sha256") == usc_sha
                       and _same_path(rf.get("init"), final), str(rf.get("init_sha256"))[:16])
                ii = (sess[0].get("init_info") if sess else None) or {}
                _check(out, f"{t}|init_info_step_and_path", ii.get("init_global_step") == USC_STEPS
                       and _same_path(ii.get("init_ckpt"), final))
                bad = sorted(x for x in PAIR_FIELDS if rf.get(x) != rt.get(x))
                _check(out, f"{t}|pair_eq_twin", not bad, bad or None)
                tsess = rt.get("sessions") or []
                _check(out, f"{t}|twin_one_session", rt.get("status") == "completed" and len(tsess) == 1
                       and tsess[0].get("start_step") == 0 and tsess[0].get("resumed_from") is None, len(tsess))
                _check(out, f"{t}|num_workers_0_both", "data.num_workers=0" in (rf.get("overrides") or [])
                       and "data.num_workers=0" in (rt.get("overrides") or []))
                out["facts"][f"{t}|gpu_hours"] = rf.get("gpu_hours")
                out["facts"][f"{t}|twin_gpu_hours"] = rt.get("gpu_hours")
                ck = REPO_ROOT / "experiments" / run_ft / "checkpoints"
                have = sorted(int(m.group(1)) for p in ck.iterdir() if (m := re.fullmatch(r"step=(\d+)\.ckpt",
                                                                                          p.name)))
                _check(out, f"{run_ft}|grid_checkpoints", have == grid, len(have))
                tw_tts = read_json(REPO_ROOT / "experiments" / twin / "eval" / "tts_eval" / "synth.json")
                sel = check_selection(out, run_ft, grid, fs["max_steps"],
                                      lambda s: [REPO_ROOT / s["chosen"]["ckpt"]], cache, tw_tts.get("params"),
                                      matcha=True)
                mel_targets[f"{run_ft}|chosen"] = (REPO_ROOT / sel["chosen"]["ckpt"], fs["stats"],
                                                   rf.get("data_statistics"))
                for set_name in SETS:
                    folder = REPO_ROOT / "experiments" / run_ft / "eval" / set_name
                    sj = read_json(folder / "synth.json")
                    tw = read_json(REPO_ROOT / "experiments" / twin / "eval" / set_name / "synth.json")
                    stag = f"{run_ft}|{set_name}|synth"
                    _check(out, f"{stag}|ckpt_eq_chosen", sj.get("ckpt_sha256") == sel["chosen"]["ckpt_sha256"]
                           and sj.get("ckpt_global_step") == sel["chosen"]["step"] and _same_path(
                               sj.get("ckpt"), REPO_ROOT / sel["chosen"]["ckpt"]))
                    _check(out, f"{stag}|vocoder", sj.get("vocoder_sha256") == VOCODER_SHA and _same_path(
                        sj.get("vocoder"), REPO_ROOT / VOCODER))
                    _check(out, f"{stag}|params_eq_eval1a_twin", sj.get("params") == tw.get("params")
                           and sj.get("matcha") == tw.get("matcha") and sj.get("variant") == v
                           and sj.get("vocab_sha256") == tw.get("vocab_sha256"))
                    _synth_common(out, stag, sj, folder, set_name)
                    check_scores(out, f"experiments/{run_ft}/eval", set_name, run_ft)
    # D-045 section 1: the normalisation buffers really stored in the checkpoints
    mel = mel_buffers([p for p, _, _ in mel_targets.values()])
    for name, (p, stats, ds) in mel_targets.items():
        mm, ms, gs = mel[str(p.resolve())]
        ok = round(mm, 4) == stats[0] and round(ms, 4) == stats[1]
        if ds is not None:
            ok = ok and abs(mm - ds["mel_mean"]) < 1e-5 and abs(ms - ds["mel_std"]) < 1e-5
        _check(out, f"{name}|mel_buffers", ok, [round(mm, 6), round(ms, 6), gs])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", default=None, help="results JSON (numbers only)")
    ap.add_argument("--eqsteps", action="store_true", help="also check the eval2 equal-steps evaluation folders")
    args = ap.parse_args(argv)
    out: dict[str, Any] = {"kind": "postcheck_train2", "decisions": ["D-044", "D-045"], "job": 3880,
                           "eqsteps_eval_checked": bool(args.eqsteps), "checks": {}, "facts": {}}
    cache: dict[Path, str] = {}
    check_code(out)
    check_rq2(out, cache, args.eqsteps)
    check_rq4b(out, cache)
    failed = sorted(k for k, v in out["checks"].items() if not v["ok"])
    out["n_checks"] = len(out["checks"])
    out["failed"] = failed
    out["ok"] = not failed
    if args.write:
        write_json(REPO_ROOT / args.write, out)
    print(json.dumps({"ok": out["ok"], "n_checks": out["n_checks"], "failed": failed}, indent=1))
    for k, v in sorted(out["facts"].items()):
        print(f"fact {k} = {v}")
    for k in failed:
        print(f"FAIL {k} = {out['checks'][k].get('value')}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
