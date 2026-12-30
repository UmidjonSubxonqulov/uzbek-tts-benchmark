"""Post-job checks of the Track C overlap queue (recipes/trackc/README.md section 12; D-046). Numbers, hashes and
booleans only: no text, no utterance ids, no audio leave this script.

Run on the cluster login node from the repo root (CPU only; it imports recipes.trackc but loads no model):

    nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/postcheck_trackc.py --write results/trackc/postcheck.json

It checks, for every Track C system and set that the queue produced (F5-uz is excluded by D-046 section 1):
- synth.json: final status, n_written + len(failures) == n_items, no synthesis failure, the wav count of the folder,
  no leftover tmp wavs;
- OmniVoice: model_files_sha256 == download.json and the pins, params == the pins (`synth_params` rebuilt with seed
  1234 and, for P1, the provenance of the reference clip loaded and re-hashed now by `common.load_f5_reference`), the
  adapter sha256 of the run == the current recipes/trackc/*.py, asr_pipe_loaded false, and the smoke's passed /
  determinism / VRAM;
- the P1 reference: id == pins.F5_REF_ID and audio sha256 prefix == pins.F5_REF_SHA_PREFIX;
- MMS: weights_sha256 == pins.MMS, inference settings 0.667 / 0.8 / 1.0, seed 1234, oov "error" (D-046 section 2, D5);
- every score folder (Track C x {lufs23, raw} and the 11 anchors x {lufs23, raw}): config.json lufs (-23.0 / null),
  wavs == the expected wav folder, n_ids, refs / judge identity / scoring files equal to a D-040 folder outside this
  check (m4_matcha_A_full_s1), the utterances.jsonl line count (ids x 3 judges), and that each `_scores_lufs23` folder
  scored the same audio (wavs, audio_fingerprint) as its raw twin;
- the anchors' existing raw folders were not written after the queue started: config.json created_at present and
  earlier, summary.json updated_at earlier, and the mtimes of config.json, summary.json and utterances.jsonl earlier;
- the levels audit: all 17 files present, every expected wav read (n_missing 0, F5 TTS-Eval 9 = its too_long ids).
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recipes.m4_matcha.common import REPO_ROOT, read_json, write_json  # noqa: E402
from recipes.trackc import common as C  # noqa: E402
from recipes.trackc import pins  # noqa: E402

SYSTEMS = ("trackc_mms_zeroshot", "trackc_omnivoice_design", "trackc_omnivoice_fzref")
SETS = ("tts_eval", "feruza_test")
N_ITEMS = {"tts_eval": 1000, "feruza_test": 200}
# The D-039 judge identity is compared against these already-reported raw folders (D-040), which are not themselves
# checked here (so no folder is compared with itself).
JUDGE_REFERENCE = {"tts_eval": "experiments/m4_matcha_A_full_s1/eval/tts_eval_scores",
                   "feruza_test": "experiments/m4_matcha_A_full_s1/eval/feruza_test_scores"}
QUEUE_STARTED = "2026-12-04T07:50:08"   # state/queue/trackc1_ovl/ovl.status started= (UTC)
QUEUE_STARTED_TS = datetime.fromisoformat(QUEUE_STARTED).replace(tzinfo=timezone.utc).timestamp()
GT_WAVS = "data/processed/feruza/wav16k"
LEVELS_DIR = "experiments/trackc/levels"
# wavs that are expected to be missing in a levels file: the 9 too_long ids of the F5 anchors on TTS-Eval (D-042)
LEVELS_MISSING = {"m6_f5_A_s1_tts_eval": 9, "m6_f5_Asyl_s1_tts_eval": 9}
# MMS inference settings (D-046 section 2; README section 12). pins.MMS["params"] is the generator parameter count.
MMS_SETTINGS = {"noise_scale": 0.667, "noise_scale_duration": 0.8, "speaking_rate": 1.0, "seed": 1234, "oov": "error"}


def _check(out: dict[str, Any], key: str, ok: bool, value: Any = None) -> None:
    out["checks"][key] = {"ok": bool(ok)} | ({"value": value} if value is not None else {})


def _wav_counts(folder: Path) -> tuple[int, int]:
    wavs = [p for p in folder.glob("*.wav") if not C._TMP_RE.match(p.name)]
    tmps = list(folder.glob(C.TMP_GLOB))
    return len(wavs), len(tmps)


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def check_synth(out: dict[str, Any], system: str, set_name: str) -> None:
    folder = REPO_ROOT / "experiments" / system / "eval" / set_name
    sj = read_json(folder / "synth.json")
    tag = f"{system}|{set_name}"
    n_items = sj.get("n_items")
    n_fail = len(sj.get("failures") or [])
    n_wav, n_tmp = _wav_counts(folder)
    _check(out, f"{tag}|n_items", n_items == N_ITEMS[set_name], n_items)
    _check(out, f"{tag}|written_plus_failures", sj.get("n_written", -1) + n_fail == n_items,
           {"n_written": sj.get("n_written"), "n_failures": n_fail})
    _check(out, f"{tag}|no_synth_failures", n_fail == 0 and not sj.get("n_failed"), n_fail)
    _check(out, f"{tag}|wav_count", n_wav == sj.get("n_written"), n_wav)
    _check(out, f"{tag}|no_tmp_wavs", n_tmp == 0, n_tmp)
    _check(out, f"{tag}|texts_sha256", sj.get("texts_sha256") == C.sha256_file(REPO_ROOT / pins.SETS[set_name]))
    model = pins.SYSTEMS[system]["model"]
    if model == "omnivoice":
        from recipes.trackc import omnivoice_synth as OS

        _check(out, f"{tag}|status_done", sj.get("status") == "done", sj.get("status"))
        _check(out, f"{tag}|system", sj.get("system") == system)
        dl = read_json(REPO_ROOT / pins.DOWNLOAD_JSON["omnivoice"])
        dl_sha = {name: rec["sha256"] if isinstance(rec, dict) else rec[1] for name, rec in dl["files"].items()}
        _check(out, f"{tag}|model_files_sha256_eq_download_json", sj.get("model_files_sha256") == dl_sha)
        _check(out, f"{tag}|model_files_sha256_eq_pins",
               sj.get("model_files_sha256") == {k: v[1] for k, v in pins.OMNIVOICE_FILES.items()})
        _check(out, f"{tag}|revision", sj.get("model_revision") == pins.OMNIVOICE_REVISION)
        ref = sj["params"].get("ref")
        clone = pins.SYSTEMS[system]["mode"] == "clone"
        want_ref = C.provenance(C.load_f5_reference(REPO_ROOT)) if clone else None
        expected = OS.synth_params(pins.SYSTEMS[system], 1234, want_ref)
        _check(out, f"{tag}|params_eq_pins", sj.get("params") == expected,
               sorted(k for k in set(expected) | set(sj["params"]) if expected.get(k) != sj["params"].get(k)))
        _check(out, f"{tag}|adapter_sha256_current", sj.get("code", {}).get("adapter_sha256") == C.adapter_sha256())
        _check(out, f"{tag}|code_pin", sj.get("code", {}).get("omnivoice") == pins.OMNIVOICE_CODE["version"]
               and sj["code"].get("wheel_sha256") == pins.OMNIVOICE_CODE["wheel_sha256"])
        _check(out, f"{tag}|asr_pipe_not_loaded", sj.get("asr_pipe_loaded") is False)
        _check(out, f"{tag}|abort_reason_none", sj.get("abort_reason") is None)
        if clone:
            _check(out, f"{tag}|p1_reference", isinstance(ref, dict) and ref.get("id") == pins.F5_REF_ID
                   and str(ref.get("audio_sha256", "")).startswith(pins.F5_REF_SHA_PREFIX))
        else:
            _check(out, f"{tag}|p0_no_reference", ref is None)
        out["facts"][f"{tag}|peak_vram_gib"] = sj.get("peak_vram_gib")
        out["facts"][f"{tag}|rtf_total_shared_gpu"] = sj.get("rtf_total")
        out["facts"][f"{tag}|wall_s"] = sj.get("wall_s")
    elif model == "mms":
        _check(out, f"{tag}|finished", bool(sj.get("finished_at")))
        _check(out, f"{tag}|weights_sha256", sj.get("weights_sha256") == pins.MMS["weights_sha256"])
        params = sj.get("params") or {}
        _check(out, f"{tag}|settings", all(params.get(k) == v for k, v in MMS_SETTINGS.items()),
               sorted(k for k, v in MMS_SETTINGS.items() if params.get(k) != v))
        _check(out, f"{tag}|ckpt_is_mms_folder",
               Path(str(sj.get("ckpt", ""))).resolve() == (REPO_ROOT / pins.MMS["dir"]).resolve())


def check_smoke(out: dict[str, Any], system: str) -> None:
    sm = read_json(REPO_ROOT / "experiments" / "trackc_smoke" / system / "smoke.json")
    det = sm.get("determinism") or {}
    _check(out, f"{system}|smoke_passed", sm.get("passed") is True)
    _check(out, f"{system}|smoke_determinism", det.get("same_length") is True and det.get("max_abs_diff") == 0.0,
           det.get("max_abs_diff"))
    out["facts"][f"{system}|smoke_peak_vram_gib"] = sm.get("peak_vram_gib")


def _judges(cfg: dict[str, Any]) -> Any:
    return cfg.get("judges")


def _before_queue(path: Path) -> bool:
    return path.is_file() and path.stat().st_mtime < QUEUE_STARTED_TS


def check_scores(out: dict[str, Any], folder: str, set_name: str, lufs: float | None, system: str, wavs: str,
                 must_predate: bool = False) -> dict[str, Any]:
    path = REPO_ROOT / folder
    cfg = read_json(path / "config.json")
    ref = read_json(REPO_ROOT / JUDGE_REFERENCE[set_name] / "config.json")
    tag = f"scores|{folder}"
    _check(out, f"{tag}|lufs", cfg.get("lufs") == lufs, cfg.get("lufs"))
    _check(out, f"{tag}|wavs", cfg.get("wavs") == wavs)
    _check(out, f"{tag}|system", cfg.get("system") == system)
    _check(out, f"{tag}|n_ids", cfg.get("n_ids") == N_ITEMS[set_name], cfg.get("n_ids"))
    _check(out, f"{tag}|refs_sha256_eq_reference", cfg.get("refs_sha256") == ref.get("refs_sha256"))
    _check(out, f"{tag}|judges_eq_reference", _judges(cfg) == _judges(ref))
    _check(out, f"{tag}|scoring_eq_reference", cfg.get("scoring_version") == ref.get("scoring_version")
           and cfg.get("scoring_files_sha256") == ref.get("scoring_files_sha256"))
    n_judges = len(_judges(cfg) or {})
    n_lines = _count_lines(path / "utterances.jsonl")   # one line per id and judge
    _check(out, f"{tag}|utterances_lines", n_judges == 3 and n_lines == n_judges * N_ITEMS[set_name], n_lines)
    if must_predate:
        summ = read_json(path / "summary.json", default=None) or {}
        created, updated = str(cfg.get("created_at") or ""), str(summ.get("updated_at") or "")
        _check(out, f"{tag}|untouched_by_queue",
               bool(created) and created < QUEUE_STARTED and bool(updated) and updated < QUEUE_STARTED
               and all(_before_queue(path / f) for f in ("config.json", "summary.json", "utterances.jsonl")),
               {"created_at": created[:19], "summary_updated_at": updated[:19]})
    return cfg


def check_twin(out: dict[str, Any], lufs_cfg: dict[str, Any], raw_cfg: dict[str, Any], folder: str) -> None:
    """A `_scores_lufs23` folder scored the same audio as its raw twin (only the loudness rule differs)."""
    _check(out, f"scores|{folder}|same_audio_as_raw", lufs_cfg.get("wavs") == raw_cfg.get("wavs")
           and bool(lufs_cfg.get("audio_fingerprint")) and lufs_cfg.get("audio_fingerprint") == raw_cfg.get(
               "audio_fingerprint"))


def check_levels(out: dict[str, Any], names: list[tuple[str, str, int]]) -> None:
    for name, wavs, n_expected in names:
        p = REPO_ROOT / LEVELS_DIR / f"{name}.json"
        d = read_json(p, default=None) or {}
        miss = LEVELS_MISSING.get(name, 0)
        _check(out, f"levels|{name}", bool(d) and d.get("wavs") == wavs and d.get("n_expected") == n_expected
               and d.get("n_missing") == miss and d.get("n") == n_expected - miss and d.get("n_unusable") == 0,
               {k: d.get(k) for k in ("n", "n_missing", "n_unusable")})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", default=None, help="results JSON (numbers only)")
    args = ap.parse_args(argv)
    out: dict[str, Any] = {"kind": "postcheck_trackc", "decision": "D-046", "checks": {}, "facts": {}}
    levels: list[tuple[str, str, int]] = []
    for system in SYSTEMS:
        for set_name in SETS:
            check_synth(out, system, set_name)
            base = f"experiments/{system}/eval/{set_name}"
            a = check_scores(out, f"{base}_scores_lufs23", set_name, -23.0, system, base)
            b = check_scores(out, f"{base}_scores", set_name, None, system, base)
            check_twin(out, a, b, f"{base}_scores_lufs23")
            levels.append((f"{system}_{set_name}", base, N_ITEMS[set_name]))
    for system in pins.OMNIVOICE_SYSTEMS:
        check_smoke(out, system)
    for system, template, sets in pins.ANCHORS:
        for set_name in sets:
            if system == "ground_truth":
                base, wavs = f"experiments/reference_audio/{set_name}", GT_WAVS
            else:
                base = wavs = template.format(set=set_name)
            a = check_scores(out, f"{base}_scores_lufs23", set_name, -23.0, system, wavs)
            b = check_scores(out, f"{base}_scores", set_name, None, system, wavs, must_predate=True)
            check_twin(out, a, b, f"{base}_scores_lufs23")
            levels.append((f"{system}_{set_name}", wavs, N_ITEMS[set_name]))
    check_levels(out, levels)
    n_levels = len(list((REPO_ROOT / LEVELS_DIR).glob("*.json")))
    _check(out, "levels|file_count", n_levels == len(levels) == 17, n_levels)
    failed = sorted(k for k, v in out["checks"].items() if not v["ok"])
    out["n_checks"] = len(out["checks"])
    out["failed"] = failed
    out["ok"] = not failed
    if args.write:
        write_json(REPO_ROOT / args.write, out)
    print(json.dumps({"ok": out["ok"], "n_checks": out["n_checks"], "failed": failed}, indent=1))
    for k, v in sorted(out["facts"].items()):
        print(f"fact {k} = {v}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
