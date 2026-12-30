"""CLI of the RQ2 recipes M3 (VITS from scratch) and M5 (MMS-VITS fine-tune). Run from the repo root in envs/vits:

    python -m recipes.m3m5_vits.run download                 # cluster LOGIN node only (network)
    python -m recipes.m3m5_vits.run prepare                  # index data/processed/vits/{train,val}.jsonl
    python -m recipes.m3m5_vits.run prepare-init --init mms scratch
    python -m recipes.m3m5_vits.run smoke --init mms          # -> experiments/smoke_m3m5_vits_mms/smoke.json
    python -m recipes.m3m5_vits.run budget --smoke experiments/smoke_m3m5_vits_{mms,scratch}/smoke.json --hours 55 \
        --ckpt-every K
    python -m recipes.m3m5_vits.run train --init scratch --seed 1 --max-steps S --ckpt-every K \
        --out experiments/m3_vits_scratch_s1
    python -m recipes.m3m5_vits.run train --init mms --seed 1 --max-steps S --ckpt-every K \
        --out experiments/m5_mms_ft_s1
    python -m recipes.m3m5_vits.run synth --ckpt <checkpoint dir> --texts <jsonl id,text_norm> --out <dir>
    python -m recipes.m3m5_vits.run synth --run experiments/m5_mms_ft_s1 --texts data/manifests/feruza_val.jsonl \
        --ids data/manifests/selection_val50_ids.txt --out experiments/m5_mms_ft_s1/selection
    python -m recipes.m3m5_vits.run export --ckpt <checkpoint dir> --out <dir>
    python -m recipes.m3m5_vits.run check-env [--write envs/vits/check_env.json]
    python -m recipes.m3m5_vits.run run-id --init mms --seed 1

`train` uses the same model and training configuration for both inits (configs/); it prepares the index and the
init folder itself when they are missing (under a lock), resumes from the newest resumable checkpoint in
<out>/checkpoints and appends a session to <out>/run.json. `--ckpt-every` is required (it is the PREREG 4
checkpoint grid, a resume key) and `--max-steps` must be a multiple of it (`budget` gives one).
Exit codes: 0 done, 1 error, 2 usage, 143 stopped by SIGTERM after writing a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from recipes.m3m5_vits import pins
from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, read_json, utc_now, write_json


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


def cmd_run_id(args) -> int:
    print(pins.run_id(args.init, args.seed))
    return 0


def cmd_download(args) -> int:
    from recipes.m3m5_vits.download import download

    rec = download(REPO_ROOT, with_original_generator=args.with_original_generator)
    print(json.dumps({k: {"size": v["size"], "sha256": v["sha256"]} for k, v in rec["files"].items()}, indent=2))
    return 0


def cmd_prepare(args) -> int:
    from recipes.m3m5_vits import plan as PL
    from recipes.m3m5_vits.prepare import dir_lock, prepare

    cfg = PL.load_train_config()
    with dir_lock(REPO_ROOT / pins.PREP_DIR / ".prepare.lock"):
        info = prepare(REPO_ROOT, cfg, max_reject_frac=args.max_reject_frac, check_audio=not args.no_audio_check)
    print(json.dumps({k: info.get(k) for k in ("train_items", "train_hours", "val_items", "val_hours",
                                               "train_index_sha256", "val_index_sha256")}, indent=2))
    return 0


def cmd_prepare_init(args) -> int:
    from recipes.m3m5_vits import models as M
    from recipes.m3m5_vits import plan as PL

    M.quiet_transformers()
    M.check_transformers()
    mcfg = PL.load_model_config()
    for init in args.init:
        info = M.ensure_init(init, mcfg, seed=args.seed)
        log(f"{init}: {pins.init_dir(init, args.seed)} weights sha256 {info['weights_sha256']}")
    return 0


def _check_out_name(out: Path, init: str, seed: int) -> None:
    expected = pins.run_id(init, seed)
    if out.name != expected:
        log(f"WARNING: --out name {out.name!r} differs from the run id convention {expected!r}")


def cmd_train(args) -> int:
    from recipes.m3m5_vits import models as M
    from recipes.m3m5_vits import train as TR
    from recipes.m3m5_vits.prepare import ensure_prepared

    out = _p(args.out)
    _check_out_name(out, args.init, args.seed)
    plan = TR.build_plan(init=args.init, seed=args.seed, max_steps=args.max_steps, out=out,
                         ckpt_every=args.ckpt_every, keep_full=args.keep_full, num_workers=args.workers,
                         val_workers=args.val_workers, batch_size=args.batch_size, lr=args.lr, device=args.device)
    from recipes.m3m5_vits import plan as PL

    PL.check_step_grid(plan)
    if args.dry_run:  # login node: read only (no index, no init folder is built)
        from recipes.m3m5_vits import checkpoints as CK

        prep = read_json(REPO_ROOT / pins.PREP_DIR / "prepare.json", default={}) or {}
        init_info = read_json(Path(plan.init_dir) / "init.json", default={}) or {}
        facts = PL.static_facts(plan, prep=prep, init_info=init_info)
        point = CK.resume_point(out / "checkpoints")
        print(json.dumps({"run_id": facts["run_id"], "config_hash": facts["config_hash"], "init": plan.init,
                          "max_steps": plan.max_steps, "ckpt_every": plan.ckpt_every,
                          "init_dir": str(plan.init_dir), "init_ready": bool(init_info),
                          "init_rule": init_info.get("init_rule"),
                          "index_ready": bool(prep), "resume": str(point[1]) if point else None,
                          "start_step": point[0] if point else 0, "deviations": facts["deviations_from_upstream"]},
                         indent=2))
        return 0
    prep = ensure_prepared(REPO_ROOT, plan.train, max_reject_frac=args.max_reject_frac)
    M.quiet_transformers()
    init_info = M.ensure_init(args.init, plan.model_config, seed=args.seed, path=plan.init_dir)
    res = TR.run_training(plan, prep=prep, init_info=init_info, mas_impl=args.mas, force_resume=args.force_resume)
    return int(res["exit_code"])


def cmd_smoke(args) -> int:
    from recipes.m3m5_vits import train as TR

    out = _p(args.out or f"experiments/smoke_m3m5_vits_{args.init}")
    res = TR.run_smoke(init=args.init, steps=args.steps, minutes=args.minutes, out=out, batch_size=args.batch_size,
                       lr=args.lr, num_workers=args.workers, val_workers=args.val_workers, mas_impl=args.mas,
                       probe=not args.no_probe, loader_probe_batches=args.loader_probe_batches,
                       max_reject_frac=args.max_reject_frac, device=args.device)
    return int(res["exit_code"])


def cmd_budget(args) -> int:
    from recipes.m3m5_vits.budget import budget

    smokes = {}
    for path in args.smoke:
        s = read_json(_p(path), default=None)
        if not s:
            raise RecipeError(f"{path}: not found (run smoke first)")
        smokes[path] = s
    res = budget(smokes, hours=args.hours, ckpt_every=args.ckpt_every, safety=args.safety,
                 train_items=args.train_items, batch_size=args.batch_size, val_items=args.val_items,
                 val_every_steps=args.val_every_steps)
    print(json.dumps(res, indent=2))
    return 0


def cmd_synth(args) -> int:
    from recipes.m3m5_vits import synth as S

    kw = dict(texts=_p(args.texts), ids_file=_p(args.ids) if args.ids else None, seed=args.seed,
              noise_scale=args.noise_scale, noise_scale_duration=args.noise_scale_duration,
              speaking_rate=args.speaking_rate, device=args.device, oov=args.oov, overwrite=args.overwrite)
    if bool(args.ckpt) == bool(args.run):
        raise RecipeError("give exactly one of --ckpt and --run")
    if args.run:
        res = S.synthesize_run(run_dir=_p(args.run), out_root=_p(args.out), steps=args.steps, **kw)
        print(json.dumps(res, indent=2))
    else:
        S.synthesize(ckpt=_p(args.ckpt), out=_p(args.out), **kw)
    return 0


def cmd_export(args) -> int:
    from recipes.m3m5_vits import models as M

    M.quiet_transformers()
    rec = M.export(_p(args.ckpt), _p(args.out))
    print(json.dumps(rec, indent=2))
    return 0


def cmd_check_env(args) -> int:
    """Imports and exactness checks of envs/vits (transformers pin, copied modules, MAS, tokenizer, features)."""
    import tempfile

    import numpy as np
    import torch

    from recipes.m3m5_vits import data as D
    from recipes.m3m5_vits import mas
    from recipes.m3m5_vits import models as M
    from recipes.m3m5_vits import plan as PL
    from recipes.m3m5_vits import text as TX
    from recipes.m3m5_vits.train import SAMPLE_SENTENCES

    M.quiet_transformers()
    report: dict = {"checked_at": utc_now(), "transformers": M.check_transformers(), "torch": torch.__version__,
                    "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                    "numpy": np.__version__}
    import transformers

    if transformers.__version__ != pins.TRANSFORMERS_VERSION:
        raise RecipeError(f"transformers {transformers.__version__} != pinned {pins.TRANSFORMERS_VERSION}")
    for mod in ("third_party.finetune_hf_vits.modeling_vits_training", "third_party.finetune_hf_vits.run_vits_parts",
                "recipes.m3m5_vits.train", "recipes.m3m5_vits.synth"):
        __import__(mod)
        report[f"import {mod}"] = "ok"
    report.update(mas.self_check(args.mas, cases=30))
    from transformers import VitsTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        pins.write_tokenizer_files(Path(tmp))
        tok = VitsTokenizer.from_pretrained(tmp)
        sentences = list(SAMPLE_SENTENCES) + ["salom, dunyo.", "ota-ona farzandini sevadi.", "ma'no — bilan"]
        same = all(tok(TX.mms_text(s))["input_ids"] == TX.check(s).ids for s in sentences)
    if not same:
        raise RecipeError("recipes.m3m5_vits.text.encode differs from transformers.VitsTokenizer")
    report["tokenizer_equal_to_VitsTokenizer"] = same
    fe = M.feature_extractor(PL.load_model_config())
    x = torch.randn(2, 16000) * 0.1
    a = fe._torch_extract_fbank_features(x)
    b = D.fbank(x, fe.mel_filters)
    report["fbank_equal_to_VitsFeatureExtractor"] = bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
    if not report["fbank_equal_to_VitsFeatureExtractor"]:
        raise RecipeError("data.fbank differs from VitsFeatureExtractor._torch_extract_fbank_features")
    print(json.dumps(report, indent=2, default=str))
    if args.write:
        write_json(_p(args.write), report)
    return 0


def _add_common_train(p: argparse.ArgumentParser) -> None:
    p.add_argument("--init", choices=pins.INITS, required=True)
    p.add_argument("--batch-size", type=int, default=None, help="configs/rq2_train.json: 64; same for both runs")
    p.add_argument("--lr", type=float, default=None, help="configs/rq2_train.json: 2e-4; same for both runs")
    p.add_argument("--workers", type=int, default=4, help="train DataLoader workers (spawn, persistent; <= 8)")
    p.add_argument("--val-workers", type=int, default=2, help="<= 2")
    p.add_argument("--mas", choices=("auto", "cython", "glow_so", "numpy"), default="auto")
    p.add_argument("--device", default="cuda")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m recipes.m3m5_vits.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-id", help="print the run id")
    p.add_argument("--init", choices=pins.INITS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(fn=cmd_run_id)

    p = sub.add_parser("download", help="MMS weights into models/mms_tts_uzb_cyrillic/ (cluster login node)")
    p.add_argument("--with-original-generator", action="store_true", help="also G_100000.pth (cross-check only)")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("prepare", help="data/processed/vits/{train,val}.jsonl + prepare.json from the manifests")
    p.add_argument("--max-reject-frac", type=float, default=0.0,
                   help="fraction of records allowed to be rejected (characters outside the MMS vocab, bad audio)")
    p.add_argument("--no-audio-check", action="store_true", help="tests only: trust the manifest durations")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("prepare-init", help="init folders models/m3m5_vits/init_{mms,scratch_s<seed>} (CPU)")
    p.add_argument("--init", nargs="+", choices=pins.INITS, default=list(pins.INITS))
    p.add_argument("--seed", type=int, default=1, help="seed of the scratch init (= the run seed)")
    p.set_defaults(fn=cmd_prepare_init)

    p = sub.add_parser("train", help="train (resumable) -> <out>/checkpoints, <out>/run.json")
    _add_common_train(p)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt-every", type=int, required=True,
                   help="checkpoint grid (PREREG 4 candidates; a resume key); --max-steps must be a multiple of it")
    p.add_argument("--keep-full", type=int, default=2, help="newest checkpoints that keep the resume state")
    p.add_argument("--max-reject-frac", type=float, default=0.0)
    p.add_argument("--force-resume", action="store_true", help="resume although run.json facts changed")
    p.add_argument("--dry-run", action="store_true", help="show the plan and the resume point; writes nothing")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("smoke", help="N steps on the 30-minute smoke subset -> <out>/smoke.json")
    _add_common_train(p)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--out", default=None, help="default experiments/smoke_m3m5_vits_<init>")
    p.add_argument("--no-probe", action="store_true", help="skip the longest-batch memory probe")
    p.add_argument("--loader-probe-batches", type=int, default=40,
                   help="batches of the full-index DataLoader timed before training (0: skip)")
    p.add_argument("--max-reject-frac", type=float, default=0.0,
                   help="as prepare; also lets the smoke subset drop records prepare rejects")
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("budget", help="--max-steps for a GPU-hour budget from VITS smoke.json files")
    p.add_argument("--smoke", nargs="+", required=True)
    p.add_argument("--hours", type=float, required=True, help="PLAN section 4: scratch 55, fine-tune 8")
    p.add_argument("--ckpt-every", type=int, required=True, help="the --ckpt-every of the train lines")
    p.add_argument("--safety", type=float, default=0.85)
    p.add_argument("--train-items", type=int, default=None, help="default: the smoke's train_items_full")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--val-items", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("synth", help="checkpoint(s) + texts -> 16 kHz PCM16 wavs")
    p.add_argument("--ckpt", default=None, help="checkpoint folder or VitsModel.from_pretrained folder")
    p.add_argument("--run", default=None, help="a run dir: every complete checkpoint -> <out>/step<NNNNNNNN>/")
    p.add_argument("--steps", type=int, nargs="+", default=None, help="with --run: only these steps")
    p.add_argument("--texts", required=True, help="JSONL (id, text_norm), TSV (id<TAB>text_norm) or plain lines")
    p.add_argument("--ids", default=None, help="only these ids (one per line), e.g. selection_val50_ids.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--noise-scale", type=float, default=0.667)
    p.add_argument("--noise-scale-duration", type=float, default=0.8)
    p.add_argument("--speaking-rate", type=float, default=1.0)
    p.add_argument("--oov", choices=("error", "drop"), default="error")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("export", help="checkpoint folder -> VitsModel.from_pretrained folder")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("check-env", help="import and exactness checks of envs/vits")
    p.add_argument("--mas", choices=("auto", "cython", "glow_so", "numpy"), default="auto")
    p.add_argument("--write", default=None)
    p.set_defaults(fn=cmd_check_env)
    return ap


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except RecipeError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
