"""CLI of the M4 Matcha-TTS recipe (CONTRACTS 4.1). Run from the repo root inside envs/matcha:

    python -m recipes.m4_matcha.run export [--variants A B C] [--subsets full 10h 2h]
    python -m recipes.m4_matcha.run train --variant B --subset full --seed 1 --max-steps S \
        --out experiments/m4_matcha_B_full_s1 [--init <ckpt>]
    python -m recipes.m4_matcha.run synth --ckpt <ckpt> --vocoder <g_file> --texts <file> --out <dir> --sr 16000
    python -m recipes.m4_matcha.run smoke --variant B [--steps 500] [--minutes 30]
    python -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_B/smoke.json --hours 12 --subset full
    python -m recipes.m4_matcha.run check-env
    python -m recipes.m4_matcha.run run-id --variant B --subset full --seed 1

`train` exports missing filelists / statistics itself, resumes from the newest checkpoint in <out>/checkpoints
(on_exception.ckpt, last.ckpt, step=*.ckpt; largest global_step wins) and appends a session to <out>/run.json.
Exit codes: 0 done, 1 error, 2 usage, 143 stopped by SIGTERM after Lightning saved on_exception.ckpt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from recipes.m4_matcha import export
from recipes.m4_matcha.common import (REPO_ROOT, SUBSETS, VARIANTS, RecipeError, log, parse_run_id, run_id,
                                      utc_now, write_json)


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


def init_tag_for(init: Path | None, explicit: str | None) -> str | None:
    """`--init-tag`, else the subset of the run the init checkpoint comes from (e.g. `usc`), else `init`."""
    if explicit:
        return explicit
    if init is None:
        return None
    for parent in Path(init).resolve().parents[:3]:
        parsed = parse_run_id(parent.name)
        if parsed:
            return parsed["subset"]
    return "init"


def cmd_run_id(args) -> int:
    print(run_id(args.variant, args.subset, args.seed, args.init_tag))
    return 0


def cmd_export(args) -> int:
    rep = export.export(REPO_ROOT, args.variants, args.subsets, workers=args.workers, force=args.force,
                        max_skip_frac=args.max_skip_frac)
    for s, st in rep["stats"].items():
        log(f"stats {s}: mel_mean {st['mel_mean']:.6f} mel_std {st['mel_std']:.6f} ({st['n_files']} files)")
    return 0


def cmd_train(args) -> int:
    from recipes.m4_matcha import plan as P
    from recipes.m4_matcha import train as TR

    out = _p(args.out)
    init = _p(args.init) if args.init else None
    if init is not None and not init.is_file():
        raise RecipeError(f"--init {init} not found")
    expected = run_id(args.variant, args.subset, args.seed, init_tag_for(init, args.init_tag))
    if out.name != expected:
        log(f"WARNING: --out name {out.name!r} differs from the run id convention {expected!r}")
    if args.dry_run or args.print_overrides:  # checks on the login node: read only, no statistics (D-018)
        exported = export.peek_exported(REPO_ROOT, args.variant, args.subset, max_skip_frac=args.max_skip_frac)
    else:
        exported = export.ensure_exported(REPO_ROOT, args.variant, args.subset, workers=args.workers,
                                          max_skip_frac=args.max_skip_frac)
    plan = TR.build_plan(variant=args.variant, subset=args.subset, seed=args.seed, max_steps=args.max_steps,
                         out=out, exported=exported, run_name=out.name, ckpt_every=args.ckpt_every,
                         batch_size=args.batch_size, lr=args.lr, extra_overrides=args.override)
    if args.print_overrides:
        print("\n".join(P.overrides(plan)))
        return 0
    res = TR.run_training(plan=plan, exported=exported, init=init, mas=args.mas, dry_run=args.dry_run,
                          force_resume=args.force_resume)
    if args.dry_run:
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
        return 0
    return int(res["exit_code"])


def cmd_synth(args) -> int:
    from recipes.m4_matcha.synth import synthesize

    synthesize(ckpt=_p(args.ckpt), vocoder=_p(args.vocoder), texts=_p(args.texts), out=_p(args.out), sr=args.sr,
               variant=args.variant, n_timesteps=args.steps, temperature=args.temperature,
               length_scale=args.length_scale, denoiser_strength=args.denoiser_strength, seed=args.seed,
               device=args.device, mas=args.mas, overwrite=args.overwrite)
    return 0


def cmd_smoke(args) -> int:
    from recipes.m4_matcha import train as TR

    out = _p(args.out or f"experiments/smoke_m4_matcha_{args.variant}")
    res = TR.run_smoke(variant=args.variant, steps=args.steps, minutes=args.minutes, out=out, mas=args.mas,
                       workers=args.workers, val_items=args.val_items, probe_batch=args.probe_batch,
                       batch_size=args.batch_size, extra_overrides=args.override)
    return int(res["exit_code"])


def exported_items(root: Path, variant: str | None, subset: str) -> int | None:
    """Item count of an exported filelist (`export.json`; read only), or None."""
    if not variant:
        return None
    from recipes.m4_matcha.common import read_json

    rep = read_json(export.filelist_dir(root, variant) / "export.json", default=None) or {}
    info = (rep.get("subsets") or {}).get(subset) or {}
    return int(info["n_items"]) if info.get("n_items") else None


def cmd_budget(args) -> int:
    """`--max-steps` for a GPU-hour budget from smoke.json timing models (`common.smoke_budget_row`).

    Each smoke gives the effective seconds per step of the TARGET subset: steady-state step time plus the
    per-epoch overhead (worker start-up, validation every epoch on the whole val set, Matcha's validation-end
    syntheses) spread over that subset's steps per epoch. The slowest smoke decides, so every variant of an RQ3
    contrast gets the same step count."""
    from recipes.m4_matcha.common import read_json, smoke_budget_row, steps_for_budget

    rows = {}
    for path in args.smoke:
        s = read_json(_p(path), default=None)
        if not s:
            raise RecipeError(f"{path}: not found (run smoke first)")
        if s.get("model") == "matcha":
            n_train = args.train_items or (exported_items(REPO_ROOT, s.get("variant"), args.subset)
                                           if args.subset else None)
            if not n_train:
                raise RecipeError(f"{path}: Matcha budgets need --subset (exported: data/processed/matcha/"
                                  f"filelists/<variant>/export.json) or --train-items")
            n_val = args.val_items or exported_items(REPO_ROOT, s.get("variant"), "val")
            rows[path] = smoke_budget_row(s, train_items=n_train, batch_size=args.batch_size, val_items=n_val,
                                          val_every_epochs=args.val_every_epochs)
        else:
            rows[path] = smoke_budget_row(s, train_items=args.train_items or s.get("train_items_full"),
                                          batch_size=args.batch_size, val_items=args.val_items or None,
                                          val_every_steps=args.val_every_steps, ckpt_every=args.ckpt_every,
                                          last_every=args.last_every)
    slowest = max(rows, key=lambda p: rows[p]["sec_per_step_effective"])
    eff, startup = rows[slowest]["sec_per_step_effective"], rows[slowest]["startup_s"]
    steps = steps_for_budget(1.0 / eff, args.hours, args.ckpt_every, args.safety, fixed_s=startup)
    print(json.dumps({"subset": args.subset, "hours": args.hours, "safety": args.safety,
                      "ckpt_every": args.ckpt_every, "smokes": rows, "slowest": slowest,
                      "slowest_sec_per_step_effective": eff, "max_steps": steps,
                      "predicted_gpu_hours": round((startup + steps * eff) / 3600.0, 3)}, indent=2))
    return 0


def cmd_check_env(args) -> int:
    """Imports Matcha the way training does and checks the pieces the recipe relies on."""
    import importlib

    from recipes.m4_matcha import compat

    info = compat.prepare_matcha(args.mas)
    report = {"checked_at": utc_now(), **info}
    for mod in ("matcha.models.matcha_tts", "matcha.data.text_mel_datamodule", "matcha.hifigan.denoiser",
                "recipes.m4_matcha.data", "recipes.m4_matcha.callbacks"):
        importlib.import_module(mod)
        report[f"import {mod}"] = "ok"
    compat.check_text_binding()
    report["matcha.text"] = "benchmark token stub (espeak not used)"
    import lightning
    import torch

    report.update({"torch": torch.__version__, "cuda_build": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(), "lightning": lightning.__version__})
    from recipes.m4_matcha import train as TR

    report.update(TR.check_mel_identity())
    try:
        from frontend import tokenize

        report["vocab_sizes"] = {v: len(tokenize.build_vocab(v)) for v in VARIANTS}
    except Exception as e:  # noqa: BLE001 - report only
        report["vocab_sizes"] = f"frontend.tokenize unavailable: {type(e).__name__}: {e}"
    print(json.dumps(report, indent=2, default=str))
    if args.write:
        write_json(_p(args.write), report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m recipes.m4_matcha.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-id", help="print the run id")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--subset", choices=SUBSETS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--init-tag", default=None)
    p.set_defaults(fn=cmd_run_id)

    p = sub.add_parser("export", help="filelists <abs wav22k>|<tokens> and mel statistics")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=["full", "10h", "2h"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="replace filelists / stats whose content changed")
    p.add_argument("--max-skip-frac", type=float, default=0.0,
                   help="fraction of manifest items allowed to fail tokenisation (default 0: any failure stops)")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("train", help="train (resumable) -> <out>/checkpoints, <out>/run.json")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--subset", choices=SUBSETS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=None, help="start from this Matcha checkpoint's weights (fresh optimizer)")
    p.add_argument("--init-tag", default=None, help="run-id suffix for --init runs (default: the init run's subset)")
    p.add_argument("--ckpt-every", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=None, help="official 32; a change is reported in run.json")
    p.add_argument("--lr", type=float, default=None, help="official 1e-4; a change is reported in run.json")
    p.add_argument("--override", action="append", default=[], help="extra Hydra override (reported)")
    p.add_argument("--mas", choices=("auto", "cython", "numpy"), default="auto")
    p.add_argument("--workers", type=int, default=8, help="processes for the statistics step")
    p.add_argument("--max-skip-frac", type=float, default=0.0)
    p.add_argument("--dry-run", action="store_true",
                   help="compose the config and show the resume point; writes nothing to the repo (a temporary "
                        "config snapshot only) and needs an existing export")
    p.add_argument("--print-overrides", action="store_true",
                   help="print the Hydra overrides (no Matcha needed); writes nothing and needs an existing export")
    p.add_argument("--force-resume", action="store_true", help="resume although run.json facts changed")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("synth", help="checkpoint + HiFi-GAN generator -> <out>/<id>.wav at --sr")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vocoder", required=True, help="HiFi-GAN generator file (g_XXXXXXXX)")
    p.add_argument("--texts", required=True, help="JSONL (id, text_norm), TSV (id<TAB>text_norm) or plain lines")
    p.add_argument("--out", required=True)
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--variant", choices=VARIANTS, default=None, help="default: from the checkpoint")
    p.add_argument("--steps", type=int, default=10, help="ODE steps (Matcha CLI default 10)")
    p.add_argument("--temperature", type=float, default=0.667, help="Matcha CLI default 0.667")
    p.add_argument("--length-scale", type=float, default=1.0, help="Matcha CLI default for custom checkpoints")
    p.add_argument("--denoiser-strength", type=float, default=0.00025, help="Matcha CLI default 0.00025")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default=None)
    p.add_argument("--mas", choices=("auto", "cython", "numpy"), default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("smoke", help="N steps on a 30-minute subset -> <out>/smoke.json (timing, VRAM, loss)")
    p.add_argument("--variant", choices=VARIANTS, default="B")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--out", default=None, help="default experiments/smoke_m4_matcha_<variant>")
    p.add_argument("--val-items", type=int, default=0, help="0 (default): the whole val manifest, as in real runs")
    p.add_argument("--probe-batch", type=int, default=32, help="longest-items memory probe batch (0: off)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--override", action="append", default=[])
    p.add_argument("--mas", choices=("auto", "cython", "numpy"), default="auto")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("budget", help="--max-steps for a GPU-hour budget from smoke.json timing models")
    p.add_argument("--smoke", nargs="+", required=True, help="smoke.json file(s); the slowest one decides")
    p.add_argument("--hours", type=float, required=True, help="GPU-hours per run (PLAN section 4)")
    p.add_argument("--subset", choices=SUBSETS, default=None,
                   help="target subset of a Matcha budget (its item count is read from export.json)")
    p.add_argument("--train-items", type=int, default=None, help="target train items (instead of --subset)")
    p.add_argument("--val-items", type=int, default=None, help="default: exported val (Matcha), feruza_val (HiFi-GAN)")
    p.add_argument("--batch-size", type=int, default=None, help="default: the smoke's batch size")
    p.add_argument("--val-every-epochs", type=int, default=1,
                   help="Matcha trainer.check_val_every_n_epoch of the real runs (official 1)")
    p.add_argument("--val-every-steps", type=int, default=None,
                   help="HiFi-GAN --val-every of the real run (default 1000); VITS: default the smoke's 2000")
    p.add_argument("--ckpt-every", type=int, default=5000,
                   help="checkpoint interval of the real runs (VITS validates at every checkpoint step; F5 snapshots)")
    p.add_argument("--last-every", type=int, default=None, help="F5 model_last.pt interval (default 2000)")
    p.add_argument("--safety", type=float, default=0.85)
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("check-env", help="import checks of envs/matcha (Matcha, MAS, stub, mel identity)")
    p.add_argument("--mas", choices=("auto", "cython", "numpy"), default="auto")
    p.add_argument("--write", default=None, help="also write the report as JSON")
    p.set_defaults(fn=cmd_check_env)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except RecipeError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
