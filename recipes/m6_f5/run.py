"""CLI of the M6 F5-TTS v1 Base fine-tune recipe (RQ3-F5). Run from the repo root inside envs/f5:

    python -m recipes.m6_f5.run download                                  # login node (network), once
    python -m recipes.m6_f5.run check-env [--load-weights]
    python -m recipes.m6_f5.run prepare                                   # queue line: both variants, train + val
    python -m recipes.m6_f5.run smoke --variant A [--steps 500] [--minutes 30]
    python -m recipes.m6_f5.run budget --smoke experiments/smoke_m6_f5_{A,Asyl}/smoke.json --hours 15
    python -m recipes.m6_f5.run train --variant A --seed 1 --max-steps S --ckpt-every K --out experiments/m6_f5_A_s1
    python -m recipes.m6_f5.run valloss --out experiments/m6_f5_A_s1 --weights online
    python -m recipes.m6_f5.run durations --texts <jsonl> --out <file> [--allow-text-errors]
    python -m recipes.m6_f5.run synth --ckpt <.pt> --texts <jsonl> --out <dir> --weights online --sr 16000
    python -m recipes.m6_f5.run run-id --variant Asyl --seed 1

Variants: A (text_norm characters) and Asyl (A+·, U+00B7 between syllables inside words). `--weights` of `synth`
and `valloss` has no default: online or EMA is decision D-F5-4 (the same for both variants). `train` resumes from
<out>/checkpoints/model_last.pt and appends a session to <out>/run.json. Exit codes: 0 done, 1 error, 2 usage,
143 stopped by SIGTERM after writing model_last.pt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

from recipes.m6_f5.common import (DEFAULT_CKPT_EVERY, DEFAULT_LAST_EVERY, DEFAULT_WORKERS, FINETUNE, INFER,
                                  PRECISIONS, PRETRAINED_CKPT, REPO_ROOT, VARIANTS, VOCOS_DIR, RecipeError,
                                  dynamic_batches, log, parse_run_id, plan_budget, read_json, run_id, utc_now,
                                  warmup_updates, write_json)


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


@contextlib.contextmanager
def export_lock(root: Path):
    """Serialise `prepare` between the two queue lanes (both may start with it). Linux flock; no-op elsewhere."""
    lock = Path(root) / "data" / "processed" / "f5" / ".prepare.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows (tests)
        yield
        return
    with open(lock, "w", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def cmd_run_id(args) -> int:
    print(run_id(args.variant, args.seed))
    return 0


def cmd_download(args) -> int:
    from recipes.m6_f5.common import MODELS_DIR
    from recipes.m6_f5.download import download

    download(_p(args.dest) if args.dest else MODELS_DIR, only=args.only)
    return 0


def cmd_prepare(args) -> int:
    from recipes.m6_f5 import prepare as PR

    with export_lock(REPO_ROOT):
        summary = PR.prepare(REPO_ROOT, base_vocab=_p(args.base_vocab), force=args.force,
                             max_skip_frac=args.max_skip_frac, splits=tuple(args.splits))
    log(f"prepare: vocab {summary['vocab']['size']} tokens (added {summary['vocab']['added']}), "
        f"reference {summary.get('reference', {}).get('id')}")
    return 0


def cmd_train(args) -> int:
    from recipes.m6_f5 import prepare as PR

    out = _p(args.out)
    expected = run_id(args.variant, args.seed)
    if out.name != expected:
        log(f"WARNING: --out name {out.name!r} differs from the run id convention {expected!r}")
    exp = PR.peek_export(REPO_ROOT, args.variant, "train")
    if args.dry_run:  # login node check: reads small files only (no torch, no F5 import)
        durations = json.loads((exp["dir"] / "duration.json").read_text(encoding="utf-8"))["duration"]
        bpe = len(dynamic_batches(durations, args.batch_frames, args.max_samples))
        last = out / "checkpoints" / "model_last.pt"
        prev = read_json(out / "run.json", default=None) or {}
        print(json.dumps({"run_id": out.name, "variant": args.variant, "train_items": len(durations),
                          "train_hours": round(sum(durations) / 3600, 3), "batches_per_epoch": bpe,
                          "warmup": args.warmup if args.warmup is not None else warmup_updates(len(durations)),
                          "max_steps": args.max_steps, "epochs": round(args.max_steps / bpe, 2),
                          "resume_from": last.name if last.is_file() else None,
                          "previous_steps": prev.get("steps"), "previous_max_steps": prev.get("max_steps"),
                          "vocab_sha256": exp["vocab_sha256"]}, indent=2))
        return 0
    from recipes.m6_f5 import train as TR

    cfg = TR.TrainConfig(
        out=out, variant=args.variant, seed=args.seed, max_steps=args.max_steps, train_dir=exp["dir"],
        vocab_path=exp["vocab_path"], pretrained=_p(args.pretrained), ckpt_every=args.ckpt_every,
        last_every=args.last_every, learning_rate=args.lr, batch_frames=args.batch_frames,
        max_samples=args.max_samples, warmup=args.warmup, precision=args.precision, num_workers=args.workers,
        device=args.device, log_every=args.log_every, force_resume=args.force_resume,
        export_info={k: exp["info"].get(k) for k in ("n_items", "hours", "ids_sha256", "durations_sha256",
                                                     "manifest_sha256", "raw_arrow_sha256")})
    res = TR.train(cfg)
    return int(res["exit_code"])


def cmd_smoke(args) -> int:
    from recipes.m6_f5 import train as TR

    out = _p(args.out or f"experiments/smoke_m6_f5_{args.variant}")
    res = TR.run_smoke(variant=args.variant, steps=args.steps, minutes=args.minutes, out=out, workers=args.workers,
                       probe=not args.no_probe, synth_items=args.synth_items, keep_checkpoints=args.keep_checkpoints,
                       precision=args.precision, device=args.device)
    return int(res["exit_code"])


def cmd_budget(args) -> int:
    smokes = {}
    for path in args.smoke:
        s = read_json(_p(path), default=None)
        if not s:
            raise RecipeError(f"{path}: not found (run smoke first)")
        smokes[path] = s
    spe = {p: args.steps_per_epoch for p in smokes} if args.steps_per_epoch else None
    plan = plan_budget(smokes, hours=args.hours, ckpt_every=args.ckpt_every, last_every=args.last_every,
                       safety=args.safety, steps_per_epoch=spe)
    print(json.dumps(plan, indent=2))
    return 0


def cmd_valloss(args) -> int:
    from recipes.m6_f5 import prepare as PR
    from recipes.m6_f5 import train as TR

    out = _p(args.out)
    rj = read_json(out / "run.json", default=None) or {}
    variant = args.variant or rj.get("variant") or (parse_run_id(out.name) or {}).get("variant")
    if variant not in VARIANTS:
        raise RecipeError("cannot tell the variant: pass --variant")
    exp = PR.peek_export(REPO_ROOT, variant, "val")
    TR.run_val_loss(out, val_dir=exp["dir"], vocab_path=exp["vocab_path"], weights=args.weights,
                    device=args.device, precision=args.precision, num_workers=args.workers,
                    steps=args.steps or None)
    return 0


def cmd_durations(args) -> int:
    from recipes.m6_f5 import synth as SY

    ref = SY.load_reference(REPO_ROOT, args.ref_id)
    table = SY.plan_durations(SY.read_items(_p(args.texts), _p(args.ids) if args.ids else None), ref,
                              speed=args.speed)
    table["texts"] = str(args.texts)
    table["ids_file"] = args.ids
    table["computed_at"] = utc_now()
    write_json(_p(args.out), table)
    n_err = len(table["text_errors"])
    log(f"durations: {len(table['items'])} items, {n_err} text errors, sha256 {table['sha256']}")
    if n_err and not args.allow_text_errors:
        log(f"ERROR: {n_err} sentences cannot be built in at least one variant (ids in text_errors of {args.out}); "
            "they would fail for both variants alike. Fix the texts, or rerun with --allow-text-errors to accept")
        return 1
    return 0


def cmd_synth(args) -> int:
    from recipes.m6_f5.synth import synthesize

    synthesize(ckpt=_p(args.ckpt), texts=_p(args.texts), out=_p(args.out), variant=args.variant,
               vocab=_p(args.vocab) if args.vocab else None, vocoder_dir=_p(args.vocoder), ref_id=args.ref_id,
               weights=args.weights, nfe_step=args.nfe, cfg_strength=args.cfg, sway_sampling_coef=args.sway,
               speed=args.speed, target_rms=args.target_rms, max_total_s=args.max_total_s, dtype=args.dtype,
               seed=args.seed, sr=args.sr, durations_file=_p(args.durations) if args.durations else None,
               device=args.device, overwrite=args.overwrite, ids=_p(args.ids) if args.ids else None)
    return 0


def cmd_check_env(args) -> int:
    """Imports F5 the way training does and checks the pieces the recipe relies on."""
    import importlib

    from recipes.m6_f5 import compat

    info = compat.prepare_f5()
    report = {"checked_at": utc_now(), **info}
    root = compat.f5_root()
    report["upstream_files_verified"] = compat.verify_upstream_files(root) if root else None
    for mod in ("f5_tts.model", "f5_tts.model.dataset", "f5_tts.model.cfm", "recipes.m6_f5.data",
                "recipes.m6_f5.train", "recipes.m6_f5.synth", "vocos", "ema_pytorch", "x_transformers"):
        importlib.import_module(mod)
        report[f"import {mod}"] = "ok"
    import torch
    import torchaudio

    report.update({"torch": torch.__version__, "torchaudio": torchaudio.__version__,
                   "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                   "wandb": "stub" if getattr(sys.modules.get("wandb"), "UZTTS_STUB", False) else "real"})
    try:
        import torchcodec  # noqa: F401

        report["torchcodec"] = "installed (unexpected; audio is read with soundfile anyway)"
    except ImportError:
        report["torchcodec"] = "absent (expected)"
    from recipes.m6_f5 import text as TX
    from recipes.m6_f5.common import BASE_VOCAB

    if BASE_VOCAB.is_file():
        base = TX.read_vocab(BASE_VOCAB)
        cmap = TX.char_map(base)
        report["base_vocab"] = {"size": len(base), "missing": [f"U+{ord(c):04X}" for c in TX.F5_INVENTORY
                                                               if c not in cmap],
                                "ids": {f"U+{ord(c):04X}": cmap.get(c) for c in TX.F5_INVENTORY}}
    if args.load_weights and PRETRAINED_CKPT.is_file() and BASE_VOCAB.is_file():
        from ema_pytorch import EMA

        model, _, _ = compat.build_cfm(BASE_VOCAB)
        ema = EMA(model, include_online_model=False)
        report["pretrained_load"] = compat.load_pretrained(model, ema, PRETRAINED_CKPT)
        del model, ema
    if args.load_weights and (VOCOS_DIR / "config.yaml").is_file():
        compat.load_vocos(VOCOS_DIR)
        report["vocos_load"] = "ok"
    print(json.dumps(report, indent=2, default=str))
    if args.write:
        write_json(_p(args.write), report)
    bad = [k for k, ok in (report["upstream_files_verified"] or {}).items() if not ok]
    if bad:
        raise RecipeError(f"upstream files differ from the pinned sha256: {bad}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m recipes.m6_f5.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-id", help="print the run id")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(fn=cmd_run_id)

    p = sub.add_parser("download", help="F5 v1 Base + vocab + Vocos into models/f5 (cluster login node)")
    p.add_argument("--dest", default=None, help="default models/f5")
    p.add_argument("--only", nargs="+", choices=("f5tts_v1_base", "vocos_mel_24khz"), default=None)
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("check-env", help="import checks of envs/f5 (F5 source, stub, versions, vocab coverage)")
    p.add_argument("--load-weights", action="store_true", help="also load the pretrained checkpoint and Vocos")
    p.add_argument("--write", default=None, help="also write the report as JSON")
    p.set_defaults(fn=cmd_check_env)

    p = sub.add_parser("prepare", help="raw.arrow / duration.json / vocab.txt for A and Asyl, reference clip")
    p.add_argument("--base-vocab", default=str(REPO_ROOT / "models" / "f5" / "F5TTS_v1_Base" / "vocab.txt"))
    p.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    p.add_argument("--force", action="store_true", help="replace exported files whose content changed")
    p.add_argument("--max-skip-frac", type=float, default=0.0,
                   help="fraction of manifest items allowed to fail (default 0: any failure stops)")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("train", help="fine-tune (resumable) -> <out>/checkpoints, <out>/run.json")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-steps", type=int, required=True, help="updates; fixes the LR schedule at the first start")
    p.add_argument("--ckpt-every", type=int, default=DEFAULT_CKPT_EVERY, help="weights snapshot interval")
    p.add_argument("--last-every", type=int, default=DEFAULT_LAST_EVERY, help="full model_last.pt interval")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="spawned DataLoader workers (<= 8, D-023)")
    p.add_argument("--precision", choices=PRECISIONS, default=FINETUNE["precision"])
    p.add_argument("--lr", type=float, default=FINETUNE["learning_rate"], help="upstream fine-tune 1e-5 (reported)")
    p.add_argument("--batch-frames", type=int, default=FINETUNE["batch_size_per_gpu"], help="upstream 38400")
    p.add_argument("--max-samples", type=int, default=FINETUNE["max_samples"], help="upstream 64")
    p.add_argument("--warmup", type=int, default=None, help="default max(100, int(0.05 * train items))")
    p.add_argument("--pretrained", default=str(PRETRAINED_CKPT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--dry-run", action="store_true", help="show the plan and the resume point; writes nothing")
    p.add_argument("--force-resume", action="store_true", help="resume although run.json facts changed")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("smoke", help="N updates on the 30-minute smoke subset -> <out>/smoke.json")
    p.add_argument("--variant", choices=VARIANTS, default="A")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--out", default=None, help="default experiments/smoke_m6_f5_<variant>")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--precision", choices=PRECISIONS, default=FINETUNE["precision"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-probe", action="store_true", help="skip the longest-batch memory probe")
    p.add_argument("--synth-items", type=int, default=2, help="val sentences synthesised at the end (0: off)")
    p.add_argument("--keep-checkpoints", action="store_true", help="keep the ~8 GB of smoke checkpoints")
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("budget", help="--max-steps for a GPU-hour budget from F5 smoke.json files")
    p.add_argument("--smoke", nargs="+", required=True, help="smoke.json file(s); the slowest one decides")
    p.add_argument("--hours", type=float, required=True, help="GPU-hours per run (PLAN section 4: 15)")
    p.add_argument("--ckpt-every", type=int, default=DEFAULT_CKPT_EVERY)
    p.add_argument("--last-every", type=int, default=DEFAULT_LAST_EVERY)
    p.add_argument("--safety", type=float, default=0.85)
    p.add_argument("--steps-per-epoch", type=int, default=None, help="default: from smoke.json (full export)")
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("valloss", help="deterministic val loss of every snapshot -> <out>/val_loss.json")
    p.add_argument("--out", required=True, help="the run directory")
    p.add_argument("--variant", choices=VARIANTS, default=None, help="default: from run.json")
    p.add_argument("--weights", choices=("online", "ema"), required=True,
                   help="D-F5-4 (no default): the weights the selection synthesis uses")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--precision", choices=PRECISIONS, default=FINETUNE["precision"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, nargs="*", default=None, help="only these snapshot updates")
    p.set_defaults(fn=cmd_valloss)

    p = sub.add_parser("durations", help="fixed durations (A strings) of a text set -> JSON; no model needed")
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default=None, help="only these ids (one per line), e.g. the 50 selection ids")
    p.add_argument("--ref-id", default=None, help="default: data/processed/f5/reference.json")
    p.add_argument("--speed", type=float, default=INFER["speed"])
    p.add_argument("--allow-text-errors", action="store_true",
                   help="exit 0 although some sentences fail in a variant (both variants then fail them alike)")
    p.set_defaults(fn=cmd_durations)

    p = sub.add_parser("synth", help="checkpoint -> <out>/<id>.wav at --sr with fixed durations")
    p.add_argument("--ckpt", required=True, help="step=NNNNNNNN.pt, model_last.pt (or the pretrained .safetensors)")
    p.add_argument("--texts", required=True, help="JSONL (id, text_norm), TSV (id<TAB>text_norm) or plain lines")
    p.add_argument("--ids", default=None, help="only these ids (one per line), e.g. selection_val50_ids.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", choices=VARIANTS, default=None, help="default: from the checkpoint")
    p.add_argument("--vocab", default=None, help="default data/processed/f5/vocab.txt")
    p.add_argument("--vocoder", default=str(VOCOS_DIR))
    p.add_argument("--ref-id", default=None, help="default: data/processed/f5/reference.json")
    p.add_argument("--weights", choices=("online", "ema"), required=True,
                   help="D-F5-4 (no default; upstream inference uses ema); the same for both variants")
    p.add_argument("--nfe", type=int, default=INFER["nfe_step"])
    p.add_argument("--cfg", type=float, default=INFER["cfg_strength"])
    p.add_argument("--sway", type=float, default=INFER["sway_sampling_coef"])
    p.add_argument("--speed", type=float, default=INFER["speed"])
    p.add_argument("--target-rms", type=float, default=INFER["target_rms"], help="0 disables the RMS rule")
    p.add_argument("--max-total-s", type=float, default=INFER["max_total_s"])
    p.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
                   help="auto: fp16 on CUDA (compute capability >= 7), else fp32 (upstream)")
    p.add_argument("--durations", default=None, help="use the frames of this durations.json (e.g. the A run's)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_synth)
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
