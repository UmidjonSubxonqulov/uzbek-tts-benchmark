"""CLI of the shared HiFi-GAN vocoder (CONTRACTS 4.2). Run from the repo root inside envs/matcha:

    python -m recipes.vocoder_hifigan.run download                      # cluster login node only
    python -m recipes.vocoder_hifigan.run train --out experiments/voc_hifigan_ft --max-steps 100000
    python -m recipes.vocoder_hifigan.run smoke [--steps 500] [--minutes 30]

`train` resumes automatically from the newest g_/do_ pair in <out>/checkpoints. Exit codes: 0 done, 1 error,
2 usage, 143 stopped by SIGTERM after writing a checkpoint.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, utc_now, write_json


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


def cmd_download(args) -> int:
    from recipes.vocoder_hifigan.download import DEST, download

    rec = download(_p(args.dest) if args.dest else DEST, discriminator=not args.generator_only,
                   use_drive=not args.no_drive)
    for name, info in rec["files"].items():
        log(f"{name}: {info}")
    return 0


def _run_from_args(args, **extra):
    from recipes.m4_matcha.export import manifest_path
    from recipes.vocoder_hifigan.train import VocoderRun

    extra.setdefault("train_manifest", manifest_path(REPO_ROOT, "full"))
    extra.setdefault("val_manifest", manifest_path(REPO_ROOT, "val"))
    return VocoderRun(
        out=_p(args.out), max_steps=args.max_steps, init_dir=_p(args.init_dir) if args.init_dir else None,
        allow_random_discriminators=not args.require_discriminators, ckpt_every=args.ckpt_every,
        val_every=args.val_every, summary_every=args.summary_every, stdout_every=args.stdout_every,
        keep_do=args.keep_do, batch_size=args.batch_size, learning_rate=args.lr, num_workers=args.num_workers,
        seed=args.seed, device=args.device, val_items=args.val_items, force_resume=args.force_resume, **extra)


def cmd_train(args) -> int:
    from recipes.vocoder_hifigan.train import train

    res = train(_run_from_args(args))
    return int(res["exit_code"])


def mel_identity_check() -> dict[str, Any]:
    """third_party/hifigan mel == Matcha mel (installed Matcha if importable, else our verbatim copy)."""
    import torch

    from recipes.m4_matcha import matcha_mel
    from third_party.hifigan.meldataset import mel_spectrogram as hifigan_mel

    ref_name = "recipes.m4_matcha.matcha_mel (copy)"
    ref = matcha_mel.mel_spectrogram
    try:
        from recipes.m4_matcha import compat

        compat.ensure_matcha_importable()
        from matcha.utils.audio import mel_spectrogram as ref  # noqa: F811

        ref_name = "matcha.utils.audio (installed)"
    except Exception:  # noqa: BLE001 - the copy is the fallback reference
        pass
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(2, 22050, generator=g) * 2 - 1) * 0.5
    out = {}
    for fmax in (8000, None):
        a = hifigan_mel(y, 1024, 80, 22050, 256, 1024, 0, fmax, center=False)
        b = ref(y, 1024, 80, 22050, 256, 1024, 0, fmax, center=False)
        out[f"fmax_{fmax}"] = bool(torch.equal(a, b))
    if not all(out.values()):
        raise RecipeError(f"HiFi-GAN mel differs from {ref_name}: {out}")
    return {"mel_reference": ref_name, "mel_identical": out}


def _count_lines(path: Path) -> int | None:
    if not Path(path).is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def cmd_smoke(args) -> int:
    import torch

    from recipes.m4_matcha.common import StepTimer
    from recipes.m4_matcha.export import SMOKE_SEED, manifest_path, smoke_records
    from recipes.vocoder_hifigan.model_io import load_config
    from recipes.vocoder_hifigan.train import train

    out = _p(args.out)
    for sub in ("checkpoints", "logs"):  # a smoke run always starts from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "metrics.jsonl").unlink(missing_ok=True)
    records = smoke_records(REPO_ROOT, args.minutes, seed=SMOKE_SEED)
    src = manifest_path(REPO_ROOT, "2h")
    steps_log: list[dict[str, Any]] = []
    args.max_steps = args.steps
    args.ckpt_every = args.steps
    args.val_every = args.steps
    args.force_resume = True
    run = _run_from_args(args, kind="smoke",
                         train_manifest=src if src.is_file() else manifest_path(REPO_ROOT, "full"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    warm = 20
    timer = StepTimer(warm)
    res = train(run, train_records=records, on_step=steps_log.append, timer=timer)
    timing = timer.summary()
    summary: dict[str, Any] = {
        "kind": "smoke", "model": "hifigan_v1", "status": res["status"], "steps_requested": args.steps,
        "steps_done": res["steps"], "subset_minutes": args.minutes, "subset_items": len(records),
        "subset_seed": SMOKE_SEED, "batch_size": int(args.batch_size or load_config().batch_size),
        # sizes of the real run's data, for `recipes.m4_matcha.run budget`
        "train_items_full": _count_lines(manifest_path(REPO_ROOT, "full")),
        "val_items_full": _count_lines(manifest_path(REPO_ROOT, "val")),
        **timing,
        "gen_loss_first10": [round(s["gen_loss_total"], 4) for s in steps_log[:10]],
        "gen_loss_last10": [round(s["gen_loss_total"], 4) for s in steps_log[-10:]],
        "mel_l1_first10_mean": _mean([s["mel_l1"] for s in steps_log[:10]]),
        "mel_l1_last10_mean": _mean([s["mel_l1"] for s in steps_log[-10:]]),
        "finished_at": utc_now(),
    }
    if torch.cuda.is_available():
        summary["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        summary["peak_vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        summary["gpu_name"] = torch.cuda.get_device_name(0)
    summary.update(mel_identity_check())
    write_json(out / "smoke.json", summary)
    log(f"smoke: status {summary['status']}, it/s {summary['it_per_s']}, "
        f"peak VRAM {summary.get('peak_vram_allocated_gib')} GiB")
    return int(res["exit_code"])


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _add_train_args(p: argparse.ArgumentParser, *, smoke: bool) -> None:
    if smoke:
        p.add_argument("--out", default="experiments/smoke_voc_hifigan")
        p.add_argument("--steps", type=int, default=500)
        p.add_argument("--minutes", type=float, default=30.0)
        p.add_argument("--val-items", type=int, default=8)
    else:
        p.add_argument("--out", required=True)
        p.add_argument("--max-steps", type=int, required=True)
        p.add_argument("--ckpt-every", type=int, default=5000, help="upstream checkpoint_interval")
        p.add_argument("--val-every", type=int, default=1000, help="upstream validation_interval")
        p.add_argument("--val-items", type=int, default=None, help="default: the whole feruza_val")
        p.add_argument("--force-resume", action="store_true")
    p.add_argument("--init-dir", default=str(REPO_ROOT / "models" / "hifigan" / "universal_v1"))
    p.add_argument("--require-discriminators", action="store_true",
                   help="fail instead of initialising MPD/MSD randomly when do_02500000 is missing")
    p.add_argument("--summary-every", type=int, default=100)
    p.add_argument("--stdout-every", type=int, default=50)
    p.add_argument("--keep-do", type=int, default=2, help="keep the newest N do_ files (all g_ files are kept)")
    p.add_argument("--batch-size", type=int, default=None, help="default config_v1: 16")
    p.add_argument("--lr", type=float, default=None, help="default config_v1: 2e-4")
    p.add_argument("--num-workers", type=int, default=None, help="default config_v1: 4")
    p.add_argument("--seed", type=int, default=None, help="default config_v1: 1234")
    p.add_argument("--device", default="cuda")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m recipes.vocoder_hifigan.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="fetch UNIVERSAL_V1 into models/hifigan/universal_v1 (cluster login node)")
    p.add_argument("--dest", default=None)
    p.add_argument("--generator-only", action="store_true")
    p.add_argument("--no-drive", action="store_true", help="skip Google Drive, use the HF mirror for do_02500000")
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("train", help="fine-tune from UNIVERSAL_V1 (resumable)")
    _add_train_args(p, smoke=False)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("smoke", help="N steps on a 30-minute subset: it/s, peak VRAM, losses -> smoke.json")
    _add_train_args(p, smoke=True)
    p.set_defaults(fn=cmd_smoke)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except RecipeError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
