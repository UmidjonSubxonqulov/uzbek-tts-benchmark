"""M4 Matcha-TTS training (CONTRACTS 4.1). Needs the Matcha env; `run.py` imports this module lazily.

`train_from_cfg` is a modified copy of `train()` in Matcha-TTS `matcha/train.py` (MIT License, Copyright (c) 2023
Shivam Mehta) at commit 289ef5157814b567400e26ed43b4d708d06a5cf6, source sha256
78a159164692be675f30d84e01cbe9eb7929f96be3ffd204e3b980a78b071b18. Changes against the source:
  1. `trainer.fit(..., weights_only=False)`: torch >= 2.6 defaults torch.load to weights_only=True, and Matcha
     checkpoints pickle DictConfig / functools.partial hyper-parameters (research notes #5). Only our own files.
  2. Seeding when `seed is not None` (upstream `if cfg.get("seed")` skips seed 0).
  3. Optional `init_ckpt` (RQ4b): model weights from another run before `fit`, fresh optimizer; the new run's
     mel statistics buffers are kept. Ignored when resuming.
  4. Trainer `plugins=[LightningEnvironment()]`: no SLURM auto-requeue signal handlers inside our Slurm job
     (notes #15; one process, one GPU per lane).
  5. Extra callbacks (smoke meter); no `trainer.test` (Matcha's datamodule has no test dataloader, notes #6);
     no `@task_wrapper` / metric return value (no hyper-parameter search).
The Hydra entry point is replaced by the compose API (`compose_config`) on a snapshot of Matcha's configs/
plus ours, saved in the run directory; `paths.*` are set explicitly instead of `${hydra:runtime.*}`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from recipes.m4_matcha import compat, export, plan as P
from recipes.m4_matcha import tokens as T
from recipes.m4_matcha.common import (EXIT_TERMINATED, REPO_ROOT, RecipeError, RunJson, check_resume_consistency,
                                      config_hash, env_lock_sha256, git_commit, iter_jsonl, log,
                                      matcha_resume_candidates, pick_resume, read_json, sha256_file, utc_now,
                                      write_json)

OUR_CONFIGS = Path(__file__).resolve().parent / "configs"
RESUME_KEYS = ("variant", "subset", "seed", "config_hash", "train_filelist_sha256", "val_filelist_sha256",
               "vocab_sha256", "init_sha256")


# --------------------------------------------------------------------------------------------- configuration

def prepare_config_dir(run_dir: Path, matcha_root: Path) -> Path:
    """Snapshot `<matcha>/configs` plus our `configs/{data,experiment}` into `<run_dir>/hydra_configs`."""
    run_dir = Path(run_dir)
    dst = run_dir / "hydra_configs"
    tmp = run_dir / f"hydra_configs.tmp{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(Path(matcha_root) / "configs", tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for sub in ("data", "experiment"):
        for f in sorted((OUR_CONFIGS / sub).glob("*.yaml")):
            target = tmp / sub / f.name
            if target.exists():
                raise RecipeError(f"our config {sub}/{f.name} would shadow an upstream Matcha config")
            shutil.copy2(f, target)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp, dst)
    return dst


def compose_config(config_dir: Path, overrides: list[str]):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(Path(config_dir).resolve()), version_base="1.3", job_name="train"):
        return compose(config_name="train.yaml", overrides=list(overrides))


def resolved_container(cfg) -> dict[str, Any]:
    from omegaconf import OmegaConf

    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


# --------------------------------------------------------------------------------------------- training

def load_init(model, init_ckpt: Path) -> dict[str, Any]:
    """Copy model weights from another run (strict except the mel statistics buffers of the new run)."""
    ckpt = compat.torch_load_trusted(init_ckpt)
    state = ckpt["state_dict"]
    keep = {"mel_mean", "mel_std"}
    state = {k: v for k, v in state.items() if k not in keep}
    try:
        res = model.load_state_dict(state, strict=False)
    except RuntimeError as e:  # shape mismatch, e.g. a different token variant (n_vocab) or n_spks
        raise RecipeError(f"--init {init_ckpt} does not fit this model: {e}") from e
    missing = set(res.missing_keys) - keep
    if missing or res.unexpected_keys:
        raise RecipeError(f"--init {init_ckpt}: missing {sorted(missing)[:5]}, unexpected "
                          f"{sorted(res.unexpected_keys)[:5]}")
    return {"init_ckpt": str(init_ckpt), "init_global_step": ckpt.get("global_step"),
            "init_kept_buffers": sorted(keep)}


def train_from_cfg(cfg, *, ckpt_path: str | None = None, init_ckpt: Path | None = None,
                   extra_callbacks: list | None = None) -> dict[str, Any]:
    """Modified copy of `matcha.train.train` (see the module docstring)."""
    import hydra
    import lightning as L
    from lightning.fabric.plugins.environments import LightningEnvironment
    from matcha import utils

    log_ = utils.get_pylogger(__name__)
    if cfg.get("seed") is not None:  # CHANGE 2
        L.seed_everything(cfg.seed, workers=True)

    log_.info(f"Instantiating datamodule <{cfg.data._target_}>")  # pylint: disable=protected-access
    datamodule = hydra.utils.instantiate(cfg.data)

    log_.info(f"Instantiating model <{cfg.model._target_}>")  # pylint: disable=protected-access
    model = hydra.utils.instantiate(cfg.model)
    init_info = None
    if init_ckpt is not None and ckpt_path is None:  # CHANGE 3
        init_info = load_init(model, Path(init_ckpt))

    log_.info("Instantiating callbacks...")
    callbacks = utils.instantiate_callbacks(cfg.get("callbacks")) + list(extra_callbacks or [])  # CHANGE 5

    log_.info("Instantiating loggers...")
    logger = utils.instantiate_loggers(cfg.get("logger"))

    log_.info(f"Instantiating trainer <{cfg.trainer._target_}>")  # pylint: disable=protected-access
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger,
                                      plugins=[LightningEnvironment()])  # CHANGE 4

    object_dict = {"cfg": cfg, "datamodule": datamodule, "model": model, "callbacks": callbacks,
                   "logger": logger, "trainer": trainer}
    if logger:
        log_.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("train"):
        log_.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)  # CHANGE 1
    return {**object_dict, "init_info": init_info}


def save_final_checkpoint(trainer, ckpt_dir: Path) -> Path | None:
    """ModelCheckpoint saves only at multiples of K; make sure the last step exists as step=… and last.ckpt."""
    gs = int(trainer.global_step)
    final = Path(ckpt_dir) / f"step={gs:08d}.ckpt"
    if gs <= 0 or final.exists():
        return final if final.exists() else None
    trainer.save_checkpoint(str(final))
    trainer.save_checkpoint(str(Path(ckpt_dir) / "last.ckpt"))
    return final


def find_resume(ckpt_dir: Path) -> tuple[Path | None, dict[str, int | None]]:
    steps = {p: compat.read_global_step(p) for p in matcha_resume_candidates(ckpt_dir)}
    return pick_resume(steps), steps


def _torch_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
                            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import lightning

        info["lightning"] = lightning.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


def build_plan(*, variant: str, subset: str, seed: int, max_steps: int, out: Path, exported: dict[str, Any],
               run_name: str, ckpt_every: int, batch_size: int | None, lr: float | None,
               extra_overrides: list[str] | None, root: Path = REPO_ROOT) -> P.TrainPlan:
    stats = exported["stats"]
    return P.TrainPlan(
        variant=variant, subset=subset, seed=seed, max_steps=max_steps, out_dir=Path(out),
        train_filelist=Path(exported["train_filelist"]), val_filelist=Path(exported["val_filelist"]),
        mel_mean=float(stats["mel_mean"]), mel_std=float(stats["mel_std"]), n_vocab=len(T.get_vocab(variant)),
        run_name=run_name, ckpt_every=ckpt_every, batch_size=batch_size, lr=lr,
        extra_overrides=list(extra_overrides or []), root=root)


def run_training(*, plan: P.TrainPlan, exported: dict[str, Any], init: Path | None = None, mas: str = "auto",
                 dry_run: bool = False, force_resume: bool = False, extra_callbacks: list | None = None,
                 kind: str = "train") -> dict[str, Any]:
    """Compose, record, train (resuming automatically), record again. Returns a result dict with `exit_code`."""
    out = Path(plan.out_dir).resolve()
    ckpt_dir = out / "checkpoints"
    info = compat.prepare_matcha(mas)
    overrides = P.overrides(plan)
    if dry_run:  # compose from a throw-away snapshot; the run directory is not created
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="uztts_dry_"))
        config_dir = prepare_config_dir(tmp, Path(info["matcha_root"]))
    else:
        out.mkdir(parents=True, exist_ok=True)
        config_dir = prepare_config_dir(out, Path(info["matcha_root"]))
    cfg = compose_config(config_dir, overrides)
    if dry_run:
        shutil.rmtree(tmp, ignore_errors=True)
    resolved = resolved_container(cfg)
    chash = config_hash(resolved, P.CONFIG_HASH_EXCLUDE)

    init_sha = sha256_file(init) if init else None
    static = {
        "run_id": out.name,
        "kind": kind,
        "model": "matcha",
        "track": "A",
        "variant": plan.variant,
        "subset": plan.subset,
        "seed": plan.seed,
        "max_steps": plan.max_steps,
        "ckpt_every": plan.ckpt_every,
        "config_hash": chash,
        "config_hash_excludes": list(P.CONFIG_HASH_EXCLUDE),
        "config_file": "config.yaml",
        "overrides": overrides,
        "deviations_from_official_recipe": P.deviations(plan),
        "train_manifest": exported["train"]["manifest"],
        "train_manifest_sha256": exported["train"]["manifest_sha256"],
        "val_manifest": exported["val"]["manifest"],
        "val_manifest_sha256": exported["val"]["manifest_sha256"],
        "train_filelist": exported["train"].get("filelist"),
        "train_filelist_sha256": exported["train"]["filelist_sha256"],
        "train_items": exported["train"]["n_items"],
        "train_hours": exported["train"]["hours"],
        "val_filelist_sha256": exported["val"]["filelist_sha256"],
        "val_items": exported["val"]["n_items"],
        "vocab_variant": plan.variant,
        "n_vocab": plan.n_vocab,
        "vocab_sha256": T.vocab_sha256(plan.variant),
        "data_statistics": {"mel_mean": round(plan.mel_mean, 6), "mel_std": round(plan.mel_std, 6),
                            "stats_file_audio_list_sha256": exported["stats"].get("audio_list_sha256")},
        "init": str(init) if init else None,
        "init_sha256": init_sha,
        "git": git_commit(),
        "matcha": info,
        "env_lock_sha256": env_lock_sha256(),
        **_torch_info(),
    }
    rj = RunJson(out)
    if rj.exists():
        diffs = check_resume_consistency(rj.data, static, RESUME_KEYS)
        if diffs and not force_resume:
            raise RecipeError(f"{out}/run.json differs from this command in {diffs}; use a new --out "
                              "(or --force-resume if the change is intended)")
    resume, cand_steps = find_resume(ckpt_dir)
    start_step = cand_steps.get(resume) if resume else 0
    if dry_run:
        return {"exit_code": 0, "dry_run": True, "overrides": overrides, "config_hash": chash,
                "resume": str(resume) if resume else None, "start_step": start_step, "config": resolved}

    write_json(out / "config_resolved.json", resolved)  # machine-readable copy; config.yaml for humans
    from omegaconf import OmegaConf

    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    if resume:
        log(f"resuming from {resume.name} (global_step {start_step})")
    elif init:
        log(f"fresh run initialised from {init}")
    rj.start_session(static, {"start_step": start_step, "resumed_from": resume.name if resume else None,
                              "max_steps": plan.max_steps})

    from matcha import utils as mutils

    mutils.extras(cfg)  # upstream: print the config tree, write tags.log / config_tree.log
    t0 = time.time()
    status, exit_code, end_step, extra = "failed", 1, None, {}
    objs: dict[str, Any] = {}
    try:
        objs = train_from_cfg(cfg, ckpt_path=str(resume) if resume else None, init_ckpt=init,
                              extra_callbacks=extra_callbacks)
        trainer = objs["trainer"]
        end_step = int(trainer.global_step)
        if end_step >= plan.max_steps:
            final = save_final_checkpoint(trainer, ckpt_dir)
            status, exit_code = "completed", 0
            extra["final_checkpoint"] = final.name if final else None
        else:
            status, exit_code = "stopped_early", 1
        if objs.get("init_info"):
            extra["init_info"] = objs["init_info"]
    except BaseException as e:  # noqa: BLE001 - SIGTERMException is a SystemExit
        name = type(e).__name__
        trainer = objs.get("trainer") if objs else None
        end_step = int(trainer.global_step) if trainer is not None else None
        if name in ("SIGTERMException", "KeyboardInterrupt"):
            status, exit_code = "interrupted", EXIT_TERMINATED
            log(f"stopped by {name}; on_exception.ckpt written by Lightning, resume with the same command")
        else:
            status, exit_code = "failed", 1
            extra["error"] = f"{name}: {e}"[:500]
            rj.finish_session(status, end_step=end_step, wall_s=round(time.time() - t0, 1), **extra)
            raise
    finally:
        if status != "failed":
            rj.finish_session(status, end_step=end_step, wall_s=round(time.time() - t0, 1), **extra)
    return {"exit_code": exit_code, "status": status, "end_step": end_step, "objects": objs}


# --------------------------------------------------------------------------------------------- smoke

smoke_records = export.smoke_records


def write_records_filelist(records: list[dict[str, Any]], variant: str, root: Path, path: Path
                           ) -> dict[str, Any]:
    lines, info = export.build_filelist_from_records(records, variant, root, label=path.name)
    if info["skipped"]:
        raise RecipeError(f"{path.name}: {len(info['skipped'])} records cannot be exported")
    export.write_filelist(path, lines, force=True)
    info["filelist"] = str(path)
    return info


def check_mel_identity() -> dict[str, Any]:
    """Our copied reference mel (vocoder side) must equal the installed Matcha mel bit for bit."""
    import torch
    from matcha.utils.audio import mel_spectrogram as matcha_mel_fn

    from recipes.m4_matcha import matcha_mel

    g = torch.Generator().manual_seed(0)
    y = (torch.rand(2, 22050, generator=g) * 2 - 1) * 0.5
    p = matcha_mel.MEL_PARAMS
    a = matcha_mel_fn(y, p["n_fft"], p["num_mels"], p["sampling_rate"], p["hop_size"], p["win_size"], p["fmin"],
                      p["fmax"], center=False)
    b = matcha_mel.benchmark_mel(y)
    same = bool(torch.equal(a, b))
    if not same:
        raise RecipeError("recipes.m4_matcha.matcha_mel differs from the installed matcha.utils.audio")
    return {"mel_identical_to_installed_matcha": same}


AUTOCAST_DTYPES = {"16-mixed": "float16", "bf16-mixed": "bfloat16"}  # Lightning precision -> torch.autocast dtype


def optimizer_state_to(optimizers, device) -> int:
    """Move the tensors of the optimizers' state (Adam moments, step) to `device`; returns how many were moved."""
    import torch

    n = 0
    for opt in optimizers or ():
        for state in opt.state.values():
            for key, val in list(state.items()):
                if torch.is_tensor(val):
                    state[key] = val.to(device)
                    n += 1
    return n


def probe_longest_batch(model, records: list[dict[str, Any]], variant: str, root: Path, stats: dict[str, Any],
                        batch_size: int, tmp_dir: Path, *, optimizers=(), precision: str = "16-mixed",
                        device=None) -> dict[str, Any]:
    """Peak memory of one forward/backward on the `batch_size` longest training items, on the training GPU.

    It runs after `trainer.fit`, whose teardown (`Strategy.teardown`) has moved the module and the optimizer state
    to the CPU. The probe moves both to `device` (default: the current CUDA device; no CUDA: skipped), measures
    there under the trainer's autocast precision, and moves them back. `device="cpu"` exercises the code path in
    CPU tests; it reports no memory figures.
    """
    import contextlib

    import torch

    if batch_size <= 0:
        return {"skipped": "disabled"}
    if device is None:
        if not torch.cuda.is_available():
            return {"skipped": "no CUDA"}
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    on_cuda = device.type == "cuda"
    from matcha.data.text_mel_datamodule import TextMelBatchCollate

    from recipes.m4_matcha.data import UzTextMelDataset

    longest = sorted(records, key=lambda r: float(r.get("duration") or 0.0), reverse=True)[:batch_size]
    fl = Path(tmp_dir) / "probe_longest.txt"
    write_records_filelist(longest, variant, root, fl)
    ds = UzTextMelDataset(str(fl), 1, [T.cleaner_for(variant)], True, 1024, 80, 22050, 256, 1024, 0, 8000,
                          {"mel_mean": stats["mel_mean"], "mel_std": stats["mel_std"]}, 1234, False)
    batch = TextMelBatchCollate(1)([ds[i] for i in range(len(ds))])
    home = next(model.parameters()).device
    dtype = AUTOCAST_DTYPES.get(str(precision)) if on_cuda else None
    out: dict[str, Any] = {}
    try:
        model.to(device)
        n_opt = optimizer_state_to(optimizers, device)
        now = next(model.parameters()).device
        if now.type != device.type:
            raise RecipeError(f"memory probe: model parameters are on {now}, expected {device}")
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        model.train()
        model.zero_grad(set_to_none=True)
        if on_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ctx = torch.autocast("cuda", dtype=getattr(torch, dtype)) if dtype else contextlib.nullcontext()
        t0 = time.perf_counter()
        with ctx:
            losses = model.get_losses(batch)
            loss = sum(losses.values())
        loss.backward()
        if on_cuda:
            torch.cuda.synchronize(device)
        out = {"device": str(device), "model_device_before_probe": str(home), "precision": str(precision),
               "autocast_dtype": dtype, "optimizer_state_tensors_on_device": n_opt,
               "batch_size": len(ds), "max_duration_s": float(longest[0].get("duration") or 0.0),
               "min_duration_s": float(longest[-1].get("duration") or 0.0),
               "max_mel_frames": int(batch["y"].shape[-1]), "max_tokens": int(batch["x"].shape[-1]),
               "loss": round(float(loss.detach().float().cpu()), 5), "fwd_bwd_s": round(time.perf_counter() - t0, 3)}
        if on_cuda:
            total = torch.cuda.get_device_properties(device).total_memory / 2**30
            out.update({"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                        "gpu_total_gib": round(total, 3)})
    finally:
        model.zero_grad(set_to_none=True)
        model.to(home)
        optimizer_state_to(optimizers, home)
        if on_cuda:
            torch.cuda.empty_cache()
    return out


def run_smoke(*, variant: str, steps: int, minutes: float, out: Path, mas: str = "auto", workers: int = 8,
              val_items: int = 0, probe_batch: int = 32, batch_size: int | None = None,
              extra_overrides: list[str] | None = None, root: Path = REPO_ROOT, seed: int = export.SMOKE_SEED,
              probe_device: str | None = None) -> dict[str, Any]:
    """Pipeline check + timing model + memory on a `minutes` subset for `steps` steps; writes smoke.json.

    `val_items` 0 validates on the whole val manifest, as the real runs do, so the measured validation cost needs
    no scaling in `run.py budget`. `probe_device` is for CPU tests only (default: the CUDA device, if any).
    """
    from recipes.m4_matcha.callbacks import SmokeMeter

    out = Path(out).resolve()
    for sub in ("checkpoints", "tensorboard"):  # a smoke run always starts from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    fl_dir = out / "filelists"
    records = smoke_records(root, minutes, seed=seed)
    train_info = write_records_filelist(records, variant, root, fl_dir / "train.txt")
    val_records = list(iter_jsonl(export.manifest_path(root, "val")))
    val_records = val_records[:val_items] if val_items and val_items > 0 else val_records
    val_info = write_records_filelist(val_records, variant, root, fl_dir / "val.txt")
    if len(val_records) < 2:
        raise RecipeError("Matcha's on_validation_end synthesises 2 validation items; need >= 2")
    wavs = [line.split("|", 1)[0] for line in (fl_dir / "train.txt").read_text(encoding="utf-8").splitlines()]
    stats = export.compute_mel_stats(wavs, workers=workers)
    bs = batch_size or 32
    steps_per_epoch = max(1, len(records) // bs + (1 if len(records) % bs else 0))
    val_every = max(1, (steps // steps_per_epoch) // 5)  # about 5 validations in the smoke run
    src = export.manifest_path(root, "2h")
    src = src if src.is_file() else export.manifest_path(root, "full")
    val_src = export.manifest_path(root, "val")
    exported = {"train_filelist": fl_dir / "train.txt", "val_filelist": fl_dir / "val.txt",
                "train": {**train_info, "manifest": f"{src.name} ({len(records)} items, seeded sample, seed {seed})",
                          "manifest_sha256": sha256_file(src)},
                "val": {**val_info, "manifest": f"{val_src.name} (first {len(val_records)} items)",
                        "manifest_sha256": sha256_file(val_src)},
                "stats": stats}
    plan = build_plan(variant=variant, subset="smoke", seed=1, max_steps=steps, out=out, exported=exported,
                      run_name=out.name, ckpt_every=steps, batch_size=batch_size, lr=None,
                      extra_overrides=[f"trainer.check_val_every_n_epoch={val_every}", *(extra_overrides or [])],
                      root=root)
    meter = SmokeMeter()
    res = run_training(plan=plan, exported=exported, mas=mas, extra_callbacks=[meter], kind="smoke",
                       force_resume=True)
    summary: dict[str, Any] = {
        "kind": "smoke", "model": "matcha", "variant": variant, "steps_requested": steps,
        "steps_done": res.get("end_step"), "status": res.get("status"), "subset_minutes": minutes,
        "subset_items": len(records), "subset_hours": train_info["hours"], "subset_seed": seed,
        "steps_per_epoch": steps_per_epoch, "val_items": len(val_records),
        "check_val_every_n_epoch": val_every, "batch_size": bs, "mel_stats": stats,
        "mas_impl": compat.install_mas("auto"), **meter.summary(), "finished_at": utc_now(),
    }
    summary.update(check_mel_identity())
    trainer = res["objects"].get("trainer") if res.get("objects") else None
    if trainer is not None and res.get("status") == "completed" and probe_batch:
        full = export.manifest_path(root, "full")
        all_records = list(iter_jsonl(full)) if full.is_file() else records
        summary["longest_batch_probe"] = probe_longest_batch(
            trainer.lightning_module, all_records, variant, root, stats, probe_batch, fl_dir,
            optimizers=trainer.optimizers, precision=str(trainer.precision), device=probe_device)
    write_json(out / "smoke.json", summary)
    log(f"smoke: {json.dumps({k: summary.get(k) for k in ('status', 'steps_done', 'it_per_s', 'peak_vram_allocated_gib')})}")
    return {**res, "summary": summary}


def load_run_json(out: Path) -> dict[str, Any]:
    return read_json(Path(out) / "run.json", default={}) or {}
