"""F5-TTS v1 Base fine-tuning of the benchmark (RQ3-F5). Needs envs/f5; `run.py` imports this module lazily.

Adapted from `Trainer` in F5-TTS src/f5_tts/model/trainer.py (MIT License, Copyright (c) 2024 Yushen CHEN; licence
in recipes/m6_f5/LICENSE.F5-TTS) at commit e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac, source sha256
3fbbfd616eebb662a7c2e200e47008628e297cd6d87d4bcc2a48bb389a50f517. The per-update computation is a copy of
`Trainer.train` for `batch_size_type="frame"`, one process and `grad_accumulation_steps=1`:
    loss, cond, pred = model(mel_spec, text=text_inputs, lens=mel_lengths, noise_scheduler=None)
    backward; clip_grad_norm_(parameters, max_grad_norm); optimizer.step(); scheduler.step();
    optimizer.zero_grad(); ema_model.update()
with `AdamW(lr, fused=True)`, `EMA(model, include_online_model=False)` (ema_pytorch defaults), the
`SequentialLR([LinearLR(1e-8 -> 1, warmup), LinearLR(1 -> 1e-8, total - warmup)])` schedule,
`DynamicBatchSampler(SequentialSampler(ds), 38400, max_samples=64, random_seed=666, drop_residual=False)`,
`collate_fn`, and the pretrained start of `Trainer.load_checkpoint` (safetensors EMA dict -> EMA wrapper and online
model, update 0, fresh optimizer and scheduler). Changes against the source:
  1. One process without accelerate: `torch.autocast(bf16)` around the forward replaces
     `Accelerator(mixed_precision=...)`; fp16 uses a GradScaler and skips the scheduler step when the scaler
     skipped the optimizer step, as accelerate does. backward / clip / sync_gradients are their one-process
     equivalents. Plain `python -m`, one GPU from the lane's CUDA_VISIBLE_DEVICES.
  2. Step budget: the schedule's total is `max_steps` (upstream: ceil(len(dl) / accum) * epochs, fixed at the first
     start) and the loop stops there, across epoch boundaries. Warmup `max(100, int(0.05 * n_train))`
     (finetune_gradio auto setting; finetune_cli's default is 20000).
  3. DataLoader: spawned, persistent workers (D-023; upstream forks 16), workers ignore SIGTERM. One loader for the
     whole run; a resumed epoch skips its completed batches inside the batch sampler (upstream builds a second
     loader with accelerate.skip_first_batches). Epoch order and resume arithmetic are upstream's:
     `randperm(generator=manual_seed(666 + epoch))`, `start_epoch, done = divmod(update, updates_per_epoch)`.
  4. Checkpoints: `model_last.pt` (upstream keys model/optimizer/ema/scheduler state + update; plus epoch, scaler
     state and an `uztts` dict) every `last_every` updates, at the end and on SIGTERM; weights snapshots
     `step=NNNNNNNN.pt` (model + EMA state, update, epoch, uztts; no optimizer: ~2.7 GB instead of ~5.4 GB) every
     `ckpt_every` updates and at the end, all kept. Atomic writes. A run resumes only from model_last.pt.
  5. SIGTERM: model_last.pt at the next update boundary, exit 143. No RNG state is saved (as upstream), so a
     resumed run is not bit-identical to an uninterrupted one.
  5a. Non-finite guard: with bf16/fp32 an update whose loss or gradient norm is not finite is skipped (no
     optimizer, scheduler or EMA step; the batch counts as consumed), as GradScaler skips one for fp16; with fp16
     a step the scaler skipped also skips the scheduler and the EMA. Upstream applies such an update (bf16) and a
     single NaN would poison every later snapshot. `max_consecutive_skips` skipped updates in a row write
     model_last.pt (the last finite state) and stop the run with an error. Skips are counted in metrics.jsonl and
     run.json.
  6. Seeding: `f5_tts.model.utils.seed_everything(seed)` before the model is built (upstream train.py does not
     seed; only the batch order is seeded). The model is moved to the GPU before the EMA copy is made.
  7. Logging: metrics.jsonl and stdout every `log_every` updates (with the lane's VmData, D-023); no
     wandb/TensorBoard and no log_samples (it needs torchaudio.save -> TorchCodec/FFmpeg). tqdm bars of the sampler
     construction are kept.
  8. Data: `data.SoundfileDataset` (soundfile instead of torchaudio.load) on raw.arrow from recipes.m6_f5.prepare.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import random
import shutil
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from recipes.m6_f5 import compat
from recipes.m6_f5.common import (ARCH, DEFAULT_CKPT_EVERY, DEFAULT_LAST_EVERY, DEFAULT_WORKERS, DERIVED_LICENSE,
                                  EXIT_TERMINATED, F5_COMMIT, FINETUNE, LANE_COMMIT_LIMIT_GIB, LAST_CKPT, MEL,
                                  PRECISIONS, PRETRAINED_CKPT, REPO_ROOT, VARIANT_DESCRIPTIONS, VOCOS_DIR, WEIGHTS,
                                  FrameStepTimer, RecipeError, RunJson, check_resume_consistency, check_variant,
                                  check_workers, config_hash, dynamic_batches, env_lock_sha256, git_commit,
                                  iter_jsonl, lane_memory, log, manifest_path, padded_frames_per_batch, read_json,
                                  rel_to, sha256_file, snapshot_checkpoints, snapshot_name, utc_now, warmup_updates,
                                  write_json)

PRETRAINED_SHA256 = WEIGHTS["f5tts_v1_base"]["files"]["F5TTS_v1_Base/model_1250000.safetensors"]["sha256"]
RESUME_KEYS = ("variant", "seed", "config_hash", "train_arrow_sha256", "duration_sha256", "vocab_sha256",
               "pretrained_sha256")
CONFIG_HASH_EXCLUDE = ("num_workers", "ckpt_every", "last_every", "log_every", "device")
VAL_SEED = 20261127  # deterministic validation loss (noise, time, span), the same for every checkpoint
WEIGHT_CHOICES = ("online", "ema")
MAX_CONSECUTIVE_SKIPS = 50  # non-finite updates in a row before a run stops (fp16 scale calibration needs < 20)
DEVIATIONS = [
    "one process without accelerate: torch.autocast(bf16); upstream fine-tune default is fp16 via accelerate",
    "schedule total = --max-steps (upstream: epochs * batches per epoch); warmup max(100, 5% of train items)",
    "DataLoader: spawned persistent workers (<= 8) instead of 16 forked ones (D-023); resume skips batches in the "
    "sampler instead of accelerate.skip_first_batches",
    "checkpoints: weights snapshots step=NNNNNNNN.pt every K updates (no optimizer) + full model_last.pt",
    "SIGTERM writes model_last.pt and exits 143",
    "non-finite guard: a bf16/fp32 update with a non-finite loss or gradient norm is skipped (no optimizer, "
    "scheduler or EMA step), as GradScaler skips one for fp16; MAX_CONSECUTIVE_SKIPS in a row stop the run",
    "seed_everything(seed) at start (upstream train.py does not seed the run; batch order seed 666 as upstream)",
    "audio read with soundfile (torchaudio.load needs TorchCodec + FFmpeg); text = list of characters of our F5 "
    "strings (convert_char_to_pinyin bypassed for both variants, so ';' stays its own token, id 27 in the "
    "pretrained vocab, where upstream's custom_trans maps ';' to ',')",
    "no wandb / TensorBoard / log_samples; metrics.jsonl instead",
]


@dataclass
class TrainConfig:
    out: Path
    variant: str
    seed: int
    max_steps: int
    train_dir: Path
    vocab_path: Path
    root: Path = REPO_ROOT
    pretrained: Path = PRETRAINED_CKPT
    pretrained_sha256: str | None = PRETRAINED_SHA256   # None: not checked (tests)
    ckpt_every: int = DEFAULT_CKPT_EVERY
    last_every: int = DEFAULT_LAST_EVERY
    learning_rate: float = FINETUNE["learning_rate"]
    batch_frames: int = FINETUNE["batch_size_per_gpu"]
    max_samples: int = FINETUNE["max_samples"]
    max_grad_norm: float = FINETUNE["max_grad_norm"]
    warmup: int | None = None                           # None: max(100, int(0.05 * n_train))
    precision: str = FINETUNE["precision"]
    num_workers: int = DEFAULT_WORKERS
    shuffle_seed: int = FINETUNE["shuffle_seed"]
    device: str = "cuda"
    log_every: int = 100
    arch: dict[str, Any] | None = None                  # None: F5TTS_v1_Base (tests pass a tiny DiT)
    export_info: dict[str, Any] = field(default_factory=dict)
    kind: str = "train"
    force_resume: bool = False
    max_consecutive_skips: int = MAX_CONSECUTIVE_SKIPS  # not in the config hash: it changes no update it allows


class StopFlag:
    def __init__(self) -> None:
        self.stop = False
        self.signal: int | None = None

    def __call__(self) -> bool:
        return self.stop

    def handler(self, signum, _frame) -> None:  # idempotent: job.sbatch may deliver TERM twice
        self.stop = True
        self.signal = signum


def atomic_torch_save(obj: Any, path: Path) -> float:
    import torch

    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    t0 = time.perf_counter()
    torch.save(obj, str(tmp))
    os.replace(tmp, path)
    return time.perf_counter() - t0


def autocast_context(device, precision: str):
    import torch

    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_schedule(optimizer, warmup: int, total: int):
    """Upstream `Trainer.train` schedule with `total_updates = total` (one process: no num_processes factor)."""
    from torch.optim.lr_scheduler import LinearLR, SequentialLR

    if not 0 < warmup < total:
        raise RecipeError(f"warmup ({warmup}) must be between 0 and max_steps ({total}) exclusive")
    warmup_scheduler = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup)
    decay_scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=total - warmup)
    return SequentialLR(optimizer, schedulers=[warmup_scheduler, decay_scheduler], milestones=[warmup])


def run_config(cfg: TrainConfig, n_train: int, warmup: int) -> dict[str, Any]:
    """Everything that defines the math of a run (hashed; workers, intervals and paths excluded)."""
    return {"model": "F5TTS_v1_Base", "arch": cfg.arch or ARCH, "mel_spec": MEL,
            "cfm": {"sigma": 0.0, "audio_drop_prob": 0.3, "cond_drop_prob": 0.2, "frac_lengths_mask": [0.7, 1.0],
                    "odeint": "euler"},
            "learning_rate": cfg.learning_rate, "batch_size_per_gpu": cfg.batch_frames, "batch_size_type": "frame",
            "max_samples": cfg.max_samples, "grad_accumulation_steps": 1, "max_grad_norm": cfg.max_grad_norm,
            "warmup": warmup, "max_steps": cfg.max_steps, "precision": cfg.precision,
            "shuffle_seed": cfg.shuffle_seed, "optimizer": FINETUNE["optimizer"], "scheduler": FINETUNE["scheduler"],
            "ema_kwargs": FINETUNE["ema_kwargs"], "n_train": n_train, "tokenizer": "custom (list of characters)",
            "num_workers": cfg.num_workers, "ckpt_every": cfg.ckpt_every, "last_every": cfg.last_every,
            "log_every": cfg.log_every, "device": cfg.device}


def _torch_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
                            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for mod in ("torchaudio", "x_transformers", "ema_pytorch", "datasets", "torchdiffeq", "vocos"):
        try:
            import importlib.metadata as md

            info[mod] = md.version(mod.replace("_", "-"))
        except Exception:  # noqa: BLE001 - provenance only
            info[mod] = None
    return info


def static_facts(cfg: TrainConfig, *, out: Path, info: dict[str, Any], durations: list[float],
                 conf: dict[str, Any], chash: str, vocab_sha: str, pre_sha: str | None) -> dict[str, Any]:
    """The run.json facts of one session (ids, counts and hashes only; never transcript text)."""
    train_dir = Path(cfg.train_dir)
    return {
        "run_id": Path(out).name, "kind": cfg.kind, "model": "f5tts_v1_base", "track": "B", "variant": cfg.variant,
        "variant_description": VARIANT_DESCRIPTIONS[cfg.variant], "seed": cfg.seed, "max_steps": cfg.max_steps,
        "ckpt_every": cfg.ckpt_every, "last_every": cfg.last_every, "num_workers": cfg.num_workers,
        "config": conf, "config_hash": chash, "config_hash_excludes": list(CONFIG_HASH_EXCLUDE),
        "deviations_from_upstream": DEVIATIONS,
        "train_dir": rel_to(train_dir, cfg.root), "train_arrow_sha256": sha256_file(train_dir / "raw.arrow"),
        "duration_sha256": sha256_file(train_dir / "duration.json"), "train_items": len(durations),
        "train_hours": round(sum(durations) / 3600.0, 4), "export_info": cfg.export_info,
        "vocab": rel_to(cfg.vocab_path, cfg.root), "vocab_sha256": vocab_sha,
        "pretrained": rel_to(cfg.pretrained, cfg.root), "pretrained_sha256": pre_sha,
        "f5": info, "git": git_commit(), "env_lock_sha256": env_lock_sha256(), "license": DERIVED_LICENSE,
        **_torch_info(),
    }


def find_resume(ckpt_dir: Path) -> Path | None:
    last = Path(ckpt_dir) / LAST_CKPT
    if last.is_file():
        return last
    snaps = snapshot_checkpoints(ckpt_dir)
    if snaps:
        raise RecipeError(f"{ckpt_dir} has weights snapshots but no {LAST_CKPT} (no optimizer state to resume "
                          "from); use a new --out or move the snapshots away")
    return None


def train(cfg: TrainConfig, *, stop_flag: Callable[[], bool] | None = None, timer=None,
          on_update: Callable[[dict[str, Any]], None] | None = None, install_signal_handler: bool = True,
          keep_objects: bool = False) -> dict[str, Any]:
    """The fine-tuning loop (module docstring). `timer` is a `common.FrameStepTimer` (smoke runs). The result's
    `startup_s` is the time from this call to the first batch (data, hashes, model and checkpoint load, worker
    spawn and first prefetch): the fixed cost of every training session."""
    t_call = time.perf_counter()
    info = compat.prepare_f5()
    import torch
    from ema_pytorch import EMA
    from f5_tts.model.utils import seed_everything
    from torch.optim import AdamW

    from recipes.m6_f5 import data as D

    check_variant(cfg.variant)
    check_workers(cfg.num_workers)
    if cfg.precision not in PRECISIONS:
        raise RecipeError(f"precision must be one of {PRECISIONS}")
    if min(cfg.max_steps, cfg.ckpt_every, cfg.last_every, cfg.log_every, cfg.max_consecutive_skips) <= 0:
        raise RecipeError("max_steps, ckpt_every, last_every, log_every and max_consecutive_skips must be positive")
    out = Path(cfg.out).resolve()
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RecipeError("CUDA requested but not available")

    flag = StopFlag()
    stop = stop_flag or flag

    train_dir = Path(cfg.train_dir)
    ds = D.load_split(train_dir, root=cfg.root)
    n_train = len(ds)
    warmup = int(cfg.warmup) if cfg.warmup is not None else warmup_updates(n_train)
    conf = run_config(cfg, n_train, warmup)
    chash = config_hash(conf, CONFIG_HASH_EXCLUDE)
    vocab_sha = sha256_file(cfg.vocab_path)
    pre_sha = sha256_file(cfg.pretrained) if Path(cfg.pretrained).is_file() else None
    if cfg.pretrained_sha256 and pre_sha != cfg.pretrained_sha256:
        raise RecipeError(f"{cfg.pretrained}: sha256 {pre_sha} != pinned {cfg.pretrained_sha256} (or missing: run "
                          "`run.py download` on the login node)")
    meta = {"run_id": out.name, "variant": cfg.variant, "seed": cfg.seed, "vocab_sha256": vocab_sha,
            "config_hash": chash, "max_steps": cfg.max_steps, "f5_commit": F5_COMMIT, "license": DERIVED_LICENSE}
    static = static_facts(cfg, out=out, info=info, durations=list(ds.durations), conf=conf, chash=chash,
                          vocab_sha=vocab_sha, pre_sha=pre_sha)
    rj = RunJson(out)
    if rj.exists():
        if rj.data.get("max_steps") not in (None, cfg.max_steps):
            raise RecipeError(f"{out}/run.json was started with --max-steps {rj.data['max_steps']}: the LR schedule "
                              "is fixed at the first start (research notes #8); extending is a deviation, use a "
                              "new --out")
        diffs = check_resume_consistency(rj.data, static, RESUME_KEYS)
        if diffs and not cfg.force_resume:
            raise RecipeError(f"{out}/run.json differs from this command in {diffs}; use a new --out "
                              "(or --force-resume if the change is intended)")

    seed_everything(cfg.seed)
    model, _vmap, vocab_size = compat.build_cfm(cfg.vocab_path, arch=cfg.arch)
    model = model.to(device)
    ema_model = EMA(model, include_online_model=False, **FINETUNE["ema_kwargs"])
    ema_model.to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, fused=True)
    scheduler = build_schedule(optimizer, warmup, cfg.max_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.precision == "fp16")

    sampler = D.frame_sampler(ds, frames=cfg.batch_frames, max_samples=cfg.max_samples,
                              random_seed=cfg.shuffle_seed)
    batches_per_epoch = len(sampler)
    if not batches_per_epoch:
        raise RecipeError("the training set yields no batches")
    epoch_sampler = D.EpochBatchSampler(sampler)

    resume = find_resume(ckpt_dir)
    if resume is not None:
        ckpt = torch.load(str(resume), map_location=device, weights_only=True)
        old = ckpt.get("uztts") or {}
        for k in ("variant", "vocab_sha256", "config_hash"):
            if old.get(k) not in (None, meta[k]) and not cfg.force_resume:
                raise RecipeError(f"{resume.name} was written with {k}={old.get(k)!r}, this run has {meta[k]!r}")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        ema_model.load_state_dict(ckpt["ema_model_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        update = int(ckpt["update"])
        del ckpt
        init_info = rj.data.get("init_info") or {}
        log(f"resuming from {resume.name} at update {update}")
    else:
        init_info = compat.load_pretrained(model, ema_model, cfg.pretrained)
        update = 0
        log(f"fine-tuning from {Path(cfg.pretrained).name} (EMA step {init_info.get('pretrained_ema_step')}, "
            f"decay {init_info.get('ema_decay_at_start')})")
    static["init_info"] = init_info
    static.update({"vocab_size": vocab_size, "warmup": warmup, "batches_per_epoch": batches_per_epoch,
                   "n_parameters": int(sum(p.numel() for p in model.parameters()))})

    loader = D.make_loader(ds, epoch_sampler, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    start_epoch, updates_in_epoch = divmod(update, batches_per_epoch)
    metrics_path = out / "metrics.jsonl"
    save_times: dict[str, list[float]] = {"snapshot": [], "last": []}

    def write_metric(row: dict[str, Any]) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_last(update_: int, epoch_: int) -> None:
        ck = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
              "ema_model_state_dict": ema_model.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
              "update": update_, "epoch": epoch_, "uztts": meta}
        if scaler.is_enabled():
            ck["scaler_state_dict"] = scaler.state_dict()
        save_times["last"].append(atomic_torch_save(ck, ckpt_dir / LAST_CKPT))
        log(f"saved {LAST_CKPT} at update {update_}")

    def save_snapshot(update_: int, epoch_: int) -> None:
        ck = {"model_state_dict": model.state_dict(), "ema_model_state_dict": ema_model.state_dict(),
              "update": update_, "epoch": epoch_, "uztts": meta}
        save_times["snapshot"].append(atomic_torch_save(ck, ckpt_dir / snapshot_name(update_)))
        log(f"saved {snapshot_name(update_)}")

    rj.start_session(static, {"start_step": update, "resumed_from": resume.name if resume else None,
                              "max_steps": cfg.max_steps, "num_workers": cfg.num_workers})
    status, exit_code, t_start = "failed", 1, time.time()
    epoch = start_epoch
    last_saved = update if resume is not None else -1
    n_skipped_total, consecutive_skips = 0, 0
    lane_peak: dict[str, Any] = {}
    old_handler = signal.signal(signal.SIGTERM, flag.handler) if install_signal_handler else None
    try:
        model.train()
        if timer is not None:
            timer.fit_start()
        skip = updates_in_epoch
        acc_loss, acc_n, n_nonfinite, n_skipped, t_log = 0.0, 0, 0, 0, time.time()
        t_first_batch = None
        while update < cfg.max_steps and not stop():
            epoch_sampler.set_epoch(epoch)
            epoch_sampler.set_skip(skip)
            skip = 0
            if timer is not None:
                timer.epoch_start()
            epoch_done = True
            for batch in loader:
                if t_first_batch is None:
                    t_first_batch = time.perf_counter()
                if isinstance(timer, FrameStepTimer):  # padded frames: the work of a frame batch
                    timer.batch_start(len(batch["text"]),
                                      frames=int(batch["mel"].shape[0]) * int(batch["mel"].shape[-1]))
                elif timer is not None:
                    timer.batch_start(len(batch["text"]))
                text_inputs = batch["text"]
                mel_spec = batch["mel"].to(device, non_blocking=True).permute(0, 2, 1)
                mel_lengths = batch["mel_lengths"].to(device, non_blocking=True)

                with autocast_context(device, cfg.precision):
                    loss, cond, pred = model(mel_spec, text=text_inputs, lens=mel_lengths, noise_scheduler=None)
                scaler.scale(loss).backward()

                grad_norm = None
                if cfg.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                lv = float(loss.detach().float())
                gn = float(grad_norm) if grad_norm is not None else None

                if scaler.is_enabled():  # fp16: the scaler skips a step with inf/NaN gradients by itself
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    skipped = scaler.get_scale() < scale_before
                else:  # bf16 / fp32: nothing else would stop a NaN from reaching the weights
                    skipped = not (math.isfinite(lv) and (gn is None or math.isfinite(gn)))
                    if not skipped:
                        optimizer.step()
                if not skipped:
                    scheduler.step()
                    ema_model.update()
                optimizer.zero_grad()
                update += 1  # a skipped batch is consumed too: the batch order and resume arithmetic stay upstream's
                del cond, pred

                if timer is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    timer.batch_end()
                if math.isfinite(lv):
                    acc_loss += lv
                    acc_n += 1
                else:
                    n_nonfinite += 1
                if skipped:
                    n_skipped += 1
                    n_skipped_total += 1
                    consecutive_skips += 1
                else:
                    consecutive_skips = 0
                if on_update is not None:
                    on_update({"update": update, "loss": lv, "grad_norm": gn, "skipped": skipped,
                               "lr": scheduler.get_last_lr()[0], "batch_size": len(text_inputs)})
                if consecutive_skips >= cfg.max_consecutive_skips:
                    save_last(update, epoch)  # no skipped update changed a weight: this is the last finite state
                    last_saved = update
                    raise RecipeError(f"{consecutive_skips} consecutive non-finite updates up to update {update} "
                                      f"(loss {lv}, grad norm {gn}); {LAST_CKPT} keeps the last finite state")
                if update % cfg.log_every == 0:
                    dt = time.time() - t_log
                    mem = lane_memory()
                    if mem and mem["vmdata_gib"] > lane_peak.get("vmdata_gib", -1.0):
                        lane_peak = {**mem, "update": update}
                    row = {"update": update, "epoch": epoch, "loss": acc_loss / max(1, acc_n),
                           "lr": scheduler.get_last_lr()[0], "grad_norm": gn, "nonfinite_losses": n_nonfinite,
                           "skipped_updates": n_skipped, "sec_per_update": dt / cfg.log_every,
                           "lane_vmdata_gib": mem.get("vmdata_gib"), "time": utc_now()}
                    write_metric(row)
                    log(f"update {update} epoch {epoch} loss {row['loss']:.4f} lr {row['lr']:.3e} "
                        f"{row['sec_per_update']:.3f} s/update" + (f", {n_skipped} skipped" if n_skipped else ""))
                    acc_loss, acc_n, n_nonfinite, n_skipped, t_log = 0.0, 0, 0, 0, time.time()

                if update % cfg.last_every == 0:
                    save_last(update, epoch)
                    last_saved = update
                if update % cfg.ckpt_every == 0:
                    save_snapshot(update, epoch)
                if update >= cfg.max_steps or stop():
                    epoch_done = update % batches_per_epoch == 0
                    break
            if epoch_done:
                epoch += 1
        if timer is not None:
            timer.fit_end()
        mem = lane_memory()  # the persistent workers are still alive here
        if mem and mem["vmdata_gib"] > lane_peak.get("vmdata_gib", -1.0):
            lane_peak = {**mem, "update": update}
        if update >= cfg.max_steps:
            if last_saved != update:
                save_last(update, epoch)
            if not (ckpt_dir / snapshot_name(update)).is_file():
                save_snapshot(update, epoch)
            status, exit_code = "completed", 0
        else:
            if last_saved != update:
                save_last(update, epoch)
            status, exit_code = "interrupted", EXIT_TERMINATED
            log(f"stopped at update {update}; {LAST_CKPT} written, resume with the same command")
    except Exception as e:
        if not stop():
            rj.finish_session("failed", end_step=update, wall_s=round(time.time() - t_start, 1),
                              error=f"{type(e).__name__}: {e}"[:500], skipped_updates=n_skipped_total,
                              lane_memory_peak=lane_peak or None)
            raise
        # Stopping (TERM) and something died meanwhile, e.g. a DataLoader worker hit by the group-wide TERM
        # before its worker_init ran. `update` is a completed update (errors arise between updates or before
        # optimizer.step), so the progress is kept.
        log(f"WARNING: {type(e).__name__} while stopping: {e}"[:300])
        if last_saved != update and update > 0:
            save_last(update, epoch)
        status, exit_code = "interrupted", EXIT_TERMINATED
    except BaseException as e:  # KeyboardInterrupt and friends: no save
        rj.finish_session("interrupted", end_step=update, wall_s=round(time.time() - t_start, 1),
                          error=f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        if install_signal_handler and old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
    rj.finish_session(status, end_step=update, epoch=epoch, wall_s=round(time.time() - t_start, 1),
                      startup_s=round(t_first_batch - t_call, 1) if t_first_batch is not None else None,
                      lr=scheduler.get_last_lr()[0], save_times_s={k: [round(x, 2) for x in v]
                                                                    for k, v in save_times.items()},
                      skipped_updates=n_skipped_total, lane_memory_peak=lane_peak or None)
    if lane_peak and lane_peak["vmdata_gib"] > LANE_COMMIT_LIMIT_GIB:
        log(f"WARNING: lane VmData peaked at {lane_peak['vmdata_gib']} GiB > {LANE_COMMIT_LIMIT_GIB} GiB (D-023)")
    res = {"exit_code": exit_code, "status": status, "update": update, "epoch": epoch, "out": str(out),
           "batches_per_epoch": batches_per_epoch, "warmup": warmup, "save_times": save_times,
           "startup_s": (t_first_batch - t_call) if t_first_batch is not None else None,
           "skipped_updates": n_skipped_total, "lane_memory_peak": lane_peak or None,
           "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}}
    if keep_objects:
        res["objects"] = {"model": model, "ema": ema_model, "optimizer": optimizer, "dataset": ds,
                          "device": device}
    return res


# --------------------------------------------------------------------------------------------- validation loss

def deterministic_loss(model, loader, device, precision: str, seed: int = VAL_SEED) -> dict[str, Any]:
    """Mean flow-matching loss over fixed batches with fixed noise, time and span per batch (seed + batch index)
    and without the CFG drops (audio_drop_prob = cond_drop_prob = 0), in eval mode: a pure function of the
    weights, for the PREREG section 4 tie-break (D-F5-8). Global RNG states are restored afterwards."""
    import torch

    model.eval()
    drops = (model.audio_drop_prob, model.cond_drop_prob)
    model.audio_drop_prob = model.cond_drop_prob = 0.0
    total, n_batches, n_items = 0.0, 0, 0
    devices = [device] if device.type == "cuda" else []
    py_state = random.getstate()
    try:
        with torch.no_grad():
            for i, batch in enumerate(loader):
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed + i)
                    random.seed(seed + i)
                    mel = batch["mel"].to(device).permute(0, 2, 1)
                    lens = batch["mel_lengths"].to(device)
                    with autocast_context(device, precision):
                        loss, _, _ = model(mel, text=batch["text"], lens=lens)
                total += float(loss.float())
                n_batches += 1
                n_items += len(batch["text"])
    finally:
        random.setstate(py_state)
        model.audio_drop_prob, model.cond_drop_prob = drops
    return {"val_loss": total / max(1, n_batches), "n_batches": n_batches, "n_items": n_items, "seed": seed}


def run_val_loss(out: Path, *, val_dir: Path, vocab_path: Path, weights: str, device: str = "cuda",
                 precision: str = "bf16", num_workers: int = 2, root: Path = REPO_ROOT,
                 arch: dict[str, Any] | None = None, steps: list[int] | None = None) -> dict[str, Any]:
    """Deterministic val loss of every weights snapshot of a run -> <out>/val_loss.json (resumable). `weights`
    (online / EMA) has no default: it is decision D-F5-4 and must be the set the selection synthesis uses."""
    compat.prepare_f5()
    import torch

    from recipes.m6_f5 import data as D

    if weights not in WEIGHT_CHOICES:
        raise RecipeError(f"weights must be one of {WEIGHT_CHOICES} (D-F5-4), got {weights!r}")
    out = Path(out).resolve()
    dev = torch.device(device)
    ds = D.load_split(val_dir, root=root)
    loader = D.make_loader(ds, D.frame_sampler(ds, random_seed=None), num_workers=num_workers,
                           pin_memory=dev.type == "cuda", val=True, generator=torch.Generator().manual_seed(VAL_SEED))
    model, _, _ = compat.build_cfm(vocab_path, arch=arch)
    model = model.to(dev)
    path = out / "val_loss.json"
    res = read_json(path, default=None) or {}
    setting = {"weights": weights, "precision": precision, "seed": VAL_SEED,
               "val_arrow_sha256": sha256_file(Path(val_dir) / "raw.arrow"), "vocab_sha256": sha256_file(vocab_path)}
    if res.get("setting") not in (None, setting):
        raise RecipeError(f"{path} was computed with {res.get('setting')}; move it away to recompute")
    res["setting"] = setting
    table = res.setdefault("steps", {})
    for step, ck in snapshot_checkpoints(out / "checkpoints"):
        if (steps and step not in steps) or str(step) in table:
            continue
        compat.load_weights(model, ck, use_ema=weights == "ema", device=str(dev))
        row = deterministic_loss(model, loader, dev, precision)
        table[str(step)] = {**row, "ckpt": ck.name, "computed_at": utc_now()}
        write_json(path, res)
        log(f"val loss {ck.name}: {row['val_loss']:.5f} ({row['n_items']} items)")
    write_json(path, res)
    return res


# --------------------------------------------------------------------------------------------- smoke

def probe_longest_batch(model, optimizer, durations: list[float], dataset, device, precision: str, *,
                        frames: int = FINETUNE["batch_size_per_gpu"], max_samples: int = FINETUNE["max_samples"]
                        ) -> dict[str, Any]:
    """Peak memory of one forward/backward on the worst frame batch of the full train set: the batch of the
    sampler's packing (common.dynamic_batches) with the largest padded size (items x longest item). On a CPU
    (tests) the same code runs without memory figures."""
    import torch

    from f5_tts.model.dataset import collate_fn

    on_cuda = device.type == "cuda"
    batches = dynamic_batches(durations, frames, max_samples)
    worst = max(batches, key=lambda b: len(b) * max(durations[i] for i in b))
    batch = collate_fn([dataset[i] for i in worst])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if on_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with autocast_context(device, precision):
        loss, _, _ = model(batch["mel"].to(device).permute(0, 2, 1), text=batch["text"],
                           lens=batch["mel_lengths"].to(device))
    loss.backward()
    if on_cuda:
        torch.cuda.synchronize(device)
    out = {"device": str(device), "batch_items": len(worst),
           "max_duration_s": round(max(durations[i] for i in worst), 3),
           "padded_frames": int(batch["mel"].shape[-1]) * len(worst), "fwd_bwd_s": round(time.perf_counter() - t0, 3),
           "loss": round(float(loss.detach().float()), 5)}
    if on_cuda:
        out.update({"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                    "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                    "gpu_total_gib": round(torch.cuda.get_device_properties(device).total_memory / 2**30, 3)})
    optimizer.zero_grad(set_to_none=True)
    if on_cuda:
        torch.cuda.empty_cache()
    return out


def probe_loader(dataset, *, frames: int = FINETUNE["batch_size_per_gpu"], max_samples: int = FINETUNE["max_samples"],
                 num_workers: int = DEFAULT_WORKERS, n_batches: int = 64,
                 seed: int = FINETUNE["shuffle_seed"]) -> dict[str, Any]:
    """Steady-state rate at which `num_workers` spawned workers supply frame batches of the FULL train set (its
    epoch-0 order; the main process only receives them). This is the data side of an update, which the smoke
    subset cannot show: its ~5 batches per epoch all fit in the 2 x workers prefetch slots. Each worker holds two
    batches, so batches arrive in waves of `num_workers`; the rate is timed from the first batch of the second
    wave to the first batch of the last complete wave (worker start-up and the first wave excluded)."""
    from recipes.m6_f5 import data as D

    check_workers(num_workers)
    gc.collect()  # the training loader's persistent workers are gone before this probe spawns its own
    sampler = D.frame_sampler(dataset, frames=frames, max_samples=max_samples, random_seed=seed)
    eps = D.EpochBatchSampler(sampler)
    eps.set_epoch(0)
    batches = eps.epoch_batches()[:max(2, int(n_batches))]
    loader = D.make_loader(dataset, batches, num_workers=num_workers, pin_memory=False)
    t0 = time.perf_counter()
    arrivals: list[float] = []
    padded: list[int] = []
    for batch in loader:
        arrivals.append(time.perf_counter())
        padded.append(int(batch["mel"].shape[0]) * int(batch["mel"].shape[-1]))
    mem = lane_memory()  # this probe's workers are alive here
    del loader
    gc.collect()  # shut the persistent workers down now
    w = max(1, num_workers)
    start, end = (w, ((len(arrivals) - 1) // w) * w) if num_workers else (0, len(arrivals) - 1)
    if end <= start:  # too few batches for two waves (tiny sets): first to last arrival
        start, end = 0, len(arrivals) - 1
    sec = (arrivals[end] - arrivals[start]) / (end - start) if end > start else None
    return {"num_workers": num_workers, "n_batches": len(arrivals), "batches_timed": end - start,
            "first_batch_s": round(arrivals[0] - t0, 3) if arrivals else None,
            "sec_per_batch": sec, "mean_padded_frames": _mean(padded), "lane_memory": mem}


def _proc_memory() -> dict[str, Any]:
    """VmPeak / VmHWM / VmData of this process and the node's Committed_AS (Linux; D-023 bookkeeping)."""
    out: dict[str, Any] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.split(":")[0] in ("VmPeak", "VmHWM", "VmData"):
                out[line.split(":")[0]] = line.split(":", 1)[1].strip()
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("Committed_AS", "CommitLimit")):
                out[line.split(":")[0]] = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return out


def run_smoke(*, variant: str, steps: int = 500, minutes: float = 30.0, out: Path, root: Path = REPO_ROOT,
              workers: int = DEFAULT_WORKERS, probe: bool = True, synth_items: int = 2,
              keep_checkpoints: bool = False, precision: str = FINETUNE["precision"], device: str = "cuda",
              pretrained: Path = PRETRAINED_CKPT, pretrained_sha256: str | None = PRETRAINED_SHA256,
              arch: dict[str, Any] | None = None, warmup: int | None = None, vocoder_dir: Path | None = None,
              batch_frames: int = FINETUNE["batch_size_per_gpu"], max_samples: int = FINETUNE["max_samples"]
              ) -> dict[str, Any]:
    """`steps` updates on the fixed smoke subset -> <out>/smoke.json (timing model, VRAM, save times, probes).
    `arch`, `warmup`, `batch_frames` and `max_samples` other than the defaults are for CPU tests only."""
    import torch

    from recipes.m4_matcha.export import SMOKE_SEED, smoke_records
    from recipes.m6_f5 import prepare as PR

    check_variant(variant)
    root = Path(root).resolve()
    out = Path(out).resolve()
    for sub in ("checkpoints",):  # a smoke run always starts from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    for f in ("run.json", "metrics.jsonl"):
        (out / f).unlink(missing_ok=True)
    vocab_path = PR.export_root(root) / "vocab.txt"
    if not vocab_path.is_file():
        raise RecipeError(f"{vocab_path} missing: run `run.py prepare` (a queue line) before the smoke")
    records = smoke_records(root, minutes, seed=SMOKE_SEED)
    exp = PR.export_records(records, root, out / "data" / variant, variant, vocab_path)
    full = PR.split_dir(root, variant, "train") / "duration.json"
    full_durations = json.loads(full.read_text(encoding="utf-8"))["duration"] if full.is_file() else None
    cfg = TrainConfig(out=out, variant=variant, seed=1, max_steps=steps, train_dir=out / "data" / variant,
                      vocab_path=vocab_path, root=root, pretrained=pretrained, pretrained_sha256=pretrained_sha256,
                      ckpt_every=steps, last_every=steps, precision=precision, num_workers=workers, device=device,
                      log_every=max(1, min(50, steps)), arch=arch, warmup=warmup, kind="smoke", force_resume=True,
                      batch_frames=batch_frames, max_samples=max_samples,
                      export_info={k: exp[k] for k in ("n_items", "hours", "ids_sha256", "raw_arrow_sha256")})
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    timer = FrameStepTimer(20)
    losses: list[float] = []
    res = train(cfg, timer=timer, on_update=lambda r: losses.append(r["loss"]), keep_objects=True)
    summary: dict[str, Any] = {
        "kind": "smoke", "model": "f5tts_v1_base", "variant": variant, "status": res["status"],
        "steps_requested": steps, "steps_done": res["update"], "subset_minutes": minutes,
        "subset_items": exp["n_items"], "subset_hours": exp["hours"], "subset_seed": SMOKE_SEED,
        "batch_frames": cfg.batch_frames, "max_samples": cfg.max_samples, "num_workers": workers,
        "precision": precision, "warmup": res["warmup"], "batches_per_epoch_subset": res["batches_per_epoch"],
        **timer.summary(),
        # per-session fixed cost for `budget`: train() start to the first batch (StepTimer's own startup_s only
        # covers fit_start -> first epoch, which is ~0 here)
        "startup_s": res.get("startup_s"),
        "loss_first10_mean": _mean(losses[:10]), "loss_last10_mean": _mean(losses[-10:]),
        "loss_per_step": [round(x, 5) for x in losses],
        "save_snapshot_s": _mean(res["save_times"]["snapshot"]), "save_last_s": _mean(res["save_times"]["last"]),
        "train_items_full": len(full_durations) if full_durations else None,
        "steps_per_epoch_full": len(dynamic_batches(full_durations, cfg.batch_frames, cfg.max_samples))
        if full_durations else None,
        # mean items x longest item of the full set's frame batches: `budget` scales sec_per_frame to it
        "padded_frames_per_batch_full": padded_frames_per_batch(full_durations, cfg.batch_frames, cfg.max_samples)
        if full_durations else None,
        "skipped_updates": res.get("skipped_updates"),
        "memory": _proc_memory(),
    }
    if dev.type == "cuda":
        summary.update({"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3),
                        "gpu_name": torch.cuda.get_device_name(dev)})
    objs = res["objects"]
    if probe and res["status"] == "completed" and full_durations:
        from recipes.m6_f5 import data as D

        full_ds = D.load_split(PR.split_dir(root, variant, "train"), root=root)
        summary["longest_batch_probe"] = probe_longest_batch(objs["model"], objs["optimizer"], full_durations,
                                                             full_ds, dev, precision, frames=cfg.batch_frames,
                                                             max_samples=cfg.max_samples)
        summary["loader_probe"] = probe_loader(full_ds, frames=cfg.batch_frames, max_samples=cfg.max_samples,
                                               num_workers=workers)
    # D-023: VmData of this process + its children (spawned workers), sampled while the workers were alive
    train_peak = res.get("lane_memory_peak") or {}
    probe_mem = (summary.get("loader_probe") or {}).get("lane_memory") or {}
    peaks = [m["vmdata_gib"] for m in (train_peak, probe_mem) if m.get("vmdata_gib") is not None]
    summary["lane_memory"] = {"peak_vmdata_gib": max(peaks) if peaks else None, "training": train_peak or None,
                              "loader_probe": probe_mem or None, "limit_gib": LANE_COMMIT_LIMIT_GIB}
    vdir = Path(vocoder_dir) if vocoder_dir else VOCOS_DIR
    if synth_items and res["status"] == "completed" and (vdir / "config.yaml").is_file() and \
            (PR.export_root(root) / "reference.json").is_file():
        from recipes.m6_f5 import synth as SY

        val = list(iter_jsonl(manifest_path(root, "val")))[:synth_items]
        summary["synth_probe"] = SY.synth_probe(objs["model"], vdir, [(str(r["id"]), str(r["text_norm"]))
                                                                      for r in val],
                                                variant, out / "synth_probe", root=root, device=dev)
    summary["finished_at"] = utc_now()
    write_json(out / "smoke.json", summary)
    if not keep_checkpoints:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)  # ~8 GB; the timing is in smoke.json
    keys = ("status", "steps_done", "it_per_s", "peak_vram_allocated_gib")
    log(f"smoke: {json.dumps({k: summary.get(k) for k in keys})}")
    return {**res, "summary": summary}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None
