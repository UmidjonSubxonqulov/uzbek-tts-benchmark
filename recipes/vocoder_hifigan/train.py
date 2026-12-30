"""HiFi-GAN fine-tuning loop of the benchmark (CONTRACTS 4.2).

Adapted from jik876/hifi-gan `train.py` (MIT License, Copyright (c) 2020 Jungil Kong) at commit
4769534d45265d52a904b850da5a622601885777, source sha256
7081e768985d2cbf7e00adf5465bdef532324cd0599af30c651c3104eb6d9b3f. The per-step computation is a copy of upstream:
the same models, AdamW(lr, betas=(adam_b1, adam_b2)) for G and for MPD+MSD, ExponentialLR(lr_decay) stepped once
per epoch, discriminator update then generator update, loss_gen_all = gen_s + gen_f + fm_s + fm_f + 45 * L1(mel),
fp32 (no AMP), no gradient clipping, cudnn.benchmark, a dataset shuffled once with seed 1234 and a non-shuffling
DataLoader with drop_last, validation on full utterances with batch 1. Changes:
  1. Initialisation from UNIVERSAL_V1 with a fresh start: generator, MPD and MSD weights are loaded strictly, then
     steps = 0, epoch = 0 and fresh AdamW at config_v1's learning rate (upstream would resume at step 2.5M with the
     decayed learning rate and the universal epoch; research notes #12). Without do_02500000 the discriminators
     are initialised randomly and run.json says so.
  2. Budget `max_steps` instead of `training_epochs`; `steps` counts completed updates (g_00005000 = after 5000
     updates; upstream names a checkpoint by the 0-based index of the step that wrote it).
  3. Resume picks the newest step that has both g_ and do_ (upstream picks them independently); the LR scheduler
     state is saved and restored exactly (upstream re-creates it with last_epoch, which applies one extra decay).
  4. Files: atomic writes; do_ files beyond the newest `keep_do` are deleted (960 MB each; all g_ files are kept
     for the quality-vs-GPU-hours curve). SIGTERM: checkpoint at the next step boundary, exit 143; DataLoader
     workers ignore SIGTERM so the main process reaches that boundary.
  5. Data: absolute wav paths from our manifests; no peak normalisation (MelDataset(peak_normalize=False)), so the
     input mels equal Matcha's mels of the same audio (research notes #10).
  6. Logging: metrics.jsonl (train losses, val mel L1) next to TensorBoard; stdout every `stdout_every` steps;
     an extra validation at step 0 (the universal model on our val set). Single GPU per process (no DDP).
     Smoke runs pass a `common.StepTimer` (step, epoch and validation wall times for GPU-hour budgets).
"""

from __future__ import annotations

import itertools
import json
import os
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from recipes.m4_matcha.common import (EXIT_TERMINATED, REPO_ROOT, RecipeError, RunJson, check_resume_consistency,
                                      config_hash, env_lock_sha256, git_commit, hifigan_checkpoints,
                                      hifigan_resume_point, iter_jsonl, log, sha256_file, sha256_lines, utc_now,
                                      write_json)
from recipes.vocoder_hifigan import model_io

DEFAULT_INIT_DIR = REPO_ROOT / "models" / "hifigan" / "universal_v1"
RESUME_KEYS = ("config_hash", "train_list_sha256", "val_list_sha256", "init_g_sha256", "init_do_sha256")


@dataclass
class VocoderRun:
    out: Path
    max_steps: int
    train_manifest: Path = REPO_ROOT / "data" / "manifests" / "feruza_train.jsonl"
    val_manifest: Path = REPO_ROOT / "data" / "manifests" / "feruza_val.jsonl"
    init_dir: Path | None = DEFAULT_INIT_DIR
    allow_random_discriminators: bool = True
    ckpt_every: int = 5000            # upstream checkpoint_interval
    val_every: int = 1000             # upstream validation_interval
    summary_every: int = 100          # upstream summary_interval
    stdout_every: int = 50            # upstream stdout_interval is 5; logging only
    keep_do: int = 2
    batch_size: int | None = None     # None: config_v1 (16)
    learning_rate: float | None = None  # None: config_v1 (2e-4)
    num_workers: int | None = None    # None: config_v1 (4)
    seed: int | None = None           # None: config_v1 (1234)
    segment_size: int | None = None   # None: config_v1 (8192)
    device: str = "cuda"
    val_items: int | None = None      # None: the whole val manifest
    train_items: int | None = None    # None: the whole train manifest (smoke passes its subset via train_records)
    config_path: Path | None = None   # None: third_party/hifigan/config_v1.json
    generator_overrides: dict[str, Any] = field(default_factory=dict)  # tests only (tiny generator)
    kind: str = "train"
    force_resume: bool = False


# --------------------------------------------------------------------------------------------- helpers

def manifest_wavs(path: Path, root: Path | None = None, limit: int | None = None,
                  records: list[dict[str, Any]] | None = None) -> list[str]:
    """Absolute wav22k paths of manifest records (paths in manifests are relative to the repo root)."""
    root = root if root is not None else REPO_ROOT
    rows = records if records is not None else list(iter_jsonl(path))
    wavs = []
    for rec in rows[: limit if limit else None]:
        audio = rec.get("audio_22k")
        if not audio:
            raise RecipeError(f"record {rec.get('id')} has no audio_22k")
        wavs.append((Path(root) / audio).resolve().as_posix())
    return wavs


def _worker_init(_worker_id: int) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save(obj, str(tmp))
    os.replace(tmp, path)


def prune_do(ckpt_dir: Path, keep: int) -> list[str]:
    if keep <= 0:
        return []
    steps = sorted(s for s, d in hifigan_checkpoints(ckpt_dir).items() if "do" in d)
    removed = []
    for s in steps[:-keep]:
        p = Path(ckpt_dir) / f"do_{s:08d}"
        p.unlink(missing_ok=True)
        removed.append(p.name)
    return removed


def init_from_universal(generator, mpd, msd, init_dir: Path | None, device, *,
                        allow_random_discriminators: bool = True) -> dict[str, Any]:
    """Strictly load the UNIVERSAL_V1 generator (+ MPD/MSD if do_02500000 exists); report what was loaded."""
    if init_dir is None:
        raise RecipeError("no --init-dir: the benchmark fine-tunes from UNIVERSAL_V1, it does not train from scratch")
    init_dir = Path(init_dir)
    g_path = init_dir / "g_02500000"
    do_path = init_dir / "do_02500000"
    if not g_path.is_file():
        raise RecipeError(f"{g_path} missing: run `python -m recipes.vocoder_hifigan.run download` on the login node")
    info: dict[str, Any] = {"init_dir": str(init_dir), "init_g": g_path.name, "init_g_sha256": sha256_file(g_path)}
    if info["init_g_sha256"] != model_io.UNIVERSAL_SHA256["g_02500000"]:
        raise RecipeError(f"{g_path} sha256 {info['init_g_sha256']} != UNIVERSAL_V1 "
                          f"{model_io.UNIVERSAL_SHA256['g_02500000']}")
    generator.load_state_dict(model_io.load_trusted(g_path, device)["generator"])
    if do_path.is_file():
        info["init_do"] = do_path.name
        info["init_do_sha256"] = sha256_file(do_path)
        info["init_do_matches_hf_mirror"] = info["init_do_sha256"] == model_io.UNIVERSAL_SHA256["do_02500000"]
        # Only the known UNIVERSAL_V1 hashes may be fully unpickled; any other copy (e.g. a Drive file that differs
        # from the mirror) must load with weights_only=True or is refused.
        sd = model_io.load_trusted(do_path, device)
        mpd.load_state_dict(sd["mpd"])
        msd.load_state_dict(sd["msd"])
        info["discriminator_init"] = "universal_v1"
        info["universal_steps"] = sd.get("steps")
        info["universal_epoch"] = sd.get("epoch")
        try:
            info["universal_lr"] = sd["optim_g"]["param_groups"][0]["lr"]
        except (KeyError, IndexError, TypeError):
            info["universal_lr"] = None
        src = init_dir / "do_02500000.source"
        if src.is_file():
            info["init_do_source"] = src.read_text(encoding="utf-8").strip()
    else:
        if not allow_random_discriminators:
            raise RecipeError(f"{do_path} missing and random discriminators are not allowed")
        info["init_do"] = None
        info["init_do_sha256"] = None
        info["discriminator_init"] = "random"
        log("WARNING: do_02500000 not found: discriminators are initialised randomly (recorded in run.json)")
    info["optimizer_init"] = "fresh AdamW (universal optimizer state not used)"
    return info


# --------------------------------------------------------------------------------------------- training

class StopFlag:
    def __init__(self) -> None:
        self.stop = False
        self.signal: int | None = None

    def __call__(self) -> bool:
        return self.stop

    def handler(self, signum, _frame) -> None:
        self.stop = True
        self.signal = signum


def train(run: VocoderRun, *, train_records: list[dict[str, Any]] | None = None,
          stop_flag: Callable[[], bool] | None = None, on_step: Callable[[dict[str, Any]], None] | None = None,
          install_signal_handler: bool = True, timer=None) -> dict[str, Any]:
    """The fine-tuning loop. `timer` (a `common.StepTimer`, smoke runs) receives epoch, batch and validation events,
    with a CUDA synchronize before each step end."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from third_party.hifigan.meldataset import MelDataset, mel_spectrogram
    from third_party.hifigan.models import (Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator,
                                            discriminator_loss, feature_loss, generator_loss)

    if run.max_steps <= 0 or run.ckpt_every <= 0 or run.val_every <= 0:
        raise RecipeError("max_steps, ckpt_every and val_every must be positive")
    over = {k: v for k, v in {"batch_size": run.batch_size, "learning_rate": run.learning_rate,
                              "num_workers": run.num_workers, "seed": run.seed,
                              "segment_size": run.segment_size}.items() if v is not None}
    over.update(run.generator_overrides)
    h = model_io.load_config(run.config_path, **over)
    if h.fmax_for_loss is not None or h.sampling_rate != 22050 or h.fmax != 8000 or h.num_mels != 80:
        raise RecipeError("HiFi-GAN config must be 22050 Hz / 80 mels / fmax 8000 / fmax_for_loss null")
    if h.segment_size % h.hop_size:
        raise RecipeError("segment_size must be a multiple of hop_size")

    out = Path(run.out).resolve()
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(ckpt_dir / "config.json", dict(h))  # upstream build_env copies the config next to checkpoints
    write_json(out / "config.json", dict(h))

    flag = StopFlag()
    stop = stop_flag or flag
    old_handler = None
    if install_signal_handler:
        old_handler = signal.signal(signal.SIGTERM, flag.handler)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0" if run.device == "cuda" else run.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RecipeError("CUDA requested but not available")

    generator = Generator(h).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    train_wavs = manifest_wavs(run.train_manifest, limit=run.train_items, records=train_records)
    val_wavs = manifest_wavs(run.val_manifest, limit=run.val_items)
    if not train_wavs or not val_wavs:
        raise RecipeError("empty train or val list")
    write_json(out / "filelists.json", {"train": train_wavs, "val": val_wavs})  # paths only, no text

    static = {
        "run_id": out.name, "kind": run.kind, "model": "hifigan_v1", "track": "A (shared vocoder)",
        "max_steps": run.max_steps, "ckpt_every": run.ckpt_every, "val_every": run.val_every,
        "config": dict(h), "config_hash": config_hash(dict(h), ("num_workers",)),
        "peak_normalize": False, "fine_tuning_mode": "ground-truth mels (upstream --fine_tuning False)",
        "train_manifest": str(run.train_manifest), "val_manifest": str(run.val_manifest),
        "train_manifest_sha256": sha256_file(run.train_manifest) if Path(run.train_manifest).is_file() else None,
        "val_manifest_sha256": sha256_file(run.val_manifest) if Path(run.val_manifest).is_file() else None,
        "train_items": len(train_wavs), "val_items": len(val_wavs),
        "train_list_sha256": sha256_lines(train_wavs), "val_list_sha256": sha256_lines(val_wavs),
        "deviations_from_upstream": [
            "init: UNIVERSAL_V1 weights with steps=0, epoch=0, fresh AdamW at config lr",
            "no peak normalisation of training audio (Matcha-identical input mels)",
            "budget max_steps instead of training_epochs; extra step-0 validation",
        ],
        "git": git_commit(), "env_lock_sha256": env_lock_sha256(), "torch": torch.__version__,
        "upstream": {"repo": "jik876/hifi-gan", "commit": "4769534d45265d52a904b850da5a622601885777"},
    }

    optim_g = torch.optim.AdamW(generator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()),
                                h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay)

    rj = RunJson(out)
    resume = hifigan_resume_point(ckpt_dir)
    if resume is not None:
        step_saved, g_path, do_path = resume
        state_g = model_io.load_trusted(g_path, device)
        state_do = model_io.load_trusted(do_path, device)
        generator.load_state_dict(state_g["generator"])
        mpd.load_state_dict(state_do["mpd"])
        msd.load_state_dict(state_do["msd"])
        optim_g.load_state_dict(state_do["optim_g"])
        optim_d.load_state_dict(state_do["optim_d"])
        scheduler_g.load_state_dict(state_do["scheduler_g"])
        scheduler_d.load_state_dict(state_do["scheduler_d"])
        steps, epoch = int(state_do["steps"]), int(state_do["epoch"])
        if steps != step_saved:
            raise RecipeError(f"{do_path} stores steps={steps}")
        init_info = rj.data.get("init_info") or {}
        log(f"resuming from step {steps} (epoch {epoch})")
    else:
        init_info = init_from_universal(generator, mpd, msd, run.init_dir, device,
                                        allow_random_discriminators=run.allow_random_discriminators)
        steps, epoch = 0, 0
    static["init_info"] = init_info
    static["init_g_sha256"] = init_info.get("init_g_sha256")
    static["init_do_sha256"] = init_info.get("init_do_sha256")
    if rj.exists():
        diffs = check_resume_consistency(rj.data, static, RESUME_KEYS)
        if diffs and not run.force_resume:
            raise RecipeError(f"{out}/run.json differs in {diffs}; use a new --out")

    trainset = MelDataset(list(train_wavs), h.segment_size, h.n_fft, h.num_mels, h.hop_size, h.win_size,
                          h.sampling_rate, h.fmin, h.fmax, n_cache_reuse=0, shuffle=True,
                          fmax_loss=h.fmax_for_loss, device=device, fine_tuning=False, base_mels_path=None,
                          peak_normalize=False)
    train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=False, sampler=None,
                              batch_size=h.batch_size, pin_memory=device.type == "cuda", drop_last=True,
                              worker_init_fn=_worker_init if h.num_workers > 0 else None)
    if len(train_loader) == 0:
        raise RecipeError(f"fewer train items ({len(trainset)}) than one batch ({h.batch_size})")
    validset = MelDataset(list(val_wavs), h.segment_size, h.n_fft, h.num_mels, h.hop_size, h.win_size,
                          h.sampling_rate, h.fmin, h.fmax, False, False, n_cache_reuse=0,
                          fmax_loss=h.fmax_for_loss, device=device, fine_tuning=False, base_mels_path=None,
                          peak_normalize=False)
    validation_loader = DataLoader(validset, num_workers=1 if h.num_workers > 0 else 0, shuffle=False,
                                   sampler=None, batch_size=1, pin_memory=device.type == "cuda", drop_last=True,
                                   worker_init_fn=_worker_init if h.num_workers > 0 else None)

    try:
        from torch.utils.tensorboard import SummaryWriter

        sw = SummaryWriter(str(out / "logs"))
    except ImportError:  # tensorboard missing (laptop tests)
        sw = None
    metrics_path = out / "metrics.jsonl"

    def write_metric(row: dict[str, Any]) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save(steps_: int, epoch_: int) -> None:
        state_do_ = {"mpd": mpd.state_dict(), "msd": msd.state_dict(), "optim_g": optim_g.state_dict(),
                     "optim_d": optim_d.state_dict(), "steps": steps_, "epoch": epoch_,
                     "scheduler_g": scheduler_g.state_dict(), "scheduler_d": scheduler_d.state_dict()}
        atomic_torch_save(state_do_, ckpt_dir / f"do_{steps_:08d}")
        atomic_torch_save({"generator": generator.state_dict()}, ckpt_dir / f"g_{steps_:08d}")
        removed = prune_do(ckpt_dir, run.keep_do)
        log(f"checkpoint g_{steps_:08d} / do_{steps_:08d}" + (f" (removed {removed})" if removed else ""))

    def validate(steps_: int) -> float | None:
        generator.eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_err_tot, n = 0.0, 0
        with torch.no_grad():
            for j, batch in enumerate(validation_loader):
                if stop():
                    break
                x, y, _, y_mel = batch
                y_g_hat = generator(x.to(device))
                y_mel = y_mel.to(device, non_blocking=True)
                y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate,
                                              h.hop_size, h.win_size, h.fmin, h.fmax_for_loss)
                val_err_tot += F.l1_loss(y_mel, y_g_hat_mel).item()
                n += 1
                if sw is not None and j <= 4:
                    if steps_ == 0:
                        sw.add_audio(f"gt/y_{j}", y[0], steps_, h.sampling_rate)
                    sw.add_audio(f"generated/y_hat_{j}", y_g_hat[0], steps_, h.sampling_rate)
        generator.train()
        if n == 0:
            return None
        val_err = val_err_tot / n
        if sw is not None:
            sw.add_scalar("validation/mel_spec_error", val_err, steps_)
        write_metric({"step": steps_, "val_mel_l1": val_err, "val_items": n, "time": utc_now()})
        log(f"validation step {steps_}: mel L1 {val_err:.4f} over {n} items")
        return val_err

    def timed_validate(steps_: int) -> None:
        t0 = time.perf_counter()
        validate(steps_)
        if timer is not None:  # a validation cut short by a stop request is not timed
            timer.validation(seconds=None if stop() else time.perf_counter() - t0, items=len(validset))

    rj.start_session(static, {"start_step": steps, "resumed": resume is not None, "max_steps": run.max_steps})
    status, exit_code, t_start = "failed", 1, time.time()
    try:
        generator.train()
        mpd.train()
        msd.train()
        if timer is not None:
            timer.fit_start()
        if steps == 0 and not stop():
            timed_validate(0)
        saved_at = steps
        while steps < run.max_steps and not stop():
            epoch_complete = True
            if timer is not None:
                timer.epoch_start()
            for batch in train_loader:
                start_b = time.time()
                x, y, _, y_mel = batch
                if timer is not None:
                    timer.batch_start(int(x.shape[0]))
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                y_mel = y_mel.to(device, non_blocking=True)
                y = y.unsqueeze(1)

                y_g_hat = generator(x)
                y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate,
                                              h.hop_size, h.win_size, h.fmin, h.fmax_for_loss)

                optim_d.zero_grad()
                # MPD
                y_df_hat_r, y_df_hat_g, _, _ = mpd(y, y_g_hat.detach())
                loss_disc_f, _, _ = discriminator_loss(y_df_hat_r, y_df_hat_g)
                # MSD
                y_ds_hat_r, y_ds_hat_g, _, _ = msd(y, y_g_hat.detach())
                loss_disc_s, _, _ = discriminator_loss(y_ds_hat_r, y_ds_hat_g)
                loss_disc_all = loss_disc_s + loss_disc_f
                loss_disc_all.backward()
                optim_d.step()

                # Generator
                optim_g.zero_grad()
                loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45
                y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y, y_g_hat)
                y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y, y_g_hat)
                loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
                loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
                loss_gen_f, _ = generator_loss(y_df_hat_g)
                loss_gen_s, _ = generator_loss(y_ds_hat_g)
                loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel
                loss_gen_all.backward()
                optim_g.step()

                steps += 1
                if timer is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    timer.batch_end()
                mel_error = loss_mel.item() / 45.0
                if on_step is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    on_step({"step": steps, "sec": time.time() - start_b, "gen_loss_total": loss_gen_all.item(),
                             "disc_loss_total": loss_disc_all.item(), "mel_l1": mel_error})
                if steps % run.stdout_every == 0:
                    log(f"Steps : {steps:d}, Gen Loss Total : {loss_gen_all.item():4.3f}, "
                        f"Mel-Spec. Error : {mel_error:4.3f}, s/b : {time.time() - start_b:4.3f}")
                if steps % run.summary_every == 0:
                    lr = optim_g.param_groups[0]["lr"]
                    if sw is not None:
                        sw.add_scalar("training/gen_loss_total", loss_gen_all.item(), steps)
                        sw.add_scalar("training/mel_spec_error", mel_error, steps)
                        sw.add_scalar("training/lr", lr, steps)
                    write_metric({"step": steps, "epoch": epoch, "gen_loss_total": loss_gen_all.item(),
                                  "disc_loss_total": loss_disc_all.item(), "mel_l1": mel_error, "lr": lr})
                if steps % run.ckpt_every == 0:
                    save(steps, epoch)
                    saved_at = steps
                if steps % run.val_every == 0:
                    timed_validate(steps)
                if steps >= run.max_steps or stop():
                    epoch_complete = False
                    break
            if epoch_complete:
                scheduler_g.step()
                scheduler_d.step()
                epoch += 1
        if timer is not None:
            timer.fit_end()
        if saved_at != steps:
            save(steps, epoch)
        if steps >= run.max_steps:
            status, exit_code = "completed", 0
        else:
            status, exit_code = "interrupted", EXIT_TERMINATED
            log(f"stopped by signal at step {steps}; checkpoint written, resume with the same command")
    except BaseException as e:
        status = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        rj.finish_session(status, end_step=steps, wall_s=round(time.time() - t_start, 1),
                          error=f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        if sw is not None:
            sw.close()
        if install_signal_handler and old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
    rj.finish_session(status, end_step=steps, epoch=epoch, wall_s=round(time.time() - t_start, 1),
                      lr_g=optim_g.param_groups[0]["lr"])
    return {"exit_code": exit_code, "status": status, "steps": steps, "epoch": epoch, "out": str(out),
            "config": asdict(run) | {"h": dict(h)}}
