"""Training loop of the RQ2 pair (M3 VITS from scratch, M5 MMS-VITS fine-tune): ONE loop and ONE configuration for
both runs; `--init` only chooses the init folder (PREREG H2).

Adapted from finetune-hf-vits `run_vits_finetuning.py` (MIT License, Copyright (c) 2023 Yoach Lacombe) at commit
6f3f51f4d667f5c3eef89484d151ffd39d2c2b89, source sha256
c694bb3ea8960e8f3e0e79a7696586ce63672c4f2a1880adefaefed92b5626c7, `main()` lines 800-1263. The per-step computation
is upstream's: the model forward with labels and the monotonic alignment search; mel target / generated mel /
target waveform slices; discriminator step (LSGAN loss x weight_disc); generator step (duration + mel L1 + KL +
feature matching + adversarial, each with its weight); AdamW for G and D; ExponentialLR(lr_decay) stepped at the
start of every epoch; the copied model, feature extractor, collator semantics and loss functions
(third_party/finetune_hf_vits). Changes (also in `plan.deviations`, run.json and README section 5):
  1. Data: our prepare index (audio_16k + ids of mms_text(text_norm)) instead of `load_dataset`; features computed
     in spawned, persistent DataLoader workers (D-023) instead of a `datasets.map` cache; the collator is
     `data.collate` (tested equal to upstream's).
  2. Precision: plain torch AMP instead of accelerate: autocast(fp16) around the generator and discriminator
     forwards with fp32 outputs, one GradScaler updated after each optimizer step, gradients unscaled before
     clipping / norm logging; this is what accelerate's fp16 path does. `max_grad_norm` null = no clipping (VITS).
  3. The discriminator's gradients are zeroed before its backward (upstream zeroes them only after its step, so
     the generator backward's gradients w.r.t. the discriminator were added to the next discriminator update).
  4. LR decay: the underlying ExponentialLR is stepped at every epoch start, exactly once per epoch also across
     resumes (accelerate's wrapper skips the step after an fp16 overflow; upstream's resume adds one extra decay).
  5. Epoch order is a permutation seeded by (seed, epoch); a resumed epoch skips the batches already trained, and
     the RNG states are restored, so a resumed run continues the uninterrupted one (bit-identical on CPU / fp32,
     tested). Upstream restarts the interrupted epoch with a new shuffle.
  6. Checkpoints: written atomically every `ckpt_every` steps and at a SIGTERM (checked at step boundaries; exit
     143; DataLoader workers ignore TERM). Upstream has no signal handler. Generator weights of every grid
     checkpoint are kept; optimizer / RNG state only in the newest `keep_full` (checkpoints.prune). A SIGTERM
     checkpoint off the grid is a resume point only: never a selection candidate, deleted once superseded. A
     training run's max_steps is a multiple of ckpt_every (plan.check_step_grid).
  7. Validation every `val_every` steps AND at every checkpoint step (before the save, so state.json records it),
     on the first `val_items` val items in eval() mode under a fixed seed (upstream: train mode, unseeded),
     averaged over batches; it never changes the training RNG stream. A validation that a stop skipped is run when
     the job resumes. It logs TensorBoard scalars (`loss/val` = val_loss_mel_kl, the PREREG 4 tie-break of the
     checkpoint's own step), two syntheses of our own sentences and one alignment image (no matplotlib) and writes
     metrics.jsonl. Checkpoint selection is separate (PREREG section 4: val50 CER, `synth` + the eval module).
  8. One GPU, one process (no accelerate launch / DDP); no telemetry, no trackers but TensorBoard, no hub push.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from recipes.m3m5_vits import checkpoints as CK
from recipes.m3m5_vits import pins
from recipes.m3m5_vits import plan as PL
from recipes.m3m5_vits.prepare import load_prepared, read_index
from recipes.m4_matcha.common import (EXIT_TERMINATED, REPO_ROOT, RecipeError, RunJson, check_resume_consistency,
                                      git_commit, log, sha256_file, utc_now, write_json)

VAL_SEED = 1234
# our own sentences (never FeruzaSpeech text): TensorBoard sample syntheses during validation
SAMPLE_SENTENCES = ("bugun havo juda yaxshi, biz bog'da o'ynadik.", "kitob o'qish — eng foydali odat.")


class StopFlag:
    def __init__(self) -> None:
        self.stop = False

    def __call__(self) -> bool:
        return self.stop

    def handler(self, _signum, _frame) -> None:
        self.stop = True


def _f(x) -> float:
    return float(x.detach()) if hasattr(x, "detach") else float(x)


def env_lock_sha256(root: Path = REPO_ROOT) -> str | None:
    lock = Path(root) / pins.ENV_DIR / "requirements.lock"
    return sha256_file(lock) if lock.is_file() else None


def set_seed(seed: int) -> None:
    """accelerate.utils.set_seed (what upstream calls): python, numpy and torch (all devices)."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_fp32(obj):
    """accelerate's convert_outputs_to_fp32: half-precision tensors in (nested) outputs become float32."""
    import torch

    if torch.is_tensor(obj):
        return obj.float() if obj.dtype in (torch.float16, torch.bfloat16) else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_fp32(o) for o in obj)
    if hasattr(obj, "keys") and hasattr(obj, "__setitem__"):
        for k in list(obj.keys()):
            obj[k] = to_fp32(obj[k])
        return obj
    return obj


def rng_state() -> dict[str, Any]:
    import numpy as np
    import torch

    name, keys, pos, has_gauss, cached = np.random.get_state()
    py = random.getstate()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": {"name": name, "keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos),
                      "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
            "python": [py[0], list(py[1]), py[2]]}


def set_rng_state(st: dict[str, Any]) -> None:
    import numpy as np
    import torch

    torch.set_rng_state(st["torch"])
    if st.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])
    n = st["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"],
                         n["cached_gaussian"]))
    py = st["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))


def _torch_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
                            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


class Trainer:
    """State and step of one run; `run()` is the loop. Tests drive it on CPU with a tiny model config."""

    def __init__(self, plan: PL.RunPlan, *, mas_impl: str = "auto", timer=None, timed_mas: bool = False,
                 stop_flag: Callable[[], bool] | None = None, on_step: Callable[[dict[str, Any]], None] | None = None,
                 prep: dict[str, Any] | None = None, root: Path = REPO_ROOT):
        import torch

        from recipes.m3m5_vits import data as D
        from recipes.m3m5_vits import mas
        from recipes.m3m5_vits import models as M

        M.quiet_transformers()
        M.check_transformers()
        self.plan, self.root, self.timer, self.on_step = plan, Path(root), timer, on_step
        self.flag = StopFlag()
        self.stop = stop_flag or self.flag
        t = plan.train
        self.device = torch.device(plan.device if plan.device != "cuda" else "cuda:0")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RecipeError("CUDA requested but not available")
        self.fp16 = bool(t.fp16 and self.device.type == "cuda")
        self.out = Path(plan.out).resolve()
        self.ckpt_dir = self.out / "checkpoints"
        self.prep = prep if prep is not None else load_prepared(self.root)
        self.mas_name, self.mas_fn = mas.select(mas_impl, timed=timed_mas)

        set_seed(plan.seed)
        self.model_cfg = plan.model_config
        self.fe = M.feature_extractor(self.model_cfg)
        model, disc = M.load_for_training(plan.init_dir, self.model_cfg)
        self.model, self.disc = model.to(self.device), disc.to(self.device)
        self.segment_frames = self.model.segment_size
        self.segment_size = self.model.config.segment_size
        self.hop = self.fe.hop_length
        self.opt_g = torch.optim.AdamW(self.model.parameters(), t.learning_rate, betas=[t.adam_beta1, t.adam_beta2],
                                       eps=t.adam_epsilon, weight_decay=t.weight_decay)
        self.opt_d = torch.optim.AdamW(self.disc.parameters(), t.learning_rate, betas=[t.adam_beta1, t.adam_beta2],
                                       eps=t.adam_epsilon, weight_decay=t.weight_decay)
        self.sch_g = torch.optim.lr_scheduler.ExponentialLR(self.opt_g, gamma=t.lr_decay, last_epoch=-1)
        self.sch_d = torch.optim.lr_scheduler.ExponentialLR(self.opt_d, gamma=t.lr_decay, last_epoch=-1)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.fp16)

        rows = read_index(plan.train_index)
        val_rows = read_index(plan.val_index, limit=t.val_items or None) if t.val_items else []
        if not rows:
            raise RecipeError(f"{plan.train_index}: empty")
        self.train_items = len(rows)
        mel_filters = self.fe.mel_filters
        n_fft = (self.model_cfg["spectrogram_bins"] - 1) * 2
        self.train_ds = D.VitsIndexDataset(rows, self.root, mel_filters, n_fft=n_fft, hop_length=self.hop)
        self.sampler = D.EpochBatchSampler(len(rows), t.batch_size, plan.seed)
        self.spe = self.sampler.batches_per_epoch()
        pin = self.device.type == "cuda"
        self.train_loader = D.make_loader(self.train_ds, self.sampler, plan.num_workers, seed=plan.seed,
                                          pin_memory=pin)
        self.val_loader = None
        if val_rows:
            vds = D.VitsIndexDataset(val_rows, self.root, mel_filters, n_fft=n_fft, hop_length=self.hop)
            self.val_loader = D.make_loader(vds, D.FixedBatchSampler(len(vds), t.val_batch_size),
                                            min(plan.val_workers, len(vds)), seed=plan.seed, pin_memory=pin)
            self.val_items = len(vds)
        else:
            self.val_items = 0
        self.global_step = 0
        self.sw = None
        self.metrics_path = self.out / "metrics.jsonl"
        self.samples = None
        self.last_val_step: int | None = None

    # ----------------------------------------------------------------------------------------- checkpoints

    def save(self) -> Path:
        import torch
        from safetensors.torch import save_file

        step = self.global_step
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ckpt_dir / f".{CK.ckpt_name(step)}.tmp{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()

        def tensors(module) -> dict[str, Any]:
            return {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}

        save_file(tensors(self.model), str(tmp / "model.safetensors"), metadata={"format": "pt"})
        save_file(tensors(self.disc), str(tmp / "model_1.safetensors"), metadata={"format": "pt"})
        torch.save(self.opt_g.state_dict(), tmp / "optimizer.pt")
        torch.save(self.opt_d.state_dict(), tmp / "optimizer_1.pt")
        torch.save(self.sch_g.state_dict(), tmp / "scheduler.pt")
        torch.save(self.sch_d.state_dict(), tmp / "scheduler_1.pt")
        torch.save(self.scaler.state_dict(), tmp / "scaler.pt")
        torch.save(rng_state(), tmp / "rng_state.pt")
        (tmp / "config.json").write_text(json.dumps(self.model_cfg, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
        pins.write_tokenizer_files(tmp)
        final = CK.finalize(tmp, self.ckpt_dir / CK.ckpt_name(step), {
            "global_step": step, "epoch": step // self.spe, "steps_per_epoch": self.spe, "resumable": True,
            "run_id": self.out.name, "init": self.plan.init, "lr": self.opt_g.param_groups[0]["lr"],
            "ckpt_every": self.plan.ckpt_every, "max_steps": self.plan.max_steps,
            "on_interval": step % self.plan.ckpt_every == 0, "validated": self.last_val_step == step,
            "saved_at": utc_now()})
        pruned = CK.prune(self.ckpt_dir, self.plan.keep_full)
        log(f"checkpoint {final.name}" + (f" (pruned {pruned})" if pruned else ""))
        return final

    def load(self, path: Path) -> int:
        import torch
        from safetensors.torch import load_file

        st = CK.read_state(path) or {}
        self.model.load_state_dict(load_file(str(path / "model.safetensors"), device="cpu"), strict=True)
        self.disc.load_state_dict(load_file(str(path / "model_1.safetensors"), device="cpu"), strict=True)
        dev = self.device
        self.opt_g.load_state_dict(torch.load(path / "optimizer.pt", map_location=dev, weights_only=True))
        self.opt_d.load_state_dict(torch.load(path / "optimizer_1.pt", map_location=dev, weights_only=True))
        self.sch_g.load_state_dict(torch.load(path / "scheduler.pt", weights_only=True))
        self.sch_d.load_state_dict(torch.load(path / "scheduler_1.pt", weights_only=True))
        self.scaler.load_state_dict(torch.load(path / "scaler.pt", weights_only=True))
        set_rng_state(torch.load(path / "rng_state.pt", weights_only=True))
        if int(st.get("steps_per_epoch", self.spe)) != self.spe:
            raise RecipeError(f"{path}: steps_per_epoch {st.get('steps_per_epoch')} != {self.spe} (other data or "
                              "batch size): use a new --out")
        return int(st["global_step"])

    # ----------------------------------------------------------------------------------------- one step

    def losses(self, batch: dict[str, Any], *, train: bool):
        """Forward + losses of upstream lines 1094-1160 (the D update in between when `train`)."""
        import torch

        from third_party.finetune_hf_vits.modeling_vits_training import slice_segments
        from third_party.finetune_hf_vits.run_vits_parts import (discriminator_loss, feature_loss, generator_loss,
                                                                 kl_loss)

        t = self.plan.train
        ac = torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16)
        with ac:
            out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             labels=batch["labels"], labels_attention_mask=batch["labels_attention_mask"],
                             speaker_id=batch["speaker_id"], return_dict=True,
                             monotonic_alignment_function=self.mas_fn)
        out = to_fp32(out)
        mel_target = slice_segments(batch["mel_scaled_input_features"], out.ids_slice, self.segment_frames)
        mel_gen = self.fe._torch_extract_fbank_features(out.waveform.squeeze(1))[1]
        target_wave = slice_segments(batch["waveform"].transpose(1, 2), out.ids_slice * self.hop, self.segment_size)

        logs: dict[str, float] = {}
        if train:
            # ---- discriminator (CHANGE 3: zero its gradients before the backward)
            self.opt_d.zero_grad(set_to_none=True)
            with ac:
                d_real, _ = self.disc(target_wave)
                d_fake, _ = self.disc(out.waveform.detach())
            loss_disc, loss_real, loss_fake = discriminator_loss(to_fp32(d_real), to_fp32(d_fake))
            self.scaler.scale(loss_disc * t.weight_disc).backward()
            logs["grad_norm_d"] = self._unscale_clip(self.opt_d, self.disc.parameters())
            self.scaler.step(self.opt_d)
            self.scaler.update()
            self.opt_d.zero_grad()
            logs.update(loss_disc=_f(loss_disc), loss_real_disc=_f(loss_real), loss_fake_disc=_f(loss_fake))

        with ac:
            _, fmaps_target = self.disc(target_wave)
            d_cand, fmaps_cand = self.disc(out.waveform)
        fmaps_target, d_cand, fmaps_cand = to_fp32(fmaps_target), to_fp32(d_cand), to_fp32(fmaps_cand)
        loss_duration = torch.sum(out.log_duration)
        loss_mel = torch.nn.functional.l1_loss(mel_target, mel_gen)
        loss_kl = kl_loss(out.prior_latents, out.posterior_log_variances, out.prior_means, out.prior_log_variances,
                          out.labels_padding_mask)
        loss_fmaps = feature_loss(fmaps_target, fmaps_cand)
        loss_gen, _ = generator_loss(d_cand)
        total = (loss_duration * t.weight_duration + loss_mel * t.weight_mel + loss_kl * t.weight_kl
                 + loss_fmaps * t.weight_fmaps + loss_gen * t.weight_gen)
        logs.update(loss_total_weighted=_f(total), loss_duration=_f(loss_duration), loss_mel=_f(loss_mel),
                    loss_kl=_f(loss_kl), loss_fmaps=_f(loss_fmaps), loss_gen=_f(loss_gen))
        return total, out, logs

    def _unscale_clip(self, opt, params) -> float:
        import torch

        params = [p for p in params if p.grad is not None]
        self.scaler.unscale_(opt)
        mx = self.plan.train.max_grad_norm
        if mx is None:
            norm = torch.nn.utils.get_total_norm([p.grad for p in params]) if params else torch.tensor(0.0)
        else:
            norm = torch.nn.utils.clip_grad_norm_(params, mx)
        return float(norm)

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        total, _out, logs = self.losses(batch, train=True)
        self.scaler.scale(total).backward()
        logs["grad_norm_g"] = self._unscale_clip(self.opt_g, self.model.parameters())
        self.scaler.step(self.opt_g)
        self.scaler.update()
        self.opt_g.zero_grad()
        logs["scale"] = float(self.scaler.get_scale()) if self.fp16 else 1.0
        return logs

    # ----------------------------------------------------------------------------------------- validation

    def _sample_inputs(self):
        import torch

        from recipes.m3m5_vits import text as TX

        if self.samples is None:
            self.samples = [torch.tensor([TX.check(s).ids], dtype=torch.long) for s in SAMPLE_SENTENCES]
        return self.samples

    def validate(self) -> dict[str, float] | None:
        import numpy as np
        import torch

        from recipes.m3m5_vits import data as D

        if self.val_loader is None or self.stop():
            return None
        self.last_val_step = self.global_step
        t0 = time.perf_counter()
        np_state = np.random.get_state()
        devices = [self.device] if self.device.type == "cuda" else []
        sums: dict[str, float] = {}
        n = 0
        self.model.eval()
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(VAL_SEED)
                np.random.seed(VAL_SEED)
                for k, batch in enumerate(self.val_loader):
                    batch = D.to_device(batch, self.device)
                    _, out, logs = self.losses(batch, train=False)
                    for key in ("loss_mel", "loss_kl", "loss_duration"):
                        sums[key] = sums.get(key, 0.0) + logs[key]
                    n += 1
                    if k == 0 and self.sw is not None:
                        a = out.attn[0, 0]
                        tt = int(batch["labels_attention_mask"][0].sum())
                        ts = int(batch["attention_mask"][0].sum())
                        self._media(self.sw.add_image, "val/alignment_0",
                                    a[:tt, :ts].float().T.flip(0)[None].cpu(), self.global_step)
                if self.sw is not None:
                    for j, ids in enumerate(self._sample_inputs()):
                        wav = self.model(input_ids=ids.to(self.device)).waveform[0].float().cpu()
                        self._media(self.sw.add_audio, f"sample/{j}", wav[None], self.global_step,
                                    sample_rate=self.model_cfg["sampling_rate"])
        finally:
            self.model.train()
            np.random.set_state(np_state)
        res = {f"val_{k}": v / max(1, n) for k, v in sums.items()}
        res["val_loss_mel_kl"] = res.get("val_loss_mel", 0.0) + res.get("val_loss_kl", 0.0)
        seconds = time.perf_counter() - t0
        if self.timer is not None:
            self.timer.validation(seconds=None if self.stop() else seconds, items=self.val_items)
        self._metric({"step": self.global_step, **res, "val_items": self.val_items, "val_s": round(seconds, 3)})
        if self.sw is not None:
            for k, v in res.items():
                self.sw.add_scalar(f"val/{k}", v, self.global_step)
            # eval/select.py breaks CER ties with the TensorBoard tag `loss/val` (PREREG 4); for VITS that is
            # upstream's val_loss_mel_kl (mel L1 + KL), averaged over the val batches
            self.sw.add_scalar("loss/val", res["val_loss_mel_kl"], self.global_step)
        log(f"validation step {self.global_step}: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items()))
        return res

    def _media(self, fn, *args, **kw) -> None:
        """TensorBoard images / audio are a convenience: a failure (e.g. Pillow missing) is logged once and never
        stops a run."""
        if getattr(self, "_media_off", False):
            return
        try:
            fn(*args, **kw)
        except Exception as e:  # noqa: BLE001
            self._media_off = True
            log(f"WARNING: TensorBoard media logging disabled ({type(e).__name__}: {e})")

    def _metric(self, row: dict[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "time": utc_now()}) + "\n")

    # ----------------------------------------------------------------------------------------- loop

    def is_val_step(self, step: int) -> bool:
        return step > 0 and (step % self.plan.train.val_every == 0 or step % self.plan.ckpt_every == 0)

    def resume(self) -> tuple[Path | None, int]:
        CK.clean_tmp(self.ckpt_dir)
        point = CK.resume_point(self.ckpt_dir)
        if point is None:
            return None, 0
        step = self.load(point[1])
        log(f"resuming from {point[1].name} (global step {step}, epoch {step // self.spe})")
        return point[1], step

    def run(self, *, install_signal_handler: bool = True) -> dict[str, Any]:
        import warnings

        import torch

        from recipes.m3m5_vits import data as D

        # upstream steps the per-epoch scheduler at the epoch START (before the first optimizer step); intended
        warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")
        plan, t = self.plan, self.plan.train
        self.out.mkdir(parents=True, exist_ok=True)
        resumed_from, self.global_step = self.resume()
        old_handler = signal.signal(signal.SIGTERM, self.flag.handler) if install_signal_handler else None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.sw = SummaryWriter(str(self.out / "tensorboard"))
        except ImportError:  # tensorboard missing (tests)
            self.sw = None
        status, exit_code = "failed", 1
        saved_at = self.global_step
        self.model.train()
        self.disc.train()
        try:
            skipped_val = (resumed_from is not None and self.is_val_step(self.global_step)
                           and not (CK.read_state(resumed_from) or {}).get("validated"))
            if skipped_val:
                log(f"validation of step {self.global_step} was skipped by the stop; running it now")
                self.validate()
            if self.timer is not None:
                self.timer.fit_start()
            while self.global_step < plan.max_steps and not self.stop():
                epoch, skip = divmod(self.global_step, self.spe)
                self.sampler.set_epoch(epoch, skip)
                if skip == 0:  # upstream: do_step_schedule_per_epoch -> step at every epoch start (CHANGE 4)
                    self.sch_g.step()
                    self.sch_d.step()
                if self.sch_g.last_epoch != epoch + 1 or self.sch_d.last_epoch != epoch + 1:
                    raise RecipeError(f"LR scheduler at {self.sch_g.last_epoch} decays, expected {epoch + 1}")
                if self.timer is not None:
                    self.timer.epoch_start()
                for batch in self.train_loader:
                    if self.timer is not None:
                        self.timer.batch_start(int(batch["input_ids"].shape[0]))
                    t_b = time.perf_counter()
                    logs = self.train_step(D.to_device(batch, self.device))
                    self.global_step += 1
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    if self.timer is not None:
                        self.timer.batch_end()
                    logs.update(step=self.global_step, epoch=epoch, lr=self.opt_g.param_groups[0]["lr"],
                                sec=round(time.perf_counter() - t_b, 4))
                    if self.on_step is not None:
                        self.on_step(logs)
                    if self.global_step % t.log_every == 0:
                        self._metric(logs)
                        if self.sw is not None:
                            for k, v in logs.items():
                                if k not in ("step", "epoch"):
                                    self.sw.add_scalar(f"train/{k}", v, self.global_step)
                        log(f"step {self.global_step} epoch {epoch}: mel {logs['loss_mel']:.4f} kl "
                            f"{logs['loss_kl']:.4f} disc {logs['loss_disc']:.4f} gen {logs['loss_gen']:.4f} "
                            f"lr {logs['lr']:.3e} {logs['sec']:.2f} s/step")
                    if self.is_val_step(self.global_step):
                        self.validate()  # before the save (state.json records it); a no-op once stopped
                    if self.global_step % plan.ckpt_every == 0:
                        self.save()
                        saved_at = self.global_step
                    if self.global_step >= plan.max_steps or self.stop():
                        break
                if self.stop():
                    break
            if self.timer is not None:
                self.timer.fit_end()
            done = self.global_step >= plan.max_steps
            if done and self.last_val_step != self.global_step:
                self.validate()
            if saved_at != self.global_step:
                self.save()
            if done:
                status, exit_code = "completed", 0
            else:
                status, exit_code = "interrupted", EXIT_TERMINATED
                log(f"stopped at step {self.global_step}; checkpoint written, resume with the same command")
        finally:
            self._close(install_signal_handler, old_handler)
        return {"exit_code": exit_code, "status": status, "steps": self.global_step,
                "resumed_from": resumed_from.name if resumed_from else None, "mas_impl": self.mas_name,
                "lr": self.opt_g.param_groups[0]["lr"]}

    def _close(self, install_signal_handler: bool, old_handler) -> None:
        if self.sw is not None:
            self.sw.close()
            self.sw = None
        if install_signal_handler and old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)


# --------------------------------------------------------------------------------------------- entry points

def build_plan(*, init: str, seed: int, max_steps: int, out: Path, ckpt_every: int = 5000, keep_full: int = 2,
               num_workers: int = 4, val_workers: int = 2, batch_size: int | None = None, lr: float | None = None,
               device: str = "cuda", kind: str = "train", root: Path = REPO_ROOT,
               model_overrides: dict[str, Any] | None = None, train_overrides: dict[str, Any] | None = None,
               init_dir: Path | None = None, train_index: Path | None = None, val_index: Path | None = None
               ) -> PL.RunPlan:
    cli = {k: v for k, v in {"batch_size": batch_size, "learning_rate": lr}.items() if v is not None}
    tcfg = PL.load_train_config(**{**(train_overrides or {}), **cli})
    mcfg = PL.load_model_config(**(model_overrides or {}))
    root = Path(root)
    return PL.RunPlan(init=init, seed=seed, max_steps=max_steps, out=Path(out), train=tcfg, model_config=mcfg,
                      ckpt_every=ckpt_every, keep_full=keep_full, num_workers=num_workers, val_workers=val_workers,
                      train_index=train_index or root / pins.PREP_DIR / "train.jsonl",
                      val_index=val_index or root / pins.PREP_DIR / "val.jsonl",
                      init_dir=init_dir or root / pins.init_dir(init, seed), kind=kind, device=device,
                      cli_overrides=cli)


def run_training(plan: PL.RunPlan, *, prep: dict[str, Any], init_info: dict[str, Any], mas_impl: str = "auto",
                 force_resume: bool = False, timer=None, timed_mas: bool = False,
                 stop_flag: Callable[[], bool] | None = None, on_step=None, root: Path = REPO_ROOT,
                 install_signal_handler: bool = True) -> dict[str, Any]:
    """run.json + the loop. Returns {exit_code, status, steps, trainer}."""
    if plan.kind == "train":
        PL.check_step_grid(plan)
    out = Path(plan.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    static = PL.static_facts(plan, prep=prep, init_info=init_info)
    rj = RunJson(out)
    if rj.exists():
        diffs = check_resume_consistency(rj.data, static, PL.RESUME_KEYS)
        if diffs and not force_resume:
            raise RecipeError(f"{out}/run.json differs from this command in {diffs}; use a new --out (or "
                              "--force-resume if the change is intended)")
    trainer = Trainer(plan, mas_impl=mas_impl, timer=timer, timed_mas=timed_mas, stop_flag=stop_flag,
                      on_step=on_step, prep=prep, root=root)
    static.update({"mas_impl": trainer.mas_name, "steps_per_epoch": trainer.spe, "val_items": trainer.val_items,
                   "fp16_active": trainer.fp16, "git": git_commit(root), "env_lock_sha256": env_lock_sha256(root),
                   **_torch_info()})
    write_json(out / "train_config.json", {"train": asdict(plan.train), "model": plan.model_config})
    start = CK.resume_point(trainer.ckpt_dir)
    rj.start_session(static, {"start_step": start[0] if start else 0,
                              "resumed_from": start[1].name if start else None, "max_steps": plan.max_steps})
    t0 = time.time()
    try:
        res = trainer.run(install_signal_handler=install_signal_handler)
    except BaseException as e:  # noqa: BLE001 - record the session, then re-raise
        status = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        rj.finish_session(status, end_step=trainer.global_step, wall_s=round(time.time() - t0, 1),
                          error=f"{type(e).__name__}: {e}"[:500])
        raise
    extra = {"lr_g": res["lr"]}
    if timed_mas and hasattr(trainer.mas_fn, "summary"):
        extra.update(trainer.mas_fn.summary())
    rj.finish_session(res["status"], end_step=res["steps"], wall_s=round(time.time() - t0, 1), **extra)
    return {**res, "trainer": trainer}


def probe_longest_batch(trainer: Trainer, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Peak memory of one full step's forward/backward (D and G, no optimizer step) on the `batch_size` longest
    train items under the training precision (smoke; vits_notes 5.3)."""
    import torch

    from recipes.m3m5_vits import data as D

    bs = trainer.plan.train.batch_size
    longest = sorted(rows, key=lambda r: int(r["n_samples"]), reverse=True)[:bs]
    ds = D.VitsIndexDataset(longest, trainer.root, trainer.fe.mel_filters,
                            n_fft=(trainer.model_cfg["spectrogram_bins"] - 1) * 2, hop_length=trainer.hop)
    batch = D.to_device(D.collate([ds[i] for i in range(len(ds))]), trainer.device)
    on_cuda = trainer.device.type == "cuda"
    out: dict[str, Any] = {"batch_size": len(ds), "max_duration_s": longest[0]["n_samples"] / 16000,
                           "min_duration_s": longest[-1]["n_samples"] / 16000,
                           "max_ids": int(batch["input_ids"].shape[1]), "max_frames": int(batch["labels"].shape[2]),
                           "fp16": trainer.fp16}
    if on_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        with torch.random.fork_rng(devices=[trainer.device] if on_cuda else []):
            # the generator forward graph, the discriminator forwards of the generator loss and their backward:
            # the largest live set of a training step (the discriminator update is smaller)
            total, _o, logs = trainer.losses(batch, train=False)
            trainer.scaler.scale(total).backward()
        if on_cuda:
            torch.cuda.synchronize()
        out.update({"ok": True, "fwd_bwd_s": round(time.perf_counter() - t0, 3), "loss_mel": logs["loss_mel"]})
    except torch.cuda.OutOfMemoryError as e:  # report, do not crash the smoke
        out.update({"ok": False, "oom": True, "error": str(e)[:300]})
    finally:
        trainer.model.zero_grad(set_to_none=True)
        trainer.disc.zero_grad(set_to_none=True)
    if on_cuda:
        out.update({"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                    "gpu_total_gib": round(torch.cuda.get_device_properties(trainer.device).total_memory / 2**30, 3)})
        torch.cuda.empty_cache()
    return out


def probe_loader(rows: list[dict[str, Any]], *, root: Path, mel_filters, n_fft: int, hop_length: int,
                 batch_size: int, num_workers: int, seed: int, pin_memory: bool, n_batches: int = 40,
                 max_s: float = 300.0) -> dict[str, Any]:
    """Throughput of the real training DataLoader alone (smoke; no model): the first `n_batches` batches of epoch 0
    of the full train index at the real batch size, with the real worker settings (spawned, persistent, D-023).

    The smoke subset has only about 3 batches per epoch, all prefetched at the epoch start, so its step intervals
    never wait for data. Here the consumer takes nothing, so the batches arrive at the workers' production rate;
    the first `num_workers` arrivals (the start-up wave) are left out of the rate. `budget` uses
    max(sec_per_step, sec_per_batch). The workers are shut down before this returns."""
    import gc

    from recipes.m3m5_vits import data as D

    ds = D.VitsIndexDataset(rows, root, mel_filters, n_fft=n_fft, hop_length=hop_length)
    sampler = D.EpochBatchSampler(len(ds), batch_size, seed)
    n = min(int(n_batches), sampler.batches_per_epoch())
    k0 = max(1, int(num_workers))
    out: dict[str, Any] = {"batch_size": batch_size, "num_workers": num_workers, "batches_requested": n,
                           "full_index_items": len(ds)}
    if n <= k0:
        return {**out, "ok": False, "error": f"too few batches ({n}) for {num_workers} workers"}
    loader = D.make_loader(ds, sampler, num_workers, seed=seed, pin_memory=pin_memory)
    arrivals: list[float] = []
    items = 0
    t0 = time.perf_counter()
    it = None
    try:
        it = iter(loader)
        for _ in range(n):
            batch = next(it)
            arrivals.append(time.perf_counter())
            items += len(batch["ids"])
            if arrivals[-1] - t0 > max_s:
                break
    finally:
        del it, loader  # persistent workers end with the last reference to their iterator
        gc.collect()
    k = len(arrivals)
    if k <= k0:
        return {**out, "ok": False, "batches": k, "error": f"stopped after {max_s} s"}
    sec = (arrivals[-1] - arrivals[k0 - 1]) / (k - k0)
    return {**out, "ok": True, "batches": k, "items": items, "first_batch_s": round(arrivals[0] - t0, 3),
            "sec_per_batch": round(sec, 4), "batches_per_s": round(1.0 / sec, 4) if sec > 0 else None,
            "rate_from_batch": k0 + 1}


def loss_trajectory(steps_log: list[dict[str, Any]], points: int = 20) -> list[dict[str, Any]]:
    """Window means of the main losses (about `points` windows): the smoke's view of how the two inits train."""
    if not steps_log:
        return []
    w = max(1, math.ceil(len(steps_log) / points))
    keys = ("loss_mel", "loss_kl", "loss_duration", "loss_disc", "loss_gen", "loss_fmaps", "grad_norm_g")
    out = []
    for a in range(0, len(steps_log), w):
        win = steps_log[a:a + w]
        row: dict[str, Any] = {"step_first": win[0].get("step"), "step_last": win[-1].get("step")}
        for key in keys:
            have = [float(x[key]) for x in win if key in x]
            vals = [v for v in have if math.isfinite(v)]
            row[key] = round(sum(vals) / len(vals), 5) if vals else None
            if len(vals) < len(have):
                row[f"{key}_nonfinite"] = len(have) - len(vals)
        out.append(row)
    return out


def smoke_summary(*, init: str, timing: dict[str, Any], plan: PL.RunPlan, res: dict[str, Any],
                  subset: dict[str, Any], prep: dict[str, Any], steps_log: list[dict[str, Any]],
                  extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """smoke.json (the `budget` input; schema tested in tests/test_recipes_vits.py)."""
    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    return {
        "kind": "smoke", "model": "vits", "init": init, "status": res.get("status"),
        "steps_requested": plan.max_steps, "steps_done": res.get("steps"), **subset,
        "batch_size": plan.train.batch_size, "fp16": plan.train.fp16,
        # sizes and cadence of the REAL runs (for `run budget`)
        "train_items_full": prep.get("train_items"), "val_items_full": plan.train.val_items,
        "val_every_steps_full": plan.train.val_every, "steps_per_epoch_full":
            math.ceil(int(prep.get("train_items") or 0) / plan.train.batch_size) if prep.get("train_items") else None,
        **timing,
        "loss_mel_first10_mean": mean([s["loss_mel"] for s in steps_log[:10]]),
        "loss_mel_last10_mean": mean([s["loss_mel"] for s in steps_log[-10:]]),
        "loss_kl_first10_mean": mean([s["loss_kl"] for s in steps_log[:10] if "loss_kl" in s]),
        "loss_kl_last10_mean": mean([s["loss_kl"] for s in steps_log[-10:] if "loss_kl" in s]),
        "loss_disc_last10_mean": mean([s["loss_disc"] for s in steps_log[-10:]]),
        "loss_trajectory": loss_trajectory(steps_log),
        "grad_norm_g_max": max((s["grad_norm_g"] for s in steps_log if math.isfinite(s["grad_norm_g"])),
                               default=None),
        "mas_impl": res.get("mas_impl"), **(extra or {}), "finished_at": utc_now(),
    }


def run_smoke(*, init: str, steps: int = 500, minutes: float = 30.0, out: Path, batch_size: int | None = None,
              lr: float | None = None, num_workers: int = 4, val_workers: int = 2, mas_impl: str = "auto",
              probe: bool = True, loader_probe_batches: int = 40, max_reject_frac: float = 0.0,
              device: str = "cuda", root: Path = REPO_ROOT, seed: int = 1,
              model_overrides: dict[str, Any] | None = None, train_overrides: dict[str, Any] | None = None,
              init_dir: Path | None = None) -> dict[str, Any]:
    """`steps` steps on the smoke subset (a seeded `minutes` sample of feruza_train_2h, the same items as the Matcha
    and HiFi-GAN smokes), validating about 5 times on the real val items; writes <out>/smoke.json.

    Before the training, `probe_loader` times the real DataLoader on the full index (`loader_probe_batches`
    batches; 0 skips it); its workers are gone before the trainer starts its own. Records of the subset that
    prepare rejects are dropped when the full index allows that fraction (`max_reject_frac`, or the value
    prepare.json was built with), else the smoke stops, like prepare."""
    import torch

    from recipes.m3m5_vits import models as M
    from recipes.m3m5_vits.prepare import ensure_prepared, index_bytes, prepare_records
    from recipes.m4_matcha.common import StepTimer
    from recipes.m4_matcha.export import SMOKE_SEED, smoke_records

    root = Path(root)
    out = Path(out).resolve()
    for sub in ("checkpoints", "tensorboard"):  # a smoke run always starts from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "metrics.jsonl").unlink(missing_ok=True)
    real = build_plan(init=init, seed=seed, max_steps=steps, out=out, batch_size=batch_size, lr=lr, root=root,
                      model_overrides=model_overrides, train_overrides=train_overrides, init_dir=init_dir)
    prep = ensure_prepared(root, real.train, max_reject_frac=max_reject_frac)
    init_info = M.ensure_init(init, real.model_config, seed=seed, root=root, path=real.init_dir)
    records = smoke_records(root, minutes, seed=SMOKE_SEED)
    rows, rep = prepare_records(records, root, real.train)
    allowed = max(float(max_reject_frac), float(prep.get("max_reject_frac") or 0.0))
    if rep["items_rejected"]:
        detail = {k: (len(v), v[:10]) for k, v in rep["rejected"].items()}
        if rep["items_rejected"] / max(1, rep["items_in"]) > allowed:
            raise RecipeError(f"smoke subset: {rep['items_rejected']} records rejected {detail}; characters outside "
                              f"the MMS vocab: {rep['oov_char_counts']} (max_reject_frac {allowed})")
        log(f"WARNING: smoke subset: {rep['items_rejected']} rejected records dropped {detail} "
            f"(max_reject_frac {allowed})")
    loader_probe = None
    if loader_probe_batches > 0:
        fe = M.feature_extractor(real.model_config)
        loader_probe = probe_loader(read_index(real.train_index), root=root, mel_filters=fe.mel_filters,
                                    n_fft=(real.model_config["spectrogram_bins"] - 1) * 2, hop_length=fe.hop_length,
                                    batch_size=real.train.batch_size, num_workers=num_workers, seed=seed,
                                    pin_memory=device == "cuda" and torch.cuda.is_available(),
                                    n_batches=loader_probe_batches)
        log("smoke: loader probe " + json.dumps(loader_probe))
    sub_index = out / "smoke_index" / "train.jsonl"
    sub_index.parent.mkdir(parents=True, exist_ok=True)
    sub_index.write_bytes(index_bytes(rows))
    val_every = max(1, steps // 5)
    plan = build_plan(init=init, seed=seed, max_steps=steps, out=out, ckpt_every=steps, batch_size=batch_size, lr=lr,
                      num_workers=num_workers, val_workers=val_workers, device=device, kind="smoke", root=root,
                      model_overrides=model_overrides,
                      train_overrides={**(train_overrides or {}), "val_every": val_every},
                      init_dir=real.init_dir, train_index=sub_index)
    sub_prep = {**prep, "train_index_sha256": sha256_file(sub_index), "train_items": len(rows),
                "train_hours": rep["hours"]}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    steps_log: list[dict[str, Any]] = []
    timer = StepTimer(20)
    res = run_training(plan, prep=sub_prep, init_info=init_info, mas_impl=mas_impl, force_resume=True, timer=timer,
                       timed_mas=True, on_step=steps_log.append, root=root)
    trainer = res["trainer"]
    extra: dict[str, Any] = {"subset_val_every_steps": val_every, "subset_items_rejected": rep["items_rejected"]}
    if loader_probe is not None:
        extra["loader_probe"] = loader_probe
    if torch.cuda.is_available():
        extra.update({"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                      "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                      "gpu_name": torch.cuda.get_device_name(0)})
    if hasattr(trainer.mas_fn, "summary"):
        mas_sum = trainer.mas_fn.summary()
        extra.update(mas_sum)
    timing = timer.summary()
    if timing.get("sec_per_step") and extra.get("mas_sec_per_call"):
        extra["mas_share_of_step"] = round(extra["mas_sec_per_call"] / timing["sec_per_step"], 4)
    if probe and res["status"] == "completed":
        extra["longest_batch_probe"] = probe_longest_batch(trainer, read_index(real.train_index))
    summary = smoke_summary(init=init, timing=timing, plan=real, res=res,
                            subset={"subset_minutes": minutes, "subset_items": len(rows),
                                    "subset_hours": rep["hours"], "subset_seed": SMOKE_SEED},
                            prep=prep, steps_log=steps_log, extra=extra)
    write_json(out / "smoke.json", summary)
    keys = ("status", "steps_done", "it_per_s", "peak_vram_allocated_gib", "mas_share_of_step")
    log("smoke: " + json.dumps({k: summary.get(k) for k in keys}))
    return {**res, "summary": summary}
