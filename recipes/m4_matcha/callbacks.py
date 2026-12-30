"""Lightning callbacks of the M4 recipe (cluster env only)."""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint

from recipes.m4_matcha.common import StepTimer


class StepModelCheckpoint(ModelCheckpoint):
    """`ModelCheckpoint` whose `{step}` is `trainer.global_step`.

    Matcha's `training_step` logs a metric called "step" with the value *before* the optimizer step, and
    `ModelCheckpoint._monitor_candidates` prefers a logged "step" over `trainer.global_step`, so upstream file names
    lag the stored global_step by one. Only the file name changes; what is saved, and when, is unchanged.
    """

    def _monitor_candidates(self, trainer) -> dict[str, torch.Tensor]:  # noqa: D401
        candidates = super()._monitor_candidates(trainer)
        candidates["step"] = torch.tensor(trainer.global_step)
        return candidates


def _batch_size(batch: Any) -> int:
    if isinstance(batch, dict) and torch.is_tensor(batch.get("x")):
        return int(batch["x"].shape[0])
    try:
        return len(batch)
    except TypeError:
        return 0


class SmokeMeter(Callback):
    """Timing model of the whole fit (`common.StepTimer`: steady-state step time including data-loading waits,
    per-epoch overhead, validation overhead), the loss per step and the peak CUDA memory of training.

    Validation runs inside the epoch loop after the epoch's last `on_train_batch_end`; Matcha's own
    `on_validation_end` (2 syntheses, TensorBoard images, a new val iterator) runs after the callbacks' hook. The
    timer therefore never times validation from hooks; it takes the difference between epochs with and without
    validation. The peak memory is read in `on_train_end`, before Lightning's teardown moves the model to the CPU.
    """

    def __init__(self, warmup: int = 20):
        self.warmup = warmup
        self.timer = StepTimer(warmup)
        self.losses: list[float] = []
        self.peak: dict[str, Any] = {}

    @staticmethod
    def _sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer, pl_module) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.timer.fit_start()

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._sync()
        self.timer.epoch_start()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        self._sync()
        self.timer.batch_start(_batch_size(batch))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._sync()
        self.timer.batch_end()
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is not None:
            self.losses.append(float(loss.detach().float().cpu()))

    def on_validation_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self.timer.validation()

    def on_train_end(self, trainer, pl_module) -> None:
        self._sync()
        self.timer.fit_end()
        if torch.cuda.is_available():
            self.peak = {"peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                         "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = self.timer.summary()
        out.update({
            "loss_first10_mean": _mean(self.losses[:10]),
            "loss_last10_mean": _mean(self.losses[-10:]),
            "loss_per_step": [round(x, 5) for x in self.losses],
        })
        if torch.cuda.is_available():
            out.update(self.peak or {
                "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)})
            out["gpu_name"] = torch.cuda.get_device_name(0)
        return out


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None
