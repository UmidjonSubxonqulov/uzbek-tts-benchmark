"""Hydra overrides for one Matcha run and the config-hash rules (pure Python; no Hydra needed).

The composed configuration is Matcha's own `configs/train.yaml` at 289ef51 with `experiment=uz_matcha`
(`recipes/m4_matcha/configs/experiment/uz_matcha.yaml`, which selects `data=uz`). The only per-run values are the
ones the official LJSpeech recipe also sets per dataset (filelists, statistics, n_vocab), plus seed, max_steps,
the checkpoint interval and optionally batch size / learning rate (spec 9.1.5). Everything else is upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from recipes.m4_matcha.common import REPO_ROOT, RecipeError
from recipes.m4_matcha.tokens import cleaner_for

DEFAULT_CKPT_EVERY = 5000

# Keys that do not change what is trained: machine paths, the step budget (a run may be extended), the resume
# path, DataLoader process settings. Data identity is checked separately through the filelist sha256 values.
CONFIG_HASH_EXCLUDE = (
    "paths",
    "run_name",
    "ckpt_path",
    "data.train_filelist_path",
    "data.valid_filelist_path",
    "data.num_workers",
    "data.pin_memory",
    "trainer.max_steps",
    "trainer.default_root_dir",
    "callbacks.model_checkpoint.dirpath",
    "callbacks.on_exception_checkpoint.dirpath",
    "logger.tensorboard.save_dir",
    "hydra",
)


def _q(value: str) -> str:
    """Quote a string value for Hydra's override grammar (paths may contain ':' or '=')."""
    if "'" in value or "\\" in value:
        raise RecipeError(f"unsupported character in override value: {value!r}")
    return f"'{value}'"


@dataclass
class TrainPlan:
    variant: str
    subset: str
    seed: int
    max_steps: int
    out_dir: Path
    train_filelist: Path
    val_filelist: Path
    mel_mean: float
    mel_std: float
    n_vocab: int
    run_name: str
    ckpt_every: int = DEFAULT_CKPT_EVERY
    batch_size: int | None = None
    lr: float | None = None
    extra_overrides: list[str] = field(default_factory=list)
    root: Path = REPO_ROOT

    def validate(self) -> None:
        if self.max_steps <= 0:
            raise RecipeError("max_steps must be positive")
        if self.ckpt_every <= 0:
            raise RecipeError("ckpt_every must be positive")
        if self.batch_size is not None and self.batch_size <= 0:
            raise RecipeError("batch_size must be positive")
        if self.lr is not None and not self.lr > 0:
            raise RecipeError("lr must be positive")
        if not self.mel_std > 0:
            raise RecipeError("mel_std must be positive")
        if self.n_vocab < 2:
            raise RecipeError("n_vocab too small")
        for o in self.extra_overrides:
            if "=" not in o:
                raise RecipeError(f"override must be key=value: {o!r}")


def overrides(plan: TrainPlan) -> list[str]:
    plan.validate()
    root = Path(plan.root).resolve().as_posix()
    out = Path(plan.out_dir).resolve().as_posix()
    o = [
        "experiment=uz_matcha",
        f"run_name={plan.run_name}",
        f"seed={int(plan.seed)}",
        f"data.train_filelist_path={_q(Path(plan.train_filelist).resolve().as_posix())}",
        f"data.valid_filelist_path={_q(Path(plan.val_filelist).resolve().as_posix())}",
        f"data.cleaners=[{cleaner_for(plan.variant)}]",
        # 6 decimals, like the statistics in Matcha's configs/data/*.yaml
        f"data.data_statistics.mel_mean={plan.mel_mean:.6f}",
        f"data.data_statistics.mel_std={plan.mel_std:.6f}",
        f"model.n_vocab={int(plan.n_vocab)}",
        f"trainer.max_steps={int(plan.max_steps)}",
        f"callbacks.model_checkpoint.every_n_train_steps={int(plan.ckpt_every)}",
        f"paths.root_dir={_q(root)}",
        f"paths.output_dir={_q(out)}",
        f"paths.work_dir={_q(root)}",
    ]
    if plan.batch_size is not None:
        o.append(f"data.batch_size={int(plan.batch_size)}")
    if plan.lr is not None:
        o.append(f"model.optimizer.lr={plan.lr!r}")
    o.extend(plan.extra_overrides)
    return o


def deviations(plan: TrainPlan) -> list[str]:
    """Human-readable list of hyper-parameter changes against the official LJSpeech recipe (for run.json)."""
    dev = []
    if plan.batch_size is not None and plan.batch_size != 32:
        dev.append(f"data.batch_size={plan.batch_size} (official 32)")
    if plan.lr is not None and plan.lr != 1e-4:
        dev.append(f"model.optimizer.lr={plan.lr} (official 1e-4)")
    dev.extend(f"override {o}" for o in plan.extra_overrides)
    return dev
