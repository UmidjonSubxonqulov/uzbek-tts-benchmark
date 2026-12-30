"""Configuration of one RQ2 run (standard library only, so the config-identity tests run without torch).

A run is (init, seed, step budget, output dir) plus two shared files:
- `configs/model_vits_mms_uzb.json`: the VitsConfig of both runs (architecture, dropouts, LayerDrop 0, segment);
- `configs/rq2_train.json`: optimizer, schedule, loss weights, precision, data filters, validation cadence.
`config_hash` covers both (and the batch size / learning rate after command-line changes); it must be equal for
the M3 and the M5 run. Paths, the step budget, the checkpoint cadence, worker counts and the init are not part of
it: the init is the one intended difference (PREREG H2) and is recorded separately with the sha256 of its weights.
The checkpoint cadence is a resume key instead (it defines the PREREG 4 candidate grid of a run), and a training
run's `max_steps` must lie on that grid (`check_step_grid`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from recipes.m3m5_vits import pins
from recipes.m4_matcha.common import REPO_ROOT, RecipeError, canonical_json, sha256_text

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
MODEL_CONFIG = CONFIG_DIR / "model_vits_mms_uzb.json"
TRAIN_CONFIG = CONFIG_DIR / "rq2_train.json"
# D-023: spawn + persistent DataLoader workers; at most 8 train / 2 val workers per run
MAX_WORKERS, MAX_VAL_WORKERS = 8, 2
# ckpt_every: the checkpoint grid is the PREREG 4 candidate set of a run, so a resumed job may not change it
RESUME_KEYS = ("init", "seed", "config_hash", "model_config_sha256", "train_index_sha256", "val_index_sha256",
               "init_weights_sha256", "vocab_sha256", "ckpt_every")


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 2e-4
    adam_beta1: float = 0.8
    adam_beta2: float = 0.99
    adam_epsilon: float = 1e-9
    weight_decay: float = 0.01
    lr_decay: float = 0.999875
    batch_size: int = 64
    fp16: bool = True
    max_grad_norm: float | None = None
    weight_duration: float = 1.0
    weight_kl: float = 1.0
    weight_mel: float = 45.0
    weight_disc: float = 1.0
    weight_gen: float = 1.0
    weight_fmaps: float = 1.0
    min_duration_s: float = 0.9
    max_duration_s: float = 20.5
    max_tokens: int = 1000
    val_every: int = 2000
    val_items: int = 25
    val_batch_size: int = 16
    log_every: int = 50

    def validate(self) -> None:
        if self.batch_size <= 0 or self.learning_rate <= 0 or not 0 < self.lr_decay <= 1:
            raise RecipeError("batch_size, learning_rate must be positive and 0 < lr_decay <= 1")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise RecipeError("max_grad_norm must be positive or null (no clipping)")
        if not 0 < self.min_duration_s < self.max_duration_s or self.max_tokens <= 2:
            raise RecipeError("bad data filters (min_duration_s, max_duration_s, max_tokens)")
        if self.val_every <= 0 or self.val_items < 0 or self.val_batch_size <= 0 or self.log_every <= 0:
            raise RecipeError("val_every, val_batch_size, log_every must be positive and val_items >= 0")


# The finetune-hf-vits defaults (run_vits_finetuning.py + TrainingArguments 4.46.3 + training_config_examples/
# finetune_mms.json) next to ours, for run.json / README.
UPSTREAM_DEFAULTS: dict[str, Any] = {
    "learning_rate": "2e-5 (finetune_mms.json; TrainingArguments default 5e-5)",
    "adam_epsilon": "1e-8", "batch_size": "16 (finetune_mms.json; TrainingArguments default 8)",
    "fp16": "true (finetune_mms.json; default false)", "max_grad_norm": "1.0 on G and D",
    "weight_kl": "1.5", "weight_mel": "35.0", "weight_disc": "3.0",
    "min_duration_s": "1.0 (finetune_mms.json; default 0.0)", "max_duration_s": "20.0",
    "max_tokens": "500 (finetune_mms.json; default 450)", "layerdrop": "0.1 (from the MMS config.json)",
    "val_every": "50 steps on 25 items (finetune_mms.json)",
}


def _strip_comments(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if not k.startswith("_")}


def load_train_config(path: Path = TRAIN_CONFIG, **overrides: Any) -> TrainConfig:
    raw = _strip_comments(json.loads(Path(path).read_text(encoding="utf-8")))
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise RecipeError(f"{Path(path).name}: unknown keys {sorted(unknown)}")
    cfg = TrainConfig(**raw)
    over = {k: v for k, v in overrides.items() if v is not None}
    if over:
        cfg = replace(cfg, **over)
    cfg.validate()
    return cfg


def load_model_config(path: Path = MODEL_CONFIG, **overrides: Any) -> dict[str, Any]:
    """The VitsConfig keyword arguments of both runs (`overrides`: tests only, for a tiny model)."""
    cfg = _strip_comments(json.loads(Path(path).read_text(encoding="utf-8")))
    cfg.update(overrides)
    if cfg.get("vocab_size") != len(pins.MMS_VOCAB):
        raise RecipeError(f"model config vocab_size {cfg.get('vocab_size')} != MMS vocab {len(pins.MMS_VOCAB)}")
    hop = 1
    for r in cfg["upsample_rates"]:
        hop *= int(r)
    if hop != cfg["hop_length"] or cfg["segment_size"] % cfg["hop_length"]:
        raise RecipeError("upsample_rates must multiply to hop_length, and segment_size must be a multiple of it")
    return cfg


def model_config_sha256(model_cfg: dict[str, Any]) -> str:
    return sha256_text(canonical_json({k: v for k, v in model_cfg.items() if k not in pins.CONFIG_META_KEYS}))


@dataclass
class RunPlan:
    init: str                          # "mms" | "scratch": the only intended difference (PREREG H2)
    seed: int
    max_steps: int
    out: Path
    train: TrainConfig
    model_config: dict[str, Any]
    ckpt_every: int = 5000
    keep_full: int = 2                 # newest checkpoints that keep optimizer / RNG state (resumable)
    num_workers: int = 4
    val_workers: int = 2
    train_index: Path = REPO_ROOT / pins.PREP_DIR / "train.jsonl"
    val_index: Path = REPO_ROOT / pins.PREP_DIR / "val.jsonl"
    init_dir: Path | None = None       # default: pins.init_dir(init, seed) under the repo root
    kind: str = "train"
    device: str = "cuda"
    cli_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.init not in pins.INITS:
            raise RecipeError(f"--init must be one of {pins.INITS}, got {self.init!r}")
        if self.max_steps <= 0 or self.ckpt_every <= 0 or self.keep_full < 1:
            raise RecipeError("max_steps and ckpt_every must be positive and keep_full >= 1")
        if not 0 <= self.num_workers <= MAX_WORKERS or not 0 <= self.val_workers <= MAX_VAL_WORKERS:
            raise RecipeError(f"workers: train 0..{MAX_WORKERS}, val 0..{MAX_VAL_WORKERS} (D-023 commit budget)")
        if self.init_dir is None:
            self.init_dir = REPO_ROOT / pins.init_dir(self.init, self.seed)
        self.out = Path(self.out)


def check_step_grid(plan: RunPlan) -> None:
    """A training run ends on its checkpoint grid (PREREG 4: checkpoints at fixed step intervals; `budget` rounds
    `--max-steps` down to a multiple of `--ckpt-every`), so its last checkpoint is a selection candidate too and the
    two RQ2 runs share grid steps when they use the same `--ckpt-every`."""
    if plan.max_steps % plan.ckpt_every:
        raise RecipeError(f"--max-steps {plan.max_steps} is not a multiple of --ckpt-every {plan.ckpt_every} "
                          "(PREREG 4: checkpoints at fixed step intervals; take both from `run budget`)")


def config_hash(plan: RunPlan) -> str:
    """Hash of everything that must be identical between the scratch and the fine-tune run."""
    return sha256_text(canonical_json({"train": asdict(plan.train),
                                       "model": model_config_sha256(plan.model_config)}))


def deviations(plan: RunPlan) -> list[str]:
    """Differences from finetune-hf-vits (defaults and run_vits_finetuning.py behaviour) for run.json / report."""
    t = plan.train
    out = [
        f"hyper-parameters: MMS/VITS pretraining values for both runs (lr {t.learning_rate}, eps {t.adam_epsilon}, "
        f"batch {t.batch_size}, mel {t.weight_mel}, kl {t.weight_kl}, disc {t.weight_disc}, "
        f"max_grad_norm {t.max_grad_norm}) instead of the few-sample fine-tune defaults",
        "layerdrop 0.0 in both init configs (HF MMS config: 0.1)",
        f"data filters: {t.min_duration_s} s < duration < {t.max_duration_s} s, tokens < {t.max_tokens} "
        "(upstream 0/20 s and 450; drops are logged by prepare)",
        "data: our manifests (audio_16k, text = mms_text(text_norm)), features computed in spawned DataLoader "
        "workers with the same STFT/mel code instead of a datasets.map cache",
        "DataLoader: spawn + persistent workers (D-023); epoch order seeded by (seed, epoch); a resumed epoch skips "
        "the batches already trained (upstream restarts the epoch with a new shuffle)",
        "plain torch AMP (autocast fp16 + one GradScaler, update after each optimizer step) instead of accelerate; "
        "same numerics as accelerate's fp16 path",
        "discriminator gradients zeroed before the discriminator backward (upstream zeroes after the step, so the "
        "generator backward's gradients w.r.t. the discriminator leak into the next discriminator update)",
        "per-epoch LR decay applied at every epoch start (accelerate's scheduler wrapper skips it after an fp16 "
        "overflow step), exactly once per epoch across resumes (upstream adds one extra decay per resume)",
        "checkpoints written atomically, every --ckpt-every steps and on SIGTERM; generator weights of every grid "
        f"checkpoint kept, optimizer/RNG state only in the newest {plan.keep_full}; an off-grid SIGTERM checkpoint "
        "is a resume point only (never a selection candidate) and is deleted once superseded",
        f"validation in eval() mode with a fixed seed (upstream validates in train mode) every {plan.train.val_every} "
        "steps AND at every checkpoint step (so the PREREG 4 tie-break has the val loss of the checkpoint's own "
        "step); a validation skipped by a stop is run on resume; val loss averaged over batches; TensorBoard "
        "scalars, two sample syntheses of our own sentences and an alignment image",
        "no telemetry, no hub push, no wandb",
        "scratch init (M3 only; the init is the H2 factor): the original VITS initialisation (models.apply_vits_init:"
        " PyTorch default layers, embeddings N(0, hidden^-0.5), xavier q/k/v, zero stochastic-duration spline "
        "projections, flow conv_post N(0, 1e-3) with zero bias because training puts weight_norm on it) instead of "
        "HF _init_weights alone (upstream has no from-scratch option)",
    ]
    for k, v in sorted(plan.cli_overrides.items()):
        out.append(f"command-line change: {k}={v} (must be the same for both RQ2 runs)")
    return out


def static_facts(plan: RunPlan, *, prep: dict[str, Any], init_info: dict[str, Any]) -> dict[str, Any]:
    """The run.json facts that do not need torch (tests compare them between the two inits)."""
    return {
        "run_id": plan.out.name,
        "kind": plan.kind,
        "model": "vits",
        "rq": "RQ2",
        "track": pins.TRACK[plan.init],
        "init": plan.init,
        "init_dir": str(plan.init_dir),
        "init_weights_sha256": init_info.get("weights_sha256"),
        "init_info": init_info,
        "seed": plan.seed,
        "max_steps": plan.max_steps,
        "ckpt_every": plan.ckpt_every,
        "keep_full": plan.keep_full,
        "num_workers": plan.num_workers,
        "val_workers": plan.val_workers,
        "config_hash": config_hash(plan),
        "config_hash_covers": ["configs/rq2_train.json (+ --batch-size / --lr)", "configs/model_vits_mms_uzb.json"],
        "train_config": asdict(plan.train),
        "model_config": plan.model_config,
        "model_config_sha256": model_config_sha256(plan.model_config),
        "deviations_from_upstream": deviations(plan),
        "upstream_defaults": UPSTREAM_DEFAULTS,
        "train_index": str(plan.train_index),
        "train_index_sha256": prep.get("train_index_sha256"),
        "val_index": str(plan.val_index),
        "val_index_sha256": prep.get("val_index_sha256"),
        "train_items": prep.get("train_items"),
        "train_hours": prep.get("train_hours"),
        "val_items_total": prep.get("val_items"),
        "manifests": prep.get("manifests"),
        "vocab_sha256": pins.MMS_HF_FILES["vocab.json"][1],
        "text_rule": prep.get("text_rule"),
        "finetune_hf_vits_commit": pins.FTVITS_COMMIT,
    }
