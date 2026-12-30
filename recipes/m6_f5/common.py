"""Constants and standard-library helpers of the M6 F5-TTS recipe (RQ3-F5).

Standard library only, so it imports on the laptop without torch. The generic helpers (hashing, atomic writes,
run.json sessions, StepTimer, step budgets) are the Track A ones in `recipes.m4_matcha.common` (also stdlib only).
Logs, run.json, export.json and synth.json never contain transcript text (FeruzaSpeech licence): only ids, counts
and hashes.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import (EXIT_TERMINATED, REPO_ROOT, RecipeError, RunJson, StepTimer,  # noqa: F401
                                      atomic_write_text, canonical_json, check_resume_consistency, config_hash,
                                      effective_sec_per_step, git_commit, host_info, iter_jsonl, log, read_json,
                                      sha256_file, sha256_lines, sha256_text, steps_for_budget, utc_now, write_json)

# --------------------------------------------------------------------------------------------- upstream pins

# F5-TTS tag 1.2.0. Its src/ is byte-identical to the PyPI wheel f5_tts-1.2.0-py3-none-any.whl (research notes A.1).
F5_COMMIT = "e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac"
F5_VERSION = "1.2.0"
F5_TARBALL_URL = f"https://codeload.github.com/SWivid/F5-TTS/tar.gz/{F5_COMMIT}"
F5_WHEEL_SHA256 = "214f7f8c3c71ea440eefda0f68d9a2dcaca87026e00e8f9da1e4c6c327ed26f6"  # for the record only
F5_SHA_LIST = Path(__file__).resolve().parent / "f5tts_e37d184.sha256"  # every file of the source tarball
# Files this recipe copies from or mirrors (provenance headers); check-env verifies them in the checkout.
UPSTREAM_SHA256 = {
    "LICENSE": "c70811d1402134de900e811d3eaa349eb60f4d38a8f635b27b1e378c630facd2",
    "src/f5_tts/model/trainer.py": "3fbbfd616eebb662a7c2e200e47008628e297cd6d87d4bcc2a48bb389a50f517",
    "src/f5_tts/model/dataset.py": "7dee4d3169f1e177895ab59d10cc5afe7add86c4036f8703696267ea0e3d16c3",
    "src/f5_tts/model/utils.py": "37bf43bd5206cc0df0af28939bfdb6fe1d72fb222c88acef922f1da6e7dc8cd2",
    "src/f5_tts/model/cfm.py": "8818186a0d5f352e76a7aa77b8a52c744d9b90efd639f04fb1268f2c51737f46",
    "src/f5_tts/infer/utils_infer.py": "13c9f55b3b5a44f0b60ee68ab4d34506829bf7260360bccd960cf0b804a128fd",
    "src/f5_tts/train/finetune_gradio.py": "05d090fb09cec11fc9b9a0632056405e04a8464824871b105897f100e78af675",
    "src/f5_tts/train/finetune_cli.py": "c04786bf9631406fbea26b1b51f469fa6e7ddb9a3607090baa217ef45c23c4ae",
    "src/f5_tts/configs/F5TTS_v1_Base.yaml": "578c69105617922ecee24211954e9a8102c451fec76d67c4fb9baeaa0a2930af",
    "data/Emilia_ZH_EN_pinyin/vocab.txt": "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c",
}

# Weights (fetched by `run.py download` on the cluster login node; never on the laptop).
MODELS_DIR = REPO_ROOT / "models" / "f5"
WEIGHTS: dict[str, dict[str, Any]] = {
    "f5tts_v1_base": {
        "repo": "SWivid/F5-TTS",
        "revision": "84e5a410d9cead4de2f847e7c9369a6440bdfaca",
        "local_dir": ".",  # relative to MODELS_DIR; the file names keep the repo's F5TTS_v1_Base/ folder
        "license": "CC-BY-NC-4.0 (weights; Emilia training data), code MIT",
        "files": {
            "F5TTS_v1_Base/model_1250000.safetensors": {
                "sha256": "670900fd14e6c458b95da6e9ed317cdb20dbaf7a1c02ac06a05475a9d32b6a38", "size": 1348435761},
            "F5TTS_v1_Base/vocab.txt": {
                "sha256": "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c", "size": 13800},
        },
    },
    "vocos_mel_24khz": {
        "repo": "charactr/vocos-mel-24khz",
        "revision": "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21",
        "local_dir": "vocos-mel-24khz",
        "license": "MIT",
        "files": {
            "pytorch_model.bin": {
                "sha256": "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a", "size": 54365991},
            "config.yaml": {
                "sha256": "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc", "size": 461},
        },
    },
}
PRETRAINED_CKPT = MODELS_DIR / "F5TTS_v1_Base" / "model_1250000.safetensors"
BASE_VOCAB = MODELS_DIR / "F5TTS_v1_Base" / "vocab.txt"
VOCOS_DIR = MODELS_DIR / "vocos-mel-24khz"
PRETRAINED_EMA_STEP = 1_250_000  # the `step` buffer stored in the safetensors (research notes #7)
# Licence of everything this recipe derives (fine-tuned checkpoints, synthesized audio): recorded in run.json, in
# every checkpoint's `uztts` dict and in synth.json, for the model cards and the samples page (PLAN section 7).
DERIVED_LICENSE = ("CC-BY-NC-4.0 (derived from the F5-TTS v1 Base weights, attribution SWivid/F5-TTS) + FeruzaSpeech "
                   "terms of use (academic research, non-commercial; docs/licenses/feruzaspeech_terms_2026-11-24.md); "
                   "non-commercial use only. Recipe code MIT.")

# --------------------------------------------------------------------------------------------- model and recipe

VARIANTS = ("A", "Asyl")
VARIANT_DESCRIPTIONS = {
    "A": "characters of text_norm, unchanged",
    "Asyl": "A+·: text_norm with U+00B7 between consecutive syllables inside each word (frontend.syllables)",
}
# configs/F5TTS_v1_Base.yaml `model.mel_spec` and `model.arch` (must match the checkpoint).
MEL = {"target_sample_rate": 24000, "n_mel_channels": 100, "hop_length": 256, "win_length": 1024, "n_fft": 1024,
       "mel_spec_type": "vocos"}
SAMPLE_RATE = MEL["target_sample_rate"]
HOP = MEL["hop_length"]
ARCH = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "text_mask_padding": True,
        "qk_norm": None, "conv_layers": 4, "pe_attn_head": None, "attn_backend": "torch",
        "attn_mask_enabled": False, "checkpoint_activations": False}
# Fine-tune hyper-parameters, identical for A and A+· (README section 4 lists the upstream source of each value).
FINETUNE = {
    "learning_rate": 1e-5,          # finetune_cli / finetune_gradio fine-tune default
    "batch_size_per_gpu": 38400,    # frames; F5TTS_v1_Base.yaml per-GPU batch (Gradio auto setting on 80 GB: ~38k)
    "batch_size_type": "frame",
    "max_samples": 64,              # F5TTS_v1_Base.yaml / finetune_cli
    "grad_accumulation_steps": 1,
    "max_grad_norm": 1.0,
    "warmup_min": 100,              # finetune_gradio: max(num_warmup_updates=100, int(0.05 * n_samples))
    "warmup_frac": 0.05,
    "shuffle_seed": 666,            # upstream resumable_with_seed (batch order of DynamicBatchSampler)
    "precision": "bf16",            # upstream Gradio default fp16; bf16 needs no loss scaling on A100 (deviation)
    "optimizer": "AdamW(lr, fused=True), torch defaults otherwise (betas 0.9/0.999, eps 1e-8, weight_decay 0.01)",
    "scheduler": "LinearLR(1e-8 -> 1) over warmup, then LinearLR(1 -> 1e-8) to max_steps (SequentialLR)",
    "ema_kwargs": {},               # ema_pytorch defaults (beta 0.9999, update_every 10, update_after_step 100)
}
PRECISIONS = ("bf16", "fp16", "fp32")
MAX_WORKERS = 8       # D-023: at most 8 spawned DataLoader workers per process
MAX_VAL_WORKERS = 2
LANE_COMMIT_LIMIT_GIB = 25.0  # D-023: commit budget of one lane (main process + its workers)
DEFAULT_WORKERS = 8   # one batch is ~410 s of audio whose mels are computed in the workers
DEFAULT_CKPT_EVERY = 5000
DEFAULT_LAST_EVERY = 2000
# Inference defaults (f5_tts/infer/utils_infer.py module constants); frozen for H3-F5 before synthesis (D-F5-9).
INFER = {"nfe_step": 32, "cfg_strength": 2.0, "sway_sampling_coef": -1.0, "speed": 1.0, "target_rms": 0.1,
         "ode_method": "euler", "max_total_s": 30.0}
MANIFEST_DIR = "data/manifests"
MANIFESTS = {"train": "feruza_train.jsonl", "val": "feruza_val.jsonl", "test": "feruza_test.jsonl"}
SELECTION_IDS = "data/manifests/selection_val50_ids.txt"
EXPORT_DIR = Path("data") / "processed" / "f5"
SPLIT_SEED = 20261126  # the split seed (CONTRACTS 3.2 step 8), also used for the reference-clip tie-break

_RUN_ID_RE = re.compile(r"^m6_f5_(?P<variant>A|Asyl)_s(?P<seed>\d+)$")
SNAPSHOT_RE = re.compile(r"^step=(\d{8})\.pt$")
LAST_CKPT = "model_last.pt"


def check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise RecipeError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant


def run_id(variant: str, seed: int) -> str:
    """`m6_f5_<variant>_s<seed>` (full FeruzaSpeech train only; PLAN section 4 has one seed per variant)."""
    check_variant(variant)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise RecipeError(f"seed must be a non-negative int, got {seed!r}")
    return f"m6_f5_{variant}_s{seed}"


def parse_run_id(rid: str) -> dict[str, Any] | None:
    m = _RUN_ID_RE.match(rid)
    return {"variant": m["variant"], "seed": int(m["seed"])} if m else None


def warmup_updates(n_train: int) -> int:
    """`max(100, int(0.05 * n_train))` updates (finetune_gradio `calculate_train`)."""
    return max(int(FINETUNE["warmup_min"]), int(int(n_train) * FINETUNE["warmup_frac"]))


def check_workers(n: int, *, val: bool = False) -> int:
    cap = MAX_VAL_WORKERS if val else MAX_WORKERS
    if not isinstance(n, int) or n < 0 or n > cap:
        raise RecipeError(f"{'val ' if val else ''}num_workers must be 0..{cap} (D-023 strict overcommit), got {n!r}")
    return n


def loader_mp_kwargs(num_workers: int) -> dict[str, Any]:
    """D-023: spawned (never forked) and persistent DataLoader workers. A fork re-commits the parent's writable
    memory (several GB for a process holding the 337 M-parameter model, its EMA copy and the optimizer state)
    under the node's vm.overcommit_memory=2; persistent workers are created once per run, not once per epoch."""
    if not num_workers:
        return {}
    return {"multiprocessing_context": "spawn", "persistent_workers": True}


def _status_kib(path: Path, keys: tuple[str, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        k, _, v = line.partition(":")
        if k in keys:
            out[k] = int(v.split()[0])  # "1234 kB"
    return out


def lane_memory(pid: int | None = None, proc: Path = Path("/proc")) -> dict[str, Any]:
    """VmData and VmRSS summed over process `pid` (default: this one) and all its descendants, i.e. one queue
    lane's training process with its spawned DataLoader workers and the multiprocessing resource tracker. VmData
    (private writable data) is what a process charges to the node's Committed_AS under vm.overcommit_memory=2
    (D-023), up to stacks. Linux /proc only; {} elsewhere or when /proc cannot be read."""
    pid = os.getpid() if pid is None else int(pid)
    proc = Path(proc)
    try:
        if not (proc / str(pid) / "status").is_file():
            return {}
        children: dict[int, list[int]] = {}
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:  # "pid (comm) state ppid ...": comm may hold spaces and parentheses
                ppid = int((d / "stat").read_text(encoding="ascii", errors="replace").rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue  # the process ended meanwhile
            children.setdefault(ppid, []).append(int(d.name))
    except OSError:
        return {}
    tree, todo, seen = [], [pid], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        tree.append(p)
        todo.extend(children.get(p, []))
    rows: dict[int, dict[str, int]] = {}
    for p in tree:
        try:
            rows[p] = _status_kib(proc / str(p) / "status", ("VmData", "VmRSS"))
        except (OSError, IndexError, ValueError):
            continue
    if pid not in rows:
        return {}
    gib = 1024.0 ** 2  # kB -> GiB
    return {"n_processes": len(rows),
            "vmdata_gib": round(sum(r.get("VmData", 0) for r in rows.values()) / gib, 3),
            "vmrss_gib": round(sum(r.get("VmRSS", 0) for r in rows.values()) / gib, 3),
            "main_vmdata_gib": round(rows[pid].get("VmData", 0) / gib, 3),
            "max_child_vmdata_gib": round(max([r.get("VmData", 0) for q, r in rows.items() if q != pid] or [0]) / gib,
                                          3)}


def env_lock_sha256(root: Path = REPO_ROOT) -> str | None:
    lock = Path(root) / "envs" / "f5" / "requirements.lock"
    return sha256_file(lock) if lock.is_file() else None


def snapshot_name(update: int) -> str:
    return f"step={int(update):08d}.pt"


def snapshot_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """`step=NNNNNNNN.pt` files (weights only) sorted by update."""
    out = []
    ckpt_dir = Path(ckpt_dir)
    if ckpt_dir.is_dir():
        for p in ckpt_dir.iterdir():
            m = SNAPSHOT_RE.match(p.name)
            if m and p.is_file():
                out.append((int(m.group(1)), p))
    return sorted(out)


def utterance_seed(seed: int, uid: str) -> int:
    """Per-utterance noise seed; the same rule as recipes.m4_matcha.synth.utterance_seed."""
    return int(hashlib.sha256(f"{seed}:{uid}".encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def manifest_path(root: Path, split: str) -> Path:
    if split not in MANIFESTS:
        raise RecipeError(f"split must be one of {tuple(MANIFESTS)}, got {split!r}")
    return Path(root) / MANIFEST_DIR / MANIFESTS[split]


def rel_to(path: Path, root: Path) -> str:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


# --------------------------------------------------------------------------------------------- batching / budget

def frame_len(duration_s: float) -> float:
    """`CustomDataset.get_frame_len`: duration * 24000 / 256 (a float, as upstream)."""
    return float(duration_s) * SAMPLE_RATE / HOP


def dynamic_batches(durations: list[float], frames_threshold: int = FINETUNE["batch_size_per_gpu"],
                    max_samples: int = FINETUNE["max_samples"], drop_residual: bool = False) -> list[list[int]]:
    """Pure-Python copy of `DynamicBatchSampler.__init__` (f5_tts/model/dataset.py at e37d184): items sorted by
    frame length (stable), packed while `frames + len <= threshold` and `len(batch) < max_samples`; an item longer
    than the threshold is dropped. Used for budgets and checks; training uses the upstream class itself."""
    indices = sorted(((i, frame_len(d)) for i, d in enumerate(durations)), key=lambda e: e[1])
    batches: list[list[int]] = []
    batch: list[int] = []
    batch_frames = 0.0
    for idx, flen in indices:
        if batch_frames + flen <= frames_threshold and (max_samples == 0 or len(batch) < max_samples):
            batch.append(idx)
            batch_frames += flen
        else:
            if batch:
                batches.append(batch)
            if flen <= frames_threshold:
                batch, batch_frames = [idx], flen
            else:
                batch, batch_frames = [], 0.0
    if not drop_residual and batch:
        batches.append(batch)
    return batches


def mel_frames(duration_s: float) -> int:
    """Mel frames of one clip as the dataset computes them (vocos mel, center=True): samples // hop + 1."""
    return int(round(float(duration_s) * SAMPLE_RATE)) // HOP + 1


def padded_frames_per_batch(durations: list[float], frames_threshold: int = FINETUNE["batch_size_per_gpu"],
                            max_samples: int = FINETUNE["max_samples"]) -> float | None:
    """Mean padded size (items x longest item, in mel frames) of the frame batches of `durations`: the work of
    one update, which `collate_fn` pads to the longest clip of the batch."""
    batches = dynamic_batches(durations, frames_threshold, max_samples)
    if not batches:
        return None
    return sum(len(b) * max(mel_frames(durations[i]) for i in b) for b in batches) / len(batches)


class FrameStepTimer(StepTimer):
    """`StepTimer` that also records the padded mel frames of each batch (`batch_start(items, frames=...)`).

    With frame batching the item count is not the batch size: the batch with the most items holds the 64 shortest
    clips, a fraction of the frame budget, so StepTimer's `compute_sec_per_step` (timed on the batches of maximal
    item count only) and a plain `sec_per_step` do not carry over from the small smoke subset to the full train set.
    `summary()` adds, over exactly the batches StepTimer times:
    - `mean_padded_frames_timed` and `sec_per_frame`: the interval of `sec_per_step` divided by the padded frames of
      the batch it starts with (compute, logging and any data wait);
    - `compute_sec_per_frame`: batch start -> end (synchronised) per padded frame, over every timed batch.
    Their ratio shows data waits inside the subset; `budget_row` scales `sec_per_frame` to the full set's mean
    padded batch. To first order the DiT's cost is linear in padded frames (its linear layers dominate attention
    at F5's clip lengths)."""

    def batch_start(self, size: int = 0, frames: int = 0) -> None:
        super().batch_start(size)
        self.epochs[-1].setdefault("frames", []).append(int(frames))

    def summary(self) -> dict[str, Any]:
        s = super().summary()
        w = s["warmup_steps_excluded"]
        iv_t, iv_f, c_t, c_f = 0.0, 0, 0.0, 0
        n_iv = 0
        for ep in self.epochs:
            starts, ends, first = ep["starts"], ep["ends"], ep["first_step"]
            frames = ep.get("frames") or [0] * len(starts)
            for k in range(1, len(starts)):  # the same intervals as StepTimer.summary
                if first + k - 1 >= w and (k - 1) not in ep["val_after"]:
                    iv_t += starts[k] - starts[k - 1]
                    iv_f += frames[k - 1]
                    n_iv += 1
            for k, (t0, t1) in enumerate(zip(starts, ends)):
                if first + k >= w:
                    c_t += t1 - t0
                    c_f += frames[k]
        s["mean_padded_frames_timed"] = (iv_f / n_iv) if n_iv and iv_f else None
        s["sec_per_frame"] = (iv_t / iv_f) if iv_f else None
        s["compute_sec_per_frame"] = (c_t / c_f) if c_f else None
        return s


def budget_row(smoke: dict[str, Any], *, ckpt_every: int, last_every: int,
               steps_per_epoch: int | None = None) -> dict[str, Any]:
    """Wall seconds per update of a real run from one F5 smoke.json (FrameStepTimer fields).

    F5 trains without validation. Per update:
    - the step time of a full-set batch: the smoke's `sec_per_frame` x the full export's mean padded frames per
      batch (`padded_frames_per_batch_full`). The 30-minute subset packs into ~5 batches per epoch whose padding
      and partial last batch differ from the full set's ~370; a smoke.json without frame timing falls back to the
      subset's `sec_per_step` (noted);
    - or, if slower, the rate at which the workers supply full-set batches (`loader_probe.sec_per_batch`): with ~5
      batches per epoch the whole subset epoch sits in the prefetch slots, so the subset cannot show a steady-state
      data bottleneck;
    - plus the epoch overhead (a new iterator over persistent workers, the first-batch wait, the last batch) spread
      over the target run's batches per epoch, plus one weights snapshot every `ckpt_every` and one full
      `model_last.pt` every `last_every` updates, timed in the smoke run."""
    if smoke.get("model") != "f5tts_v1_base":
        raise RecipeError(f"not an F5 smoke.json (model {smoke.get('model')!r})")
    if "step_intervals_timed" not in smoke or not smoke.get("sec_per_step"):
        raise RecipeError("smoke.json has no timing model (sec_per_step / step_intervals_timed)")
    spe = int(steps_per_epoch or smoke.get("steps_per_epoch_full") or 0)
    if spe <= 0:
        raise RecipeError("batches per epoch of the full train set unknown: export first (run.py prepare) or pass "
                          "--steps-per-epoch")
    if ckpt_every <= 0 or last_every <= 0:
        raise RecipeError("ckpt_every and last_every must be positive")
    notes: list[str] = []
    epoch_oh = smoke.get("epoch_overhead_s")
    if epoch_oh is None:
        notes.append("no complete epoch was timed: epoch overhead taken as 0")
    snap_s = float(smoke.get("save_snapshot_s") or 0.0)
    last_s = float(smoke.get("save_last_s") or 0.0)
    if not smoke.get("save_snapshot_s") or not smoke.get("save_last_s"):
        notes.append("checkpoint save times missing: not charged")
    sec_subset = float(smoke["sec_per_step"])
    spf, pf_full = smoke.get("sec_per_frame"), smoke.get("padded_frames_per_batch_full")
    if spf and pf_full:
        sec_compute = float(spf) * float(pf_full)
        basis = "sec_per_frame x padded_frames_per_batch_full"
    else:
        sec_compute = sec_subset
        basis = "sec_per_step of the smoke subset (unscaled)"
        notes.append("no frame timing in smoke.json: the subset's sec_per_step is used unscaled")
    loader_s = (smoke.get("loader_probe") or {}).get("sec_per_batch")
    sec = sec_compute
    if loader_s is None:
        notes.append("no loader probe: a steady-state data bottleneck of the full set is not checked")
    elif float(loader_s) > sec_compute:
        sec = float(loader_s)
        basis = "loader_probe.sec_per_batch (data-bound)"
        notes.append(f"DATA-BOUND: the workers supply a full-set batch every {float(loader_s):.3f} s, the GPU step "
                     f"takes {sec_compute:.3f} s; workers are at the D-023 maximum, report it")
    eff = effective_sec_per_step(sec, steps_per_epoch=spe, epoch_overhead_s=float(epoch_oh or 0.0))
    eff += snap_s / ckpt_every + last_s / last_every
    mem = smoke.get("lane_memory") or {}
    lane_gib = mem.get("peak_vmdata_gib")
    if lane_gib is not None and float(lane_gib) > LANE_COMMIT_LIMIT_GIB:
        notes.append(f"lane VmData {lane_gib} GiB exceeds the D-023 lane budget of {LANE_COMMIT_LIMIT_GIB} GiB")
    return {"model": smoke["model"], "variant": smoke.get("variant"), "sec_per_step": sec,
            "sec_per_step_basis": basis, "sec_per_step_subset": sec_subset,
            "sec_per_step_full_compute": sec_compute, "loader_sec_per_batch": loader_s,
            "sec_per_frame": spf, "padded_frames_per_batch_full": pf_full,
            "padded_frames_per_batch_subset": smoke.get("mean_padded_frames_timed"),
            "steps_per_epoch": spe, "epoch_overhead_s": epoch_oh, "save_snapshot_s": snap_s,
            "save_last_s": last_s, "ckpt_every": ckpt_every, "last_every": last_every,
            "startup_s": max(0.0, float(smoke.get("startup_s") or 0.0)), "sec_per_step_effective": eff,
            "lane_vmdata_gib": lane_gib, "notes": notes}


def plan_budget(smokes: dict[str, dict[str, Any]], *, hours: float, ckpt_every: int, last_every: int,
                safety: float = 0.85, steps_per_epoch: dict[str, int] | None = None) -> dict[str, Any]:
    """`--max-steps` for both variants: the slowest smoke decides (one step count per contrast, PLAN section 4)."""
    if not smokes:
        raise RecipeError("no smoke.json given")
    rows = {k: budget_row(s, ckpt_every=ckpt_every, last_every=last_every,
                          steps_per_epoch=(steps_per_epoch or {}).get(k)) for k, s in smokes.items()}
    slowest = max(rows, key=lambda k: rows[k]["sec_per_step_effective"])
    eff, startup = rows[slowest]["sec_per_step_effective"], rows[slowest]["startup_s"]
    steps = steps_for_budget(1.0 / eff, hours, ckpt_every, safety, fixed_s=startup)
    return {"hours": hours, "safety": safety, "ckpt_every": ckpt_every, "last_every": last_every, "smokes": rows,
            "slowest": slowest, "slowest_sec_per_step_effective": eff, "max_steps": steps,
            "predicted_gpu_hours": round((startup + steps * eff) / 3600.0, 3),
            "epochs_at_max_steps": round(steps / rows[slowest]["steps_per_epoch"], 2),
            "lane_vmdata_gib": {k: r["lane_vmdata_gib"] for k, r in rows.items()},
            "lane_commit_limit_gib": LANE_COMMIT_LIMIT_GIB}


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
