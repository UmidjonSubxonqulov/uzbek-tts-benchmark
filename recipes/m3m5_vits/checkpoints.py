"""Checkpoint folders of the RQ2 runs: naming, completeness, resume point, pruning (standard library only).

`<out>/checkpoints/checkpoint-<step>/` (the upstream accelerate layout and names, so vits_notes 2.10 applies):
- `model.safetensors`: generator (VitsModelForPreTraining without the discriminator, training weight norms on);
- `model_1.safetensors`: discriminator (weight norm on);
- `optimizer.pt`, `optimizer_1.pt`, `scheduler.pt`, `scheduler_1.pt`, `scaler.pt`, `rng_state.pt`: resume state;
- `config.json`, `vocab.json`, `tokenizer_config.json`, `special_tokens_map.json`: so synthesis needs nothing else;
- `state.json`: written last; lists every file with its size, says whether the folder can resume a run, and
  whether it lies on the run's checkpoint grid (`on_interval`: step % ckpt_every == 0).

A folder is written as `.checkpoint-<step>.tmp<pid>` and renamed when complete, so a crash never leaves a
half-written `checkpoint-<step>`. `prune` turns all but the newest `keep_full` resumable folders into weights-only
folders (about 145 MB instead of about 1 GB), so every grid step stays synthesizable for the quality-vs-GPU-hours
curve. A checkpoint written off the grid (a SIGTERM / time-limit stop between two grid steps) is a resume point
only: `synthesizable` leaves it out (PREREG 4 selects among checkpoints saved at fixed step intervals, so the
candidate set must not depend on when a job was killed), and `prune` deletes it once `keep_full` newer resumable
folders exist.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
TMP_RE = re.compile(r"^\.checkpoint-\d+\.tmp\d+$")
STATE = "state.json"
WEIGHTS = ("model.safetensors",)
RESUME_ONLY = ("model_1.safetensors", "optimizer.pt", "optimizer_1.pt", "scheduler.pt", "scheduler_1.pt",
               "scaler.pt", "rng_state.pt")
SIDE_FILES = ("config.json", "vocab.json", "tokenizer_config.json", "special_tokens_map.json")


def ckpt_name(step: int) -> str:
    return f"checkpoint-{int(step)}"


def read_state(path: Path) -> dict[str, Any] | None:
    p = Path(path) / STATE
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_complete(path: Path, state: dict[str, Any] | None = None) -> bool:
    """state.json exists and every file it lists exists with the listed size."""
    state = state if state is not None else read_state(path)
    if not state or not isinstance(state.get("files"), dict):
        return False
    for name, size in state["files"].items():
        f = Path(path) / name
        if not f.is_file() or (size is not None and f.stat().st_size != size):
            return False
    return all(w in state["files"] for w in WEIGHTS)


def on_interval(state: dict[str, Any] | None) -> bool:
    """The folder lies on the run's checkpoint grid. `train.Trainer.save` always records `on_interval`; a state
    without the key (none exists on the cluster) counts as on the grid."""
    return bool(state) and state.get("on_interval", True) is not False


def list_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path, dict[str, Any] | None]]:
    """(step, folder, state) of every `checkpoint-<step>` folder, sorted by step (incomplete ones have state None
    or fail `is_complete`)."""
    out = []
    d = Path(ckpt_dir)
    if d.is_dir():
        for p in d.iterdir():
            m = CKPT_RE.match(p.name)
            if m and p.is_dir():
                out.append((int(m.group(1)), p, read_state(p)))
    return sorted(out, key=lambda t: t[0])


def synthesizable(ckpt_dir: Path, *, include_off_interval: bool = False) -> list[tuple[int, Path]]:
    """(step, folder) of the complete checkpoints on the grid: the PREREG 4 candidate set, used by `synth --run` and
    by eval/select.py's `vits` layout. `include_off_interval=True` adds the stop checkpoints (resume points)."""
    return [(s, p) for s, p, st in list_checkpoints(ckpt_dir)
            if is_complete(p, st) and (include_off_interval or on_interval(st))]


def resume_point(ckpt_dir: Path) -> tuple[int, Path] | None:
    """Newest complete folder that still holds the optimizer / RNG state; None: start from the init."""
    best = None
    for step, path, st in list_checkpoints(ckpt_dir):
        if st and st.get("resumable") and is_complete(path, st) and int(st.get("global_step", -1)) == step:
            best = (step, path)
    return best


def clean_tmp(ckpt_dir: Path) -> list[str]:
    """Remove `.checkpoint-*.tmp*` leftovers of a process that died while writing (or while deleting)."""
    removed = []
    d = Path(ckpt_dir)
    if d.is_dir():
        for p in d.iterdir():
            if TMP_RE.match(p.name):
                shutil.rmtree(p, ignore_errors=True)
                removed.append(p.name)
    return removed


def write_state(path: Path, state: dict[str, Any]) -> None:
    from recipes.m4_matcha.common import write_json

    write_json(Path(path) / STATE, state)


def finalize(tmp: Path, final: Path, state: dict[str, Any]) -> Path:
    """Record the files of `tmp` in state.json and rename it to `final` (replacing an older folder of that step)."""
    files = {p.name: p.stat().st_size for p in sorted(Path(tmp).iterdir()) if p.is_file() and p.name != STATE}
    state = {**state, "files": files}
    write_state(tmp, state)
    final = Path(final)
    if final.exists():
        shutil.rmtree(final)
    Path(tmp).rename(final)
    return final


def _delete_folder(path: Path) -> None:
    """Rename to a `.checkpoint-<step>.tmp<pid>` name first (atomic), so a crash half-way leaves a leftover that
    `clean_tmp` removes, never a torn `checkpoint-<step>`."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    path.rename(tmp)
    shutil.rmtree(tmp, ignore_errors=True)


def prune(ckpt_dir: Path, keep_full: int) -> list[str]:
    """All but the newest `keep_full` resumable folders: grid folders lose their resume-only files (weights stay),
    off-grid folders are deleted. Returns the names of the folders changed."""
    full = [(s, p, st) for s, p, st in list_checkpoints(ckpt_dir) if st and st.get("resumable") and is_complete(p, st)]
    pruned = []
    for step, path, st in full[:-keep_full] if keep_full > 0 else full:
        if not on_interval(st):
            _delete_folder(path)
            pruned.append(path.name)
            continue
        files = {k: v for k, v in st["files"].items() if k not in RESUME_ONLY}
        # state.json first (atomic write): a crash before the deletions leaves extra files, never a state.json
        # that lists missing ones (which would drop the folder out of `synthesizable`)
        write_state(path, {**st, "files": files, "resumable": False, "pruned": True})
        for name in RESUME_ONLY:
            (path / name).unlink(missing_ok=True)
        pruned.append(path.name)
    return pruned
