"""`--max-steps` for a GPU-hour budget from the VITS smoke.json (standard library only).

The smoke's `common.StepTimer` fields have the meaning documented in recipes/m4_matcha/common.py. The VITS loop
keeps the last partial batch (ceil(train_items / batch) steps per epoch, as Matcha) and validates on `val_items`
items every `val_every_steps` steps and at every checkpoint step (train.py), i.e. on average every

    V = 1 / (1 / val_every_steps + 1 / ckpt_every - 1 / lcm(val_every_steps, ckpt_every))

steps. The smoke subset has about 3 batches per epoch, all prefetched at the epoch start, so its `sec_per_step`
never waits for data; the smoke therefore also times the real DataLoader alone on the full index
(`loader_probe.sec_per_batch`), and the step time used is the larger of the two. The effective seconds per step are

    max(sec_per_step, loader sec_per_batch) + epoch_overhead_s / steps_per_epoch + val_sec_per_item * val_items / V

and `--max-steps` = (hours x 3600 x safety - startup_s) / that, rounded down to a multiple of `--ckpt-every`
(`common.steps_for_budget`). `recipes.m4_matcha.common.smoke_budget_row` delegates `model: vits` smokes to
`vits_budget_row` (integration), so `python -m recipes.m4_matcha.run budget --ckpt-every K` gives the same numbers.
"""

from __future__ import annotations

import math
from typing import Any

from recipes.m4_matcha.common import RecipeError, effective_sec_per_step, steps_for_budget


def val_interval(val_every_steps: int, ckpt_every: int | None) -> float:
    """Mean steps between validations when the loop validates every `val_every_steps` steps and at every
    checkpoint step."""
    if not ckpt_every:
        return float(val_every_steps)
    a, b = int(val_every_steps), int(ckpt_every)
    lcm = a * b // math.gcd(a, b)
    return 1.0 / (1.0 / a + 1.0 / b - 1.0 / lcm)


def vits_budget_row(smoke: dict[str, Any], *, train_items: int | None = None, batch_size: int | None = None,
                    val_items: int | None = None, val_every_steps: int | None = None,
                    ckpt_every: int | None = None) -> dict[str, Any]:
    if smoke.get("model") != "vits":
        raise RecipeError(f"not a VITS smoke.json (model {smoke.get('model')!r})")
    if "step_intervals_timed" not in smoke or not smoke.get("sec_per_step"):
        raise RecipeError("smoke.json has no timing model (sec_per_step / step_intervals_timed)")
    n_train = int(train_items or smoke.get("train_items_full") or 0)
    if n_train <= 0:
        raise RecipeError("the number of training items is unknown (run prepare before smoke, or pass --train-items)")
    bs = int(batch_size or smoke.get("batch_size") or 0)
    if bs <= 0:
        raise RecipeError("batch size unknown")
    notes: list[str] = []
    gpu_sec = float(smoke["sec_per_step"])
    sec = gpu_sec
    probe = smoke.get("loader_probe") or {}
    loader_sec = float(probe["sec_per_batch"]) if probe.get("ok") and probe.get("sec_per_batch") else None
    if loader_sec is None:
        notes.append("no DataLoader probe in the smoke: data loading assumed faster than the step")
    elif loader_sec > gpu_sec:
        sec = loader_sec
        notes.append(f"data-loading bound: the DataLoader delivers a batch every {loader_sec:.3f} s, slower than the "
                     f"{gpu_sec:.3f} s step; more --workers (<= 8, D-023) would help")
    spe = math.ceil(n_train / bs)
    n_val = int(smoke.get("val_items_full") if val_items is None else val_items)
    every = int(val_every_steps or smoke.get("val_every_steps_full") or 0)
    per_item = smoke.get("val_sec_per_item")
    interval: float | None
    if n_val and every:
        if per_item is None:
            raise RecipeError("smoke.json lacks val_sec_per_item (no timed validation)")
        val_s = float(per_item) * n_val
        interval = val_interval(every, ckpt_every)
    else:
        val_s, every, interval = 0.0, None, None
        notes.append("no validation in the real runs")
    epoch_oh = smoke.get("epoch_overhead_s")
    if epoch_oh is None:
        notes.append("no complete epoch without validation was timed: epoch overhead taken as 0")
    if batch_size and smoke.get("batch_size") and int(batch_size) != int(smoke["batch_size"]):
        notes.append("batch size differs from the smoke's: sec_per_step is not rescaled (rerun the smoke)")
    eff = effective_sec_per_step(sec, steps_per_epoch=spe, epoch_overhead_s=float(epoch_oh or 0.0), val_s=val_s,
                                 val_every_steps=interval)
    return {"model": "vits", "init": smoke.get("init"), "sec_per_step": gpu_sec,
            "loader_sec_per_batch": loader_sec, "sec_per_step_used": sec, "train_items": n_train,
            "batch_size": bs, "steps_per_epoch": spe, "epoch_overhead_s": epoch_oh, "val_items": n_val,
            "val_every_steps": every, "ckpt_every": ckpt_every, "val_interval_steps": interval, "val_s": val_s,
            "startup_s": max(0.0, float(smoke.get("startup_s") or 0.0)), "sec_per_step_effective": eff,
            "notes": notes}


def budget(smokes: dict[str, dict[str, Any]], *, hours: float, ckpt_every: int, safety: float = 0.85,
           **row_kw: Any) -> dict[str, Any]:
    """The slowest smoke decides (the two inits share the architecture; MAS time may differ slightly)."""
    if not smokes:
        raise RecipeError("no smoke.json given")
    rows = {name: vits_budget_row(s, ckpt_every=ckpt_every, **row_kw) for name, s in smokes.items()}
    slowest = max(rows, key=lambda n: rows[n]["sec_per_step_effective"])
    eff, startup = rows[slowest]["sec_per_step_effective"], rows[slowest]["startup_s"]
    steps = steps_for_budget(1.0 / eff, hours, ckpt_every, safety, fixed_s=startup)
    return {"hours": hours, "safety": safety, "ckpt_every": ckpt_every, "smokes": rows, "slowest": slowest,
            "slowest_sec_per_step_effective": eff, "max_steps": steps,
            "predicted_gpu_hours": round((startup + steps * eff) / 3600.0, 3)}
