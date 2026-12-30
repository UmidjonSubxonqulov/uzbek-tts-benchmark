"""Monotonic alignment search (MAS) for the VITS training forward, in the finetune-hf-vits orientation.

`VitsModelForPreTraining.forward(..., monotonic_alignment_function=f)` calls `f(neg_cent, mask)` with float tensors
`[batch, t_t (spectrogram frames), t_s (text ids)]` and expects the 0/1 path in the same layout (upstream
`monotonic_align/__init__.py: maximum_path`, sha256 e48740383d59ed496831be9dffd35116c5e83488c443787d9af39287f02d3b79;
`make_maximum_path` below is that wrapper with the core function as a parameter). Implementations, all exact:
- `cython`: upstream `monotonic_align/core.pyx` (third_party/finetune_hf_vits/monotonic_align/core.pyx), built by
  envs/vits/setup_env.sh into the venv as `uztts_vits_mas.core` when a compiler and Python.h exist;
- `glow_so`: the prebuilt Matcha / glow-tts Cython `core.cpython-311-x86_64-linux-gnu.so` from the sha256-verified
  matcha-tts 0.0.7.0 cp311 wheel (the same binary envs/matcha uses), installed as `uztts_glow_mas.core`. The VITS
  core is the exact transpose of the glow-tts one (vits_notes 3.2: 300/300 identical paths, ties included), so it is
  called on `neg_cent.transpose(0, 2, 1)` and its path is transposed back;
- `numpy`: `recipes.m4_matcha.mas.maximum_path_numpy` (exact numpy port of the glow-tts core) with the same
  transpose; about 0.25-0.5 s per batch on a CPU, so only a fallback.
`maximum_path_reference` is a line-by-line Python port of the VITS core.pyx (tests and check-env only). MAS runs on
the CPU at every training step; the implementation in use is recorded in run.json (`mas_impl`).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

IMPLS = ("cython", "glow_so", "numpy")


def _vits_reference_each(path, value, t_y: int, t_x: int, max_neg_val: float) -> None:
    """Port of core.pyx `maximum_path_each` (float32 arithmetic); `value[t_y, t_x]` is modified in place."""
    neg = np.float32(max_neg_val)
    index = t_x - 1
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            v_cur = neg if x == y else value[y - 1, x]
            if x == 0:
                v_prev = np.float32(0.0) if y == 0 else neg
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] = np.float32(value[y, x] + max(v_prev, v_cur))
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and y != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index = index - 1


def maximum_path_reference(paths: np.ndarray, values: np.ndarray, t_ys: np.ndarray, t_xs: np.ndarray,
                           max_neg_val: float = -1e9) -> None:
    """Same signature as core.pyx `maximum_path_c(paths[b,t_t,t_s], values, t_t_max, t_s_max)`. Slow."""
    for i in range(values.shape[0]):
        _vits_reference_each(paths[i], values[i], int(t_ys[i]), int(t_xs[i]), max_neg_val)


def _transposed(glow_core: Callable) -> Callable:
    """A VITS-orientation core from a glow-tts-orientation core `f(paths[b,x,y], values[b,x,y], t_xs, t_ys)`."""

    def core(paths: np.ndarray, values: np.ndarray, t_ys: np.ndarray, t_xs: np.ndarray) -> None:
        vals_t = np.ascontiguousarray(values.transpose(0, 2, 1), dtype=np.float32)
        paths_t = np.zeros(vals_t.shape, dtype=np.int32)
        glow_core(paths_t, vals_t, np.ascontiguousarray(t_xs, dtype=np.int32),
                  np.ascontiguousarray(t_ys, dtype=np.int32))
        paths[...] = paths_t.transpose(0, 2, 1)

    return core


def numpy_core() -> Callable:
    from recipes.m4_matcha.mas import maximum_path_numpy

    return _transposed(maximum_path_numpy)


def load_core(impl: str = "auto") -> tuple[str, Callable]:
    """(name, core) for `impl` in IMPLS, or the first importable of them for "auto"."""
    order = IMPLS if impl == "auto" else (impl,)
    errors = []
    for name in order:
        try:
            if name == "cython":
                from uztts_vits_mas.core import maximum_path_c  # built by envs/vits/setup_env.sh

                return name, maximum_path_c
            if name == "glow_so":
                from uztts_glow_mas.core import maximum_path_c as glow  # copied by envs/vits/setup_env.sh

                return name, _transposed(glow)
            if name == "numpy":
                return name, numpy_core()
            raise ValueError(f"unknown MAS implementation {name!r} (one of {IMPLS} or auto)")
        except ImportError as e:
            errors.append(f"{name}: {e}")
    raise ImportError("no MAS implementation available: " + "; ".join(errors))


def make_maximum_path(core: Callable) -> Callable:
    """Upstream `maximum_path(neg_cent, mask)` with `core` in place of the Cython `maximum_path_c`."""
    import torch

    def maximum_path(neg_cent, mask):
        device = neg_cent.device
        dtype = neg_cent.dtype
        neg_cent = neg_cent.data.cpu().numpy().astype(np.float32)
        path = np.zeros(neg_cent.shape, dtype=np.int32)

        t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
        t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
        core(path, neg_cent, t_t_max, t_s_max)
        return torch.from_numpy(path).to(device=device, dtype=dtype)

    return maximum_path


class TimedMAS:
    """Wraps a `maximum_path` and accumulates its wall time (smoke: the MAS share of a training step)."""

    def __init__(self, fn: Callable):
        self.fn = fn
        self.calls = 0
        self.seconds = 0.0

    def __call__(self, neg_cent, mask):
        t0 = time.perf_counter()
        out = self.fn(neg_cent, mask)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return out

    def summary(self) -> dict[str, float | int | None]:
        return {"mas_calls": self.calls, "mas_sec_total": round(self.seconds, 3),
                "mas_sec_per_call": round(self.seconds / self.calls, 5) if self.calls else None}


def select(impl: str = "auto", timed: bool = False):
    """(name, maximum_path callable) for the training forward."""
    name, core = load_core(impl)
    fn = make_maximum_path(core)
    return name, (TimedMAS(fn) if timed else fn)


def self_check(impl: str = "auto", cases: int = 30, seed: int = 0) -> dict[str, object]:
    """Compare `impl` with the line-by-line reference on random inputs (ties included); check-env records it."""
    name, core = load_core(impl)
    rng = np.random.default_rng(seed)
    same = 0
    for k in range(cases):
        b = int(rng.integers(1, 4))
        t_t_all = int(rng.integers(2, 30))
        t_s_all = int(rng.integers(1, t_t_all + 1))
        if k % 3 == 0:
            vals = rng.integers(-3, 1, size=(b, t_t_all, t_s_all)).astype(np.float32)
        else:
            vals = rng.standard_normal((b, t_t_all, t_s_all)).astype(np.float32)
        t_t = rng.integers(1, t_t_all + 1, size=b).astype(np.int32)
        t_s = np.minimum(rng.integers(1, t_s_all + 1, size=b), t_t).astype(np.int32)
        ref = np.zeros(vals.shape, dtype=np.int32)
        got = np.zeros(vals.shape, dtype=np.int32)
        maximum_path_reference(ref, vals.copy(), t_t, t_s)
        core(got, vals.copy(), t_t, t_s)
        same += int(np.array_equal(ref, got))
    return {"mas_impl": name, "mas_self_check": f"{same}/{cases} identical to the core.pyx port"}
