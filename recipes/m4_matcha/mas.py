"""Monotonic alignment search (MAS) without the compiled Cython extension.

Matcha calls `matcha.utils.monotonic_align.core.maximum_path_c(paths, values, t_xs, t_ys)` (Cython, built from
`matcha/utils/monotonic_align/core.pyx`, MIT, Copyright (c) 2023 Shivam Mehta; the algorithm is from glow-tts) on
CPU at every training step. Building it needs a C compiler, which the cluster may lack (research notes 0/#1).

- `maximum_path_numpy` is an exact port: the same float32 dynamic program, the same strict `<` tie rule in the
  backtrack, vectorised over the batch and the text axis (one Python loop over mel frames). It writes `paths` and
  overwrites `values` in place, like the Cython function.
- `maximum_path_reference` is a line-by-line pure-Python port of `core.pyx` (slow; tests only).

The source file `core.pyx` at commit 289ef5157814b567400e26ed43b4d708d06a5cf6 has sha256
b768c96a6b256831a41599d685d510d2ab384f88239ed30e01748f32d65aab4c.
"""

from __future__ import annotations

import numpy as np


def maximum_path_numpy(paths: np.ndarray, values: np.ndarray, t_xs: np.ndarray, t_ys: np.ndarray,
                       max_neg_val: float = -1e9) -> None:
    """In-place equivalent of Cython `maximum_path_c` for int32 `paths[b, x, y]` and float32 `values[b, x, y]`."""
    if values.dtype != np.float32 or paths.dtype != np.int32:
        raise TypeError("values must be float32 and paths int32 (as in matcha.utils.monotonic_align)")
    b, t_x_max, t_y_max = values.shape
    if b == 0:
        return
    neg = np.float32(max_neg_val)
    t_x = np.asarray(t_xs, dtype=np.int64)
    t_y = np.asarray(t_ys, dtype=np.int64)
    xs = np.arange(t_x_max, dtype=np.int64)[None, :]
    tx_col = t_x[:, None]
    ty_col = t_y[:, None]
    v_prev = np.empty((b, t_x_max), dtype=np.float32)

    # forward pass: value[x, y] = max(value[x, y-1] (x != y), value[x-1, y-1]) + value[x, y]
    for y in range(t_y_max):
        lo = np.maximum(0, tx_col + y - ty_col)
        hi = np.minimum(tx_col, y + 1)
        valid = (xs >= lo) & (xs < hi)
        if not valid.any():
            continue
        if y == 0:
            v_cur = np.full((b, t_x_max), neg, dtype=np.float32)
            v_prev.fill(neg)
            v_prev[:, 0] = np.float32(0.0)
        else:
            prev = values[:, :, y - 1]
            v_cur = np.where(xs == y, neg, prev).astype(np.float32, copy=False)
            v_prev[:, 0] = neg
            v_prev[:, 1:] = prev[:, :-1]
        new = np.maximum(v_cur, v_prev) + values[:, :, y]
        values[:, :, y] = np.where(valid, new, values[:, :, y])

    # backtrack from (t_x - 1, t_y - 1)
    ok = (t_x > 0) & (t_y > 0)
    index = t_x - 1
    rows = np.arange(b)
    for y in range(t_y_max - 1, -1, -1):
        act = rows[ok & (y < t_y)]
        if act.size == 0:
            continue
        idx = index[act]
        paths[act, idx, y] = 1
        if y == 0:
            continue
        movable = idx != 0
        left = values[act, idx, y - 1]
        diag = values[act, np.maximum(idx - 1, 0), y - 1]
        move = movable & ((idx == y) | (left < diag))
        index[act[move]] -= 1


def _maximum_path_each_reference(path, value, t_x, t_y, max_neg_val):
    index = t_x - 1
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[x, y - 1]
            if x == 0:
                if y == 0:
                    v_prev = np.float32(0.0)
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = np.float32(max(v_cur, v_prev) + value[x, y])
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index = index - 1


def maximum_path_reference(paths, values, t_xs, t_ys, max_neg_val=-1e9) -> None:
    """Line-by-line port of `core.pyx` (`maximum_path_each` per batch item). Slow; for tests."""
    neg = np.float32(max_neg_val)
    for i in range(values.shape[0]):
        _maximum_path_each_reference(paths[i], values[i], int(t_xs[i]), int(t_ys[i]), neg)


def maximum_path(value, mask):
    """Drop-in for `matcha.utils.monotonic_align.maximum_path` (torch in, torch out) using the numpy port."""
    import torch

    value = value * mask
    device = value.device
    dtype = value.dtype
    value = value.data.cpu().numpy().astype(np.float32)
    path = np.zeros_like(value).astype(np.int32)
    mask = mask.data.cpu().numpy()
    t_x_max = mask.sum(1)[:, 0].astype(np.int32)
    t_y_max = mask.sum(2)[:, 0].astype(np.int32)
    maximum_path_numpy(path, value, t_x_max, t_y_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)
