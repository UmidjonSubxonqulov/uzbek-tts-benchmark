"""Splits and nested subsets (CONTRACTS 3.2 step 8).

- `test`: `n_test` (200) random filtered items of the official test; the rest is `test_rest`.
- `val`: round(0.02 * n_train) random filtered items of the official dev; the rest is `dev_rest`.
- `train`: the filtered (deduplicated, leakage-free) official train.
- nested subsets: train ids shuffled once; the shortest prefix with >= 2 h is `train_2h`, with >= 10 h `train_10h`.
Every random choice uses numpy's PCG64 seeded with [seed, stream], stream fixed per purpose, over ids sorted first,
so the result depends only on the seed and the set of ids.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

STREAM_TEST, STREAM_VAL, STREAM_SUBSETS, STREAM_LISTEN = 1, 2, 3, 4
SUBSETS = {"train_2h": 2.0, "train_10h": 10.0}     # name -> hours (CONTRACTS 3.2 step 8)
EVAL_FAMILY = ("val", "test", "test_rest", "dev_rest")


def is_train_family(name: str) -> bool:
    return name == "train" or name.startswith("train_")


def rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(stream)])


def pick(ids: Sequence[str], n: int, seed: int, stream: int) -> tuple[list[str], list[str]]:
    """(n randomly chosen ids, the rest), both sorted; all ids when n >= len(ids)."""
    pool = sorted(ids)
    n = max(0, min(int(n), len(pool)))
    perm = rng(seed, stream).permutation(len(pool))
    chosen = {pool[i] for i in perm[:n]}
    return sorted(chosen), sorted(set(pool) - chosen)


def nested_prefixes(durations: Mapping[str, float], seed: int, hours: Sequence[float] = (2.0, 10.0),
                    stream: int = STREAM_SUBSETS) -> dict[float, list[str]]:
    """{h: ids of the shortest prefix of one seeded shuffle with >= h hours} (all ids if the total is smaller)."""
    pool = sorted(durations)
    order = [pool[i] for i in rng(seed, stream).permutation(len(pool))]
    cum = np.cumsum([float(durations[i]) for i in order]) if order else np.zeros(0)
    out: dict[float, list[str]] = {}
    for h in hours:
        need = float(h) * 3600.0
        k = int(np.searchsorted(cum, need - 1e-9, side="left")) + 1 if cum.size and cum[-1] >= need - 1e-9 else len(order)
        out[h] = order[:k]
    return out


def make_splits(train: Mapping[str, float], dev: Sequence[str], test: Sequence[str], seed: int, *, n_test: int = 200,
                val_frac: float = 0.02, subsets: Mapping[str, float] | None = None) -> dict[str, list[str]]:
    """All manifests' id lists. `train` maps filtered train ids to durations; dev/test are filtered ids;
    `subsets` maps nested-subset names to hours (default train_2h: 2, train_10h: 10)."""
    subsets = dict(SUBSETS if subsets is None else subsets)
    test_ids, test_rest = pick(test, n_test, seed, STREAM_TEST)
    n_val = int(round(val_frac * len(train)))
    val_ids, dev_rest = pick(dev, n_val, seed, STREAM_VAL)
    prefixes = nested_prefixes(train, seed, list(subsets.values()))
    out = {"train": sorted(train), "val": val_ids, "test": test_ids, "test_rest": test_rest, "dev_rest": dev_rest}
    for name, h in subsets.items():
        out[name] = prefixes[h]                         # kept in shuffle order (the prefix order)
    return out


def check_splits(splits: Mapping[str, Sequence[str]], records: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Assert the split invariants; returns a summary. Raises AssertionError on any violation.

    - train_2h ⊂ train_10h ⊂ train; val ⊂ dev, test ⊂ test (official), and the base sets are disjoint;
    - every item's official split matches its manifest (train family <- official train, val/dev_rest <- dev,
      test/test_rest <- test);
    - all pieces of one original recording are on one side (never both in the train family and the eval family).
    """
    sets = {k: set(v) for k, v in splits.items()}
    base = ("train", "val", "test", "test_rest", "dev_rest")
    for i, a in enumerate(base):
        for b in base[i + 1:]:
            if a in sets and b in sets:
                assert not (sets[a] & sets[b]), f"{a} and {b} overlap"
    if "train_2h" in sets and "train_10h" in sets:
        assert sets["train_2h"] <= sets["train_10h"], "train_2h is not inside train_10h"
    for k in sets:
        if k != "train" and is_train_family(k):
            assert sets[k] <= sets["train"], f"{k} is not inside train"
    official = {"val": "dev", "dev_rest": "dev", "test": "test", "test_rest": "test"}
    side: dict[str, set[str]] = defaultdict(set)
    for name, ids in sets.items():
        for i in ids:
            rec = records[i]
            exp = "train" if is_train_family(name) else official.get(name)
            if exp is not None:
                assert rec["official_split"] == exp, f"{i} in {name} comes from official {rec['official_split']}"
            side[rec["orig_audio"]].add("train" if is_train_family(name) else "eval")
    crossing = [o for o, s in side.items() if len(s) > 1]
    assert not crossing, f"{len(crossing)} original recordings have pieces in both train and eval manifests"
    return {"originals": len(side), "crossing_originals": 0}
