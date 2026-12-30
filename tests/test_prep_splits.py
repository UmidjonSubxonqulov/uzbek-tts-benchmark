"""Filters, duplicates, near-duplicates, splits, nested subsets and leakage checks (CONTRACTS 3.2 steps 6-8)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import filters as F  # noqa: E402
from prep import splits as S  # noqa: E402

SEED = 20261126


def test_segment_reasons_thresholds():
    ok = {"duration": 5.0, "clip_frac": 0.0, "snr_db": 30.0, "asr_cer": 0.05, "text_norm": "salom."}
    assert F.segment_reasons(ok) == []
    assert F.segment_reasons({**ok, "duration": 0.9}) == ["duration_short"]
    assert F.segment_reasons({**ok, "duration": 20.01}) == ["duration_long"]
    assert F.segment_reasons({**ok, "duration": 20.0}) == []
    assert F.segment_reasons({**ok, "clip_frac": 0.0011}) == ["clipping"]
    assert F.segment_reasons({**ok, "snr_db": 14.9}) == ["low_snr"]
    assert F.segment_reasons({**ok, "asr_cer": 0.151}) == ["asr_cer"]
    assert F.segment_reasons({**ok, "asr_cer": None}) == ["asr_missing"]
    assert F.segment_reasons({**ok, "text_norm": " "}) == ["empty_text"]
    cfg = F.FilterConfig(min_snr_db=10.0)
    assert F.segment_reasons({**ok, "snr_db": 12.0}, cfg) == []


def test_exact_duplicates_keep_first_by_id():
    items = [("fz_train_b_0", "salom."), ("fz_train_a_0", "salom."), ("fz_train_c_0", "boshqa."),
             ("fz_train_d_1", "salom.")]
    assert F.exact_duplicates(items) == {"fz_train_b_0": "fz_train_a_0", "fz_train_d_1": "fz_train_a_0"}


def test_char_ngrams_ignore_punctuation():
    assert F.char_ngrams("salom, dunyo.") == F.char_ngrams("salom dunyo!")
    assert F.char_ngrams("abc") == frozenset({"abc"})
    assert F.char_ngrams("") == frozenset()


def _brute(queries, refs, t, n=4):
    out = {}
    for qid, qt in sorted(queries):
        best = None
        for rid, rt in sorted(refs):
            sim = 1.0 if qt == rt else F.jaccard(F.char_ngrams(qt, n), F.char_ngrams(rt, n))
            if sim >= t and (best is None or sim > best[1]):
                best = (rid, sim)
        if best:
            out[qid] = best
    return out


def test_near_duplicates_match_brute_force():
    rng = random.Random(7)
    words = ["ota", "ona", "bola", "kitob", "maktab", "shahar", "katta", "yaxshi", "keldi", "ketdi", "uy", "bog'"]

    def sent():
        return " ".join(rng.choice(words) for _ in range(rng.randint(2, 7))) + "."

    refs = [(f"r{i:03d}", sent()) for i in range(80)]
    queries = []
    for i in range(150):
        if i % 3 == 0:                       # a light edit of a reference
            base = refs[rng.randrange(len(refs))][1]
            queries.append((f"q{i:03d}", base.replace(".", "!") if i % 2 else base[:-1] + " uy."))
        else:
            queries.append((f"q{i:03d}", sent()))
    fast = F.near_duplicate_matches(queries, refs, 0.8)
    slow = _brute(queries, refs, 0.8)
    assert set(fast) == set(slow)
    for q in fast:
        assert fast[q][1] == pytest.approx(slow[q][1], abs=1e-4)


def test_near_duplicate_examples():
    refs = [("t1", "bugun havo juda yaxshi bo'ldi.")]
    q = [("a", "bugun havo juda yaxshi bo'ldi!"), ("b", "bugun havo juda yaxshi bo'ldi-da."),
         ("c", "ertaga yomg'ir yog'adi."), ("d", "bugun havo juda yaxshi bo'ldi.")]
    m = F.near_duplicate_matches(q, refs, 0.8)
    assert set(m) == {"a", "b", "d"} and m["d"] == ("t1", 1.0)


def test_pick_is_deterministic_and_partitions():
    ids = [f"id{i:04d}" for i in range(500)]
    a, rest = S.pick(ids, 200, SEED, S.STREAM_TEST)
    b, _ = S.pick(list(reversed(ids)), 200, SEED, S.STREAM_TEST)
    assert a == b and len(a) == 200 and set(a) | set(rest) == set(ids) and not set(a) & set(rest)
    c, _ = S.pick(ids, 200, SEED + 1, S.STREAM_TEST)
    assert c != a
    assert S.pick(ids[:10], 200, SEED, 1)[0] == sorted(ids[:10])


def test_nested_subsets():
    rng = random.Random(1)
    durations = {f"fz_train_{i:05d}_0": rng.uniform(1, 20) for i in range(4000)}
    pre = S.nested_prefixes(durations, SEED)
    h2, h10 = set(pre[2.0]), set(pre[10.0])
    assert h2 < h10 < set(durations)
    for h, ids in pre.items():
        total = sum(durations[i] for i in ids)
        assert total >= h * 3600
        assert total - durations[ids[-1]] < h * 3600          # shortest such prefix
    assert pre == S.nested_prefixes(dict(reversed(list(durations.items()))), SEED)


def _records(splits):
    recs = {}
    for name, ids in splits.items():
        for i in ids:
            off = {"train": "train", "train_2h": "train", "train_10h": "train", "val": "dev", "dev_rest": "dev",
                   "test": "test", "test_rest": "test"}[name]
            recs[i] = {"official_split": off, "orig_audio": f"{off}/{i.rsplit('_', 1)[0]}.wav"}
    return recs


def test_make_and_check_splits():
    rng = random.Random(2)
    train = {f"fz_train_{i:04d}-0{k}_{j}": rng.uniform(2, 15) for i in range(1500) for k in (1,) for j in (0, 1)}
    dev = [f"fz_dev_{i:04d}-01_0" for i in range(300)]
    test = [f"fz_test_{i:04d}-01_{j}" for i in range(250) for j in (0, 1)]
    sp = S.make_splits(train, dev, test, SEED)
    assert len(sp["test"]) == 200 and len(sp["test_rest"]) == 300
    assert len(sp["val"]) == round(0.02 * len(train)) and len(sp["val"]) + len(sp["dev_rest"]) == 300
    summary = S.check_splits(sp, _records(sp))
    assert summary["crossing_originals"] == 0
    assert sp == S.make_splits(train, list(reversed(dev)), test, SEED)


def test_check_splits_detects_leakage_and_nesting_errors():
    sp = {"train": ["a", "b"], "train_2h": ["a"], "train_10h": ["a", "b"], "val": ["c"], "test": ["d"],
          "test_rest": [], "dev_rest": []}
    recs = {"a": {"official_split": "train", "orig_audio": "o1"}, "b": {"official_split": "train", "orig_audio": "o2"},
            "c": {"official_split": "dev", "orig_audio": "o3"}, "d": {"official_split": "test", "orig_audio": "o4"}}
    S.check_splits(sp, recs)
    # a piece of the same original in train and val
    bad = {**recs, "c": {"official_split": "dev", "orig_audio": "o1"}}
    with pytest.raises(AssertionError, match="original"):
        S.check_splits(sp, bad)
    with pytest.raises(AssertionError, match="train_2h"):
        S.check_splits({**sp, "train_2h": ["a", "b"], "train_10h": ["a"]}, recs)
    with pytest.raises(AssertionError, match="official"):
        S.check_splits({**sp, "train": ["b"], "train_2h": [], "train_10h": ["b"], "val": ["a"]}, recs)
    with pytest.raises(AssertionError, match="overlap"):
        S.check_splits({**sp, "test": ["d", "a"]}, {**recs})
