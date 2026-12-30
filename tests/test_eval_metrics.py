"""eval.metrics: per-utterance edit counts (characters, words, syllables), corpus rates, the CER > 0.5 flag."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics as M  # noqa: E402

HAS_JIWER = importlib.util.find_spec("jiwer") is not None


def _lev(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def test_edit_distances_match_a_reference_implementation():
    rng = random.Random(7)
    alphabet = "ab o'g"
    for _ in range(300):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        assert M.string_distance(a, b) == M._lev_np(a, b) == _lev(a, b)
        wa, wb = a.split(), b.split()
        assert M.token_distance(wa, wb) == _lev(wa, wb)


def test_hand_made_counts():
    c = M.utterance_counts("salom dunyo", "salom dunya")
    assert (c["char_errors"], c["ref_chars"], c["word_errors"], c["ref_words"]) == (1, 11, 1, 2)
    assert (c["syl_errors"], c["ref_syls"]) == (1, 4)          # sa·lom·dun·yo vs sa·lom·dun·ya
    assert c["cer"] == pytest.approx(1 / 11) and not c["failure"]
    c = M.utterance_counts("salom dunyo", "salomdunyo")         # a missing space is one character error
    assert c["char_errors"] == 1 and c["word_errors"] == 2
    assert c["syl_errors"] == 0                                 # word boundaries are dropped for SylER
    c = M.utterance_counts("ota ona", "ota ona keldi")
    assert c["word_errors"] == 1 and c["char_errors"] == 6


def test_empty_hypothesis_is_cer_one_and_a_failure():
    c = M.utterance_counts("o'zbek tili", "")
    assert c["char_errors"] == c["ref_chars"] == 11 and c["cer"] == 1.0 and c["failure"]
    assert c["word_errors"] == 2 and c["syl_errors"] == c["ref_syls"]
    assert M.utterance_counts("o'zbek tili", None)["char_errors"] == 11


def test_failure_threshold_is_strictly_above_half():
    assert not M.is_failure(5, 10) and M.is_failure(6, 10) and M.is_failure(1, 1) and not M.is_failure(0, 1)


def test_syllables_use_the_frontend_adapter():
    assert M.syllable_tokens("ota ona")[0] == ["o", "ta", "o", "na"]
    assert M.syllable_tokens("ma'no")[0] == ["ma'", "no"]
    assert M.syllable_tokens("tong")[0] == ["tong"]
    assert M.syllable_tokens("kg")[0] == ["k", "g"]               # no vowel: one token per letter
    toks, fallback = M.syllable_tokens("salom шаҳар")             # characters analyze rejects
    assert toks == ["sa", "lom", "шаҳар"] and fallback == 1


def test_syllable_fallback_never_raises_and_is_counted():
    c = M.utterance_counts("salom", "salom ß")
    assert c["syl_fallback_words"] == 1 and c["syl_errors"] == 1


def test_empty_reference_is_refused():
    with pytest.raises(ValueError):
        M.utterance_counts("", "salom")


def test_corpus_rates_are_sums_not_means():
    rows = [M.utterance_counts("ab", "xy"), M.utterance_counts("abcdefghij", "abcdefghij")]
    r = M.corpus_rates(rows)
    assert r["cer"] == pytest.approx(2 / 12)                    # mean of per-utterance rates would be 0.5
    assert r["failures"] == 1 and r["failure_rate"] == 0.5 and r["utterances"] == 2
    assert r["char_errors"] == 2 and r["ref_chars"] == 12
    empty = M.corpus_rates([])
    assert empty["cer"] == 0.0 and empty["utterances"] == 0


def test_ref_counts_match_utterance_counts():
    ref = "o'zbekiston poytaxti toshkent"
    rc = M.ref_counts(ref)
    c = M.utterance_counts(ref, "x")
    assert rc == {k: c[k] for k in rc}


def test_count_arrays_in_id_order():
    rows = {"b": {"char_errors": 3}, "a": {"char_errors": 1}}
    assert M.count_arrays(rows, ["a", "b"]).tolist() == [1, 3]
    with pytest.raises(KeyError):
        M.count_arrays(rows, ["a", "c"])


@pytest.mark.skipif(not HAS_JIWER, reason="jiwer not installed (envs/eval has jiwer 4.0.0)")
def test_counts_equal_jiwer():
    import jiwer

    rng = random.Random(3)
    words = ["salom", "dunyo", "o'zbek", "tili", "ota", "ona", "kel", "di"]
    refs, hyps = [], []
    for _ in range(200):
        refs.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 8))))
        hyps.append(" ".join(rng.choice(words) for _ in range(rng.randint(0, 8))))
    ours = [M.utterance_counts(r, h) for r, h in zip(refs, hyps)]
    ch = jiwer.process_characters(refs, hyps)
    wo = jiwer.process_words(refs, hyps)
    assert sum(c["char_errors"] for c in ours) == ch.substitutions + ch.deletions + ch.insertions
    assert sum(c["ref_chars"] for c in ours) == ch.hits + ch.substitutions + ch.deletions
    assert sum(c["word_errors"] for c in ours) == wo.substitutions + wo.deletions + wo.insertions
    assert sum(c["ref_words"] for c in ours) == wo.hits + wo.substitutions + wo.deletions
