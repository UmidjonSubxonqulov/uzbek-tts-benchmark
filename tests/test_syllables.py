"""Sentence-level syllable adapter (CONTRACTS 2.3; spec 7.2, Appendix A). Sentences are our own."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontend.normalize import normalize  # noqa: E402
from frontend.syllables import analyze  # noqa: E402


def words(items):
    return [it for it in items if "word" in it]


def test_spec_example():
    items = analyze("singlim keldi.")
    assert items == [
        {"word": "singlim", "syllables": ["sing", "lim"], "letters": ["s", "i", "n", "g", "l", "i", "m"],
         "syl_letters": [["s", "i", "n", "g"], ["l", "i", "m"]]},
        {"word": "keldi", "syllables": ["kel", "di"], "letters": ["k", "e", "l", "d", "i"],
         "syl_letters": [["k", "e", "l"], ["d", "i"]]},
        {"punct": "."},
    ]


def test_punctuation_items_in_order():
    items = analyze("salom, dunyo! qayerga? — dedi.")
    kinds = [it.get("punct") or it["word"] for it in items]
    assert kinds == ["salom", ",", "dunyo", "!", "qayerga", "?", "—", "dedi", "."]


def test_hyphen_parts_are_separate_words():
    items = analyze("ota-ona keldi")
    assert [it["word"] for it in items] == ["ota", "ona", "keldi"]
    assert [it["syllables"] for it in items[:2]] == [["o", "ta"], ["o", "na"]]


def test_word_final_ng_is_one_letter():
    (it,) = analyze("tong")
    assert it["letters"] == ["t", "o", "ng"] and it["syl_letters"] == [["t", "o", "ng"]]
    (it,) = analyze("ming")
    assert it["letters"] == ["m", "i", "ng"]


def test_word_internal_ng_is_two_letters():
    (it,) = analyze("singil")
    assert it["letters"] == ["s", "i", "n", "g", "i", "l"]
    assert it["syllables"] == ["sin", "gil"]
    (it,) = analyze("tongda")
    assert it["letters"] == ["t", "o", "n", "g", "d", "a"] and it["syllables"] == ["tong", "da"]


def test_final_ng_in_each_hyphen_part():
    items = analyze("tong-tong")
    assert [it["letters"] for it in items] == [["t", "o", "ng"], ["t", "o", "ng"]]


def test_digraphs_and_tutuq():
    (it,) = analyze("o'qituvchi")
    assert it["letters"] == ["o'", "q", "i", "t", "u", "v", "ch", "i"]
    assert it["syllables"] == ["o'", "qi", "tuv", "chi"]
    (it,) = analyze("san'at")
    assert it["syllables"] == ["san'", "at"] and it["syl_letters"] == [["s", "a", "n", "'"], ["a", "t"]]
    (it,) = analyze("g'isht")
    assert it["letters"] == ["g'", "i", "sh", "t"]


def test_word_without_vowel_one_syllable_per_letter():
    (it,) = analyze("kg")
    assert it["syllables"] == ["k", "g"] and it["syl_letters"] == [["k"], ["g"]]
    (it,) = analyze("sh")
    assert it["syllables"] == ["sh"]


def test_apostrophe_variants_unified():
    (it,) = analyze("o‘g‘il")
    assert it["word"] == "o'g'il" and it["letters"] == ["o'", "g'", "i", "l"]


@pytest.mark.parametrize("text", [
    "men ikki ming yigirma to'rtinchi yilning uchinchi mayida samarqandga bordim.",
    "be-em-tening qarori, — dedi u.", "ma'naviyat va ma'rifat, mo'jiza!", "o'n-o'n beshta kitob; xolos.",
    "transport stol spektr", "qayerga? hech qayerga!", "aqsh dollari", "bog' tog' to'g'ri",
])
def test_invariants(text):
    for it in words(analyze(text)):
        assert sum(it["syl_letters"], []) == it["letters"]
        assert "".join(it["syllables"]) == it["word"]
        assert ["".join(g) for g in it["syl_letters"]] == it["syllables"]
        assert "".join(it["letters"]) == it["word"]


@pytest.mark.parametrize("raw", ["Men 2024-yilda BMTning 5-sessiyasida 14:30 da gapirdim.",
                                 "«Salom», dedi u... — Qayerga?!"])
def test_normalize_output_is_accepted(raw):
    items = analyze(normalize(raw))
    assert items and all("word" in it or it["punct"] in (",", ".", "?", "!", ":", ";", "—") for it in items)


@pytest.mark.parametrize("bad", ["salom2", "dunyo«", "a_b", "x/y"])
def test_unexpected_characters_raise(bad):
    with pytest.raises(ValueError):
        analyze(bad)


def test_empty_and_stray_marks():
    assert analyze("") == []
    assert analyze("ota- ona") == [analyze("ota")[0], analyze("ona")[0]]
    assert analyze("' salom") == analyze("salom")
