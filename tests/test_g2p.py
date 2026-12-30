"""Rule-based G2P (CONTRACTS 2.4; spec 7.4, Appendix B). Words are our own examples."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontend.g2p import LENGTH, LETTER2PHONE, PHONES, syllable_phones, word_phones  # noqa: E402
from frontend.syllables import analyze  # noqa: E402
from frontend.tokenize import LETTERS  # noqa: E402

APPENDIX_B = {
    "a": "a", "b": "b", "d": "d", "e": "e", "f": "f", "g": "g", "h": "h", "i": "i", "j": "dʒ", "k": "k",
    "l": "l", "m": "m", "n": "n", "o": "ɔ", "p": "p", "q": "q", "r": "r", "s": "s", "t": "t", "u": "u",
    "v": "v", "x": "χ", "y": "j", "z": "z", "o'": "o", "g'": "ʁ", "sh": "ʃ", "ch": "tʃ", "ng": "ŋ", "'": "ʔ",
}


def phones(word, **kw):
    (it,) = analyze(word)
    return word_phones(it["letters"], **kw)


def test_appendix_b_table():
    assert LETTER2PHONE == APPENDIX_B


def test_inventory():
    assert PHONES == tuple(dict.fromkeys(APPENDIX_B.values())) + (LENGTH,)
    assert len(set(PHONES)) == len(PHONES)
    assert "dʒ" in PHONES and "tʃ" in PHONES


def test_every_letter_maps():
    assert set(LETTERS) == set(LETTER2PHONE)


@pytest.mark.parametrize("word,expected", [
    ("tong", ["t", "ɔ", "ŋ"]), ("ming", ["m", "i", "ŋ"]),
    ("singil", ["s", "i", "n", "g", "i", "l"]), ("menga", ["m", "e", "n", "g", "a"]),
    ("tongda", ["t", "ɔ", "n", "g", "d", "a"]),
    ("o'g'il", ["o", "ʁ", "i", "l"]), ("choy", ["tʃ", "ɔ", "j"]), ("jo'ja", ["dʒ", "o", "dʒ", "a"]),
    ("shaxs", ["ʃ", "a", "χ", "s"]), ("ma'no", ["m", "a", "ʔ", "n", "ɔ"]), ("hovli", ["h", "ɔ", "v", "l", "i"]),
])
def test_word_phones(word, expected):
    assert phones(word) == expected


def test_raw_bogin_letters_merge_final_ng():
    assert word_phones(["t", "o", "n", "g"]) == ["t", "ɔ", "ŋ"]
    assert word_phones(["s", "i", "n", "g", "i", "l"]) == ["s", "i", "n", "g", "i", "l"]


def test_multichar_symbols_are_single_tokens():
    out = phones("chiroyli")
    assert out[0] == "tʃ" and len(out) == 7


def test_glottal_default_and_custom():
    assert phones("san'at") == ["s", "a", "n", "ʔ", "a", "t"]
    assert phones("ma'no", glottal="ʔ") == ["m", "a", "ʔ", "n", "ɔ"]
    assert phones("ma'no", glottal="") == ["m", "a", "n", "ɔ"]


def test_glottal_length():
    assert phones("ma'no", glottal="length") == ["m", "a", LENGTH, "n", "ɔ"]
    assert phones("e'lon", glottal="length") == ["e", LENGTH, "l", "ɔ", "n"]
    assert phones("san'at", glottal="length") == ["s", "a", "n", "a", "t"]     # no vowel before the tutuq


@pytest.mark.parametrize("glottal", ["ʔ", "length", "", "Q"])
def test_s_h_separator_is_not_a_tutuq(glottal):
    """IMLO 17: the apostrophe in Is'hoq only keeps s + h apart from the digraph sh; it is not pronounced."""
    assert phones("is'hoq", glottal=glottal) == ["i", "s", "h", "ɔ", "q"]
    assert phones("mus'haf", glottal=glottal) == ["m", "u", "s", "h", "a", "f"]
    (it,) = analyze("is'hoq")
    assert it["letters"] == ["i", "s", "'", "h", "o", "q"]            # variant A keeps the separator letter
    assert syllable_phones(it, glottal=glottal) == [["i", "s"], ["h", "ɔ", "q"]]
    assert phones("san'at", glottal=glottal)[:3] == ["s", "a", "n"]   # a real tutuq after another consonant


def test_s_h_separator_tokens():
    from frontend.tokenize import tokens

    assert tokens("is'hoq", "A") == ["i", "s", "'", "h", "o", "q"]
    assert tokens("is'hoq", "B") == ["i", "s", "h", "ɔ", "q"]
    assert tokens("is'hoq", "C") == ["i", "s", "·", "h", "ɔ", "q"]
    assert tokens("ma'no", "B") == ["m", "a", "ʔ", "n", "ɔ"]


def test_final_devoicing():
    assert phones("kitob") == ["k", "i", "t", "ɔ", "b"]
    assert phones("kitob", final_devoicing=True) == ["k", "i", "t", "ɔ", "p"]
    assert phones("ozod", final_devoicing=True)[-1] == "t"
    assert phones("barg", final_devoicing=True)[-1] == "k"
    assert phones("tog'", final_devoicing=True)[-1] == "χ"
    assert phones("suv", final_devoicing=True)[-1] == "v"
    assert phones("kitobim", final_devoicing=True)[3] == "ɔ" and phones("kitobim", final_devoicing=True)[4] == "b"


def test_syllable_phones_boundaries():
    (it,) = analyze("singlim")
    assert syllable_phones(it) == [["s", "i", "n", "g"], ["l", "i", "m"]]
    (it,) = analyze("o'qituvchi")
    assert syllable_phones(it) == [["o"], ["q", "i"], ["t", "u", "v"], ["tʃ", "i"]]
    (it,) = analyze("san'at")
    assert syllable_phones(it) == [["s", "a", "n", "ʔ"], ["a", "t"]]
    assert syllable_phones(it, glottal="length") == [["s", "a", "n"], ["a", "t"]]
    (it,) = analyze("kitob")
    assert syllable_phones(it, final_devoicing=True) == [["k", "i"], ["t", "ɔ", "p"]]


@pytest.mark.parametrize("word", ["tong", "o'qituvchi", "ma'naviyat", "transport", "kg", "chiroyli"])
def test_syllable_phones_flatten_to_word_phones(word):
    (it,) = analyze(word)
    for kw in ({}, {"glottal": "length"}, {"final_devoicing": True}):
        assert sum(syllable_phones(it, **kw), []) == word_phones(it["letters"], **kw)


def test_unknown_letter_raises():
    with pytest.raises(KeyError):
        word_phones(["c"])
