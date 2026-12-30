"""Spec Appendix A golden cases for the authors' syllabifier (CONTRACTS 2.3; spec 7.1, Appendix A; D-003, Q1).

Goldens that `bogin_ajratish.py` passes are run against it directly. The two it fails (`tong` letters: no
word-final `ng` merge; `ota-ona`: no hyphen split) are run against the adapter `frontend.syllables.analyze`.
The file itself must stay byte-identical and its doctest must pass.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend.bogin_ajratish import bogin_ajratish, harflarga_ajratish  # noqa: E402
from frontend.syllables import analyze  # noqa: E402

BOGIN_SHA256 = "51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078"

# Appendix A, syllable table (word -> expected syllables)
SYLLABLE_GOLDENS = [
    ("salom", "sa-lom"), ("kitob", "ki-tob"), ("maktab", "mak-tab"), ("oila", "o-i-la"),
    ("o'qituvchi", "o'-qi-tuv-chi"), ("san'at", "san'-at"), ("ma'no", "ma'-no"), ("do'stlar", "do'st-lar"),
    ("transport", "trans-port"), ("stol", "stol"), ("katta", "kat-ta"), ("Toshkent", "tosh-kent"),
    ("singil", "sin-gil"), ("dengiz", "den-giz"), ("ko'ngil", "ko'n-gil"), ("tongda", "tong-da"),
    ("menga", "men-ga"), ("mung'aymoq", "mun-g'ay-moq"), ("ota-ona", "o-ta-o-na"),
]
# Appendix A, letter table (word -> expected letters)
LETTER_GOLDENS = [
    ("tong", ["t", "o", "ng"]),
    ("singil", ["s", "i", "n", "g", "i", "l"]),
    ("o'qituvchi", ["o'", "q", "i", "t", "u", "v", "ch", "i"]),
]
# The two goldens bogin_ajratish.py does not pass (D-003); they are tested at the adapter level.
ADAPTER_SYLLABLES = {"ota-ona"}
ADAPTER_LETTERS = {"tong"}


def test_file_unchanged():
    assert hashlib.sha256((ROOT / "frontend" / "bogin_ajratish.py").read_bytes()).hexdigest() == BOGIN_SHA256


def test_doctest_passes():
    res = subprocess.run([sys.executable, "-m", "doctest", "frontend/bogin_ajratish.py"], cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("word,expected", [g for g in SYLLABLE_GOLDENS if g[0] not in ADAPTER_SYLLABLES])
def test_syllables_direct(word, expected):
    assert "-".join(bogin_ajratish(word)) == expected


@pytest.mark.parametrize("word,expected", [g for g in LETTER_GOLDENS if g[0] not in ADAPTER_LETTERS])
def test_letters_direct(word, expected):
    assert harflarga_ajratish(word) == expected


@pytest.mark.parametrize("word,expected", [g for g in SYLLABLE_GOLDENS if g[0] in ADAPTER_SYLLABLES])
def test_syllables_adapter(word, expected):
    items = analyze(word)
    syllables = [s for it in items for s in it["syllables"]]
    assert "-".join(syllables) == expected


@pytest.mark.parametrize("word,expected", [g for g in LETTER_GOLDENS if g[0] in ADAPTER_LETTERS])
def test_letters_adapter(word, expected):
    (item,) = analyze(word)
    assert item["letters"] == expected


def test_known_failures_still_fail_directly():
    """Documents D-003: the unmodified file does not merge final ng and does not split hyphens."""
    assert harflarga_ajratish("tong") == ["t", "o", "n", "g"]
    assert bogin_ajratish("ota-ona") == ["o", "ta", "-o", "na"]


@pytest.mark.parametrize("word,expected", SYLLABLE_GOLDENS)
def test_every_golden_through_adapter(word, expected):
    syllables = [s for it in analyze(word.lower()) for s in it["syllables"]]
    assert "-".join(syllables) == expected
