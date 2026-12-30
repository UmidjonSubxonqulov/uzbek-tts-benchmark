"""eval.textnorm.score_norm: one scoring normalization for references and every judge's output (PREREG 3).

All sentences are our own; none comes from FeruzaSpeech.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import textnorm as TN  # noqa: E402
from eval.textnorm import score_norm, score_norm_with_flags  # noqa: E402
from frontend.normalize import normalize  # noqa: E402
from frontend.translit import cyr2lat  # noqa: E402

RAW = "Ўзбекистон пойтахти — Тошкент, маъно-мазмун 5 та."
SCORED = "o'zbekiston poytaxti toshkent ma'no mazmun beshta"


def test_reference_text_norm_is_scored_without_punctuation_and_hyphens():
    ref = normalize(cyr2lat(RAW))
    assert ref == "o'zbekiston poytaxti— toshkent, ma'no-mazmun beshta."
    assert score_norm(ref) == SCORED


@pytest.mark.parametrize("hyp", [
    "oʻzbekiston poytaxti toshkent maʼno mazmun beshta",            # CORE / LARGE char (U+02BB, U+02BC)
    "o'zbekiston poytaxti toshkent ma'no mazmun beshta",            # GigaAM (ASCII apostrophe, lowercase)
    "O‘zbekiston poytaxti – Toshkent, ma’no-mazmun 5 ta.",          # Whisper-like: cased, punctuated, digits
    "Ўзбекистон пойтахти — Тошкент, маъно-мазмун 5 та.",            # a Cyrillic hypothesis
    "'O'zbekiston' poytaxti, toshkent... ma`no mazmun beshta!",     # quotes at word edges, backtick tutuq
    "  O`zbekiston poytaxti\ttoshkent  ma’no​mazmun beshta ",   # odd whitespace
])
def test_every_judge_style_scores_like_the_reference(hyp):
    assert score_norm(hyp) == SCORED


@pytest.mark.parametrize("variants,expected", [
    (["o'g'il", "oʻgʻil", "o‘g‘il", "o’g’il", "o`g`il", "O'G'IL"], "o'g'il"),
    (["g'alaba", "gʻalaba", "G‘alaba", "g´alaba"], "g'alaba"),
    (["ma'no", "maʼno", "ma’no", "ma`no", "maʹno"], "ma'no"),           # tutuq
    (["mas'uliyat", "masʼuliyat", "mas’uliyat"], "mas'uliyat"),
    (["s'hoq"], "s'hoq"),
])
def test_apostrophe_variants(variants, expected):
    assert {score_norm(v) for v in variants} == {expected}


def test_apostrophes_at_word_edges_are_quotes_and_go():
    assert score_norm("'salom' dedi") == "salom dedi"
    assert score_norm("ʻʼ") == ""
    assert score_norm("o''zbek") == "o'zbek"


def test_cyrillic_hypotheses_and_foreign_cyrillic_letters():
    t, flags = score_norm_with_flags("Қалайсиз, дўстим?")
    assert t == "qalaysiz do'stim" and "cyrillic" in flags
    assert score_norm("ғалаба") == "g'alaba"
    kaz = score_norm("ңә")                                           # Kazakh letters GigaAM can emit
    assert kaz and set(kaz) <= TN.ALPHABET
    assert score_norm("salom дунё") == "salom dunyo"                 # mixed script


@pytest.mark.parametrize("hyp,expected", [
    ("5 ta olma", "beshta olma"),
    ("2026-yil", "ikki ming yigirma oltinchi yil"),
    ("80% o'quvchi", "sakson foiz o'quvchi"),
    ("XX asr", "yigirmanchi asr"),
    ("BBC xabar berdi", "bi bi si xabar berdi"),
    ("bi-bi-si xabar berdi", "bi bi si xabar berdi"),                # a CTC judge hearing the spoken form
])
def test_digits_and_abbreviations_are_read_like_the_reference(hyp, expected):
    assert score_norm(hyp) == expected


def test_hyphens_and_dashes_become_spaces():
    assert score_norm("ota-ona") == "ota ona"
    assert score_norm("ota—ona") == score_norm("ota – ona") == "ota ona"
    assert score_norm("- — –") == ""


def test_empty_inputs():
    assert score_norm("") == score_norm(None) == score_norm("   ") == score_norm("...") == ""


@pytest.mark.parametrize("text", [
    RAW, SCORED, "Salom, Dunyo!", "U 'Yangi kino' dedi.", "COVID-19 ga qarshi", "5-mart kuni", "Facebook'da",
    "qalaysan? — dedi.", "o'zbek tili", "tong otdi", "kg va km", "1995 yilda", "ҳа", "a  b",
])
def test_idempotent(text):
    once = score_norm(text)
    assert score_norm(once) == once
    assert set(once) <= TN.ALPHABET


def test_normalize_error_falls_back_and_is_flagged(monkeypatch):
    def boom(text):
        raise RuntimeError("frontend bug")

    import frontend.normalize as FN

    monkeypatch.setattr(FN, "normalize_with_flags", boom)
    t, flags = score_norm_with_flags("O‘zbek  tili, ota-ona!")
    assert t == "o'zbek tili ota ona"
    assert "normalize_error" in flags


def test_leftover_characters_are_kept_and_flagged(monkeypatch):
    import frontend.normalize as FN

    monkeypatch.setattr(FN, "normalize_with_flags", lambda text: (text.lower(), []))
    t, flags = score_norm_with_flags("salom ß")
    assert t == "salom ß" and "leftover_chars" in flags


def test_provenance_hashes_every_file():
    p = TN.provenance(ROOT)
    assert p["scoring_version"] == TN.SCORING_VERSION
    assert all(v and len(v) == 64 for v in p["files_sha256"].values())
    assert p["files_sha256"]["frontend/bogin_ajratish.py"] == \
        "51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078"


def test_strict_form_is_the_prereg_list_alone():
    from eval.textnorm import score_norm_strict

    assert score_norm_strict(normalize(cyr2lat(RAW))) == SCORED              # references: both forms agree
    assert score_norm_strict("Ўзбекистон пойтахти — Тошкент, маъно-мазмун беш та.") == \
        "o'zbekiston poytaxti toshkent ma'no mazmun besh ta"
    assert score_norm_strict("O‘zbekiston, 5 ta!") == "o'zbekiston 5 ta"     # digits are not expanded
    for cased, strict, primary in [("X", "x", "o'ninchi"), ("MEN", "men", "em e en"), ("b", "b", "be")]:
        assert score_norm_strict(cased) == strict and score_norm(cased) == primary   # no normalize() branches
    assert score_norm_strict("'salom' dedi") == "salom dedi" and score_norm_strict(None) == ""
