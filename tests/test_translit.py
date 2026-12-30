"""Cyrillic <-> Latin transliteration (CONTRACTS 2.1; spec Appendix C; docs/research/frontend_notes.md 2).

Cases T1-T60 are the tagged cases of frontend_notes 2.12 (IMLO = 1995 spelling rules, KUN-* = R. Jomonov's
articles, J = our judgement). Example words and sentences are our own or from those sources, not FeruzaSpeech.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontend.translit import cyr2lat, lat2cyr  # noqa: E402

CYR2LAT = [
    ("ер", "yer"), ("Европа", "Yevropa"), ("етти", "yetti"), ("поезд", "poyezd"), ("қаерда", "qayerda"),
    ("Мирзиёев", "Mirziyoyev"), ("телефон", "telefon"), ("Йенс", "Yens"), ("эди Энди", "edi Endi"),
    ("ателье", "atelye"), ("премьер", "premyer"), ("Вьетнам", "Vyetnam"), ("мебель", "mebel"),
    ("компьютер", "kompyuter"), ("бульон", "bulyon"), ("Васильев", "Vasilyev"), ("объект", "obyekt"),
    ("подъезд", "podyezd"), ("съезд", "syezd"), ("адъютант", "adyutant"), ("маъно", "ma'no"),
    ("санъат", "san'at"), ("қатъий", "qat'iy"), ("маъюс", "ma'yus"), ("меъёр", "me'yor"),
    ("мўъжиза", "mo'jiza"), ("Коммерсантъ", "Kommersant"), ("Исҳоқ", "Is'hoq"), ("цирк", "sirk"),
    ("абзац", "abzas"), ("акция", "aksiya"), ("концерт", "konsert"), ("доцент", "dotsent"),
    ("конституция", "konstitutsiya"), ("радиостанция", "radiostansiya"), ("унтер-офицер", "unter-ofitser"),
    ("пицца", "pitsa"), ("сценарий", "senariy"), ("антициклон", "antisiklon"), ("Франция", "Fransiya"),
    ("Швейцария", "Shveysariya"), ("Донецк", "Donetsk"), ("дунё тайёр актёр", "dunyo tayyor aktyor"),
    ("ўғил", "o'g'il"), ("сентябрь октябрда ноябрь", "sentabr oktabrda noyabr"),
    ("Шаҳар ШАҲАР", "Shahar SHAHAR"), ("АҚШ АҚШнинг", "AQSH AQSHning"), ("Ёшлар ЁШЛАР Ё", "Yoshlar YOSHLAR Yo"),
    ("ЮНЕСКО", "YUNESKO"), ("ёмғир-ей келди-ей қўй-е", "yomg'ir-ey keldi-yey qo'y-e"),
    ("етар-етмас", "yetar-yetmas"), ("энди-енди", "endi-endi"), ("Eнди", "Endi"), ("Росcия", "Rossiya"),
    ("бӯлди Ӯзбекистон", "bo'ldi O'zbekiston"), ("ӽам Тоҷикистон", "ham Tojikiston"),
    ("Навальный", "Navalniy"), ("Хрущёв", "Xrushchyov"),
    ("Facebookда 5-синф «Салом»,", "Facebookda 5-sinf «Salom»,"), ("манбаъ", "manba'"),
]

EXTRA = [
    ("Тoқаев", "Toqayev"),             # Latin o inside a Cyrillic word
    ("кun.uz", "kun.uz"),              # Cyrillic к inside a Latin word
    ("BBCнинг", "BBCning"),            # a Latin abbreviation with a Cyrillic suffix is left alone
    ("Ельцин", "Yelsin"),              # ь is transparent for ц
    ("ЕИ ЎФФ", "YEI O'FF"),
    ("Ш. Рашидов", "Sh. Rashidov"),
    ("ОБЪЕКТ", "OBYEKT"),
    ("эҳтиëж", "ehtiyoj"),            # Latin ë inside a Cyrillic word
    ("ИИ ХХ асрда", "II XX asrda"),
    ("ЎзА", "O'zA"),
    ("эс-ес", "es-es"),
    ("Мўминов", "Mo'minov"),
    ("Ғарб ҒАРБ", "G'arb G'ARB"),
    ("ЧЕМПИОН Чемпион", "CHEMPION Chempion"),
    ("щука", "shchuka"),
    ("сентябрдан", "sentabrdan"),
]


@pytest.mark.parametrize("cyr,lat", CYR2LAT + EXTRA)
def test_cyr2lat(cyr, lat):
    assert cyr2lat(cyr) == lat


def test_pass_through_latin_digits_punctuation_whitespace():
    s = "Salom, dunyo! 2026-yil 14:30 — «test» (a) [b]\t\nfoo-bar 5%"
    assert cyr2lat(s) == s


def test_whitespace_and_punctuation_preserved_around_cyrillic():
    assert cyr2lat("Салом,  дунё!\n— Ҳа.") == "Salom,  dunyo!\n— Ha."


def test_nfc_decomposed_input():
    decomposed = unicodedata.normalize("NFD", "йўл ёз")
    assert decomposed != "йўл ёз"
    assert cyr2lat(decomposed) == "yo'l yoz"


def test_stress_mark_removed():
    assert cyr2lat("мука́") == "muka"


def test_output_apostrophe_is_ascii():
    out = cyr2lat("ўғил маъно Ғўза")
    assert "'" in out and not any(c in out for c in "ʻʼ‘’")


def test_no_cyrillic_left_for_uzbek_letters():
    alphabet = "абвгдеёжзийклмнопрстуфхцчшъьэюяўқғҳ"
    out = cyr2lat(alphabet + " " + alphabet.upper())
    assert not any("Ѐ" <= c <= "ӿ" for c in out)


LAT2CYR = [
    ("Yevropa", "Европа"), ("ekran", "экран"), ("poema", "поэма"), ("poyezd", "поезд"), ("Is'hoq", "Исҳоқ"),
    ("o'g'il", "ўғил"), ("ma'no", "маъно"), ("tong", "тонг"), ("tayyor", "тайёр"), ("ketsa", "кетса"),
    ("shahar", "шаҳар"), ("yo'l", "йўл"), ("obyekt", "обьект"), ("e'lon", "эълон"), ("ya'ni", "яъни"),
    ("salom, dunyo!", "салом, дунё!"), ("SHAHAR", "ШАҲАР"), ("singlim keldi.", "синглим келди."),
    ("chiroyli", "чиройли"), ("ming", "минг"), ("premyer", "премьер"),
]


@pytest.mark.parametrize("lat,cyr", LAT2CYR)
def test_lat2cyr(lat, cyr):
    assert lat2cyr(lat) == cyr


def test_lat2cyr_quote_apostrophe_passes_through():
    assert lat2cyr("'salom'") == "'салом'"


@pytest.mark.parametrize("word", ["o'g'il", "ma'no", "san'at", "tayyor", "shahar", "chiroyli", "Is'hoq",
                                  "yaxshi", "qayerda", "yetti", "dunyo", "kitob", "Toshkent"])
def test_round_trip_regular_words(word):
    assert cyr2lat(lat2cyr(word)) == word
