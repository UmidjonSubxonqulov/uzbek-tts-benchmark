"""Sentence/clause units, frontend wrapping and the ASR alphabet (CONTRACTS 1, 3.2 steps 2 and 5).

Example sentences are our own; no FeruzaSpeech text is used.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import textunits as TU  # noqa: E402
from third_party.asr_ctc import normalize as asr_norm  # noqa: E402

_CYR = {"а": "a", "б": "b", "в": "v", "д": "d", "е": "e", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
        "н": "n", "о": "o", "р": "r", "с": "s", "т": "t", "у": "u", "ў": "o'", "ғ": "g'", "ш": "sh", "ч": "ch",
        "ҳ": "h", "қ": "q", "з": "z", "ъ": "'", "ё": "yo", "я": "ya", "г": "g", "п": "p", "х": "x", "ф": "f",
        "ж": "j", "ю": "yu", "э": "e", "ц": "s", "ь": ""}


def fake_cyr2lat(text: str) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        rep = _CYR.get(low, ch)
        out.append(rep.capitalize() if ch != low and rep != ch else rep)
    return "".join(out)


def fake_normalize_with_flags(text: str) -> tuple[str, list[str]]:
    flags = ["unexpanded_digit"] if any(c.isdigit() for c in text) else []
    t = text.replace("«", "").replace("»", "").replace("…", ".").replace(" - ", " — ").lower()
    return " ".join(t.split()), flags


FAKE = TU.TextFns(fake_cyr2lat, fake_normalize_with_flags, "fake")


def test_split_sentences_keeps_marks_and_quotes():
    text = "Бу китоб. Сен келдингми? «Ҳа!» — деди у. Кетдик…"
    assert TU.split_sentences(text) == ["Бу китоб.", "Сен келдингми?", "«Ҳа!» — деди у.", "Кетдик…"]


def test_split_sentences_dialogue_and_lowercase_continuation():
    assert TU.split_sentences("— Ҳа, — деди у. — Кетдик.") == ["— Ҳа, — деди у.", "— Кетдик."]
    assert TU.split_sentences("Мен... билмайман. Сен?") == ["Мен... билмайман.", "Сен?"]
    assert TU.split_sentences("2.5 фоиз ўсди. Яна") == ["2.5 фоиз ўсди.", "Яна"]
    assert TU.split_sentences("А. Навоий ёзган.") == ["А. Навоий ёзган."]
    assert TU.split_sentences("Нима?! Йўқ!!") == ["Нима?!", "Йўқ!!"]
    assert TU.split_sentences("  ") == []
    assert TU.split_sentences("Нуқтасиз гап") == ["Нуқтасиз гап"]


def test_split_clauses():
    # CONTRACTS 3.2 step 2: clauses split at `, ; :` only (the default)
    assert TU.split_clauses("— Ҳа, — деди у, бу — китоб.") == ["— Ҳа,", "— деди у,", "бу — китоб."]
    assert TU.split_clauses("2,5 ва 14:30 ота-она келди; бас.") == ["2,5 ва 14:30 ота-она келди;", "бас."]
    assert TU.split_clauses("Бу - мен.") == ["Бу - мен."]
    assert TU.split_clauses("Бир.") == ["Бир."]


def test_split_clauses_at_dashes_is_opt_in():
    assert TU.split_clauses("— Ҳа, — деди у, бу — китоб.", dashes=True) == ["— Ҳа,", "— деди у,", "бу —", "китоб."]
    assert TU.split_clauses("Бу - мен.", dashes=True) == ["Бу -", "мен."]
    assert TU.split_clauses("ота-она келди.", dashes=True) == ["ота-она келди."]         # a word hyphen never
    rec = TU.process_row_text("Бу — китоб.", "", FAKE)
    assert len(rec["sentences"][0]["clauses"]) == 1
    assert len(TU.process_row_text("Бу — китоб.", "", FAKE, clause_dashes=True)["sentences"][0]["clauses"]) == 2


def test_to_asr_alphabet_apostrophes_and_drops():
    text, dropped = TU.to_asr_alphabet("o'zbek tili, ma'no — bog' ota-ona.")
    assert text == "oʻzbek tili maʼno bogʻ ota ona"
    assert not dropped
    text2, dropped2 = TU.to_asr_alphabet("salom ё dunyo ñ x")
    assert text2 == "salom dunyo x" and dropped2 == {"ё": 1, "ñ": 1}
    # the conversion agrees with the copied ASR normalizer on clean text
    clean = "g'alaba qo'shiq san'at"
    assert TU.to_asr_alphabet(clean)[0] == asr_norm.normalize(clean)[0]


def test_asr_chars_match_the_char_vocab():
    letters = set("abcdefghijklmnopqrstuvwxyz") | {"ʻ", "ʼ"}
    assert set(TU.ASR_CHARS) == letters


def test_process_row_text_units_and_latin():
    raw = "Бу китоб, жуда яхши. Сен ўқидингми?"
    latin = "Bu kitob, juda yaxshi. Sen o'qidingmi?"
    rec = TU.process_row_text(raw, latin, FAKE)
    assert rec["text_lat"] == "Bu kitob, juda yaxshi. Sen o'qidingmi?"
    assert rec["text_norm"] == "bu kitob, juda yaxshi. sen o'qidingmi?"
    assert rec["n_sentences"] == 2 and rec["latin_sentences"] == ["Bu kitob, juda yaxshi.", "Sen o'qidingmi?"]
    s0 = rec["sentences"][0]
    assert [c["norm"] for c in s0["clauses"]] == ["bu kitob,", "juda yaxshi."]
    assert s0["n_words"] == 4 and rec["sentences"][1]["n_words"] == 2
    assert rec["sentences"][1]["clauses"][0]["asr"] == "sen oʻqidingmi"


def test_process_row_text_latin_count_mismatch():
    rec = TU.process_row_text("Бир. Икки.", "Bir ikki.", FAKE)
    assert rec["latin_sentences"] is None and rec["n_sentences_latin"] == 1


def test_units_without_asr_words_are_absorbed():
    # "— " clause and a "123." sentence have no ASR words (digits are dropped by the ASR alphabet)
    rec = TU.process_row_text("Бир, икки. 123. Уч.", "", FAKE)
    assert [s["orig"] for s in rec["sentences"]] == [[0, 1], [2]]
    assert all(c["n_words"] > 0 for s in rec["sentences"] for c in s["clauses"])
    assert rec["sentences"][0]["norm"].endswith("123.")
    assert "unexpanded_digit" in rec["sentences"][0]["flags"]


def test_piece_text_flags_union():
    rec = TU.process_row_text("Бир 5. Икки.", "", FAKE)
    p = TU.piece_texts(rec, [(0, 0), (1, 0)])
    assert p["text_flags"] == ["unexpanded_digit"]


@pytest.mark.skipif(importlib.util.find_spec("frontend.translit") is None
                    or importlib.util.find_spec("frontend.normalize") is None,
                    reason="frontend.translit / frontend.normalize not available yet")
def test_real_frontend_integration():
    try:
        fns = TU.frontend_text_fns()
    except ImportError as err:  # pragma: no cover - depends on the frontend module state
        pytest.skip(f"frontend not importable: {err}")
    rec = TU.process_row_text("Ўзбекистон гўзал. Шаҳар катта.", "", fns)
    assert rec["n_sentences"] == 2
    norm = rec["text_norm"]
    assert norm == norm.lower() and "'" in norm and not any(c.isdigit() for c in norm)
    for s in rec["sentences"]:
        assert s["n_words"] > 0
        for c in s["clauses"]:
            assert set(c["asr"]) <= set(TU.ASR_CHARS) | {" "}
