"""Model input tokens and vocabularies (CONTRACTS 2.5; spec 7.5). Sentences are our own."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend import g2p  # noqa: E402
from frontend.normalize import PUNCT, normalize  # noqa: E402
from frontend.tokenize import (LETTERS, PAD, SYL_SEP, VARIANTS, WORD_SEP, build_vocab, decode,  # noqa: E402
                               encode, tokens, write_vocabs)


def test_spec_example_variants():
    assert " ".join(tokens("singlim keldi.", "A")) == "s i n g l i m ␣ k e l d i ."
    assert " ".join(tokens("singlim keldi.", "B")) == "s i n g l i m ␣ k e l d i ."
    assert " ".join(tokens("singlim keldi.", "C")) == "s i n g · l i m ␣ k e l · d i ."


def test_digraphs_and_ng():
    assert tokens("o'g'il choy tong", "A") == ["o'", "g'", "i", "l", WORD_SEP, "ch", "o", "y", WORD_SEP,
                                                "t", "o", "ng"]
    assert tokens("o'g'il choy tong", "B") == ["o", "ʁ", "i", "l", WORD_SEP, "tʃ", "ɔ", "j", WORD_SEP,
                                                "t", "ɔ", "ŋ"]


def test_punctuation_then_word_sep():
    toks = tokens("salom, dunyo! qayerga? — dedi.", "A")
    assert toks == ["s", "a", "l", "o", "m", ",", WORD_SEP, "d", "u", "n", "y", "o", "!", WORD_SEP,
                    "q", "a", "y", "e", "r", "g", "a", "?", "—", WORD_SEP, "d", "e", "d", "i", "."]


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_leading_trailing_word_sep_and_no_sep_at_word_edges(variant):
    toks = tokens("ota-ona, bola va kitob o'qituvchi.", variant)
    assert toks[0] != WORD_SEP and toks[-1] != WORD_SEP
    for a, b in zip(toks, toks[1:]):
        assert not (a == WORD_SEP and b == WORD_SEP)
        assert not ({a, b} & {SYL_SEP} and {a, b} & {WORD_SEP})
        assert not (a == SYL_SEP and b in PUNCT)
    assert SYL_SEP not in toks if variant != "C" else SYL_SEP in toks


def test_hyphen_parts_separated_by_word_sep():
    assert tokens("ota-ona", "A") == ["o", "t", "a", WORD_SEP, "o", "n", "a"]
    assert tokens("ota-ona", "C") == ["ɔ", SYL_SEP, "t", "a", WORD_SEP, "ɔ", SYL_SEP, "n", "a"]


def test_c_is_b_plus_syl_sep():
    text = "o'qituvchi ma'naviyat haqida gapirdi, transport."
    assert [t for t in tokens(text, "C") if t != SYL_SEP] == tokens(text, "B")


def test_g2p_options_pass_through():
    assert "ː" in tokens("ma'no", "B", glottal="length")
    assert tokens("kitob", "B", final_devoicing=True)[-1] == "p"


def test_unknown_variant():
    with pytest.raises(ValueError):
        tokens("salom", "D")
    with pytest.raises(ValueError):
        build_vocab("D")


def test_vocab_layout():
    a, b, c = (build_vocab(v) for v in VARIANTS)
    assert a == [PAD, WORD_SEP, *PUNCT, *LETTERS]
    assert b == [PAD, WORD_SEP, *PUNCT, *g2p.PHONES]
    assert c == b + [SYL_SEP]
    for v in (a, b, c):
        assert v[0] == PAD and len(set(v)) == len(v)
    assert build_vocab("A") == build_vocab("A")


def test_encode_decode_round_trip():
    for v in VARIANTS:
        vocab = build_vocab(v)
        toks = tokens(normalize("Men 2026-yilda BMTning 5-sessiyasida gapirdim, — dedi u."), v)
        ids = encode(toks, vocab)
        assert 0 not in ids
        assert decode(ids, vocab) == toks


def test_encode_oov_raises():
    with pytest.raises(KeyError):
        encode(["c"], build_vocab("A"))
    with pytest.raises(KeyError):
        encode([SYL_SEP], build_vocab("B"))


def test_vocab_files_match_build_vocab():
    for v in VARIANTS:
        path = ROOT / "frontend" / f"vocab_{v}.txt"
        assert path.read_text(encoding="utf-8").split("\n")[:-1] == build_vocab(v)


def test_write_vocabs(tmp_path):
    paths = write_vocabs(tmp_path)
    assert [p.name for p in paths] == ["vocab_A.txt", "vocab_B.txt", "vocab_C.txt"]
    assert paths[2].read_bytes().endswith(b"\xc2\xb7\n") and b"\r" not in paths[2].read_bytes()


def test_cli_text():
    res = subprocess.run([sys.executable, "-m", "frontend.tokenize", "--variant", "C", "--text", "singlim keldi."],
                         cwd=ROOT, capture_output=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.decode("utf-8").strip() == "s i n g · l i m ␣ k e l · d i ."
