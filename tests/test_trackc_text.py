"""recipes/trackc/text.py (`check-text`): counts-only checks for MMS, OmniVoice and F5-uz, the D5 OOV decision, and
the frozen TTS-Eval v1 inventory (counts only; no text is printed). Sentences are our own."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m3m5_vits import text as VT  # noqa: E402
from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.m6_f5 import text as FT  # noqa: E402
from recipes.trackc import pins  # noqa: E402
from recipes.trackc import run as R  # noqa: E402
from recipes.trackc import text as T  # noqa: E402

OWN = [("a1", "salom, dunyo."), ("a2", "'kitob' o'qidim."), ("a3", "ota-ona keldi — xursand!"),
       ("a4", "ertaga yomg'ir yog'adimi?")]
TTS_EVAL = ROOT / "data" / "tts_eval" / "tts_eval_v1.jsonl"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "OMP_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)


def _jsonl(path: Path, items) -> Path:
    path.write_text("".join(json.dumps({"id": u, "text_norm": t}, ensure_ascii=False) + "\n" for u, t in items),
                    encoding="utf-8")
    return path


def test_mms_check_counts_a_word_edge_apostrophe(tmp_path, capsys):
    res = T.check_mms(OWN)
    assert res["n_items"] == 4 and res["items_with_oov"] == 1 and res["oov_ids"] == ["a2"]
    assert res["oov_chars"] == {"'": 2} and res["oov_codepoints"] == {"'": "U+0027"}   # two quote marks in a2
    assert res["dropped_marks"] == {",": 1, ".": 2, "-": 1, "!": 1, "?": 1} and res["suggested_oov"] == "drop"
    for uid, text in OWN:                                    # the same verdict as the VITS recipe's own check
        assert bool(VT.check(text).bad_chars) == (uid in res["oov_ids"])
    one = T.check_mms([("b1", "salom kitob' dunyo.")])
    assert one["items_with_oov"] == 1 and one["oov_chars"] == {"'": 1}
    clean = T.check_mms([OWN[0], OWN[2]])
    assert clean["items_with_oov"] == 0 and clean["suggested_oov"] == "error"
    texts = _jsonl(tmp_path / "own.jsonl", OWN)
    rc = R.main(["check-text", "--system", "trackc_mms_zeroshot", "--texts", str(texts), "--write",
                 str(tmp_path / "c.json")])
    assert rc == 0
    out = capsys.readouterr().out + (tmp_path / "c.json").read_text(encoding="utf-8")
    for _, text in OWN:
        for word in text.replace(",", " ").replace(".", " ").split():
            if len(word) > 3:
                assert word not in out                        # ids, characters and counts only


def test_omnivoice_inventory_and_round_trip():
    res = T.check_omnivoice([*OWN, ("f1", "salom dunyö."), ("f2", "салом.")])
    assert res["items_outside_inventory"] == 2 and res["outside_ids"] == ["f1", "f2"]
    assert res["outside_chars"]["ö"] == 1 and res["outside_codepoints"]["ö"] == "U+00F6"
    assert res["tokenizer_round_trip"] is None

    class ByteTok:
        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            return list(text.encode("utf-8"))

        def decode(self, ids):
            return bytes(ids).decode("utf-8").replace("—", "-")   # a lossy tokenizer for the test

    rt = T.check_omnivoice(OWN, ByteTok())["tokenizer_round_trip"]
    assert rt == {"checked": 4, "mismatches": 1, "mismatch_ids": ["a3"]}


def _vocab(path: Path, tokens, newline: str) -> Path:
    path.write_bytes("".join(t + newline for t in tokens).encode("utf-8"))
    return path


def test_f5uz_vocab_equality_and_item_errors(tmp_path):
    tokens = [" ", *"abcdefghijklmnopqrstuvwxyz", "'", "-", ",", ".", "?", "!", ":", ";", "—", "·"]
    crlf = _vocab(tmp_path / "model_vocab.txt", tokens, "\r\n")
    lf = _vocab(tmp_path / "processed_vocab.txt", tokens, "\n")
    res = T.check_f5uz(OWN, crlf, lf)
    assert res["vocab_processed_equal"] is True and res["vocab_tokens"] == len(tokens)
    assert res["items_with_errors"] == 0 and res["vocab_equals_f5_base_pin"] is False
    other = _vocab(tmp_path / "other.txt", [*tokens[:-1], "x2"], "\n")
    with pytest.raises(RecipeError, match="different token lists"):
        T.check_f5uz(OWN, crlf, other)
    small = _vocab(tmp_path / "small.txt", [t for t in tokens if t != "—"], "\n")
    res2 = T.check_f5uz(OWN, small)
    assert res2["items_with_errors"] == 1 and res2["error_ids"] == ["a3"]
    assert list(res2["errors"]) == ["characters missing from the vocab: ['U+2014']"]
    assert FT.read_vocab(crlf) == FT.read_vocab(lf)


def test_oov_decision_and_collection(tmp_path):
    assert T.oov_decision({}) is None
    assert T.oov_decision({"tts_eval": {"items_with_oov": 0}}) is None
    assert T.oov_decision({"tts_eval": {"items_with_oov": 0}, "feruza_test": {"items_with_oov": 0}}) == "error"
    assert T.oov_decision({"tts_eval": {"items_with_oov": 2}}) == "drop"      # drop on both sets as soon as one has
    d = tmp_path / pins.TEXT_CHECK_DIR
    d.mkdir(parents=True)
    for name, texts, ids in (("mms_tts_eval", pins.SETS["tts_eval"], None), ("mms_sub", pins.SETS["feruza_test"], "x"),
                             ("omni", "data/other.jsonl", None)):
        rec = {"kind": "trackc_text_check", "model": "mms" if name.startswith("mms") else "omnivoice",
               "texts": texts, "ids_file": ids, "items_with_oov": 0}
        (d / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")
    got = T.collect_checks(tmp_path)
    assert list(got) == ["mms"] and list(got["mms"]) == ["tts_eval"]         # subsets and other files ignored


def test_frozen_tts_eval_has_no_mms_oov_and_stays_in_the_omnivoice_inventory():
    if not TTS_EVAL.is_file():
        pytest.skip("TTS-Eval v1 not present")
    items = [(str(json.loads(ln)["id"]), json.loads(ln)["text_norm"])
             for ln in TTS_EVAL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mms = T.check_mms(items)
    assert mms["n_items"] == 1000 and mms["items_with_oov"] == 0 and mms["empty_after_rule"] == 0
    assert mms["dropped_marks"] == {"!": 7, ",": 490, "-": 131, ".": 931, ":": 2, "?": 62}
    assert T.check_omnivoice(items)["items_outside_inventory"] == 0
