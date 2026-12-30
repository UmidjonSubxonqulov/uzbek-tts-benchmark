"""`check-text`: count-only text checks of a Track C system on a text set (README "Text rules", decision D5).

Every result holds ids, characters, code points and counts only (never a text); stdout prints the same JSON.

- MMS (`check_mms`, envs/vits): `recipes.m3m5_vits.text.check` per item, i.e. the exact rule `synth` applies
  (lat2cyr, lowercase, hyphen and `, . ? ! : ;` -> space, every character in the 45-entry MMS vocab, no digits).
  Reports the items with characters outside the vocab (`items_with_oov`, the characters with their number of
  occurrences, the first 20 ids), texts that are empty after the rule, the marks turned into spaces, and the
  suggested `--oov` value for this set ("error" when no item has an OOV character, else "drop"). The D5 rule applies
  "drop" to BOTH sets as soon as either set has an OOV item (`oov_decision`).
- OmniVoice (`check_omnivoice`, envs/trackc/omnivoice): text_norm is passed verbatim; reports characters outside
  `a-z ' , . ? ! : ; — -` and space, and, with the model's tokenizer, items whose `decode(encode(text))` differs from
  the text (byte-level BPE: expected 0).
- F5-uz (`check_f5uz`, envs/f5): the model's vocab.txt and data/processed/f5/vocab.txt must be the same token list
  (`recipes.m6_f5.text.read_vocab`, CRLF = LF); then the items whose F5 strings cannot be built (both variants, as
  `recipes.m6_f5.synth.plan_durations` does, so the durations file and the check agree) or whose A string has a
  character outside the vocab.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, read_json, sha256_file, utc_now
from recipes.trackc import pins

FIRST = 20
OMNIVOICE_INVENTORY = frozenset(" abcdefghijklmnopqrstuvwxyz',.?!:;—-")


def _cp(c: str) -> str:
    return f"U+{ord(c):04X}"


def check_mms(items: Sequence[tuple[str, str]]) -> dict[str, Any]:
    from recipes.m3m5_vits import text as TX

    oov: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    oov_ids: list[str] = []
    empty: list[str] = []
    for uid, text in items:
        r = TX.check(text)
        dropped.update(r.dropped)
        if not r.text:
            empty.append(uid)
        if r.bad_chars:
            oov_ids.append(uid)
            bad = set(r.bad_chars)
            oov.update(c for c in r.text if c in bad)
    return {"model": "mms", "rule": TX.TEXT_RULE, "n_items": len(items), "items_with_oov": len(oov_ids),
            "oov_chars": dict(sorted(oov.items())), "oov_codepoints": {c: _cp(c) for c in sorted(oov)},
            "oov_ids": oov_ids[:FIRST], "empty_after_rule": len(empty), "empty_ids": empty[:FIRST],
            "dropped_marks": dict(sorted(dropped.items())),
            "suggested_oov": "error" if not oov_ids else "drop",
            "note": "an empty text after the rule stops recipes.m3m5_vits synth with either --oov value"}


def load_tokenizer(model_dir: Path) -> Any:
    """The OmniVoice text tokenizer (Qwen2 byte-level BPE) from the local model folder, offline."""
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def check_omnivoice(items: Sequence[tuple[str, str]], tokenizer: Any = None) -> dict[str, Any]:
    outside: Counter[str] = Counter()
    ids: list[str] = []
    for uid, text in items:
        bad = [c for c in text if c not in OMNIVOICE_INVENTORY]
        if bad:
            ids.append(uid)
            outside.update(bad)
    res: dict[str, Any] = {
        "model": "omnivoice", "rule": "text_norm verbatim (language='uz', normalize_text=False)",
        "n_items": len(items), "items_outside_inventory": len(ids),
        "outside_chars": dict(sorted(outside.items())), "outside_codepoints": {c: _cp(c) for c in sorted(outside)},
        "outside_ids": ids[:FIRST], "tokenizer_round_trip": None}
    if tokenizer is not None:
        mism: list[str] = []
        for uid, text in items:
            back = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False))
            if back != text:
                mism.append(uid)
        res["tokenizer_round_trip"] = {"checked": len(items), "mismatches": len(mism), "mismatch_ids": mism[:FIRST]}
    return res


def check_f5uz(items: Sequence[tuple[str, str]], vocab_model: Path, vocab_processed: Path | None = None
               ) -> dict[str, Any]:
    from recipes.m6_f5 import text as TX
    from recipes.m6_f5.common import WEIGHTS

    vm = TX.read_vocab(Path(vocab_model))
    base_pin = WEIGHTS["f5tts_v1_base"]["files"]["F5TTS_v1_Base/vocab.txt"]["sha256"]
    sha = sha256_file(Path(vocab_model))
    res: dict[str, Any] = {"model": "f5uz", "rule": "recipes.m6_f5.text A strings (text_norm characters)",
                           "vocab_model_sha256": sha, "vocab_tokens": len(vm), "vocab_equals_f5_base_pin": sha == base_pin,
                           "vocab_processed_equal": None}
    if vocab_processed is not None:
        vp = TX.read_vocab(Path(vocab_processed))
        if vp != vm:
            raise RecipeError(f"{vocab_model} and {vocab_processed} are different token lists")
        res["vocab_processed_equal"] = True
    cmap = TX.char_map(vm)
    errors: Counter[str] = Counter()
    err_ids: list[str] = []
    for uid, text in items:
        try:
            strings = TX.f5_strings(text)
            TX.check_in_vocab(strings["A"], cmap)
        except ValueError as e:
            errors[TX.error_detail(e)] += 1        # code points / counts or an exception type, never text
            err_ids.append(uid)
    res.update({"n_items": len(items), "items_with_errors": len(err_ids), "errors": dict(sorted(errors.items())),
                "error_ids": err_ids[:FIRST]})
    return res


def run_check(system: str, texts: Path, *, ids: Path | None = None, root: Path = REPO_ROOT,
              tokenizer_dir: Path | str | None = "auto", vocab: Path | None = None,
              vocab_processed: Path | str | None = "auto") -> dict[str, Any]:
    """The check of `system`'s model on `texts`, with provenance (texts path and sha256)."""
    from recipes.trackc.common import read_items, rel

    try:
        sysdef = pins.system(system)
    except ValueError as e:
        raise RecipeError(str(e)) from None
    root, texts = Path(root), Path(texts)
    items = read_items(texts, ids)
    model = sysdef["model"]
    if model == "mms":
        res = check_mms(items)
    elif model == "omnivoice":
        tok = None
        tdir = root / pins.OMNIVOICE_DIR if tokenizer_dir == "auto" else (Path(tokenizer_dir) if tokenizer_dir
                                                                        else None)
        if tdir is not None and (tdir / "tokenizer.json").is_file():
            tok = load_tokenizer(tdir)
        res = check_omnivoice(items, tok)
        res["tokenizer_dir"] = rel(tdir, root) if tok is not None else None
    elif model == "f5uz":
        vm = Path(vocab) if vocab else root / pins.F5UZ_DIR / "vocab.txt"
        if not vm.is_file():
            raise RecipeError(f"{vm} is missing: run `python -m recipes.trackc.run download --model f5uz`")
        vp = root / pins.F5_PROCESSED_VOCAB if vocab_processed == "auto" else (Path(vocab_processed)
                                                                               if vocab_processed else None)
        res = check_f5uz(items, vm, vp if vp is not None and vp.is_file() else None)
    else:  # pragma: no cover - pins.SYSTEMS has no other model
        raise RecipeError(f"no text check for model {model!r}")
    return {"kind": "trackc_text_check", "system": system, **res, "texts": rel(texts, root),
            "texts_sha256": sha256_file(texts), "ids_file": rel(Path(ids), root) if ids else None,
            "checked_at": utc_now()}


def set_of(texts: str) -> str | None:
    """'tts_eval' / 'feruza_test' for the frozen set paths, else None."""
    for name, path in pins.SETS.items():
        if str(texts).replace("\\", "/") == path:
            return name
    return None


def collect_checks(root: Path = REPO_ROOT) -> dict[str, dict[str, dict[str, Any]]]:
    """{model: {set: check}} of the check-text results under experiments/trackc/text_check/ (frozen sets only)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    d = Path(root) / pins.TEXT_CHECK_DIR
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        rec = read_json(p, default=None) or {}
        s = set_of(rec.get("texts", ""))
        if rec.get("kind") == "trackc_text_check" and s and not rec.get("ids_file"):
            out.setdefault(rec["model"], {})[s] = rec
    return out


def oov_decision(mms_checks: dict[str, dict[str, Any]], sets: Sequence[str] = tuple(pins.SETS)) -> str | None:
    """D5: "error" when every set was checked and none has an OOV item, "drop" (for both sets) as soon as one has;
    None while a set is unchecked and none of the checked ones has an OOV item."""
    if any(c.get("items_with_oov") for c in mms_checks.values()):
        return "drop"
    if all(s in mms_checks for s in sets):
        return "error"
    return None
