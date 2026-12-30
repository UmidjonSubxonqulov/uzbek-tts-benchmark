"""Text input of the RQ2 pair: `text_norm` (normalized Latin, CONTRACTS 1) -> the string the MMS tokenizer reads.

Both runs (M3 scratch and M5 fine-tune) use this one function, so the text path is not a difference between them.

`mms_text(text_norm)`:
1. `frontend.translit.lat2cyr` (CONTRACTS 2.1: the function named for M5) and lowercasing (a no-op on text_norm);
2. the hyphen becomes a space: the MMS tokenizer deletes `-`, which would merge `ota-ona` into one word `отаона`
   (vits_notes section 4: 4.0% of normalized sentences contain a hyphen); CONTRACTS 2.3 treats hyphen parts as words;
3. the punctuation marks the MMS vocab lacks (`, . ? ! : ;`) become spaces. The tokenizer would delete them anyway;
   a space keeps two words apart if a mark ever stands between them without one. `—` (U+2014) is in the vocab and
   stays: it is the only pause cue either model sees (the same for both runs; a known limit of the pair);
4. whitespace is collapsed and stripped.

The result must consist of vocab characters only (`check`). Anything else is reported and refused by `prepare`:
`ц щ ы` never come out of lat2cyr, so in practice that is a stray apostrophe (a quote mark at a word edge), a digit
(text_norm has none, CONTRACTS 1) or a foreign letter. Digits are refused although `0-6` are in the MMS vocab:
`7-9` are not, and an unexpanded number is a frontend problem, not something to read digit by digit.

`encode(text)` reproduces `transformers.VitsTokenizer` (4.46.3, `normalize=True`, `add_blank=True`) on such a
string: one id per character and the blank id 0 between characters and at both ends (2n + 1 ids). For a string that
passes `check`, the tokenizer's own filter (delete characters outside the vocab, strip) is a no-op;
tests/test_recipes_vits_integration.py asserts equality with the real tokenizer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from recipes.m3m5_vits.pins import MMS_VOCAB

BLANK_ID = 0  # "|" : pad token and add_blank id
DROP_PUNCT = (",", ".", "?", "!", ":", ";")  # CONTRACTS 1 PUNCT minus the em dash
HYPHEN = "-"
ALLOWED = frozenset(c for c in MMS_VOCAB if c != "|" and not c.isdigit())
TEXT_RULE = ("lat2cyr(text_norm).lower(); '-' and , . ? ! : ; -> space; collapse whitespace; every character must be "
             "in the MMS vocab (no digits, no '|'); ids = blank-interspersed vocab ids (VitsTokenizer add_blank)")


@dataclass
class TextResult:
    text: str                      # what the model reads
    ids: list[int]                 # tokenizer ids, blank-interspersed
    bad_chars: list[str] = field(default_factory=list)  # characters outside ALLOWED (sorted, unique)
    dropped: dict[str, int] = field(default_factory=dict)  # punctuation / hyphens turned into spaces

    @property
    def ok(self) -> bool:
        return bool(self.text) and not self.bad_chars


def _lat2cyr(text: str) -> str:
    from frontend.translit import lat2cyr  # stdlib-only module of this repo

    return lat2cyr(text)


def mms_text(text_norm: str) -> str:
    """The string the MMS tokenizer reads (see the module docstring)."""
    return _clean(_lat2cyr(text_norm))[0]


def _clean(cyr: str) -> tuple[str, dict[str, int]]:
    cyr = cyr.lower()
    dropped: dict[str, int] = {}
    for ch in (HYPHEN, *DROP_PUNCT):
        n = cyr.count(ch)
        if n:
            dropped[ch] = n
            cyr = cyr.replace(ch, " ")
    return " ".join(cyr.split()), dropped


def intersperse_blank(ids: list[int]) -> list[int]:
    out = [BLANK_ID] * (len(ids) * 2 + 1)
    out[1::2] = ids
    return out


def encode(text: str) -> list[int]:
    """VitsTokenizer ids of a checked string. KeyError on a character outside the vocab."""
    return intersperse_blank([MMS_VOCAB[c] for c in text])


def check(text_norm: str) -> TextResult:
    text, dropped = _clean(_lat2cyr(text_norm))
    bad = sorted({c for c in text if c not in ALLOWED})
    ids = encode(text) if not bad else []
    return TextResult(text=text, ids=ids, bad_chars=bad, dropped=dropped)


def decode(ids: list[int]) -> str:
    """Inverse of `encode` (drops the blanks); for logs and tests."""
    inv = {v: k for k, v in MMS_VOCAB.items()}
    return "".join(inv[i] for i in ids[1::2])


def rule_provenance(root: Path) -> dict[str, str | None]:
    """sha256 of the files that define the text path (recorded in prepare.json and run.json)."""
    out: dict[str, str | None] = {"rule": TEXT_RULE}
    for rel in ("frontend/translit.py", "recipes/m3m5_vits/text.py"):
        p = Path(root) / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out
