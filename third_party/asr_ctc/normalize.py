# Copied from the authors' CTC ASR code base: src/text/normalize.py
#   source sha256: 6e4ae383544ecb26fab4054b3a0f23e53e1355b9eaf5beac80e0786137286dc5
# Excerpt: normalization steps 0-9 (`_normalize_base`, `_fix_apostrophes`, `_respell_with`, `normalize`,
# `normalize_hypothesis` and the character classes they use), unchanged except:
#   - the manifest/CLI machinery (steps 10, reports, done markers) is not copied;
#   - the report-only rule/diagnostic bookkeeping (`_hit`, `_has_inner_punct`, `normalize_trace`) is removed;
#     the text transformations themselves are byte-for-byte the same;
#   - the respelling table (step 9) is the ASR project's `configs/respellings.yaml` value, which is empty
#     (`respellings: {}`, `final: true`, file sha256 67c33d85c5e4662909fc18dc0f8003d80267de0d73acfbf061a5a552914f1ce8),
#     so it is a constant here instead of a YAML read; step 9 is therefore the identity, as in the ASR project.
# See third_party/asr_ctc/NOTICE.md.
"""ASR text normalizer of the authors' CTC ASR code base (the alphabet its CHAR CTC model was trained on).

Order (ASR CONTRACTS.md 4.1; step 0 is the pre-step declared in its D-029):
  0. Unicode whitespace (NBSP, \\r, \\n, \\t, U+2028, ...) and U+200B ZERO WIDTH SPACE -> space; other invisible
     format characters (category Cf: soft hyphen, ZWJ/ZWNJ, BOM, bidi marks) are deleted.
  1. NFC.
  2. Apostrophes, before punctuation removal. A run of apostrophe-like characters
       - after Latin `o`/`g` (any case)            -> U+02BB `ʻ`  (oʻ, gʻ)
       - between two letters elsewhere              -> U+02BC `ʼ`  (maʼno, googleʼning)
       - at a word edge (quotation use)             -> removed     ('salom' -> salom)
  3. Lowercase.
  4. Any Cyrillic character -> excluded (`cyrillic`).
  5. Any digit or other numeric character -> excluded (`digits`).
  6. Hyphen-like characters -> space (`ob-havo` -> `ob havo`).
  7. Remaining punctuation and symbols (Unicode P*, S*; incl. `•`) are deleted; spaces collapsed; strip.
  8. Only `a-z`, `ʻ`, `ʼ` and space are allowed, otherwise excluded (`disallowed_chars:<chars>`); an empty
     result is excluded (`empty`).
  9. Respelling (ASR D-032): empty table in the ASR project, so no change.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

APOSTROPHES = "‘’ʻʼ'`´"  # ‘ ’ ʻ ʼ ' ` ´  (TOPSHIRIQ §6)
EXTRA_APOSTROPHES = "‛′ʹʽ＇"        # ‛ ′ ʹ ʽ ＇  (declared extension)
OKINA = "ʻ"   # ʻ  MODIFIER LETTER TURNED COMMA (oʻ, gʻ)
TUTUQ = "ʼ"   # ʼ  MODIFIER LETTER APOSTROPHE (tutuq belgisi)
HYPHENS = "-‐‑‒–—"                  # - ‐ ‑ ‒ – —  (all are Unicode Pd)
MINUS_SIGN = "−"
ZERO_WIDTH_SPACE = "​"

REASONS = ("ok", "cyrillic", "digits", "disallowed_chars", "empty", "loanword")

# Step 9 table: `respellings:` of the ASR configs/respellings.yaml (empty there; see the header).
RESPELLINGS: dict[str, str] = {}

_APOS_ALL = APOSTROPHES + EXTRA_APOSTROPHES
_APOS_RUN = re.compile("[" + re.escape(_APOS_ALL) + "]+")
_OG = frozenset("oOgG")
_CYRILLIC = re.compile("[Ѐ-ԯᲀ-᲏ⷠ-ⷿꙀ-ꚟ]")
_DISALLOWED = re.compile(f"[^a-z{OKINA}{TUTUQ} ]")


class _CharMap(dict):
    """`str.translate` table that classifies each code point on first use and caches the answer."""

    def __init__(self, classify: Callable[[str], str | None]) -> None:
        super().__init__()
        self._classify = classify

    def __missing__(self, codepoint: int) -> str | None:
        value = self._classify(chr(codepoint))
        self[codepoint] = value
        return value


def _space_class(ch: str) -> str | None:
    if ch.isspace() or ch == ZERO_WIDTH_SPACE:
        return " "
    if unicodedata.category(ch) == "Cf":
        return None
    return ch


def _is_hyphen(ch: str) -> bool:
    return ch in HYPHENS or ch == MINUS_SIGN or unicodedata.category(ch) == "Pd"


def _hyphen_class(ch: str) -> str:
    return " " if _is_hyphen(ch) else ch


def _punct_class(ch: str) -> str | None:
    return None if unicodedata.category(ch)[0] in "PS" else ch


_SPACE_MAP = _CharMap(_space_class)
_HYPHEN_MAP = _CharMap(_hyphen_class)
_PUNCT_MAP = _CharMap(_punct_class)


def _is_letter(ch: str) -> bool:
    return ch.isalpha() and ch not in _APOS_ALL


def _fix_apostrophes(text: str, hits: set[str] | None) -> str:
    """Step 2: classify every run of apostrophe-like characters by its neighbours in the original text."""

    def repl(m: re.Match[str]) -> str:
        start, end = m.span()
        prev = text[start - 1] if start > 0 else ""
        nxt = text[end] if end < len(text) else ""
        if prev and prev in _OG:
            out, rule = OKINA, "apostrophe_okina"
        elif prev and nxt and _is_letter(prev) and _is_letter(nxt):
            out, rule = TUTUQ, "apostrophe_tutuq"
        else:
            out, rule = "", "apostrophe_edge"
        if hits is not None and m.group() != out:
            hits.add(rule)
        return out

    return _APOS_RUN.sub(repl, text)


def _normalize_base(text: str, hits: set[str] | None = None) -> tuple[str | None, str]:
    """Steps 0-8 (everything except the D-032 respelling)."""
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects str, got {type(text).__name__}")
    t0 = text.translate(_SPACE_MAP)                              # 0
    t1 = unicodedata.normalize("NFC", t0)                         # 1
    t2 = _fix_apostrophes(t1, hits)                               # 2
    t3 = t2.lower()                                               # 3
    if _CYRILLIC.search(t3):                                      # 4
        return None, "cyrillic"
    if any(map(str.isnumeric, t3)):                               # 5
        return None, "digits"
    t6 = t3.translate(_HYPHEN_MAP)                                # 6
    t7 = t6.translate(_PUNCT_MAP)                                 # 7
    out = " ".join(t7.split())
    if not out:                                                   # 8
        return None, "empty"
    bad = set(_DISALLOWED.findall(out))
    if bad:
        return None, "disallowed_chars:" + "".join(sorted(bad))
    return out, "ok"


def _respell_with(table: dict[str, str], text: str) -> str:
    if not table:
        return text
    words = []
    for word in text.split(" "):
        if word in table:
            word = table[word]
        elif TUTUQ in word:
            stem, rest = word.split(TUTUQ, 1)
            if stem in table and rest:
                word = table[stem] + rest
        words.append(word)
    return " ".join(words)


def _normalize(text: str, hits: set[str] | None) -> tuple[str | None, str]:
    out, reason = _normalize_base(text, hits)
    if out is None:
        return out, reason
    return _respell_with(RESPELLINGS, out), "ok"                   # 9


def normalize(text: str) -> tuple[str | None, str]:
    """Normalize one transcript. Returns (normalized text, "ok") or (None, reason) when the row is excluded."""
    return _normalize(text, None)


def normalize_hypothesis(text: str | None) -> str:
    """Same rules for model output; never None: an excluded or empty hypothesis is scored as ""."""
    norm, _ = _normalize(text or "", None)
    return norm or ""
