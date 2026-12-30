"""Sentence-level adapter over the user's syllabifier `bogin_ajratish.py` (CONTRACTS 2.3; spec 7.2, Appendix A).

`bogin_ajratish.py` works on one word, lowercases it and treats every character as a letter. This adapter:

1. splits a normalized sentence (`text_norm`, CONTRACTS 1) into word and punctuation tokens; a punctuation mark
   from `normalize.PUNCT` becomes its own item, in text order;
2. splits a hyphenated word (`ota-ona`) into separate word items (Appendix A rule 6);
3. calls `harflarga_ajratish` / `bogin_ajratish` on each word part, then merges a word-final `n`,`g` into the
   single letter `ng` (Appendix A rule 3: `tong` -> `t, o, ng`; word-internal `n`, `g` stay apart: `sin-gil`);
4. distributes the letters over the syllables (`syl_letters`), so that `sum(syl_letters, []) == letters` and
   `"".join(syllables) == word`;
5. a word without a vowel (an abbreviation left over after normalize, `kg`) gets one "syllable" per letter
   (the ASR project's rule `letters_if_no_vowel`, D-032 there).

Word items: `{"word": str, "syllables": [str], "letters": [str], "syl_letters": [[str]]}`.
Punctuation items: `{"punct": ","}`.

A word part may only contain the letters a-z and the apostrophe (after apostrophe unification); anything else
raises `ValueError`, because `normalize` guarantees this inventory and a silent strip would hide a frontend bug.
`bogin_ajratish.py` is imported, never modified or monkeypatched (sha256 51ec03e9...b1f078).
"""

from __future__ import annotations

import re

from frontend.bogin_ajratish import APOSTROF_JADVALI, UNLILAR, bogin_ajratish, harflarga_ajratish
from frontend.normalize import PUNCT

__all__ = ["analyze", "split_letters", "PUNCT", "VOWELS", "NG"]

#: Vowel letters of the syllabifier (a e i o u o').
VOWELS: frozenset[str] = frozenset(UNLILAR)
#: The word-final letter `ng` (Appendix A rule 3).
NG = "ng"

_WORD_OK = re.compile(r"[a-z']+")
_PUNCT_SET = frozenset(PUNCT)


def split_letters(word: str) -> list[str]:
    """Letters of one word part: `harflarga_ajratish` plus the word-final `ng` merge (`tong` -> t, o, ng)."""
    letters = harflarga_ajratish(word)
    if len(letters) >= 2 and letters[-2] == "n" and letters[-1] == "g":
        letters[-2:] = [NG]
    return letters


def _syllabify(word: str) -> dict:
    """One word item for a hyphen-free word part (already lowercase with ASCII apostrophes)."""
    letters = split_letters(word)
    if not any(h in VOWELS for h in letters):
        syl_letters = [[h] for h in letters]            # letters_if_no_vowel
    else:
        syl_letters = []
        k = 0
        for syl in bogin_ajratish(word):
            group: list[str] = []
            text = ""
            while text != syl:
                if k >= len(letters) or len(text) >= len(syl):
                    raise ValueError(f"cannot align syllable {syl!r} of {word!r} with letters {letters}")
                text += letters[k]
                group.append(letters[k])
                k += 1
            syl_letters.append(group)
        if k != len(letters):
            raise ValueError(f"syllables of {word!r} do not cover its letters {letters}")
    return {"word": word, "syllables": ["".join(g) for g in syl_letters], "letters": letters,
            "syl_letters": syl_letters}


def _split_token(tok: str) -> tuple[list[str], str, list[str]]:
    """(leading punctuation marks, core, trailing punctuation marks) of one whitespace token."""
    i, j = 0, len(tok)
    while i < j and tok[i] in _PUNCT_SET:
        i += 1
    while j > i and tok[j - 1] in _PUNCT_SET:
        j -= 1
    return list(tok[:i]), tok[i:j], list(tok[j:])


def analyze(text_norm: str) -> list[dict]:
    """Word and punctuation items of a normalized sentence, in text order (CONTRACTS 2.3)."""
    items: list[dict] = []
    for tok in text_norm.split():
        lead, core, trail = _split_token(tok)
        items.extend({"punct": p} for p in lead)
        if core:
            word = core.lower().translate(APOSTROF_JADVALI)
            for part in word.split("-"):
                if not part:
                    continue                             # a stray hyphen (`ota-`) carries no letters
                if not _WORD_OK.fullmatch(part):
                    raise ValueError(f"unexpected characters in word {part!r} (token {tok!r}); "
                                     "analyze expects normalize() output")
                if part.strip("'") == "":
                    continue                             # an apostrophe alone is not a word
                items.append(_syllabify(part))
        items.extend({"punct": p} for p in trail)
    return items
