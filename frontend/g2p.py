"""Rule-based Uzbek G2P over syllabifier letters (CONTRACTS 2.4; spec 7.4 and Appendix B).

Input is a list of letters as `frontend.syllables.analyze` returns them (digraphs ch/sh/o'/g' and the word-final
`ng` already merged). The mapping is the Appendix B table:

    a a, b b, d d, e e, f f, g g, h h, i i, j dʒ, k k, l l, m m, n n, o ɔ, p p, q q, r r, s s, t t, u u, v v,
    x χ, y j, z z, o' o, g' ʁ, sh ʃ, ch tʃ, ng (word-final only) ŋ, ' (tutuq) ʔ

- **ng:** only the word-final `ng` becomes /ŋ/; a word-internal `n` + `g` stays /n/ /g/ (Q2 answer (a), D-015).
  `word_phones` also accepts raw `harflarga_ajratish` letters, whose word-final `n`, `g` it merges first.
- **Tutuq:** `glottal="ʔ"` (default) emits /ʔ/. `glottal="length"` lengthens the previous vowel with the token
  `ː` instead; a tutuq that does not follow a vowel (`san'at`) is then dropped, since there is no vowel to
  lengthen. Any other string is emitted as the tutuq token (an empty string drops it).
- **s'h:** an apostrophe between `s` and `h` is not a tutuq but the IMLO 17 separator that keeps `s` + `h` apart
  from the digraph `sh` (`Is'hoq`, `mus'haf`); it gives no phone (`i s h ɔ q`), whatever `glottal` is. Variant A
  keeps it as a letter.
- **Final devoicing** (Appendix B, optional, off by default): a word-final voiced obstruent loses its voice:
  b p, d t, g k, z s, j(dʒ) tʃ, g'(ʁ) χ (`kitob` -> k i t ɔ p). `v` is not devoiced, because word-final Uzbek
  `v` is a labial approximant ([w], `suv`), not a fricative.
- Multi-character IPA symbols (`dʒ`, `tʃ`) are single tokens.
- `syllable_phones` maps per syllable, so phone boundaries equal syllable boundaries.

Unknown letters raise `KeyError` (normalize guarantees the letter inventory).
"""

from __future__ import annotations

__all__ = ["PHONES", "LETTER2PHONE", "LENGTH", "word_phones", "syllable_phones"]

#: Letter -> phone (spec Appendix B). Keys are the letters of variant A in alphabet order.
LETTER2PHONE: dict[str, str] = {
    "a": "a", "b": "b", "d": "d", "e": "e", "f": "f", "g": "g", "h": "h", "i": "i", "j": "dʒ", "k": "k",
    "l": "l", "m": "m", "n": "n", "o": "ɔ", "p": "p", "q": "q", "r": "r", "s": "s", "t": "t", "u": "u",
    "v": "v", "x": "χ", "y": "j", "z": "z", "o'": "o", "g'": "ʁ", "sh": "ʃ", "ch": "tʃ", "ng": "ŋ", "'": "ʔ",
}
#: Length mark emitted for a tutuq when `glottal="length"`.
LENGTH = "ː"
#: Phone inventory in deterministic order (Appendix B order, then the length mark).
PHONES: tuple[str, ...] = tuple(dict.fromkeys(LETTER2PHONE.values())) + (LENGTH,)

_VOWEL_PHONES = frozenset({"a", "e", "i", "ɔ", "u", "o"})
_DEVOICE: dict[str, str] = {"b": "p", "d": "t", "g": "k", "z": "s", "dʒ": "tʃ", "ʁ": "χ"}
_TUTUQ = "'"


def _merge_final_ng(letters: list[str]) -> list[str]:
    if len(letters) >= 2 and letters[-2] == "n" and letters[-1] == "g":
        return letters[:-2] + ["ng"]
    return list(letters)


def _letter_phones(letters: list[str], glottal: str, final_devoicing: bool) -> list[list[str]]:
    """Phones per letter (a tutuq may give zero phones or a length mark)."""
    out: list[list[str]] = []
    prev_phone = ""
    for k, letter in enumerate(letters):
        if letter == "ng" and k != len(letters) - 1:
            raise ValueError(f"'ng' is a letter only word-finally: {letters}")
        if letter == _TUTUQ and 0 < k < len(letters) - 1 and letters[k - 1] == "s" and letters[k + 1] == "h":
            ph = []                                  # the s'h separator (Is'hoq, IMLO 17): spelling only
        elif letter == _TUTUQ and glottal != LETTER2PHONE[_TUTUQ]:
            if glottal == "length":
                ph = [LENGTH] if prev_phone in _VOWEL_PHONES else []
            else:
                ph = [glottal] if glottal else []
        else:
            ph = [LETTER2PHONE[letter]]
        out.append(ph)
        if ph:
            prev_phone = ph[-1]
    if final_devoicing:
        for ph in reversed(out):
            if ph:
                if ph[-1] in _DEVOICE:
                    ph[-1] = _DEVOICE[ph[-1]]
                break
    return out


def word_phones(letters: list[str], *, glottal: str = "ʔ", final_devoicing: bool = False) -> list[str]:
    """Phones of one word from its letters (`["t", "o", "ng"]` -> `["t", "ɔ", "ŋ"]`)."""
    return [p for ph in _letter_phones(_merge_final_ng(letters), glottal, final_devoicing) for p in ph]


def syllable_phones(item: dict, *, glottal: str = "ʔ", final_devoicing: bool = False) -> list[list[str]]:
    """Phones per syllable of one `analyze` word item (phone boundaries = syllable boundaries)."""
    groups = [list(g) for g in item["syl_letters"]]
    if groups and len(groups[-1]) >= 2 and groups[-1][-2:] == ["n", "g"]:
        groups[-1] = _merge_final_ng(groups[-1])
    flat = [h for g in groups for h in g]
    per_letter = _letter_phones(flat, glottal, final_devoicing)
    out: list[list[str]] = []
    k = 0
    for g in groups:
        out.append([p for ph in per_letter[k:k + len(g)] for p in ph])
        k += len(g)
    return out
