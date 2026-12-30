"""Uzbek Cyrillic <-> Latin transliteration (CONTRACTS 2.1; spec Appendix C; 1995 rules).

`cyr2lat` turns the FeruzaSpeech `text_cyrillic` (what the speaker read) into Uzbek Latin text (`text_lat`).
Latin letters, digits, punctuation and whitespace pass through unchanged (apart from NFC and the homoglyph
repair below); apostrophes in the output are ASCII `'` (o', g', tutuq). Rules, with their sources (tags as in
`docs/research/frontend_notes.md`):

Letters (ALIFBO95 table): а a, б b, в v, г g, д d, ж j, з z, и i, й y, к k, л l, м m, н n, о o, п p, р r,
с s, т t, у u, ф f, х x, ч ch, ш sh, ў o', қ q, ғ g', ҳ h, э e, ё yo, ю yu, я ya (тайёр -> tayyor).

Context letters:
- е -> `ye` at word start, after a vowel and after ъ/ь; otherwise `e` (Европа -> Yevropa, поезд -> poyezd,
  телефон -> telefon, Йенс -> Yens). A hyphen starts a new word (етар-етмас -> yetar-yetmas) except the particles
  -е / -ей, which follow the previous letter (қўй-е -> qo'y-e, келди-ей -> keldi-yey; IMLO 55), and a
  reduplication whose first part starts with э (энди-енди -> endi-endi).
- ц -> `s` at word start, at word end, after a consonant, after с (сценарий -> senariy) and after the prefixes
  in `TS_PREFIXES` (антициклон -> antisiklon); `ts` after a vowel when a letter follows (доцент -> dotsent,
  Донецк -> Donetsk); цц counts as one ц (пицца -> pitsa); `TS_EXCEPTIONS` overrides whole words.
- ъ -> dropped after ў (мўъжиза -> mo'jiza; IMLO 32), after a consonant before е/ё/ю/я (объект -> obyekt) and
  word-finally after a consonant (Коммерсантъ -> Kommersant); `'` elsewhere (маъно -> ma'no, санъат -> san'at).
- ь -> `y` before о/и (бульон -> bulyon); dropped elsewhere (премьер -> premyer, компьютер -> kompyuter).
- сҳ -> `s'h` (Исҳоқ -> Is'hoq; IMLO 17), so that it is not read as sh.
- Month stems сентябр(ь) / октябр(ь) -> `sentabr` / `oktabr` (IMLO 1, 56); suffixes are kept.

Russian-only and stray letters ("mapped sensibly"): щ shch, ы i, ӯ o' (used for ў in the corpus), ӽ h, ҷ j,
Ukrainian/Kazakh і i, ї yi, є ye, ґ g, ә a, ө o', ү u, ұ u, һ h, ң ng, ӣ i; other Cyrillic letters lose their
diacritics (NFKD) or pass through. Combining stress marks after Cyrillic letters are deleted.

Homoglyph repair (refinement (d)): inside one letter run that mixes scripts, Latin look-alike letters are mapped
to the majority script (Росcия with a Latin c -> Rossiya; a Latin E/e opening a Cyrillic run is Э/э: Eнди -> Endi;
кun -> kun). A Latin word followed by a Cyrillic suffix (Facebookда, BBCнинг) is left alone.

Case: an isolated capital gives title case (Шаҳар -> Shahar, Ё -> Yo); a capital inside a run of two or more
capitals gives all caps (ШАҲАР -> SHAHAR, АҚШнинг -> AQSHning, ЮНЕСКО -> YUNESKO).

`lat2cyr` (for the MMS M5 model; input is normalized Latin): longest match first, s'h -> сҳ, o' -> ў, g' -> ғ,
sh -> ш, ch -> ч, yo/yu/ya -> ё/ю/я (yo' is й + ў: yo'l -> йўл; ya'ni -> яъни), ye -> е at word start, after a vowel
or tutuq and ье after a consonant, e -> э at word start and after a vowel else е, tutuq ' -> ъ, ts -> тс (never ц).
Known non-round-trips (fine for MMS): obyekt -> обьект, aksiya -> аксия, sentabr -> сентабр.
"""

from __future__ import annotations

import unicodedata

__all__ = ["cyr2lat", "lat2cyr", "TS_PREFIXES", "TS_EXCEPTIONS", "MONTH_STEMS"]

# --------------------------------------------------------------------------------------------- tables

_BASE: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h", "э": "e", "ё": "yo", "ю": "yu",
    "я": "ya",
    # Russian-only and stray letters (documented choices)
    "щ": "shch", "ы": "i", "ӯ": "o'", "ӽ": "h", "ҷ": "j",
    "і": "i", "ї": "yi", "є": "ye", "ґ": "g", "ә": "a", "ө": "o'", "ү": "u", "ұ": "u", "һ": "h", "ң": "ng",
    "ӣ": "i", "ӆ": "l", "ҡ": "q", "ҙ": "z", "ҫ": "s",
}
_CONTEXT = frozenset("ецъь")
_VOWELS = frozenset("аеёиоуўэюяыӯіїєәөүұӣ") | frozenset("aeiouAEIOU")
_SOFT_HARD = frozenset("ъь")
_IOTATED = frozenset("еёюя")

#: Prefixes after which ц counts as word-initial (KUN-TS: анти-, эпи-, гео-; the rest by analogy).
TS_PREFIXES: tuple[str, ...] = ("анти", "эпи", "гео", "био", "микро", "гидро", "электро")
#: Whole-word exceptions to the ц rule (lowercase Cyrillic -> lowercase Latin). Kept deliberately small.
TS_EXCEPTIONS: dict[str, str] = {
    "цзян": "szyan",
}
#: Month stems whose 1995 Latin spelling differs from the mechanical one (an optional ь after the stem is dropped).
MONTH_STEMS: dict[str, str] = {"сентябр": "sentabr", "октябр": "oktabr"}

# Latin look-alikes of Cyrillic letters (homoglyph repair) and the inverse.
_LAT2CYR_LOOK: dict[str, str] = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т",
    "X": "Х", "Y": "У", "a": "а", "c": "с", "e": "е", "k": "к", "m": "м", "o": "о", "p": "р", "x": "х",
    "y": "у", "ë": "ё", "Ë": "Ё",
}
_CYR2LAT_LOOK: dict[str, str] = {v: k for k, v in _LAT2CYR_LOOK.items() if k not in "ëË"}

_STRESS_MARKS = frozenset("̀́")


def _is_cyr(ch: str) -> bool:
    return "Ѐ" <= ch <= "ԯ" or "ᲀ" <= ch <= "᲏" or "Ꙁ" <= ch <= "ꚟ"


def _is_lat(ch: str) -> bool:
    return ch.isalpha() and (ch.isascii() or "À" <= ch <= "ɏ")


# --------------------------------------------------------------------------------------------- helpers

def _letter_runs(text: str) -> list[tuple[int, int]]:
    """(start, end) of every maximal run of alphabetic characters."""
    runs: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isalpha():
            j = i + 1
            while j < n and text[j].isalpha():
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _script_segments(run: str) -> list[tuple[str, str]]:
    """Consecutive same-script pieces of a run: [("cyr"|"lat"|"oth", text), ...]."""
    segs: list[tuple[str, str]] = []
    for ch in run:
        s = "cyr" if _is_cyr(ch) else "lat" if _is_lat(ch) else "oth"
        if segs and segs[-1][0] == s:
            segs[-1] = (s, segs[-1][1] + ch)
        else:
            segs.append((s, ch))
    return segs


def _repair_homoglyphs(run: str) -> str:
    """Map look-alike letters of the minority script to the majority script inside one mixed letter run."""
    segs = _script_segments(run)
    kinds = {s for s, _ in segs}
    if not {"cyr", "lat"} <= kinds:
        return run
    if len(segs) == 2 and segs[0][0] == "lat" and segs[1][0] == "cyr":
        lat = segs[0][1]
        foreign = any(ch not in _LAT2CYR_LOOK for ch in lat)
        abbrev = len(lat) >= 2 and lat.isupper() and segs[1][1].islower()
        if foreign or abbrev:  # a Latin word or abbreviation with a Cyrillic suffix (Facebookда, BBCнинг)
            return run
    n_cyr = sum(len(t) for s, t in segs if s == "cyr")
    n_lat = sum(len(t) for s, t in segs if s == "lat")
    out = []
    if n_cyr >= n_lat:
        for i, ch in enumerate(run):
            if _is_lat(ch) and ch in _LAT2CYR_LOOK:
                if i == 0 and ch in "Ee":
                    out.append("Э" if ch == "E" else "э")
                else:
                    out.append(_LAT2CYR_LOOK[ch])
            else:
                out.append(ch)
    else:
        for ch in run:
            out.append(_CYR2LAT_LOOK.get(ch, ch) if _is_cyr(ch) else ch)
    return "".join(out)


def _caps_mask(run: str) -> list[bool]:
    """True where a character is upper case and has an upper-case neighbour (part of an all-caps stretch)."""
    up = [ch.isupper() for ch in run]
    n = len(run)
    return [up[i] and ((i > 0 and up[i - 1]) or (i + 1 < n and up[i + 1])) for i in range(n)]


def _cased(lat: str, upper: bool, all_caps: bool) -> str:
    if not lat or not upper:
        return lat
    return lat.upper() if all_caps else lat[0].upper() + lat[1:]


def _fallback(ch: str) -> str:
    """A Cyrillic letter outside the tables: strip diacritics and retry, else pass it through."""
    base = "".join(c for c in unicodedata.normalize("NFKD", ch.lower()) if not unicodedata.combining(c))
    if base in _BASE:
        return _BASE[base]
    if base in _CONTEXT:
        return {"е": "e", "ц": "s", "ъ": "'", "ь": ""}[base]
    return ch.lower()


def _is_vowel(ch: str) -> bool:
    return ch in _VOWELS


def _is_consonant_cyr(ch: str) -> bool:
    return bool(ch) and _is_cyr(ch) and ch not in _VOWELS and ch not in _SOFT_HARD


# --------------------------------------------------------------------------------------------- cyr2lat

def _translit_run(run: str, prev_part: str | None) -> str:
    """Transliterate one letter run. `prev_part` is the run before a joining hyphen (`ёмғир` in `ёмғир-ей`)."""
    low = run.lower()
    n = len(run)
    caps = _caps_mask(run)

    if low in TS_EXCEPTIONS:
        lat = TS_EXCEPTIONS[low]
        if run.isupper() and n > 1:
            return lat.upper()
        return _cased(lat, run[0].isupper(), False)

    out: list[str] = []
    i = 0
    for stem, lat in MONTH_STEMS.items():
        if low.startswith(stem):
            k = len(stem)
            all_caps = run[:k].isupper()
            out.append(lat.upper() if all_caps else _cased(lat, run[0].isupper(), False))
            i = k + (1 if low[k:k + 1] == "ь" else 0)
            break

    while i < n:
        src = run[i]
        ch = low[i]
        if not _is_cyr(src):
            out.append(src)  # Latin (or other) letters pass through
            i += 1
            continue
        prev = low[i - 1] if i > 0 else ""
        nxt = low[i + 1] if i + 1 < n else ""
        if ch == "е":
            if i == 0:
                lat = "ye"
                if prev_part:
                    pl = prev_part.lower()
                    if low in ("е", "ей"):           # particles -е / -ей follow the previous letter
                        lat = "ye" if _is_vowel(pl[-1]) else "e"
                    elif pl.startswith("э") and low[1:] == pl[1:]:  # энди-енди
                        lat = "e"
            elif _is_vowel(prev) or prev in _SOFT_HARD:
                lat = "ye"
            else:
                lat = "e"
        elif ch == "ц":
            if prev == "ц" or prev == "с":
                lat = ""                               # цц is one ц; сц -> s
            else:
                j = i - 1
                while j >= 0 and low[j] == "ь":       # ь is transparent (Ельцин)
                    j -= 1
                p = low[j] if j >= 0 else ""
                k = i + 1
                while k < n and low[k] == "ц":
                    k += 1
                q = low[k] if k < n else ""
                if not p or low[:i] in TS_PREFIXES or not q:
                    lat = "s"
                elif _is_vowel(p):
                    lat = "ts"
                else:
                    lat = "s"
        elif ch == "ъ":
            if prev == "ў":
                lat = ""
            elif _is_consonant_cyr(prev) and (nxt in _IOTATED and nxt != "" or nxt == ""):
                lat = ""
            else:
                lat = "'"
        elif ch == "ь":
            lat = "y" if nxt in ("о", "и") and nxt != "" else ""
        elif ch == "с" and nxt == "ҳ":
            lat = "s'"
        elif ch in _BASE:
            lat = _BASE[ch]
        else:
            lat = _fallback(ch)
        out.append(_cased(lat, src.isupper(), caps[i]))
        i += 1
    return "".join(out)


def cyr2lat(text: str) -> str:
    """Uzbek Cyrillic -> Uzbek Latin (1995 rules); see the module docstring for every rule."""
    text = unicodedata.normalize("NFC", text)
    if any(c in _STRESS_MARKS for c in text):
        text = "".join(c for k, c in enumerate(text)
                       if not (c in _STRESS_MARKS and k > 0 and _is_cyr(text[k - 1])))
    runs = _letter_runs(text)
    if not runs:
        return text
    out: list[str] = []
    last = 0
    prev_end = -1
    prev_run = ""
    for start, end in runs:
        out.append(text[last:start])
        raw = text[start:end]
        if any(_is_cyr(c) for c in raw):
            run = _repair_homoglyphs(raw)
            hyph = prev_run if (start >= 1 and text[start - 1] == "-" and prev_end == start - 1) else None
            out.append(_translit_run(run, hyph) if any(_is_cyr(c) for c in run) else run)
        else:
            run = raw
            out.append(raw)
        prev_end, prev_run = end, run
        last = end
    out.append(text[last:])
    return "".join(out)


# --------------------------------------------------------------------------------------------- lat2cyr

_L2C: dict[str, str] = {
    "a": "а", "b": "б", "d": "д", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к", "l": "л",
    "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в",
    "x": "х", "y": "й", "z": "з", "c": "к", "w": "в",
}
_LAT_VOWELS = frozenset("aeiou")
_APOS = str.maketrans(dict.fromkeys("ʻʼ‘’`´′ʹ‛＇", "'"))


def lat2cyr(text: str) -> str:
    """Uzbek Latin (normalized, ASCII apostrophe) -> Uzbek Cyrillic, for the MMS M5 model."""
    t = unicodedata.normalize("NFC", text).translate(_APOS)
    n = len(t)
    out: list[str] = []
    i = 0
    prev = ""  # previous Latin letter unit (lowercase): "", a letter, "o'" or "'"

    def emit(cyr: str, src: str) -> None:
        # `src` is the Latin unit: all caps (SH, YE) -> all caps, a capital first letter -> title case
        if len(src) > 1 and src.replace("'", "").isupper():
            out.append(cyr.upper())
        elif src[:1].isupper():
            out.append(cyr[0].upper() + cyr[1:])
        else:
            out.append(cyr)

    while i < n:
        c = t[i]
        lc = c.lower()
        if not (c.isascii() and c.isalpha()) and c != "'":
            out.append(c)
            prev = ""
            i += 1
            continue
        tri = t[i:i + 3].lower()
        duo = t[i:i + 2].lower()
        if c == "'":
            # tutuq only between letters; elsewhere it is a quote mark and passes through
            nx = t[i + 1:i + 2]
            if prev and nx.isascii() and nx.isalpha():
                out.append("ъ")
                prev = "'"
            else:
                out.append(c)
                prev = ""
            i += 1
            continue
        if tri == "s'h":
            emit("сҳ", t[i:i + 3])
            prev, i = "h", i + 3
        elif duo in ("o'", "g'"):
            emit("ў" if duo == "o'" else "ғ", t[i:i + 2])
            prev, i = duo, i + 2
        elif duo == "sh":
            emit("ш", t[i:i + 2])
            prev, i = "sh", i + 2
        elif duo == "ch":
            emit("ч", t[i:i + 2])
            prev, i = "ch", i + 2
        elif duo in ("yo", "yu", "ya") and not (duo == "yo" and t[i + 2:i + 3] == "'"):
            emit({"yo": "ё", "yu": "ю", "ya": "я"}[duo], t[i:i + 2])
            prev, i = duo[1], i + 2
        elif duo == "ye":
            if not prev or prev in _LAT_VOWELS or prev in ("o'", "'"):
                emit("е", t[i:i + 2])
            else:
                emit("ье", t[i:i + 2])
            prev, i = "e", i + 2
        elif lc == "e":
            emit("э" if (not prev or prev in _LAT_VOWELS or prev == "o'") else "е", c)
            prev, i = "e", i + 1
        elif lc in _L2C:
            emit(_L2C[lc], c)
            prev, i = lc, i + 1
        else:
            out.append(c)
            prev, i = lc, i + 1
    return "".join(out)
