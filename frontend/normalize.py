"""Uzbek Latin text normalization for TTS (CONTRACTS 1 and 2.2; spec 6.2).

Input is Latin text (`text_lat`, the output of `translit.cyr2lat`); output is `text_norm`: lowercase words of the
variant-A letter inventory (a-z without c outside `ch` and without w, ASCII `'`, word-internal `-`), single spaces,
and the punctuation marks `PUNCT` attached to the preceding word, the dash too (`salom, dunyo.`, `ota— ona`,
`qayerga?— dedi.`). `text_norm` never contains digits. Rules and their sources are in
`docs/research/frontend_notes.md` (tags IMLO, KASR, INFOEDU, J).

Order of operations
1. Characters: NFC; any Cyrillic left is transliterated with `cyr2lat` (flag `foreign_char`); whitespace -> space;
   invisible format characters are deleted; apostrophe variants (ʻ ʼ ‘ ’ ` ´ ′ ʹ ‛ ＇) -> `'`; `…` and `...`
   between two numbers are a range dash (`-3...-8` -> minus uch— minus sakkiz), elsewhere `.`; a quote between a
   word and its suffix or particle is deleted (`"O'zbekiston"ning`, `keldi"mi`), any other quote becomes a space
   (`kelibsan"dedi`); brackets become a space; a line-break hyphen before a lowercase part is joined when one
   half is a single syllable (`ke- yin` -> keyin; `aql- zakovat` stays two words); ` - `, `–`, `--` and a hyphen
   glued to punctuation (`qanday?-`) used as a dash -> `—`, but a hyphen before a digit is a minus
   (`harorat:-5`); `&` -> `va`; `/` between words -> space; `*` `#` `@` are deleted and other symbols become a
   space. A spaced `ga` after a number that ends the text, precedes `)` or another number is the unit `gektar`
   (IMLO 80).
2. Tokens (split on spaces): leading/trailing punctuation is peeled; single quotes used as quotation marks are
   resolved (`_closing_quotes`: `U 'Yangi kino' dedi.` -> kino, not kino'); every core is read in context:
   numbers (below), Roman numerals, abbreviations, foreign words, plain words.
3. Words: abbreviation detection runs on the original case, then everything is lowercased. Apostrophes follow
   the positional rule: after o/g -> the letter o'/g' (`o''` -> `o'`, IMLO 32); between two letters -> tutuq,
   except between two consonants, where it is a quote mark or an English possessive and is removed
   (`davlat'ga`, `Gallup'ning`), the s'h separator excepted (`Is'hoq`, IMLO 17); at a word edge -> removed
   (`'salom'` -> salom, `manba'` -> manba). An apostrophe between an abbreviation or a foreign stem and a suffix
   is dropped (`BMT'ga`, `Twitter'ga`). A lowercase one-letter part of a hyphenated word keeps its letter
   (`qil-mi-sh`), it is not spelled with a letter name.
4. Punctuation: runs of marks between two words are reduced to the first mark (plus a dash if one was present);
   marks before the first word are dropped (a dialogue dash).

Numbers (`cardinal`, `ordinal`)
- Cardinals up to 10^15 - 1 (bir ... trillion); groups are read `[hundreds] [tens] [units] [scale]`; a leading
  1 before a scale keeps `bir` (1995 -> bir ming to'qqiz yuz to'qson besh, IMLO 62); a hundreds digit 1 is
  `HUNDRED_ONE` (`yuz`, J; one constant so that the reading audit can switch it to `bir yuz`).
- Ordinals add -inchi / -nchi to the last word (INFOEDU; ellik -> elliginchi). A hyphen after a number marks an
  ordinal (IMLO 56): `5-sinf` -> beshinchi sinf, `3-,` -> uchinchi, `1-si` -> birinchisi, `5-chi` -> beshinchi
  (the marker only with a suffix after it: `3-chiqish` -> uchinchi chiqish).
- Years: a 4-digit 1000-2100 number before `yil*` (not `yillik`) is an ordinal (`2018 yil`); `y.` after a year is
  `yil` (`2026 y.`, `2026-y.`, `2026 y.da` -> ... yilda); dates: 1-31 before a month name is an ordinal
  (`5 mart` -> beshinchi mart); `DD.MM.YYYY` -> day, month name, year, `yil`, where a following or hyphenated
  `yil` / `yilda` / `y.` is that `yil` (`01.09.2026 yilda`, `01.09.2026-yil`). A year span with a slash is
  ordinal-ordinal (`2025/2026`, `2023/24 mavsumi` -> ... uchinchi-yigirma to'rtinchi mavsumi).
- Ranges `N-M` keep the hyphen (IMLO 51: `10-15` -> o'n-o'n besh, `10-15 ta` -> o'n-o'n beshta, `1-0` -> bir-nol);
  both ends are ordinals in an ordinal context (`5-6 yanvar`, `7-8-asrlarda`, `1990-1995 yillar`). A percent,
  degree or currency sign on either end goes after the range (`5-10%`, `5%-10%` -> besh-o'n foiz; `$5-10 mln`
  -> besh-o'n million dollar; `100-200$`; `20-25°C`).
- Times `H:MM` (and `H.MM` after `soat` or before a time suffix): `14:30` -> o'n to'rt o'ttiz, `10:00` -> o'n,
  `9:05` -> to'qqiz nol besh; time ranges `14:00-16:00` -> o'n to'rt-o'n olti.
- Decimals `N,D` / `N.D` -> `<N> butun <10^k>dan <D>` (KASR: 2,5 -> ikki butun o'ndan besh). `N,DDD` / `N.DDD`
  with exactly three decimals is a thousands separator (4,000 -> to'rt ming) unless a scale word follows
  (28,639 million) or N is 0. Space-grouped thousands (`1 000 000`) are joined.
- `%` -> foiz; `$ € £ ₽ ¥` -> dollar / yevro / funt / rubl / iyena, moved after the number and its scale word
  (`$60 ming` -> oltmish ming dollar; `$23 millionlik` -> yigirma uch million dollarlik; `$300 dollardan` ->
  uch yuz dollardan); a letter tail that is not a suffix is the next word (`100%Cotton` -> yuz foiz kotton);
  fractions `a/b` -> `<b>dan <a>`, ½ yarim, ¼ chorak; `+44` -> plyus qirq to'rt, `+30°C` -> plyus o'ttiz daraja;
  `18+` -> o'n sakkiz plyus; `-5` -> minus besh; phone-like digit groups are read group by group.
- Suffixes written on a number (`19ning`, `5ta`) or as the next token (`5 ta`, `COVID-19 ga`) are attached to the
  last number word with Uzbek harmony (IMLO 37.3: `50ga` -> ellikka, `40gacha` -> qirqqacha; possessive -i/-si).
- Units directly after a number are expanded (`5 kg` -> besh kilogramm); `mln`/`mlrd`/`trln` everywhere, also
  when a dot or an apostrophe is split off (`mlrd.so'm`, `mln'`).
- Anything left with digits is read digit run by digit run (signs `% ° + $ ...` as their words) and flagged
  `unexpanded_digit`; so is a number beyond 10^15 - 1 (read digit by digit), grouped or not.

Abbreviations (`ABBREV`): a lexicon first; then a strict Roman numeral in context (`XX asr`, `Yelizaveta II`,
`II jahon urushi`: a numeral of I/V/X only before any lowercase word) or a Roman range of I/V/X numerals
(`XIX-XX asrlar` -> o'n to'qqizinchi-yigirmanchi asrlar);
then an unknown all-caps token is read as a word if it is pronounceable (`BAXT`) or spelled with `LETTER_NAMES`
joined by `-` (`XQZ` -> xa-qa-ze); both are flagged `unknown_abbrev`. A suffix goes on the last name
(`BMTning` -> be-em-tening, IMLO 49).

Foreign words: a small respelling lexicon (`RESPELL`, facebook -> feysbuk) and a vocabulary-safety fallback for
letters outside the Uzbek alphabet (c -> k / s, ck -> k, w -> v, ph -> f; diacritics are stripped); such words are
flagged `latin_foreign_word` (and `foreign_char` for non-ASCII letters). Domains read `.` as `nuqta`.

`normalize(normalize(x)) == normalize(x)` holds for every input (tested over the whole corpus).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["PUNCT", "FLAGS", "normalize", "normalize_with_flags", "cardinal", "ordinal", "attach_suffix",
           "HUNDRED_ONE", "ABBREV", "RESPELL", "LETTER_NAMES", "UNITS", "MONTHS"]

#: Punctuation marks that survive normalization (CONTRACTS 1).
PUNCT: tuple[str, ...] = (",", ".", "?", "!", ":", ";", "—")
#: Flags `normalize_with_flags` may return (CONTRACTS 2.2), in this order.
FLAGS: tuple[str, ...] = ("unexpanded_digit", "unknown_abbrev", "foreign_char", "latin_foreign_word")

# --------------------------------------------------------------------------------------------- number words

_ONES = ("nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz")
_TENS = ("", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson")
_SCALES = ("", "ming", "million", "milliard", "trillion")
#: Reading of a hundreds digit 1 (100 -> yuz, 150 -> yuz ellik, 1100 -> bir ming yuz). J; audit may set "bir yuz".
HUNDRED_ONE = "yuz"
_MAX_CARDINAL = 10 ** 15 - 1
_ORD_IRREGULAR = {"ellik": "elliginchi"}
_VOWEL_END = frozenset("aeiou")


def _hundreds(g: int) -> list[str]:
    h, r = divmod(g, 100)
    t, u = divmod(r, 10)
    words: list[str] = []
    if h:
        words += HUNDRED_ONE.split() if h == 1 else [_ONES[h], "yuz"]
    if t:
        words.append(_TENS[t])
    if u:
        words.append(_ONES[u])
    return words


def _digits_words(s: str) -> str:
    return " ".join(_ONES[int(d)] for d in s)


def cardinal(n: int) -> str:
    """Cardinal number words (0 -> nol, 1995 -> bir ming to'qqiz yuz to'qson besh); digit by digit above 10^15."""
    if n < 0:
        return "minus " + cardinal(-n)
    if n == 0:
        return "nol"
    if n > _MAX_CARDINAL:
        return _digits_words(str(n))
    groups: list[int] = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    words: list[str] = []
    for scale in range(len(groups) - 1, -1, -1):
        g = groups[scale]
        if not g:
            continue
        words += _hundreds(g)
        if scale:
            words.append(_SCALES[scale])
    return " ".join(words)


def _ordinal_word(word: str) -> str:
    if word in _ORD_IRREGULAR:
        return _ORD_IRREGULAR[word]
    return word + ("nchi" if word[-1] in _VOWEL_END else "inchi")


def ordinal(n: int) -> str:
    """Ordinal number words (5 -> beshinchi, 1785 -> bir ming yetti yuz sakson beshinchi)."""
    words = cardinal(n).split()
    words[-1] = _ordinal_word(words[-1])
    return " ".join(words)


def _denominator(k: int) -> str:
    """10^k without a leading `bir` (o'n, yuz, ming, o'n ming, ...)."""
    words = cardinal(10 ** k).split()
    if len(words) > 1 and words[0] == "bir":
        words = words[1:]
    return " ".join(words)


def _decimal(ip: str, fp: str) -> str:
    """`<N> butun <10^k>dan <D>` (KASR: 0,71 -> nol butun yuzdan yetmish bir)."""
    return f"{cardinal(int(ip))} butun {_denominator(len(fp))}dan {cardinal(int(fp))}"


def _group_digits(s: str) -> str:
    """A digit group read with its leading zeros as `nol` (`02` -> nol ikki, `00` -> nol nol)."""
    stripped = s.lstrip("0")
    zeros = len(s) - len(stripped)
    words = ["nol"] * zeros
    if stripped:
        words.append(cardinal(int(stripped)))
    return " ".join(words)


# --------------------------------------------------------------------------------------------- suffixes

_MORPHEMES = ("lar", "lari", "imiz", "ingiz", "si", "i", "ning", "ni", "ga", "ka", "qa", "gacha", "kacha",
              "qacha", "da", "dan", "dagi", "dek", "day", "cha", "gi", "ki", "niki", "siz", "lik", "ligi", "li",
              "chi", "ta", "tadan", "tacha", "lab", "gina")
#: Suffix grammar for a tail written on a number, an abbreviation or a foreign stem (`AQSHning`, `5ta`, `GESi`).
_SUFFIX_RE = re.compile("(?:" + "|".join(sorted(set(_MORPHEMES), key=len, reverse=True)) + ")+")
#: Suffixes accepted as a separate token after a number / abbreviation / foreign word (`5 ta`, `TV dagi`).
_SPACED_SUFFIX = frozenset({"ta", "tadan", "tacha", "tasi", "tasini", "taga", "tani", "tagacha", "dan", "da",
                            "dagi", "dagilar", "ga", "gacha", "ni", "ning", "lar", "larda", "lardan", "larga", "i", "si",
                            "larni", "larning"})
_POSSESSIVE = frozenset({"i", "si", "ini", "sini", "ida", "sida", "idan", "sidan", "iga", "siga", "ining",
                         "sining", "idagi", "sidagi", "igacha", "sigacha"})
_ORD_MARKER = re.compile(r"(i?nchi|chi)(.*)")


def _is_suffix_or_empty(tail: str) -> bool:
    """Whether a tail after the ordinal marker is a suffix (`5-chisi`), not a word (`3-chiqish`, `5-chiziq`)."""
    return not tail or _SUFFIX_RE.fullmatch(tail) is not None


def _ends_with_vowel(word: str) -> bool:
    if word.endswith("o'"):
        return True
    return bool(word) and word[-1] in _VOWEL_END


def attach_suffix(phrase: str, suffix: str) -> str:
    """Attach a suffix to the last word of `phrase` with Uzbek harmony (IMLO 37.3, 35)."""
    suffix = suffix.lower().lstrip("'-")
    if not suffix:
        return phrase
    last = phrase.rsplit(" ", 1)[-1]
    end = last[-1:] if not last.endswith("'") else last[-2:]
    if suffix.startswith(("ga", "gina")):          # -ga/-gacha/-gina -> -ka after k, -qa after q
        if end == "k":
            suffix = "k" + suffix[1:]
        elif end == "q":
            suffix = "q" + suffix[1:]
    if suffix in _POSSESSIVE:                        # possessive 3sg: -si after a vowel, -i after a consonant
        bare = suffix[1:] if suffix.startswith("s") else suffix
        suffix = ("s" + bare) if _ends_with_vowel(last) else bare
    return phrase + suffix


# --------------------------------------------------------------------------------------------- lexicons

#: Months in 1995 Latin spelling (IMLO 1, 56: sentabr; oktabr by analogy).
MONTHS: tuple[str, ...] = ("yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust", "sentabr",
                           "oktabr", "noyabr", "dekabr")
_MONTH_SUFFIX = r"(?:|i|ning|ni|ga|da|dan|dagi|gacha|ida|idan|iga|igacha|ining|ini|idagi)"
_MONTH_RE = re.compile(r"(?:yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|sent?yabr|sentabr|okt?yabr|oktabr|"
                       r"noyabr|dekabr)" + _MONTH_SUFFIX)
_MONTH_CANON = re.compile(r"^(sen|ok)tyabr")
_YIL_RE = re.compile(r"yil(?!lik|lig)")
_Y_ABBREV = re.compile(r"y(?:\.([a-z]+))?")


def _yil_form(low: str) -> tuple[str, bool] | None:
    """A lowercase year word after a year or a date: (`yil` word, whether it is the bare abbreviation `y`).

    `yil`, `yilda`, `yillari` -> themselves; `y` -> yil (its dot is the abbreviation dot); `y.da` -> yilda.
    """
    if _YIL_RE.match(low) and (low == "yil" or _SUFFIX_RE.fullmatch(low[3:])):
        return low, False
    m = _Y_ABBREV.fullmatch(low)
    if m and (m.group(1) is None or _SUFFIX_RE.fullmatch(m.group(1))):
        return attach_suffix("yil", m.group(1) or ""), m.group(1) is None
    return None
_SCALE_RE = re.compile(r"(?:ming|million|milliard|trillion|mln|mlrd|trln)")
_TIME_SUFFIX = frozenset({"da", "ga", "dan", "gacha", "lar", "larda", "dagi"})

#: Letter names for spelling abbreviations (Cyrillic-reader names, J; frontend_notes 5.1).
LETTER_NAMES: dict[str, str] = {
    "A": "a", "B": "be", "C": "si", "D": "de", "E": "e", "F": "ef", "G": "ge", "H": "ha", "I": "i", "J": "je",
    "K": "ka", "L": "el", "M": "em", "N": "en", "O": "o", "P": "pe", "Q": "qa", "R": "er", "S": "es", "T": "te",
    "U": "u", "V": "ve", "W": "dablyu", "X": "xa", "Y": "ye", "Z": "ze", "O'": "o'", "G'": "g'a", "SH": "sha",
    "CH": "che", "YE": "ye", "YO": "yo", "YU": "yu", "YA": "ya",
}
_VOWEL_UNITS = frozenset({"A", "E", "I", "O", "U", "O'"})
_IOTATED_UNITS = frozenset({"YE", "YO", "YU", "YA"})
_DIGRAPH_UNITS = ("SH", "CH", "YE", "YO", "YU", "YA", "O'", "G'")
_TITLE_DIGRAPHS = ("Sh", "Ch", "Ye", "Yo", "Yu", "Ya")
#: Two-letter all-caps tokens that are ordinary words, read rather than spelled.
_SHORT_WORDS = frozenset({"VA", "BU", "HA", "YO"})

#: Abbreviation lexicon (keys: upper case, digraphs upper case). J unless noted in frontend_notes 5.3.
ABBREV: dict[str, str] = {
    "AQSH": "aqsh", "BMT": "be-em-te", "ISHID": "ishid", "NATO": "nato", "MXX": "em-xa-xa", "DXX": "de-xa-xa",
    "BBC": "bi-bi-si", "BBS": "bi-bi-si", "FIFA": "fifa", "MDH": "em-de-ha", "SSSR": "es-es-es-er",
    "VICH": "vich", "IIV": "i-i-ve", "TV": "te-ve", "IIB": "i-i-be", "IIBB": "i-i-be-be", "GES": "ges",
    "YEI": "ye-i", "EI": "ye-i", "SHHT": "sha-ha-te", "OAV": "o-a-ve", "OITS": "o-i-te-es", "OIV": "o-i-ve",
    "SPID": "spid", "NASA": "nasa", "LDPR": "el-de-pe-er", "AES": "a-e-es", "YUNESKO": "yunesko",
    "UNESCO": "yunesko", "YUNISEF": "yunisef", "UNICEF": "yunisef", "FVV": "ef-ve-ve", "SSV": "es-es-ve",
    "COVID": "kovid", "YAIM": "ya-i-em", "MCHJ": "em-che-je", "XXR": "xa-xa-er", "KGB": "ka-ge-be",
    "DNK": "de-en-ka", "OMON": "omon", "ID": "i-de", "BBCUZBEK": "bi-bi-si uzbek", "USD": "dollar",
    "EUR": "yevro", "RUB": "rubl", "UZS": "so'm",
}
#: Respelling of frequent foreign (English) words, lowercase (J; frontend_notes 6). Values must not be keys.
RESPELL: dict[str, str] = {
    "facebook": "feysbuk", "youtube": "yutub", "twitter": "tvitter", "whatsapp": "vatsap", "google": "gugl",
    "iphone": "ayfon", "the": "ze", "news": "nyus", "watch": "uoch", "human": "xyuman", "rights": "rayts",
    "times": "tayms", "covid": "kovid", "bbc": "bi-bi-si", "bbcuzbek": "bi-bi-si uzbek", "com": "kom",
    "www": "ve-ve-ve", "telegram": "telegram", "instagram": "instagram",
}
#: Hyphenated spellings that are one word when read (typesetting syllabification of datelines in the source).
_DEHYPHENATE: dict[str, str] = {"zay-ni-lar": "zaynilar", "fa-ri-da": "farida", "qusha-da-si": "qushadasi"}
#: Particles and verb suffixes that may follow a closing quote mark inside a word (`keldi"mi`, `chux"lash`).
_QUOTE_TAIL_RE = re.compile("(?:" + "|".join(sorted(set(_MORPHEMES) | {"mi", "ku", "dir", "la", "lash", "lan", "lay"},
                                                     key=len, reverse=True)) + ")+")
#: Dotted abbreviations (lowercase, final dot removed): IMLO 82.
_DOTTED: dict[str, str] = {"v.b": "va boshqalar", "sh.k": "shu kabilar", "h.k": "hokazo"}
_TLDS = frozenset({"com", "uz", "ru", "org", "net", "info", "tv", "io", "gov", "edu", "kz", "kg", "tj", "tr",
                   "de", "uk", "me", "report"})

#: Units expanded directly after a number (IMLO 80 forms); `kv` combines with the next unit.
UNITS: dict[str, str] = {
    "kg": "kilogramm", "g": "gramm", "gr": "gramm", "mg": "milligramm", "t": "tonna", "km": "kilometr",
    "m": "metr", "sm": "santimetr", "mm": "millimetr", "l": "litr", "ml": "millilitr", "kVt": "kilovatt",
    "MVt": "megavatt", "GVt": "gigavatt", "Vt": "vatt", "sek": "soniya", "min": "daqiqa", "kv": "kvadrat",
    "km²": "kvadrat kilometr", "m²": "kvadrat metr", "m³": "kub metr", "°": "daraja", "°C": "daraja",
    "°S": "daraja", "mln": "million", "mlrd": "milliard", "trln": "trillion",
}
_ANYWHERE_UNITS = {"mln": "million", "mlrd": "milliard", "trln": "trillion"}
_UNIT_SUFFIX = frozenset({"", "dan", "da", "ga", "gacha", "ni", "ning", "lik", "li", "dagi", "lar", "larda"})
_CURRENCY: dict[str, str] = {"$": "dollar", "€": "yevro", "£": "funt", "₽": "rubl", "¥": "iyena"}
_CURRENCY_WORD = re.compile(r"(?:dollar|yevro|evro|funt|rubl|iyena)")
_SYM = "$€£₽¥"
#: Words of the signs written on a number (`5%`, `30°C`, `+5`, `$5`).
_SIGN_WORDS: dict[str, str] = {"%": "foiz", "°": "daraja", "°C": "daraja", "°S": "daraja", "+": "plyus", **_CURRENCY}
_SIGN = f"%|°[CS]?|[{_SYM}]"
_VULGAR: dict[str, str] = {"½": "yarim", "¼": "chorak", "¾": "to'rtdan uch", "⅓": "uchdan bir",
                           "⅔": "uchdan ikki"}

# --------------------------------------------------------------------------------------------- characters

_APOSTROPHES = "ʻʼ‘’`´′ʹ‛＇ʽ"
_QUOTES = "«»“”„‟\"‹›"
_BRACKETS = "()[]{}"
_EN_DASHES = "–‒―"
_HYPHENS = "‐‑−"
_KEEP_SYMBOLS = frozenset("'-—.,?!:;%+/$€£₽¥½¼¾⅓⅔°²³") | frozenset(_QUOTES) | frozenset(_BRACKETS) \
    | frozenset(_EN_DASHES)
_SYMBOL_WORDS = {"&": " va ", "№": " raqam ", "=": " teng ", "*": "", "#": "", "@": ""}
_CYR = re.compile("[Ѐ-ԯ]")
_LATIN_OK = frozenset("abcdefghijklmnopqrstuvwxyz'")
_NUM = r"\d+(?:[.,]\d+)*"
#: A range with a percent, degree or currency sign on either end (`5-10%`, `5%-10%`, `$5-10`, `100-200$`).
_UNIT_RANGE = re.compile(f"([{_SYM}])?({_NUM})({_SIGN})?-([{_SYM}])?({_NUM})({_SIGN})?(.*)")
_PUNCT_SET = frozenset(PUNCT)
_LEAD_STRIP = frozenset(",.?!:;—'")


def _char_class(ch: str) -> str:
    if ch.isspace():
        return " "
    if ch in _APOSTROPHES:
        return "'"
    if ch in _HYPHENS:
        return "-"
    if ch == "…":
        return "..."                                 # handled with `...` (a range dash between numbers)
    if ch in _SYMBOL_WORDS:
        return _SYMBOL_WORDS[ch]
    if ch.isalnum() or ch in _KEEP_SYMBOLS:
        return ch
    cat = unicodedata.category(ch)
    if cat == "Cf":
        return ""                                    # zero-width space, soft hyphen, BOM, bidi marks
    if cat.startswith("M"):
        return ch                                    # combining marks stay with their letter (stripped later)
    return " "


def _vowel_count(word: str) -> int:
    return sum(c in "aeiouAEIOU" for c in word)


def _soft_hyphen(m: re.Match[str]) -> str:
    """`ke- yin` -> keyin: a line-break hyphen left in the source joins its two halves.

    The halves are joined when the right one is a single syllable (`nima- ga`, `irg'iganim- ni`) or the left one
    is a single open syllable (`jo- yiga`, `ke- yingina`); two longer halves are a compound written with a stray
    space (`aql- zakovat`, `shahri- afsonaviy`) and stay two words.
    """
    left, right = m.group(1), m.group(2)
    if _vowel_count(right) == 1 or (_vowel_count(left) == 1 and re.search(r"[aeiouAEIOU]'?$", left)):
        return left + right
    return m.group(0)


def _clean(text: str, flags: set[str]) -> str:
    """Step 1: character-level unification (see the module docstring)."""
    text = unicodedata.normalize("NFC", text)
    if _CYR.search(text):
        from frontend.translit import cyr2lat     # lazy: translit is only needed for stray Cyrillic
        text = unicodedata.normalize("NFC", cyr2lat(text))
        flags.add("foreign_char")
    text = "".join(_char_class(ch) for ch in text)
    # quotes: deleted between a word and its suffix or particle ("O'zbekiston"ning, keldi"mi), a space elsewhere
    # (kelibsan"dedi)
    text = re.sub(f"(?<=[\\w'])[{_QUOTES}]+(?=([\\w']+))",
                  lambda m: "" if _QUOTE_TAIL_RE.fullmatch(m.group(1)) else " ", text)
    text = re.sub(f"[{_QUOTES}]", " ", text)
    # a spaced `ga` after a number that ends a sentence, closes a bracket or precedes a number: hectares (IMLO 80)
    text = re.sub(r"(?<![\w:.,-])(\d+(?:[.,]\d+)?) ga(?=\s*[)\]]|\s*[.!?;]?\s*$|\s+\d)", r"\1 gektar", text)
    text = re.sub(f"[{re.escape(_BRACKETS)}]", " ", text)
    # a line-break hyphen before a lowercase word part: `ke- yin` -> keyin (see `_soft_hyphen`)
    text = re.sub(r"((?<![\w'-])[^\W\d_](?:[^\W\d_]|')*)- +([a-z][a-z']*)(?![\w'-])", _soft_hyphen, text)
    # ellipses between numbers are a range dash (`-3...-8`); this runs before the dash rules below, so that the
    # sign of the second number survives
    text = re.sub(r"(?<=\d)\.{2,}(?=[+\-]?\d)", " — ", text)
    # dashes: an en dash between two alphanumerics (or after % / °: `5%–10%`) is a hyphen, otherwise a dash;
    # `--` and spaced `-` are dashes
    text = re.sub(f"(?<=[\\w%°])[{_EN_DASHES}](?=[\\w{_SYM}])", "-", text)
    text = re.sub(f"[{_EN_DASHES}]", " — ", text)
    text = re.sub(r"-{2,}", " — ", text)
    text = text.replace("—", " — ")
    text = re.sub(r"(?<!\S)-+(?!\S)", " — ", text)
    # `qanday?-` / `dedi,-`: a dialogue dash, not a hyphen; a hyphen before a digit is a minus (`harorat:-5`)
    text = re.sub(r"(?<=[,.?!:;])-+(?!\d)", " — ", text)
    text = re.sub(r"(?<=[,.?!:;])'+", "", text)     # a closing quote mark after punctuation (`so'z.'`)
    # other ellipses: a full stop
    text = re.sub(r"\.{2,}", ".", text)
    # `/` is a fraction only between digits
    text = re.sub(r"(?<!\d)/|/(?!\d)", " ", text)
    # glued punctuation: `so'z,so'z`, `dedi:Salom`, `keldi.Keyin`, `J.Aripov`, `harorat:-5`, `sovuq.-3`
    text = re.sub(r"([,;:!?])(?=[^\W\d_]|[+\-]\d)", r"\1 ", text)
    text = re.sub(r"\.(?=[A-Z][a-z'])|(?<=[^\W\d_])\.(?=[+\-]\d)", ". ", text)
    # space-grouped thousands: 1 000 000 (also NBSP / U+202F, already spaces here)
    text = re.sub(r"(?<![\d.,])\d{1,3}(?: \d{3})+(?![\d])",
                  lambda m: m.group().replace(" ", ""), text)
    return re.sub(r" {2,}", " ", text).strip()


# --------------------------------------------------------------------------------------------- word helpers

def _apostrophes(word: str) -> str:
    """Positional apostrophe rule on one hyphen-free word (original case)."""
    if "'" not in word:
        return word
    out: list[str] = []
    i, n = 0, len(word)
    while i < n:
        if word[i] != "'":
            out.append(word[i])
            i += 1
            continue
        j = i
        while j < n and word[j] == "'":
            j += 1
        prev = word[i - 1] if i else ""
        nxt = word[j] if j < n else ""
        if prev and prev in "oOgG":
            out.append("'")                          # o'/g' (a doubled o'' collapses, IMLO 32)
        elif prev.isalpha() and nxt.isalpha() and not (
                _is_consonant(prev) and _is_consonant(nxt) and (prev + nxt).lower() != "sh"):
            out.append("'")                          # tutuq between two letters; the s'h separator (IMLO 17)
        i = j                                        # at a word edge, or a quote mark / English possessive
        #                                              between two consonants (davlat'ga, Gallup'ning): removed
    return "".join(out)


def _is_consonant(ch: str) -> bool:
    """An ASCII consonant letter (Uzbek has no tutuq between two consonants, only the s'h separator)."""
    return ch.isascii() and ch.isalpha() and ch.lower() not in "aeiou"


def _closing_quotes(toks: list[_Tok]) -> None:
    """Single quotes used as quotation marks (`U 'Yangi kino' dedi.`): drop the closing one after o / g.

    A word-final apostrophe after o or g is normally the letter o' / g'. After an opening single quote (a token
    that starts with an apostrophe) it may be the closing quote instead. The last such candidate before the
    sentence ends (or before the next opening quote) is taken as the closing quote, unless a definite closing
    quote (after another letter, `tili'`, or doubled, `bog''`) comes first. Tokens are changed in place.
    """
    is_open = False
    pending: _Tok | None = None
    for tok in toks:
        if "'" in tok.lead:
            if pending is not None:
                pending.core = pending.core[:-1]
            is_open, pending = True, None
        if is_open and tok.core.endswith("'"):
            body = tok.core.rstrip("'")
            if len(tok.core) - len(body) == 1 and body[-1:] in ("o", "O", "g", "G"):
                pending = tok
            else:
                is_open, pending = False, None
        if any(mark in tok.trail for mark in ".?!"):
            if is_open and pending is not None:
                pending.core = pending.core[:-1]
            is_open, pending = False, None
    if pending is not None:
        pending.core = pending.core[:-1]


def _strip_accents(word: str) -> str:
    special = {"ß": "ss", "æ": "ae", "ø": "o", "ı": "i", "ł": "l", "đ": "d", "þ": "th", "œ": "oe"}
    word = "".join(special.get(c, c) for c in word)
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))


def _foreign_letters(word: str) -> str:
    """Map c / w / ph of a lowercase foreign word onto the Uzbek letters (c -> s before e/i/y, else k)."""
    word = word.replace("ph", "f").replace("w", "v")
    word = re.sub(r"sc(?=[eiy])", "s", word)
    out: list[str] = []
    for k, c in enumerate(word):
        if c != "c":
            out.append(c)
            continue
        nxt = word[k + 1:k + 2]
        if nxt == "h":
            out.append("c")                          # the Uzbek digraph ch
        elif nxt == "k":
            continue                                 # ck -> k
        elif nxt in ("e", "i", "y"):
            out.append("s")
        else:
            out.append("k")
    return "".join(out)


def _has_foreign_c(word: str) -> bool:
    low = word.lower()
    return "w" in low or bool(re.search(r"c(?!h)", low))


@dataclass
class _Tok:
    lead: str
    core: str
    trail: str


def _peel(raw: str) -> _Tok:
    i, n = 0, len(raw)
    while i < n and (raw[i] in _LEAD_STRIP or (raw[i] == "-" and not raw[i + 1:i + 2].isdigit())):
        i += 1
    j = n
    while j > i and raw[j - 1] in _PUNCT_SET:
        j -= 1
    return _Tok(raw[:i], raw[i:j], raw[j:])


_ROMAN = re.compile(r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_ROMAN_VALUES = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}
_ROMAN_PREV = frozenset({"qism", "bob", "jild", "tom", "kitob", "bo'lim", "fasl"})
#: Numerals of I, V, X only (1-39): read before any lowercase word and in ranges. C, D, L, M are left out, so that
#: abbreviations such as CD, CV, DC, MC, MM, XL stay abbreviations.
_ROMAN_PLAIN = re.compile(r"[IVX]+")


def _roman_value(s: str) -> int:
    total = 0
    for k, c in enumerate(s):
        v = _ROMAN_VALUES[c]
        total += -v if k + 1 < len(s) and _ROMAN_VALUES[s[k + 1]] > v else v
    return total


def _is_roman(s: str) -> bool:
    return bool(s) and _ROMAN.fullmatch(s) is not None


def _caps_units(part: str) -> tuple[list[str], list[int]]:
    """Greedy letter units of an all-caps prefix and the end position after each unit."""
    units: list[str] = []
    ends: list[int] = []
    p, n = 0, len(part)
    while p < n:
        two = part[p:p + 2]
        if two in _DIGRAPH_UNITS or two in _TITLE_DIGRAPHS:
            units.append(two.upper())
            p += 2
        elif part[p].isascii() and part[p].isupper():
            units.append(part[p])
            p += 1
        else:
            break
        ends.append(p)
    return units, ends


_CODA_FIRST = frozenset({"R", "L", "M", "N", "S", "SH", "X", "F", "Z", "Y"})


def _is_consonant_unit(u: str) -> bool:
    return u not in _VOWEL_UNITS and u not in _IOTATED_UNITS


def _pronounceable(units: list[str]) -> bool:
    """J: whether an unknown all-caps token is read as a word (NATO, BAXT, SPID) rather than spelled (BMT, OTM).

    Needs >= 3 letter units (three only with o' g' sh ch) and a vowel; no two adjacent vowels in a token of up
    to 4 units (OAV, IATA; UZAUTO is read); no run of >= 3 consonants; no doubled final consonant; a word-initial
    consonant pair only as s+C or C+r/l (SPID, TRANS); a word-final pair only after r l m n s sh x f z y or
    before s (BAXT, ZAGS).
    """
    if len(units) < 3 or not any(not _is_consonant_unit(u) for u in units):
        return False
    if len(units) == 3 and not any(u in ("O'", "G'", "SH", "CH") for u in units):
        return False                                 # three initials are spelled (TIV, JOD); SO'Z is read
    run = 0
    for k, u in enumerate(units):
        if u in _VOWEL_UNITS:
            if k and not _is_consonant_unit(units[k - 1]) and len(units) <= 4:
                return False
            run = 0
        elif u in _IOTATED_UNITS:
            run = 0
        else:
            run += 1
            if run >= 3:
                return False
    if units[-1] == units[-2] and _is_consonant_unit(units[-1]):
        return False
    if _is_consonant_unit(units[0]) and _is_consonant_unit(units[1]) \
            and not (units[0] == "S" or units[1] in ("R", "L")):
        return False
    if _is_consonant_unit(units[-1]) and _is_consonant_unit(units[-2]) \
            and not (units[-2] in _CODA_FIRST or units[-1] == "S"):
        return False
    return True


def _spell(units: list[str]) -> str:
    return "-".join(LETTER_NAMES[u] for u in units)


# --------------------------------------------------------------------------------------------- processor

class _Processor:
    """Reads the token list left to right; handlers may consume following tokens (suffixes, units, scales)."""

    def __init__(self, toks: list[_Tok], flags: set[str]) -> None:
        self.toks = toks
        self.flags = flags
        self.pieces: list[tuple[str, str]] = []      # ("w", words) or ("p", mark)

    # ------------------------------------------------------------------ driver
    def run(self) -> None:
        i, n = 0, len(self.toks)
        while i < n:
            tok = self.toks[i]
            for mark in tok.lead:
                if mark in _PUNCT_SET:
                    self.pieces.append(("p", mark))
            if not tok.core:
                self._marks(tok.trail)
                i += 1
                continue
            words, j, trail = self._core(i)
            for w in words:
                if w:
                    self.pieces.append(("w", w))
            self._marks(trail)
            i = max(j, i + 1)

    def _marks(self, trail: str) -> None:
        for mark in trail:
            if mark in _PUNCT_SET:
                self.pieces.append(("p", mark))

    def _last_word(self) -> str:
        for kind, text in reversed(self.pieces):
            if kind == "w":
                return text.rsplit(" ", 1)[-1]
            return ""
        return ""

    def _peek(self, j: int, trail: str) -> _Tok | None:
        """Token j if it directly follows (no punctuation in between)."""
        if trail or j >= len(self.toks) or self.toks[j].lead:
            return None
        return self.toks[j]

    def _sentence_dot(self, j: int) -> bool:
        """Whether a dot after an abbreviation ending at token j-1 also ends a sentence."""
        if j >= len(self.toks):
            return True
        nxt = self.toks[j].lead + self.toks[j].core
        return nxt[:1].isupper()

    def _dot_trail(self, trail: str, j: int) -> str:
        """Drop the abbreviation dot (`mlrd.`, `v.b.`) unless it also ends the sentence."""
        if trail.startswith(".") and not self._sentence_dot(j):
            return trail[1:]
        return trail

    # ------------------------------------------------------------------ one token
    def _core(self, i: int) -> tuple[list[str], int, str]:
        tok = self.toks[i]
        core, trail = tok.core, tok.trail
        if re.search(r"[\d½¼¾⅓⅔]", core):
            return self._number(core, i, trail)
        if core in _CURRENCY:
            return [_CURRENCY[core]], i + 1, trail
        if core == "%":
            return ["foiz"], i + 1, trail
        if core == "+":
            return ["plyus"], i + 1, trail
        if core in ("°", "°C", "°S"):
            return ["daraja"], i + 1, trail
        roman = self._roman(core, i)
        if roman is not None:
            return self._post([roman], i + 1, trail, units=False)
        low = core.lower()
        if low in _DOTTED:
            return [_DOTTED[low]], i + 1, self._dot_trail(trail, i + 1)
        if low in _ANYWHERE_UNITS:
            return [_ANYWHERE_UNITS[low]], i + 1, self._dot_trail(trail, i + 1)
        words, kind = self._phrase(core)
        j = i + 1
        # a spaced suffix after an abbreviation, a foreign word or a consonant letter (not the pronoun in `U da`)
        if (kind in ("abbrev", "foreign") or kind == "letter" and words[-1] not in ("a", "e", "i", "o", "u", "o'")) \
                and not trail:
            t = self._peek(j, trail)
            if t is not None and t.core.islower() and t.core in _SPACED_SUFFIX:
                words[-1] = attach_suffix(words[-1], t.core.lower())
                trail, j = t.trail, j + 1
        if kind == "letter" and trail.startswith(".") and j < len(self.toks):
            trail = trail[1:]                       # an initial: `Sh. Rashidov` (a dot ends only the text)
        return words, j, trail

    def _roman(self, core: str, i: int) -> str | None:
        """Ordinal words of a Roman numeral (or a Roman range) in an ordinal context, else None."""
        hyph = None
        suffix = ""
        if "-" in core:
            parts = core.split("-")
            nums: list[str] = []
            while parts and len(nums) < 3 and _is_roman(parts[0]) and parts[0] not in ABBREV:
                nums.append(parts.pop(0))
            rest = "-".join(parts)
            if rest and not rest[:1].islower():
                return None
            if len(nums) == 2:                       # XIX-XX asrlar, VII-VIII-asrlarda
                va, vb = _roman_value(nums[0]), _roman_value(nums[1])
                if not (_ROMAN_PLAIN.fullmatch(nums[0]) and _ROMAN_PLAIN.fullmatch(nums[1]) and va < vb):
                    return None
                words = f"{ordinal(va)}-{ordinal(vb)}"
                return f"{words} {self._phrase(rest)[0][0]}" if rest else words
            if len(nums) != 1 or not rest:
                return None
            hyph = rest
            core = nums[0]
        m = re.fullmatch(r"([IVXLCDM]+)'?([a-z]+)", core)
        if m and _SUFFIX_RE.fullmatch(m.group(2)):
            core, suffix = m.group(1), m.group(2)            # Yelizaveta IIning
        if not _is_roman(core) or core in ABBREV:
            return None
        value = _roman_value(core)
        if hyph is not None:
            return f"{ordinal(value)} {self._phrase(hyph)[0][0]}"
        words = attach_suffix(ordinal(value), suffix)
        tok = self.toks[i]
        nxt = self._peek(i + 1, tok.trail)
        nlow = nxt.core.lower() if nxt is not None else ""
        if nlow.startswith(("asr", "sinf")):
            return words
        if len(self.toks) == 1:
            return words                             # a heading: the whole text is the numeral
        prev = self.toks[i - 1] if i > 0 else None
        prev_ok = prev is not None and not prev.trail and not tok.lead
        if prev_ok and prev.core.lower() in _ROMAN_PREV:
            return words
        if len(core) >= 2:
            if prev_ok and prev.core[:1].isupper() and not prev.core.isupper():
                return words                         # after a name: Yelizaveta II, Charlz III
            if nxt is not None and nxt.core[:1].isupper() and not re.search(r"\d", nxt.core):
                return words                         # before a capitalised word: XXII Qishki
            if nxt is not None and nxt.core[:1].islower() and _ROMAN_PLAIN.fullmatch(core):
                return words                         # before a lowercase word: II jahon urushi, III darajali
        return None

    # ------------------------------------------------------------------ words
    def _phrase(self, core: str) -> tuple[list[str], str]:
        """Words of a digit-free core and its kind: word / abbrev / foreign / letter / domain."""
        low = core.lower()
        if low in _DOTTED:
            return [_DOTTED[low]], "word"
        if "." in core:
            parts = core.split(".")
            if len(parts) >= 2 and all(parts) and parts[-1].lower() in _TLDS:
                self.flags.add("latin_foreign_word")
                return [" nuqta ".join(self._phrase(p.lower())[0][0] for p in parts)], "domain"
            m = re.fullmatch(r"(.+)\.([a-z]+)", core)
            if m and _SUFFIX_RE.fullmatch(m.group(2)) and self._abbrev(m.group(1)) is not None:
                w, kind = self._abbrev(m.group(1))
                return [attach_suffix(w, m.group(2))], kind
            words: list[str] = []
            kind = "word"
            for p in parts:
                if p:
                    ws, kind = self._phrase(p)
                    words += ws
            return (words or [""]), kind
        if "-" in core:
            joined = low.replace("-", "")
            if low in _DEHYPHENATE:
                return [_DEHYPHENATE[low]], "word"
            if _MONTH_RE.fullmatch(joined) and joined != low:
                return [_MONTH_CANON.sub(r"\1tabr", joined)], "word"
            outs: list[str] = []
            kinds: list[str] = []
            # two or more parts with letters: the hyphen survives in the output (a letter-free part vanishes)
            multi = sum(1 for part in core.split("-") if re.search(r"[A-Za-z]", part)) >= 2
            for part in core.split("-"):
                if not part:
                    continue
                if outs and kinds[-1] in ("abbrev", "foreign", "letter") and part.islower() \
                        and _SUFFIX_RE.fullmatch(part):
                    outs[-1] = attach_suffix(outs[-1], part)
                    continue
                w, kind = self._simple(part)
                if kind == "letter" and multi and part.islower() and part not in ("c", "w"):
                    w, kind = part, "word"           # a lowercase hyphen part keeps its letters (qil-mi-sh)
                if w:
                    outs.append(w)
                    kinds.append(kind)
            return ["-".join(outs)], (kinds[-1] if kinds else "word")
        w, kind = self._simple(core)
        return [w], kind

    def _abbrev(self, part: str) -> tuple[str, str] | None:
        """An all-caps abbreviation with an optional lowercase suffix, else None."""
        units, ends = _caps_units(part)
        if not units:
            return None
        if len(units) == 1:
            if ends[0] != len(part):
                return None                          # a capitalised word (Ota, Shahar)
            return LETTER_NAMES[units[0]], "letter"
        for k in range(len(units), 1, -1):
            stem_units = units[:k]
            tail = part[ends[k - 1]:]
            if tail and not (tail.islower() and _SUFFIX_RE.fullmatch(tail)):
                continue
            stem = part[:ends[k - 1]]
            if sum(c.isupper() for c in stem) < 2:
                continue
            key = "".join(stem_units)
            if key in ABBREV:
                return attach_suffix(ABBREV[key], tail), "abbrev"
            self.flags.add("unknown_abbrev")
            if any(u in ("W", "C") for u in stem_units):
                self.flags.add("latin_foreign_word")
            if (len(stem_units) == 2 and key in _SHORT_WORDS) or _pronounceable(stem_units):
                word = _foreign_letters(stem.lower()) if _has_foreign_c(stem) else stem.lower()
                return attach_suffix(word, tail), "abbrev"
            return attach_suffix(_spell(stem_units), tail), "abbrev"
        return None

    def _respell(self, low: str) -> str | None:
        if low in RESPELL:
            return RESPELL[low]
        for k in range(len(low) - 1, 2, -1):
            stem, tail = low[:k], low[k:]
            if stem in RESPELL and _SUFFIX_RE.fullmatch(tail):
                return attach_suffix(RESPELL[stem], tail)
        return None

    def _simple(self, part: str) -> tuple[str, str]:
        """One hyphen-free, dot-free, digit-free word."""
        if "'" in part.strip("'"):
            m = re.fullmatch(r"(.+?)'+([a-z]+)", part)
            if m and _SUFFIX_RE.fullmatch(m.group(2)):
                stem = m.group(1)
                if (sum(c.isupper() for c in stem) >= 2 or (len(stem) == 1 and stem.isupper())
                        or _has_foreign_c(stem) or not stem.isascii() or stem.lower() in RESPELL
                        or re.search(r"[a-z][A-Z]", stem)):
                    w, kind = self._simple(stem)
                    if kind == "word":
                        self.flags.add("latin_foreign_word")
                        kind = "foreign"
                    return attach_suffix(w, m.group(2)), kind
        a = self._abbrev(part)
        if a is not None:
            return a
        low = part.lower()
        r = self._respell(low.strip("'"))
        if r is not None:
            self.flags.add("latin_foreign_word")
            return r, "foreign"
        w = _apostrophes(part).lower()
        kind = "word"
        if not all(c in _LATIN_OK for c in w):
            if not w.isascii():
                if any(not c.isascii() and unicodedata.name(c, "").startswith("LATIN") for c in w):
                    self.flags.add("latin_foreign_word")
                w = _strip_accents(w)
                self.flags.add("foreign_char")
                kind = "foreign"
            dropped = {c for c in w if c not in _LATIN_OK}
            if dropped:
                if any(c.isdigit() for c in dropped):
                    self.flags.add("unexpanded_digit")
                if any(not c.isdigit() for c in dropped):
                    self.flags.add("foreign_char")
                w = _apostrophes("".join(c for c in w if c in _LATIN_OK))
        if _has_foreign_c(w):
            w = _foreign_letters(w)
            self.flags.add("latin_foreign_word")
            kind = "foreign"
        w = w.strip("'") if not w.endswith(("o'", "g'")) else w.lstrip("'")
        if w in _ANYWHERE_UNITS:
            return _ANYWHERE_UNITS[w], "word"              # `mlrd.so'm`, `mln'` (the dot / apostrophe split off)
        if _MONTH_CANON.match(w) and _MONTH_RE.fullmatch(w):
            w = _MONTH_CANON.sub(r"\1tabr", w)             # official sentyabr / oktyabr -> sentabr / oktabr
        if len(w) == 1 and w not in "aeiou" and w.upper() in LETTER_NAMES:
            return LETTER_NAMES[w.upper()], "letter"
        if w in ("sh", "ch", "g'"):
            return LETTER_NAMES[w.upper()], "letter"
        return w, kind

    # ------------------------------------------------------------------ numbers
    def _post(self, words: list[str], j: int, trail: str, *, units: bool = True) -> tuple[list[str], int, str]:
        """Units and a spaced suffix after a number phrase."""
        if units:
            while True:
                t = self._peek(j, trail)
                u = self._unit(t.core) if t is not None else None
                if u is None:
                    break
                words = words + [u]
                trail, j = self._dot_trail(t.trail, j + 1), j + 1
                if u != "kvadrat":
                    break
        t = self._peek(j, trail)
        if t is not None and t.core.islower() and t.core in _SPACED_SUFFIX:
            words = words[:-1] + [attach_suffix(words[-1], t.core.lower())]
            trail, j = t.trail, j + 1
        return words, j, trail

    @staticmethod
    def _unit(core: str) -> str | None:
        if core in UNITS:
            return UNITS[core]
        for key in sorted(UNITS, key=len, reverse=True):
            if core.startswith(key) and core[len(key):] in _UNIT_SUFFIX and key not in ("g", "t", "m", "l"):
                return attach_suffix(UNITS[key], core[len(key):])
        return None

    def _next_low(self, j: int, trail: str) -> str:
        """Lowercase core of the directly following token (a hyphenated month `de-kabr` joined)."""
        t = self._peek(j, trail)
        if t is None:
            return ""
        low = t.core.lower()
        if "-" in low and _MONTH_RE.fullmatch(low.replace("-", "")):
            return low.replace("-", "")
        return low

    def _read(self, s: str, nxt_low: str) -> tuple[str, int | None]:
        """Words of a number string (integer, grouped thousands, decimal) and its integer value if any."""
        if s.isdigit():
            if len(s) > 15:
                self.flags.add("unexpanded_digit")
                return _digits_words(s), None
            return cardinal(int(s)), int(s)
        m = re.fullmatch(r"(\d{1,3})((?:([.,])\d{3})(?:\3\d{3})*)", s)
        if m:
            groups = m.group(2)[1:].split(m.group(3))
            decimal = len(groups) == 1 and (m.group(1) == "0" or _SCALE_RE.match(nxt_low) is not None)
            if not decimal:
                value = int(m.group(1) + "".join(groups))
                return cardinal(value), value
        m = re.fullmatch(r"(\d+)[.,](\d+)", s)
        if m:
            if len(m.group(1)) > 15 or len(m.group(2)) > 15:
                self.flags.add("unexpanded_digit")
                return " ".join(_digits_words(x) for x in m.groups()), None
            return _decimal(m.group(1), m.group(2)), None
        self.flags.add("unexpanded_digit")
        return " ".join(cardinal(int(x)) if len(x) <= 15 else _digits_words(x)
                        for x in re.findall(r"\d+", s)), None

    def _ordinal_ctx(self, value: int | None, s: str, nxt_low: str) -> bool:
        if value is None:
            return False
        if len(s) == 4 and 1000 <= value <= 2100 and _YIL_RE.match(nxt_low):
            return True
        return 1 <= value <= 31 and _MONTH_RE.fullmatch(nxt_low) is not None

    def _time(self, h: str, mm: str) -> str:
        words = [cardinal(int(h))]
        if mm != "00":
            words.append(_group_digits(mm) if mm.startswith("0") else cardinal(int(mm)))
        return " ".join(words)

    def _rest(self, words: str, value: int | None, s: str, rest: str) -> str:
        """Attach a letter tail written on a number (`19ning`, `5ta`, `5-chi`, `5kg`, `30SM`)."""
        if not rest:
            return words
        low = rest.lower().lstrip("'")
        m = _ORD_MARKER.fullmatch(low)
        if m and value is not None and _is_suffix_or_empty(m.group(2)):
            return attach_suffix(ordinal(value), m.group(2))
        if rest.islower() and _SUFFIX_RE.fullmatch(low):
            return attach_suffix(words, low)
        unit = self._unit(rest)
        if unit is not None:
            return f"{words} {unit}"
        if value is not None and (_YIL_RE.match(low) and len(s) == 4 and 1000 <= value <= 2100
                                  or 1 <= value <= 31 and _MONTH_RE.fullmatch(low)):
            return f"{ordinal(value)} {self._phrase(rest)[0][0]}"
        return " ".join([words] + self._phrase(rest)[0])

    def _number(self, core: str, i: int, trail: str) -> tuple[list[str], int, str]:
        j = i + 1
        nxt_low = self._next_low(j, trail)
        if re.search(r"\d{16,}", re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", core)):
            self.flags.add("unexpanded_digit")                               # beyond 10^15: digit by digit

        m = re.fullmatch(r"\+(\d+)", core)                                  # +44 78-58-86
        if m:
            words = ["plyus", _group_digits(m.group(1))]
            while True:
                t = self._peek(j, trail)
                if t is None or not re.fullmatch(r"\d{2,3}(?:-\d{2,3})*", t.core):
                    break
                words += [_group_digits(g) for g in t.core.split("-")]
                trail, j = t.trail, j + 1
            return words, j, trail
        m = re.fullmatch(r"\+(\d.*)", core)                                 # +30°C, +5%, +2,5
        if m:
            words, j, trail = self._number(m.group(1), i, trail)
            return ["plyus"] + words, j, trail
        m = re.fullmatch(r"(\d+)\+", core)                                  # 18+
        if m:
            return [cardinal(int(m.group(1))), "plyus"], j, trail
        m = re.fullmatch(r"-(\d.*)", core)                                  # -15, but Covid -19
        if m:
            words, j, trail = self._number(m.group(1), i, trail)
            if self._last_word() != "kovid":
                words = ["minus"] + words
            return words, j, trail
        m = _UNIT_RANGE.fullmatch(core)                                     # 5-10%, 5%-10%, $5-10, 100-200$
        if m and any(m.group(k) for k in (1, 3, 4, 6)):
            out = self._unit_range(m, j, trail, nxt_low)
            if out is not None:
                return out
        m = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})(\D*)", core)  # 14:00-16:00
        if m and all(int(m.group(k)) <= 24 for k in (1, 3)) and all(int(m.group(k)) <= 59 for k in (2, 4)):
            words = f"{self._time(m.group(1), m.group(2))}-{self._time(m.group(3), m.group(4))}"
            if m.group(5):
                words = self._rest(words, None, "", m.group(5).lstrip("-"))
            return self._post([words], j, trail, units=False)
        m = re.fullmatch(f"([{_SYM}])({_NUM})(.*)|({_NUM})([{_SYM}])(.*)", core)  # $300, 300$
        if m:
            sym, num, rest = (m.group(1), m.group(2), m.group(3)) if m.group(1) else \
                (m.group(5), m.group(4), m.group(6))
            if not re.search(r"\d", rest):
                return self._currency(_CURRENCY[sym], self._read(num, nxt_low)[0], rest, j, trail)
        m = re.fullmatch(f"({_NUM})%(\\D*)", core)                           # 80%, 7%ga, 100%li
        if m:
            words, _ = self._read(m.group(1), "")
            return self._unit_tail(f"{words} foiz", m.group(2), j, trail)
        m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})(\D*)", core)        # 04.10.2018, 01.09.2026-yilda
        if m and 1 <= int(m.group(1)) <= 31 and 1 <= int(m.group(2)) <= 12:
            out = self._date(m, j, trail)
            if out is not None:
                return out
        m = re.fullmatch(r"(\d{4})/(\d{2}|\d{4})(\D*)", core)                # 2025/2026, 2023/24 (years)
        if m:
            out = self._year_span(m, j, trail)
            if out is not None:
                return out
        m = re.fullmatch(r"(\d{1,2}):(\d{2})(\D+)?", core)                  # 14:30, 16:35da
        if m and int(m.group(1)) <= 24 and int(m.group(2)) <= 59:
            words = self._time(m.group(1), m.group(2))
            if m.group(3):
                words = self._rest(words, None, "", m.group(3))
            return self._post([words], j, trail, units=False)
        m = re.fullmatch(r"(\d+):(\d+)(\D+)?", core)                        # 1:0 (score)
        if m:
            words = f"{self._read(m.group(1), '')[0]}-{self._read(m.group(2), '')[0]}"
            if m.group(3):
                words = self._rest(words, None, "", m.group(3))
            return self._post([words], j, trail, units=False)
        m = re.fullmatch(r"(\d+)/(\d+)(\D+)?", core)                        # 2/3
        if m and int(m.group(2)) > 0:
            words = f"{cardinal(int(m.group(2)))}dan {cardinal(int(m.group(1)))}"
            if m.group(3):
                words = self._rest(words, None, "", m.group(3))
            return self._post([words], j, trail)
        m = re.fullmatch(r"(\d*)([½¼¾⅓⅔])(.*)", core)                       # 1½
        if m:
            words = (f"{cardinal(int(m.group(1)))} " if m.group(1) else "") + _VULGAR[m.group(2)]
            if m.group(3):
                words = self._rest(words, None, "", m.group(3))
            return self._post([words], j, trail)
        if re.fullmatch(r"\d{2,3}(?:-\d{2,3}){2,}", core):                   # 90-123-45-67
            return [" ".join(_group_digits(g) for g in core.split("-"))], j, trail
        m = re.fullmatch(f"({_NUM})-({_NUM})(?:(-?)(\\D+))?", core)         # 10-15, 7-8-asrlarda
        if m:
            return self._range(m, i, j, trail, nxt_low)
        if re.fullmatch(f"{_NUM}(?:-{_NUM}){{2,}}", core):                    # 1-2-3
            return ["-".join(self._read(g, "")[0] for g in core.split("-"))], j, trail
        m = re.fullmatch(r"(\d+)-(\D+)?", core)                             # 5-, 5-sinf, 1-si, 5-chi
        if m:
            return self._ordinal_hyphen(int(m.group(1)), m.group(2) or "", i, j, trail)
        m = re.fullmatch(f"({_NUM})(\\D+)?", core)                          # 5, 2,5, 19ning, 5kg
        if m:
            return self._plain_number(m.group(1), m.group(2) or "", i, j, trail, nxt_low)
        m = re.fullmatch(r"([^\d]*[^\W\d_]'?)-?(\d.*)", core)                # Covid-19, S-300, MH17
        if m:
            head = self._phrase(m.group(1))[0]
            sub, j, trail = self._number(m.group(2), i, trail)
            return [" ".join(head)] + sub, j, trail
        # fallback: every digit run is read as a cardinal, signs as their words, the rest as words
        self.flags.add("unexpanded_digit")
        out: list[str] = []
        for piece in re.split(r"(\d+)", core):
            if not piece:
                continue
            if re.fullmatch(r"\d+", piece):
                out.append(cardinal(int(piece)) if len(piece) <= 15 else _digits_words(piece))
                continue
            for sub in re.findall(f"°[CS]?|[%+{_SYM}]|[^\\W\\d_][\\w'.-]*", piece):
                if sub in _SIGN_WORDS:
                    out.append(_SIGN_WORDS[sub])
                else:
                    out += self._phrase(sub.strip("-.,:/'"))[0]
        return out, j, trail

    def _plain_number(self, s: str, rest: str, i: int, j: int, trail: str,
                      nxt_low: str) -> tuple[list[str], int, str]:
        prev = self.toks[i - 1].core.lower() if i > 0 and not self.toks[i - 1].trail else ""
        tm = re.fullmatch(r"(\d{1,2})\.(\d{2})", s)
        if tm and int(tm.group(1)) <= 24 and int(tm.group(2)) <= 59 and (
                prev == "soat" or rest.lower() in _TIME_SUFFIX or (not rest and nxt_low in _TIME_SUFFIX)):
            words = self._time(tm.group(1), tm.group(2))
            return self._post([self._rest(words, None, "", rest)], j, trail, units=False)
        words, value = self._read(s, nxt_low)
        if rest:
            return self._post([self._rest(words, value, s, rest)], j, trail)
        # `1900. yil`: a dot between a year and `yil` is an ordinal marker
        if trail == "." and value is not None and j < len(self.toks) \
                and not self.toks[j].lead and _YIL_RE.match(self.toks[j].core.lower()):
            return self._post([ordinal(value)], j, "", units=False)
        if value is not None and nxt_low[:1] == "y" and len(s) == 4 and 1000 <= value <= 2100 \
                and _Y_ABBREV.fullmatch(nxt_low):
            yil = _yil_form(nxt_low)                                         # 2026 y. -> ... yil; 2026 y.da
            if yil is not None:
                t = self.toks[j]
                return [ordinal(value), yil[0]], j + 1, (self._dot_trail(t.trail, j + 1) if yil[1] else t.trail)
        if self._ordinal_ctx(value, s, nxt_low):
            return self._post([ordinal(value)], j, trail, units=False)
        return self._post([words], j, trail)

    def _ordinal_hyphen(self, value: int, rest: str, i: int, j: int, trail: str) -> tuple[list[str], int, str]:
        low = rest.lower().lstrip("'")
        if not low:
            return self._post([ordinal(value)], j, trail, units=False)
        if 1000 <= value <= 2100 and _Y_ABBREV.fullmatch(low):
            yil = _yil_form(low)                                             # 2026-y. -> ... yil; 2026-y.da
            if yil is not None:
                return [f"{ordinal(value)} {yil[0]}"], j, (self._dot_trail(trail, j) if yil[1] else trail)
        m = _ORD_MARKER.fullmatch(low)
        if m and _is_suffix_or_empty(m.group(2)):
            return self._post([attach_suffix(ordinal(value), m.group(2))], j, trail, units=False)
        if low.startswith("ta") and _SUFFIX_RE.fullmatch(low):
            return self._post([attach_suffix(cardinal(value), low)], j, trail, units=False)
        if rest.islower() and _SUFFIX_RE.fullmatch(low):
            return self._post([attach_suffix(ordinal(value), low)], j, trail, units=False)
        return [ordinal(value)] + self._phrase(rest)[0], j, trail

    def _range(self, m: re.Match[str], i: int, j: int, trail: str,
               nxt_low: str) -> tuple[list[str], int, str]:
        a, b, hyph, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
        wa, va = self._read(a, "")
        wb, vb = self._read(b, nxt_low)
        ordinal_ctx = False
        if va is not None and vb is not None:
            if hyph and rest and not (rest.islower() and _SUFFIX_RE.fullmatch(rest.lower())):
                ordinal_ctx = True                                           # 7-8-asrlarda
            elif not rest:
                ordinal_ctx = (len(a) == 4 and 1000 <= va <= 2100 and _YIL_RE.match(nxt_low) is not None) or (
                    1 <= va <= 31 and 1 <= vb <= 31 and _MONTH_RE.fullmatch(nxt_low) is not None)
        if ordinal_ctx:
            words = f"{ordinal(va)}-{ordinal(vb)}"
            if rest:
                return [words] + self._phrase(rest)[0], j, trail
            return self._post([words], j, trail, units=False)
        words = f"{wa}-{wb}"
        if rest:
            words = self._rest(words, None, "", rest)
        return self._post([words], j, trail)

    def _unit_tail(self, phrase: str, rest: str, j: int, trail: str) -> tuple[list[str], int, str]:
        """A digit-free tail after `<number> foiz/daraja`: a suffix (`7%ga`) or a following word (`100%Cotton`)."""
        low = rest.lstrip("'-")
        if not rest:
            return self._post([phrase], j, trail, units=False)
        if low.islower() and _SUFFIX_RE.fullmatch(low):
            return self._post([attach_suffix(phrase, low)], j, trail, units=False)
        return [phrase] + self._phrase(rest)[0], j, trail

    def _unit_range(self, m: re.Match[str], j: int, trail: str,
                    nxt_low: str) -> tuple[list[str], int, str] | None:
        """`5-10%` / `5%-10%` -> besh-o'n foiz, `$5-10 mln` -> besh-o'n million dollar, `100-200$`, `20-25°C`."""
        pre_a, a, post_a, pre_b, b, post_b, rest = m.groups()
        names = {_SIGN_WORDS[s] for s in (pre_a, post_a, pre_b, post_b) if s}
        if len(names) != 1 or re.search(r"\d", rest) or ((pre_a or pre_b) and (post_a or post_b)):
            return None                                                      # mixed signs (`$5-10%`): fallback
        name = names.pop()
        words = f"{self._read(a, '')[0]}-{self._read(b, nxt_low)[0]}"
        if name in _CURRENCY.values():
            return self._currency(name, words, rest, j, trail)
        return self._unit_tail(f"{words} {name}", rest, j, trail)

    def _date(self, m: re.Match[str], j: int, trail: str) -> tuple[list[str], int, str] | None:
        """`DD.MM.YYYY` -> day month year `yil`; a following `yil` / `yilda` / `y.` (spaced or after `-`) is that
        `yil` (`01.09.2026 yilda`, `01.09.2026-yil`), a suffix goes on `yil` (`01.09.2026da`)."""
        base = f"{ordinal(int(m.group(1)))} {MONTHS[int(m.group(2)) - 1]} {ordinal(int(m.group(3)))}"
        tail = m.group(4)
        if not tail:
            t = self._peek(j, trail)
            yil = _yil_form(t.core.lower()) if t is not None else None
            if yil is None:
                return self._post([f"{base} yil"], j, trail, units=False)
            trail = self._dot_trail(t.trail, j + 1) if yil[1] else t.trail
            return self._post([f"{base} {yil[0]}"], j + 1, trail, units=False)
        low = tail.lstrip("-")
        yil = _yil_form(low) if low.islower() or low == "y" else None
        if yil is not None:
            return self._post([f"{base} {yil[0]}"], j, self._dot_trail(trail, j) if yil[1] else trail, units=False)
        if low.islower() and _SUFFIX_RE.fullmatch(low):
            return self._post([f"{base} {attach_suffix('yil', low)}"], j, trail, units=False)
        return None

    def _year_span(self, m: re.Match[str], j: int, trail: str) -> tuple[list[str], int, str] | None:
        """`2025/2026`, `2023/24` (a school year or a season) -> ordinal-ordinal, as `_range` reads `2017-18 yilgi`;
        any other `a/b` is left to the fraction rule."""
        a, bs, rest = int(m.group(1)), m.group(2), m.group(3)
        b = int(bs)
        full_b = b if len(bs) == 4 else a - a % 100 + b
        if len(bs) == 2 and full_b <= a:
            full_b += 100                                                    # 1999/00
        if not (1000 <= a <= 2100 and 0 < full_b - a <= 10):
            return None
        words = f"{ordinal(a)}-{ordinal(b if b else full_b)}"
        low = rest.lstrip("-")
        if not low:
            return self._post([words], j, trail, units=False)
        if low.islower() and _SUFFIX_RE.fullmatch(low):
            return self._post([attach_suffix(words, low)], j, trail, units=False)
        return [words] + self._phrase(low)[0], j, trail

    def _currency(self, name: str, words: str, rest: str, j: int, trail: str) -> tuple[list[str], int, str]:
        """`<words> <currency name>`, the name moved after a scale word (`$60 ming` -> oltmish ming dollar)."""
        phrase = [words]
        if rest:                                                             # $300dan
            low = rest.lstrip("-")
            if low.islower() and _SUFFIX_RE.fullmatch(low):
                return self._post([f"{words} {attach_suffix(name, low)}"], j, trail, units=False)
            return [f"{words} {name}"] + self._phrase(rest)[0], j, trail
        scale_suffix = ""
        t = self._peek(j, trail)
        if t is not None:
            sm = re.fullmatch(r"(ming|million|milliard|trillion|mln|mlrd|trln)\.?([a-z]*)", t.core.lower())
            if sm:
                phrase.append(_ANYWHERE_UNITS.get(sm.group(1), sm.group(1)))
                scale_suffix = sm.group(2)
                trail, j = self._dot_trail(t.trail, j + 1), j + 1
        t = self._peek(j, trail)
        following = t.core.lower() if t is not None else ""
        if following.startswith("aqsh"):
            t2 = self._peek(j + 1, t.trail)
            following = t2.core.lower() if t2 is not None else ""
        if not scale_suffix and _CURRENCY_WORD.match(following):
            return phrase, j, trail                                          # $300 dollardan, $410 ming AQSH dollari
        if scale_suffix and not _CURRENCY_WORD.match(following):
            phrase.append(attach_suffix(name, scale_suffix))                 # $23 millionlik -> million dollarlik
            return phrase, j, trail
        if scale_suffix:
            phrase[-1] = attach_suffix(phrase[-1], scale_suffix)
            return phrase, j, trail
        phrase.append(name)
        return self._post(phrase, j, trail, units=False)


# --------------------------------------------------------------------------------------------- assembly

def _assemble(pieces: list[tuple[str, str]], flags: set[str]) -> str:
    """Join the word and punctuation pieces; the last line of defence for the output inventory.

    Characters outside a-z ' - are deleted (digits flag `unexpanded_digit`, anything else `foreign_char`), and
    the letters c (outside ch) and w, which are not Uzbek letters, are mapped with `_foreign_letters` (flag
    `latin_foreign_word`). Handlers should never leave any of these; this keeps the output valid if one does.
    """
    words: list[list] = []
    for kind, text in pieces:
        if kind == "w":
            for w in text.split():
                clean = re.sub(r"-{2,}", "-", w).strip("-")
                dropped = {c for c in clean if c not in _LATIN_OK and c != "-"}
                if dropped:
                    if any(c.isdigit() for c in dropped):
                        flags.add("unexpanded_digit")
                    if any(not c.isdigit() for c in dropped):
                        flags.add("foreign_char")
                    clean = "".join(c for c in clean if c in _LATIN_OK or c == "-").strip("-")
                if _has_foreign_c(clean):
                    flags.add("latin_foreign_word")
                    clean = _foreign_letters(clean.lower())
                if any(c.isalpha() for c in clean):
                    words.append([clean, []])
        elif words:
            words[-1][1].append(text)
    out: list[str] = []
    for w, marks in words:
        first = next((m for m in marks if m != "—"), "")
        s = w + first
        if "—" in marks:
            s += "—"
        out.append(s)
    return " ".join(out)


def normalize_with_flags(text: str) -> tuple[str, list[str]]:
    """`text_norm` and the flags raised on the way (a subset of `FLAGS`, in `FLAGS` order)."""
    flags: set[str] = set()
    cleaned = _clean(text, flags)
    toks = [_peel(t) for t in cleaned.split()]
    _closing_quotes(toks)
    proc = _Processor(toks, flags)
    proc.run()
    out = _assemble(proc.pieces, flags)
    return out, [f for f in FLAGS if f in flags]


def normalize(text: str) -> str:
    """Latin `text_lat` -> `text_norm` (CONTRACTS 1, 2.2)."""
    return normalize_with_flags(text)[0]
