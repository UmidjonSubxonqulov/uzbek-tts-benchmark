"""Scoring normalization (PREREG v1.0 section 3): one function for references and for every judge's raw output.

PREREG 3 fixes, for reference and hypothesis alike: lowercase, apostrophes unified, punctuation removed, whitespace
collapsed. `score_norm` implements it in our Latin alphabet (CONTRACTS 1: ASCII `'` for o'/g' and tutuq), with the
frontend itself, identically for references (`text_norm`) and hypotheses (GigaAM, navai Whisper, CORE / LARGE char):

1. Whitespace and invisible characters: Unicode spaces (NBSP, tabs, line breaks, U+2028, ZWSP) -> space; other
   format characters (Cf: soft hyphen, ZWJ, BOM, bidi marks) are deleted; NFC.
   (The character classes of the copied ASR normalizer, `third_party.asr_ctc.normalize._SPACE_MAP`.)
2. Cyrillic -> Latin with `frontend.translit.cyr2lat` when the text contains any Cyrillic letter (Uzbek rules; the
   Kazakh / Russian letters GigaAM can emit are mapped too). Latin text passes through unchanged.
3. `frontend.normalize.normalize` on the still-cased text: apostrophe variants (ʻ ʼ ‘ ’ ` ´ ...) -> `'` with the
   positional rules, digits / ordinals / dates / Roman numerals / abbreviations / known foreign words in the spoken
   form the references use (`BBC` -> bi-bi-si, `5 ta` -> beshta, `XX asr` -> yigirmanchi asr), then lowercase.
   It runs BEFORE lowercasing so that a cased hypothesis (Whisper) is read exactly as the reference was.
   `normalize` is idempotent (CONTRACTS 2.2), so on a `text_norm` reference this step is the identity.
4. Apostrophes again, as a guard (normalize already applies the rule): a run of apostrophe-like characters stays
   as one `'` after `o` / `g` or between two letters, and is removed at a word edge (quotation use).
5. Hyphens and dashes (Unicode Pd, `-`, minus) -> space, so `ota-ona` scores as `ota ona` in references and
   hypotheses alike (neither CTC judge can emit a hyphen).
6. Every other punctuation mark or symbol (Unicode P* and S*) is deleted; whitespace collapsed; lowercase.
7. Characters still outside `a-z ' space` are KEPT (flag `leftover_chars`), so they count as errors; deleting them
   would turn a substitution into a deletion and change counts unequally across judges. (`normalize` itself already
   maps foreign Latin letters and drops letters of other scripts; see frontend/normalize.py.)

If `normalize` raised on some odd hypothesis, the text goes through steps 4-6 only and the row is flagged
`normalize_error` (counted in every summary), so scoring never stops on one output.

Step 3 goes beyond the four operations PREREG 3 lists, and it reads cased and lowercase text differently: on a
cased hypothesis (navai Whisper) a capital single letter can become a Roman-numeral ordinal (`X` -> o'ninchi) and an
all-caps word is spelled letter by letter (`MEN` -> em e en); on any hypothesis a lone consonant becomes its letter
name (`b` -> be). References (lowercase `text_norm`) never take the cased branches. This is a recorded
implementation choice (eval/README.md section 6.1, to go into DECISIONS before evaluation, PREREG 7). For the
sensitivity analysis PREREG 7 asks for, `score_norm_strict` is the PREREG 3 list alone: steps 1, 2 (cyr2lat, a
script mapping, not a normalization), 4, 5 and 6, with no `normalize` call. eval.score stores both forms per row
(`strict` holds the second) and reports both corpus rates; `score_norm` stays the primary form.

`SCORING_VERSION` changes whenever the output of `score_norm` or `score_norm_strict`, or the row layout, can
change; score.py records it, the sha256 of this file and the sha256 of the frontend files it calls.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from third_party.asr_ctc import normalize as _asr_norm

SCORING_VERSION = "2"           # 2: strict sensitivity form, judge identity / audio fingerprint in config.json
FRONTEND_FILES = ("frontend/translit.py", "frontend/normalize.py", "frontend/syllables.py",
                  "frontend/bogin_ajratish.py")
ALPHABET = frozenset("abcdefghijklmnopqrstuvwxyz' ")

_CYRILLIC = re.compile("[Ѐ-ԯᲀ-᲏ⷠ-ⷿꙀ-ꚟ]")
_APOSTROPHES = "‘’ʻʼ'`´‛′ʹʽ＇"
_APOS_RUN = re.compile("[" + re.escape(_APOSTROPHES) + "]+")
_OG = frozenset("oOgG")


def _fold_apostrophes(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        start, end = m.span()
        prev = text[start - 1] if start > 0 else ""
        nxt = text[end] if end < len(text) else ""
        if prev and prev in _OG:
            return "'"
        if prev.isalpha() and nxt.isalpha():
            return "'"
        return ""

    return _APOS_RUN.sub(repl, text)


def _strip_punct(text: str) -> str:
    return "".join(ch for ch in text if ch == "'" or unicodedata.category(ch)[0] not in "PS")


def _frontend():
    from frontend.normalize import normalize_with_flags
    from frontend.translit import cyr2lat

    return cyr2lat, normalize_with_flags


def score_norm_with_flags(text: str | None) -> tuple[str, list[str]]:
    """(`score_norm(text)`, flags). Flags: `cyrillic` (cyr2lat applied), the frontend's own flags
    (`unexpanded_digit`, `unknown_abbrev`, `foreign_char`, `latin_foreign_word`), `normalize_error`,
    `leftover_chars` (characters outside a-z ' space survived)."""
    cyr2lat, normalize_with_flags = _frontend()
    flags: list[str] = []
    t = unicodedata.normalize("NFC", (text or "").translate(_asr_norm._SPACE_MAP))
    if _CYRILLIC.search(t):
        t = cyr2lat(t)
        flags.append("cyrillic")
    try:
        t, fe_flags = normalize_with_flags(t)
        flags.extend(fe_flags)
    except Exception:  # noqa: BLE001 - one odd hypothesis must not stop the scoring; it is flagged instead
        flags.append("normalize_error")
    t = _fold_apostrophes(t).translate(_asr_norm._HYPHEN_MAP)
    t = " ".join(_strip_punct(t).lower().split())
    if any(ch not in ALPHABET for ch in t):
        flags.append("leftover_chars")
    return t, sorted(set(flags))


def score_norm(text: str | None) -> str:
    """The PREREG 3 scoring form of a reference or of a judge's raw output (see the module docstring)."""
    return score_norm_with_flags(text)[0]


def score_norm_strict(text: str | None) -> str:
    """Sensitivity form: only the PREREG 3 operations (whitespace / invisible characters, cyr2lat for Cyrillic,
    apostrophes unified, hyphens to spaces, punctuation and symbols removed, lowercase, whitespace collapsed); no
    `frontend.normalize` (no digit, abbreviation, letter-name or foreign-word expansion)."""
    t = unicodedata.normalize("NFC", (text or "").translate(_asr_norm._SPACE_MAP))
    if _CYRILLIC.search(t):
        cyr2lat, _ = _frontend()
        t = cyr2lat(t)
    t = _fold_apostrophes(t).translate(_asr_norm._HYPHEN_MAP)
    return " ".join(_strip_punct(t).lower().split())


def provenance(root: Path | None = None) -> dict[str, object]:
    """Version and file hashes that determine `score_norm` (recorded by every score run)."""
    from eval.common import REPO_ROOT, sha256_file

    root = Path(root or REPO_ROOT)
    files = {"eval/textnorm.py": Path(__file__)}
    files.update({f: root / f for f in FRONTEND_FILES})
    files["third_party/asr_ctc/normalize.py"] = root / "third_party" / "asr_ctc" / "normalize.py"
    return {"scoring_version": SCORING_VERSION,
            "files_sha256": {k: (sha256_file(p) if p.is_file() else None) for k, p in files.items()}}
