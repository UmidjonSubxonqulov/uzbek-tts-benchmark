# Adapted from the authors' CTC ASR code base: src/eval/metrics.py
#   source sha256: e3ccb0d599393594d637a347754fb67989179332fe456cc922d8e0d030e1aa82
# Kept: the definitions of corpus-level CER / WER (sum of edit operations S + D + I over sum of reference tokens
# H + S + D, spaces counted as characters, as jiwer.process_characters), the `_rate` rule (0 / 0 = 0.0 for wer/cer,
# nan for other ratios), integer per-utterance counts for the bootstrap, SylER as a word-level alignment of the
# syllable strings with word boundaries dropped, and an empty hypothesis scored as "" (all deletions).
# Changes (declared):
#   - edit operations are the Levenshtein distance of the token sequences (rapidfuzz, else an exact numpy DP) instead
#     of summing jiwer alignment chunks: for unit costs S + D + I of jiwer's minimal alignment IS the Levenshtein
#     distance and H + S + D is the reference length, so the counts are identical (tests/test_eval_metrics.py
#     cross-checks against jiwer 4.0.0 when it is installed); jiwer is therefore not required at runtime;
#   - SylER syllabifies with this repo's `frontend.syllables.analyze` (the adapter over the authors' bogin_ajratish.py,
#     ASCII apostrophe) on the score_norm text, instead of the ASR project's `src.units.syllabify` (its own alphabet
#     and cache); a word that `analyze` rejects (characters outside a-z ') falls back to ONE token (the whole word)
#     and is counted in `syl_fallback_words`, never an exception;
#   - the ASR-only counts (apostrophe accuracy, OOV) are not copied; the PREREG 5.4 per-sentence failure flag
#     (CER > 0.5) is added.
"""Per-utterance edit counts and corpus rates of the evaluation (PREREG 5.1 primary CER, 5.4 WER / SylER / failures).

Inputs are already in the scoring form (`eval.textnorm.score_norm`) for reference and hypothesis alike.
- `char_errors` = Levenshtein distance between the two strings (spaces count), `ref_chars` = len(ref);
- `word_errors` / `ref_words` = the same over whitespace-separated words;
- `syl_errors` / `ref_syls` = the same over the syllable token strings (`syllable_tokens`: every syllable of every
  word, word boundaries dropped, so a split or merged word costs only the syllables that differ);
- `failure` = per-sentence CER > 0.5 (PREREG 5.4), i.e. `char_errors > 0.5 * ref_chars`;
- an empty hypothesis gives char_errors = ref_chars (CER 1.0): this is how an empty or non-finite TTS output is
  scored (PREREG 4 "Failures").
Corpus rates (`corpus_rates`) are sums of counts over the selected utterances, never means of per-utterance rates.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

COUNT_FIELDS = ("char_errors", "ref_chars", "word_errors", "ref_words", "syl_errors", "ref_syls")
FAIL_CER = 0.5                         # PREREG 5.4 per-sentence failure: CER > 0.5
_PUA = 0xF0000                         # supplementary private-use planes 15-16: token -> one code point


# --------------------------------------------------------------------------------------------- edit distance

def _lev_np(a: str, b: str) -> int:
    """Exact Levenshtein distance (unit costs) of two strings; numpy row DP, O(len(a) * len(b))."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    ref = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    hyp = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    m = len(ref)
    ar = np.arange(m + 1, dtype=np.int64)
    row = ar.copy()
    for i, ch in enumerate(hyp, start=1):
        sub = row[:-1] + (ref != ch)
        dele = row[1:] + 1
        tmp = np.empty(m + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(sub, dele)
        row = np.minimum.accumulate(tmp - ar) + ar   # insertions along the row
    return int(row[-1])


try:  # rapidfuzz is what jiwer >= 3 uses internally; the numpy DP gives the same numbers, only slower
    from rapidfuzz.distance import Levenshtein as _RF
except ImportError:  # pragma: no cover - depends on the environment
    _RF = None


def string_distance(a: str, b: str) -> int:
    if _RF is not None:
        return int(_RF.distance(a, b))
    return _lev_np(a, b)


def token_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance of two token sequences: every distinct token becomes one private-use code point."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    codes: dict[str, str] = {}
    for tok in list(a) + list(b):
        if tok not in codes:
            if len(codes) >= 0x1FFFD:                # never reached by sentences; keeps the mapping valid
                raise ValueError("too many distinct tokens")
            codes[tok] = chr(_PUA + len(codes))
    return string_distance("".join(codes[t] for t in a), "".join(codes[t] for t in b))


# --------------------------------------------------------------------------------------------- syllables

@lru_cache(maxsize=500_000)
def word_syllables(word: str) -> tuple[tuple[str, ...], bool]:
    """(syllables of one score_norm word, fell_back). `frontend.syllables.analyze` with the adapter rules
    (word-final ng, no-vowel words letter by letter); a word it rejects is one token (fell_back=True)."""
    from frontend.syllables import analyze

    try:
        items = analyze(word)
    except ValueError:
        return (word,), True
    syl = tuple(s for it in items if "word" in it for s in it["syllables"] if s)
    return syl, False


def syllable_tokens(text: str) -> tuple[list[str], int]:
    """(all syllables of `text`, number of words that fell back to one token)."""
    out: list[str] = []
    fallback = 0
    for word in text.split():
        syl, fell = word_syllables(word)
        out.extend(syl)
        fallback += int(fell)
    return out, fallback


# --------------------------------------------------------------------------------------------- per utterance

def utterance_counts(ref: str, hyp: str | None) -> dict[str, Any]:
    """Counts of one utterance (both strings in score_norm form). The reference must not be empty."""
    hyp = hyp or ""
    if not ref:
        raise ValueError("empty reference: every scored sentence needs a non-empty score_norm reference")
    ref_w, hyp_w = ref.split(), hyp.split()
    ref_s, ref_fb = syllable_tokens(ref)
    hyp_s, hyp_fb = syllable_tokens(hyp)
    c = {
        "char_errors": string_distance(ref, hyp), "ref_chars": len(ref),
        "word_errors": token_distance(ref_w, hyp_w), "ref_words": len(ref_w),
        "syl_errors": token_distance(ref_s, hyp_s), "ref_syls": len(ref_s),
        "hyp_chars": len(hyp), "syl_fallback_words": ref_fb + hyp_fb,
    }
    c["cer"] = c["char_errors"] / c["ref_chars"]
    c["failure"] = is_failure(c["char_errors"], c["ref_chars"])
    return c


def ref_counts(ref: str) -> dict[str, int]:
    """Reference lengths alone (identical for every judge and system that is scored against `ref`)."""
    syl, _ = syllable_tokens(ref)
    return {"ref_chars": len(ref), "ref_words": len(ref.split()), "ref_syls": len(syl)}


def is_failure(char_errors: int, ref_chars: int) -> bool:
    """PREREG 5.4: per-sentence CER > 0.5 (integer comparison, no float rounding)."""
    return 2 * int(char_errors) > int(ref_chars)


# --------------------------------------------------------------------------------------------- corpus

def _rate(errors: int, ref_len: int) -> float:
    if ref_len == 0:
        return 0.0 if errors == 0 else float("nan")
    return errors / ref_len


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def corpus_rates(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Corpus-level CER / WER / SylER (sums of counts), the failure rate (share of sentences with CER > 0.5) and the
    raw sums, over `rows` (dicts carrying the COUNT_FIELDS)."""
    s = {f: 0 for f in COUNT_FIELDS}
    n = fails = 0
    for r in rows:
        for f in COUNT_FIELDS:
            s[f] += int(r[f])
        fails += int(is_failure(r["char_errors"], r["ref_chars"]))
        n += 1
    out: dict[str, Any] = {"cer": _rate(s["char_errors"], s["ref_chars"]),
                           "wer": _rate(s["word_errors"], s["ref_words"]),
                           "syler": _ratio(s["syl_errors"], s["ref_syls"]),
                           "failure_rate": _ratio(fails, n), "failures": fails, "utterances": n}
    out.update(s)
    return out


def count_arrays(rows_by_id: Mapping[str, Mapping[str, Any]], ids: Sequence[str],
                 field: str = "char_errors") -> np.ndarray:
    """int64 array of one count field in `ids` order (for eval.stats / eval.decision)."""
    missing = [i for i in ids if i not in rows_by_id]
    if missing:
        raise KeyError(f"{len(missing)} ids have no scored row (first: {missing[0]})")
    return np.fromiter((int(rows_by_id[i][field]) for i in ids), dtype=np.int64, count=len(ids))
