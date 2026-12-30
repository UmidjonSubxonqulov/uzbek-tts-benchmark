"""Text of the data pipeline (CONTRACTS 1, 3.2 steps 2 and 5).

- `split_sentences` / `split_clauses`: sentence and clause units of `text_raw` (Cyrillic; the same rules work on
  the official Latin). Sentences end at a run of `. ? ! …` (the marks and any closing quotes/brackets stay with
  their sentence). A run is a boundary only when whitespace follows and the next letter (after spaces, dashes and
  opening quotes) is not lowercase, and the run is not a single `.` after a one-letter capital (an initial).
  Clauses split a sentence after `, ; :` followed by whitespace (so `2,5` and `14:30` stay whole), as CONTRACTS
  3.2 step 2 says; the mark stays with the preceding clause. Optionally (`dashes=True`, CLI `--clause-dashes`, a
  proposed contract extension) also after a dash (`—`, `–`, or a spaced `-`) that has text on both sides.
- `process_row_text`: every unit goes through `cyr2lat` and `normalize_with_flags` (frontend); the whole row too.
- `to_asr_alphabet`: `text_norm` (ASCII `'`) -> the ASR CHAR alphabet with the copied ASR normalizer's own steps
  (apostrophe after o/g -> ʻ U+02BB, between letters -> ʼ U+02BC, at word edges removed; lowercase; hyphens ->
  space; punctuation and symbols removed); characters still outside `a-z ʻ ʼ` are deleted and counted.

The frontend is imported lazily (`frontend_text_fns`); tests inject their own functions through `TextFns`.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from third_party.asr_ctc import normalize as asr_norm

TERMINATORS = ".?!…"
CLOSERS = "»”\"')]’›"
OPENERS = "«“\"'([‹„"
DASHES = "—–"
CLAUSE_MARKS = ",;:"
ASR_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz") | {asr_norm.OKINA, asr_norm.TUTUQ}

_TERM_RUN = re.compile(f"[{re.escape(TERMINATORS)}]+[{re.escape(CLOSERS)}]*")


# --------------------------------------------------------------------------------------------- splitting

def _next_letter(text: str, i: int) -> str:
    """First alphanumeric character at or after `i`, skipping spaces, dashes, hyphens and opening quotes."""
    skip = set(" \t\n\r " + DASHES + "-" + OPENERS)
    while i < len(text) and text[i] in skip:
        i += 1
    return text[i] if i < len(text) else ""


def _is_initial(text: str, run_start: int, run: str) -> bool:
    """`А. Навоий`: a single `.` right after a one-letter capital token."""
    if run.rstrip(CLOSERS) != ".":
        return False
    j = run_start - 1
    if j < 0 or not text[j].isalpha() or not text[j].isupper():
        return False
    return j == 0 or not text[j - 1].isalpha()


def split_sentences(text: str) -> list[str]:
    """Sentences of `text` (stripped, non-empty, in order); a text without boundaries is one sentence."""
    text = text.strip()
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _TERM_RUN.finditer(text):
        end = m.end()
        if end >= len(text):
            break
        if not text[end].isspace():
            continue
        nxt = _next_letter(text, end)
        if not nxt or (nxt.isalpha() and nxt.islower()):
            continue
        if _is_initial(text, m.start(), m.group()):
            continue
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def split_clauses(sentence: str, *, dashes: bool = False) -> list[str]:
    """Clauses of one sentence (fallback units for cutting a too-long sentence).

    By default the split is after `, ; :` only (CONTRACTS 3.2 step 2). `dashes=True` (`--clause-dashes`, a proposed
    contract extension, prep/README.md section 5) also splits after a spaced dash."""
    s = sentence.strip()
    cuts: list[int] = []
    for i, ch in enumerate(s):
        nxt_space = i + 1 < len(s) and s[i + 1].isspace()
        if ch in CLAUSE_MARKS and nxt_space:
            cuts.append(i + 1)
        elif dashes and (ch in DASHES or ch == "-") and nxt_space and i > 0 and s[i - 1].isspace():
            cuts.append(i + 1)
    out: list[str] = []
    start = 0
    for c in cuts:
        piece = s[start:c].strip()
        # A dash or mark with nothing alphanumeric before it (dialogue dash at the start) is not a clause.
        if piece and any(ch.isalnum() for ch in piece):
            out.append(piece)
            start = c
    tail = s[start:].strip()
    if tail:
        if out and not any(ch.isalnum() for ch in tail):
            out[-1] = f"{out[-1]} {tail}"
        else:
            out.append(tail)
    return out or ([s] if s else [])


# --------------------------------------------------------------------------------------------- frontend

@dataclass(frozen=True)
class TextFns:
    """The two frontend functions the pipeline needs (injectable for tests)."""

    cyr2lat: Callable[[str], str]
    normalize_with_flags: Callable[[str], tuple[str, list[str]]]
    name: str = "custom"


_FRONTEND: TextFns | None = None


def frontend_text_fns() -> TextFns:
    """`frontend.translit.cyr2lat` + `frontend.normalize.normalize_with_flags` (imported on first use)."""
    global _FRONTEND
    if _FRONTEND is None:
        from frontend import normalize as fe_norm
        from frontend.translit import cyr2lat

        nwf = getattr(fe_norm, "normalize_with_flags", None)
        if nwf is None:
            def nwf(text: str) -> tuple[str, list[str]]:
                return fe_norm.normalize(text), []
        _FRONTEND = TextFns(cyr2lat, nwf, "frontend")
    return _FRONTEND


_TOKEN_VOCABS: dict[str, frozenset[str]] = {}


def token_problem(text_norm: str) -> str | None:
    """None when `frontend.tokenize` can encode `text_norm` in every input variant (A, B, C); else `"text_oov"`.

    The Matcha filelist export refuses an item it cannot encode (by default any such item stops the export), so a
    text that did not come from `frontend.normalize` (the USC `text_norm` of the ASR project, which keeps e.g. a
    bare `c` in an English brand name) is checked here and rejected in the data step instead."""
    from frontend import tokenize as fe_tok

    if not _TOKEN_VOCABS:
        _TOKEN_VOCABS.update({v: frozenset(fe_tok.build_vocab(v)) for v in fe_tok.VARIANTS})
    try:
        for variant, vocab in _TOKEN_VOCABS.items():
            if any(t not in vocab for t in fe_tok.tokens(text_norm, variant)):
                return "text_oov"
    except (KeyError, ValueError):     # g2p has no phone for the letter / analyze rejects the character
        return "text_oov"
    return None


def unit_texts(raw: str, fns: TextFns) -> dict[str, Any]:
    lat = fns.cyr2lat(raw)
    norm, flags = fns.normalize_with_flags(lat)
    asr, dropped = to_asr_alphabet(norm)
    return {"raw": raw, "lat": lat, "norm": norm, "flags": sorted(set(flags)), "asr": asr,
            "n_words": len(asr.split()), "dropped": dict(dropped)}


# --------------------------------------------------------------------------------------------- ASR alphabet

def to_asr_alphabet(text_norm: str, vocab: frozenset[str] = ASR_CHARS) -> tuple[str, Counter[str]]:
    """`text_norm` in the ASR CHAR alphabet, and the counts of characters deleted because the vocab lacks them."""
    t = text_norm.translate(asr_norm._SPACE_MAP)
    t = unicodedata.normalize("NFC", t)
    t = asr_norm._fix_apostrophes(t, None)
    t = t.lower()
    t = t.translate(asr_norm._HYPHEN_MAP)
    t = t.translate(asr_norm._PUNCT_MAP)
    dropped: Counter[str] = Counter(ch for ch in t if not ch.isspace() and ch not in vocab)
    if dropped:
        t = "".join(ch for ch in t if ch.isspace() or ch in vocab)
    out = " ".join(t.split())
    return asr_norm._respell_with(asr_norm.RESPELLINGS, out), dropped


# --------------------------------------------------------------------------------------------- rows

def _merge_units(units: list[dict[str, Any]]) -> dict[str, Any]:
    flags = sorted({f for u in units for f in u["flags"]})
    dropped: Counter[str] = Counter()
    for u in units:
        dropped.update(u["dropped"])
    asr = " ".join(u["asr"] for u in units if u["asr"])
    return {"raw": " ".join(u["raw"] for u in units), "lat": " ".join(u["lat"] for u in units),
            "norm": " ".join(u["norm"] for u in units if u["norm"]), "flags": flags, "asr": asr,
            "n_words": len(asr.split()), "dropped": dict(dropped)}


def _absorb_empty(units: list[dict[str, Any]]) -> list[list[int]]:
    """Groups of unit indices such that every group has at least one ASR word (when any unit has one).

    A unit without ASR words (only punctuation, or characters outside the ASR alphabet) joins the previous
    group, or the next one when it comes first.
    """
    groups: list[list[int]] = []
    pending: list[int] = []
    for i, u in enumerate(units):
        if u["n_words"] == 0:
            if groups:
                groups[-1].append(i)
            else:
                pending.append(i)
            continue
        groups.append(pending + [i])
        pending = []
    if pending:  # no unit has words at all
        groups.append(pending)
    return groups


def _absorbed(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_merge_units([units[i] for i in g]) if len(g) > 1 else units[g[0]] for g in _absorb_empty(units)]


def process_row_text(text_raw: str, text_latin: str, fns: TextFns, *, clause_dashes: bool = False) -> dict[str, Any]:
    """Whole-row texts plus sentence/clause units (CONTRACTS 3.2 step 2); `clause_dashes` as `split_clauses`."""
    raw = text_raw.strip()
    whole = unit_texts(raw, fns) if raw else {"raw": "", "lat": "", "norm": "", "flags": [], "asr": "",
                                              "n_words": 0, "dropped": {}}
    sentences_raw = split_sentences(raw)
    sentences: list[dict[str, Any]] = []
    for si, s in enumerate(sentences_raw):
        clauses = _absorbed([unit_texts(c, fns) for c in split_clauses(s, dashes=clause_dashes)])
        sent = unit_texts(s, fns)
        sent["orig"] = [si]
        sent["clauses"] = clauses
        sent["n_words"] = sum(c["n_words"] for c in clauses)      # alignment words come from the clauses
        sentences.append(sent)
    # Sentences without ASR words are merged into a neighbour (their clauses too).
    merged: list[dict[str, Any]] = []
    for g in _absorb_empty(sentences):
        if len(g) == 1:
            merged.append(sentences[g[0]])
            continue
        parts = [sentences[i] for i in g]
        m = _merge_units(parts)
        m["orig"] = [o for p in parts for o in p["orig"]]
        m["clauses"] = _absorbed([c for p in parts for c in p["clauses"]])
        m["n_words"] = sum(c["n_words"] for c in m["clauses"])
        merged.append(m)
    latin_sents = split_sentences(text_latin or "")
    return {
        "text_raw": raw, "text_lat": whole["lat"], "text_norm": whole["norm"], "text_flags": whole["flags"],
        "asr_text": whole["asr"], "asr_dropped": whole["dropped"],
        "sentences": merged, "n_sentences": len(sentences_raw), "n_sentences_latin": len(latin_sents),
        "latin_sentences": latin_sents if len(latin_sents) == len(sentences_raw) else None,
    }


def piece_texts(row_text: dict[str, Any], units: Sequence[tuple[int, int]], text_latin: str | None = None) -> dict[str, Any]:
    """Texts of a piece made of clause units `units` = [(sentence index, clause index), ...] in order.

    A sentence whose clauses are all in the piece contributes its sentence-level texts, a partial sentence the
    join of its included clauses. `text_latin_official` is set only when the official Latin had as many
    sentences as the Cyrillic text and the piece consists of whole sentences.
    """
    sentences = row_text["sentences"]
    by_sentence: dict[int, list[int]] = {}
    order: list[int] = []
    for si, ci in units:
        if si not in by_sentence:
            by_sentence[si] = []
            order.append(si)
        by_sentence[si].append(ci)
    parts: list[dict[str, Any]] = []
    whole_sentences = True
    latin_idx: list[int] = []
    for si in order:
        sent = sentences[si]
        cis = sorted(by_sentence[si])
        if cis == list(range(len(sent["clauses"]))):
            parts.append(sent)
            latin_idx.extend(sent["orig"])
        else:
            whole_sentences = False
            parts.append(_merge_units([sent["clauses"][c] for c in cis]))
    m = _merge_units(parts)
    latin = row_text.get("latin_sentences")
    official = None
    if latin is not None and whole_sentences:
        official = " ".join(latin[i] for i in sorted(latin_idx))
    if text_latin is not None and whole_sentences and len(order) == len(sentences):
        official = text_latin.strip() or None        # the piece is the whole row: its official Latin as is
    return {"text_raw": m["raw"], "text_lat": m["lat"], "text_norm": m["norm"], "text_flags": m["flags"],
            "text_latin_official": official, "asr_text": m["asr"], "asr_dropped": m["dropped"],
            "whole_sentences": whole_sentences}
