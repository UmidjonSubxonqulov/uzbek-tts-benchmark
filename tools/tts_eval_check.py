"""Deterministic assembly and checks of the Uzbek TTS-Eval drafts (PREREG 3; spec Appendix D, 7.1).

Usage (from the repo root):
    .venv/Scripts/python.exe tools/tts_eval_check.py --feruza <dir with train/dev/test.tsv>
        [--drafts data/tts_eval/drafts | --input-jsonl data/tts_eval/tts_eval_v1_draft.jsonl]
        [--out data/tts_eval] [--asr-manifests <dir>]

Input: one JSON file per category in `--drafts` (`{"key": "c01_okina", "n": ..., "desc": ..., "sentences":
[{"text": ..., "extra": {...}}, ...]}`). Every sentence gets the id `tse_<key>_<NNN>` (1-based, in file order).
With `--input-jsonl` the sentences are read from an assembled draft jsonl instead (a revised
`tts_eval_v1_draft.jsonl`): ids, `category`, `text` and `extra` are taken as they are, every check is recomputed,
and the revision fields of a row (`revised`, `revision_kind`, `revision_reason`, `text_before`, ...) are carried
to the output. In this mode a row of the existing `tts_eval_v1_rejected.jsonl` in `--out` whose id is not in the
input is kept in the rejected output (`carried_over: true`), so earlier rejections stay on record. The
per-category drafts mode refuses to overwrite an output draft jsonl that holds revised rows (`--overwrite-revised`).

Per sentence:
1. `text_norm, flags = normalize_with_flags(text)`; variant-C tokens of `text_norm` (zero OOV against
   `build_vocab("C")` is required); syllables from `syllables.analyze`; the syllable type of a syllable is its
   letters mapped to V (a e i o u o') / C (every other letter, the tutuq included, as in
   tools/frontend_corpus_check.py; word-final `ng` is one letter).
2. Generic rules (every category): no frontend flag, no digit in `text_norm`, no analysis error, zero OOV, only the
   ASCII apostrophe, no vowel-less word left in `text_norm` (an unexpanded unit or abbreviation), every unit
   written after a number is expanded (`5 kg` -> kilogramm; `ga` only when the draft declares it a unit), word
   count 4-30 (c09: 25-40), digits only in c06/c07, abbreviations only in c07.
3. Category rules: c01 >= 3 tokens with o'/g'; c02 >= 2 tokens with a tutuq; c03 >= 2 ng words and the declared
   `ng_kind` equals the computed one (final = the letters of a word part end with the letter `ng`; internal = `n`
   followed by `g` inside a part); c04 the homograph occurs and every pair has 2 sentences with 2 readings;
   c05 a question ends with `?`, a statement has none, every pair has one of each; c06 digits in `text`;
   c07 a known abbreviation (normalize.ABBREV) or unit after a number, and each one is read; c08 >= 2 tokens with
   a syllable holding two adjacent consonants (tutuq not counted); c09 25-40 words; c10 >= 2 capitalised name
   tokens (a sentence-initial token counts only if it starts a declared proper name); c11 >= 4 of the 8 target
   syllable types, and over the passing c11 sentences every target type occurs >= 30 times (category level).
4. Overlap: exact and near duplicates (char 4-gram Jaccard >= 0.8) of the key form (NFC, apostrophes unified,
   lowercase, every character other than a letter, digit or apostrophe -> space, spaces collapsed) of `text`
   and of `text_norm`, against (a) every other TTS-Eval sentence, (b) FeruzaSpeech train/dev/test (`text_latin`
   and `cyr2lat(text_cyrillic)`), (c) the ASR project's USC / Common Voice / FLEURS manifests (`text_norm`).
   Index: an inverted index of 4-gram ranks over the TTS-Eval key forms with prefix filtering (global order =
   ascending document frequency in the TTS-Eval forms, grams absent from them first), a size filter and exact
   verification. Pairs with J >= `--report-threshold` are reported; J >= 0.8 rejects (intra-set: the later id,
   except the designed pairs of c04/c05). Containment of a TTS-Eval form in a corpus item (>= 0.9 of its grams)
   is reported for review only.
5. In c04 and c05 a sentence whose pair partner is rejected is rejected too (`pair_partner_rejected`).

Outputs (in `--out`): `tts_eval_v1_draft.jsonl` (passing sentences only), `tts_eval_v1_rejected.jsonl` (with
reasons) and `check_report.json`. No corpus sentence is ever written: overlap hits carry corpus item ids only.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from frontend import tokenize as T  # noqa: E402
from frontend.normalize import ABBREV, PUNCT, UNITS, normalize_with_flags  # noqa: E402
from frontend.syllables import VOWELS, analyze, split_letters  # noqa: E402
from frontend.translit import cyr2lat  # noqa: E402

SOURCE = "written for the project (LLM draft)"
TARGET_TYPES = ("V", "CV", "VC", "CVC", "CVCC", "CCV", "CCVC", "VCC")
TARGETED = {1: 50, 2: 50, 3: 50, 8: 50, 11: 50}          # PREREG 3: >= 50 sentences per targeted category
#: Planned size of each category of TTS-Eval v1 (sum 1000; the drafting plan, reported as `target_n`).
CATEGORY_TARGETS = {1: 100, 2: 100, 3: 100, 4: 50, 5: 80, 6: 100, 7: 60, 8: 100, 9: 60, 10: 100, 11: 150}
#: Top-level row fields that are computed here; any other field of an `--input-jsonl` row is carried through.
COMPUTED_FIELDS = ("id", "category", "category_no", "text", "text_norm", "flags", "checks", "extra", "source",
                   "reasons")
C11_MIN_TYPES = 4
C11_MIN_OCC = 30
WORDS_RANGE = {9: (25, 40)}
WORDS_DEFAULT = (4, 30)
DIGIT_CATEGORIES = {6, 7}
ABBREV_CATEGORIES = {7}
PAIR_CATEGORIES = {4, 5}
NGRAM = 4
NEAR_DUP = 0.8
CONTAINMENT = 0.9
FERUZA_SPLITS = ("train", "dev", "test")
ASR_MANIFESTS = ("usc_train", "usc_dev", "usc_test", "common_voice_train", "common_voice_dev",
                 "common_voice_test", "fleurs_test")
CORPUS_GROUP = {"feruza": "feruzaspeech", "usc": "usc", "common": "common_voice", "fleurs": "fleurs"}

_APOS = str.maketrans(dict.fromkeys("ʻʼ‘’`´′ʹ‛＇ʽ", "'"))
_RAW_STRIP = "".join(PUNCT) + "\"«»“”„()[]{}…-"
_SENT_END = (".", "!", "?", "…")
_NUMBER_WORDS = frozenset({
    "nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz", "o'n", "yigirma",
    "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson", "yuz", "ming", "million", "milliard",
    "trillion", "mln", "mlrd", "trln"})
#: Units checked after a number: normalize.UNITS (without the combining `kv`) plus `ga` = gektar (IMLO 80), which
#: is only checked where a draft declares it, because a spaced `ga` after a number is usually the dative suffix.
UNIT_EXPANSION = {k: v for k, v in UNITS.items() if k != "kv"}
UNIT_EXPANSION["ga"] = "gektar"
_ABBR_KEYS = sorted(ABBREV, key=len, reverse=True)
VOCAB_C = frozenset(T.build_vocab("C"))


# ----------------------------------------------------------------------------- small helpers

def _ceil(x: float) -> int:
    return math.ceil(x - 1e-9)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _raw_tokens(text: str) -> list[str]:
    return text.split()


def _core(tok: str) -> str:
    return tok.strip(_RAW_STRIP)


def _syl_type(letters: list[str], tutuq_as_c: bool = True) -> str:
    return "".join("V" if h in VOWELS else "C" for h in letters if tutuq_as_c or h != "'")


def _has_cc(letters: list[str]) -> bool:
    cons = [h not in VOWELS for h in letters if h != "'"]
    return any(a and b for a, b in zip(cons, cons[1:]))


def _ng_kind(letters: list[str]) -> str | None:
    final = bool(letters) and letters[-1] == "ng"
    internal = any(a == "n" and b == "g" for a, b in zip(letters, letters[1:]))
    if final and internal:
        return "both"
    return "final" if final else "internal" if internal else None


def _left_bounded_count(text_norm: str, phrase: str) -> int:
    return len(re.findall(r"(?<![a-z'])" + re.escape(phrase), text_norm))


def _numberish(core: str) -> bool:
    return any(c.isdigit() for c in core) or core.lower() in _NUMBER_WORDS


def _find_abbrevs(text: str) -> list[str]:
    """Known abbreviations (normalize.ABBREV keys) written in caps, with or without a lowercase suffix."""
    found = []
    for tok in _raw_tokens(text):
        for part in _core(tok).split("-"):
            up = part.upper()
            for k in _ABBR_KEYS:
                if up.startswith(k) and sum(c.isupper() for c in part[:len(k)]) >= 2:
                    tail = part[len(k):]
                    if tail == "" or re.fullmatch(r"[a-z']+", tail):
                        found.append(k)
                        break
    return found


def _caps_parts(text: str) -> list[str]:
    """Hyphen parts with >= 2 upper-case letters (an abbreviation written in caps)."""
    return [p for tok in _raw_tokens(text) for p in _core(tok).split("-") if sum(c.isupper() for c in p) >= 2]


def _find_units(text: str) -> list[tuple[str, int]]:
    """(unit, token index) for every unit token written directly after a number or a number word."""
    toks = _raw_tokens(text)
    out = []
    for i, tok in enumerate(toks):
        core = _core(tok)
        if core in UNIT_EXPANSION and i > 0 and _numberish(_core(toks[i - 1])):
            out.append((core, i))
    return out


def key_form(s: str) -> str:
    """Punctuation-free lowercase form used for the overlap check."""
    s = unicodedata.normalize("NFC", s).translate(_APOS).lower()
    s = re.sub(r"[^\w']+", " ", s).replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def grams(s: str) -> frozenset[str]:
    if len(s) < NGRAM:
        return frozenset({s}) if s else frozenset()
    return frozenset(s[i:i + NGRAM] for i in range(len(s) - NGRAM + 1))


# ----------------------------------------------------------------------------- drafts

def load_drafts(drafts: Path) -> tuple[list[dict], list[dict]]:
    files, recs = [], []
    for path in sorted(drafts.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        key = d["key"]
        m = re.match(r"c(\d\d)_", key)
        if not m:
            raise ValueError(f"{path}: key {key!r} does not start with cNN_")
        cat = int(m.group(1))
        files.append({"path": path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path),
                      "key": key, "declared_n": d.get("n"), "n": len(d["sentences"]), "sha256": _sha256(path)})
        for k, s in enumerate(d["sentences"], 1):
            recs.append({"id": f"tse_{key}_{k:03d}", "category": key, "category_no": cat, "text": s["text"],
                         "extra": s.get("extra", {})})
    return files, recs


def load_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    """Records of an assembled draft jsonl (ids kept); one `files` entry per category, all pointing to `path`."""
    path = path.resolve()
    recs, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            key = d["category"]
            m = re.match(r"c(\d\d)_", key)
            if not m or int(m.group(1)) != d.get("category_no", int(m.group(1))):
                raise ValueError(f"{path}:{ln}: category {key!r} / category_no {d.get('category_no')!r} disagree")
            if d["id"] in seen:
                raise ValueError(f"{path}:{ln}: duplicate id {d['id']}")
            seen.add(d["id"])
            rec = {"id": d["id"], "category": key, "category_no": int(m.group(1)), "text": d["text"],
                   "extra": d.get("extra", {})}
            rec["carry"] = {k: v for k, v in d.items() if k not in COMPUTED_FIELDS}
            recs.append(rec)
    rel = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)
    sha = _sha256(path)
    counts = collections.Counter(r["category"] for r in recs)
    files = [{"path": rel, "key": key, "declared_n": CATEGORY_TARGETS.get(int(key[1:3])), "n": n, "sha256": sha}
             for key, n in sorted(counts.items())]
    return files, recs


# ----------------------------------------------------------------------------- per-sentence checks

def check_sentence(rec: dict) -> tuple[dict, list[str], list[str]]:
    """(checks, failure reasons, warnings) of one sentence; also sets rec['text_norm'] / rec['flags']."""
    text, cat, extra = rec["text"], rec["category_no"], rec["extra"]
    reasons: list[str] = []
    warnings: list[str] = []
    text_norm, flags = normalize_with_flags(text)
    rec["text_norm"], rec["flags"] = text_norm, flags
    checks: dict = {}

    # --- frontend
    for f in flags:
        reasons.append(f"normalize_flag:{f}")
    if any(c.isdigit() for c in text_norm):
        reasons.append("digit_in_text_norm")
    if any(c in text for c in "ʻʼ‘’`´′ʹ‛＇ʽ"):
        reasons.append("non_ascii_apostrophe")
    toks_norm: list[tuple[str, list[dict]]] = []
    try:
        for tok in text_norm.split():
            toks_norm.append((tok, [it for it in analyze(tok) if "word" in it]))
        ctoks = T.tokens(text_norm, "C")
    except ValueError as e:
        reasons.append("analysis_error")
        checks["analysis_error"] = str(e)
        return checks, reasons, warnings
    oov = sorted({t for t in ctoks if t not in VOCAB_C})
    checks["n_tokens_C"] = len(ctoks)
    checks["oov_C"] = len(oov)
    if oov:
        reasons.append("oov_C")
        checks["oov_tokens"] = oov
    parts = [w for _, ws in toks_norm for w in ws]
    vowelless = [w["word"] for w in parts if not any(h in VOWELS for h in w["letters"])]
    if vowelless:
        reasons.append("vowelless_word")
        checks["vowelless_words"] = vowelless
    types = collections.Counter(_syl_type(sl) for w in parts for sl in w["syl_letters"])
    checks["n_syllables"] = sum(types.values())
    checks["syllable_types"] = dict(sorted(types.items()))

    # --- length, digits, abbreviations, units
    n_words = sum(1 for t in _raw_tokens(text) if any(c.isalnum() for c in t))
    checks["n_words"] = n_words
    lo, hi = WORDS_RANGE.get(cat, WORDS_DEFAULT)
    if not lo <= n_words <= hi:
        reasons.append(f"word_count_out_of_range_{lo}_{hi}")
    has_digit = any(c.isdigit() for c in text)
    if has_digit and cat not in DIGIT_CATEGORIES:
        reasons.append("digits_outside_c06_c07")
    abbrevs = _find_abbrevs(text)
    caps = _caps_parts(text)
    if (abbrevs or caps) and cat not in ABBREV_CATEGORIES:
        reasons.append("abbreviation_outside_c07")
    for k in abbrevs:
        if _left_bounded_count(text_norm, ABBREV[k]) == 0:
            reasons.append(f"abbrev_not_read:{k}")
    declared_units = list(extra.get("units", [])) if cat == 7 else []
    units = [(u, i) for u, i in _find_units(text) if u != "ga" or "ga" in declared_units]
    need = collections.Counter(UNIT_EXPANSION[u] for u, _ in units)
    for exp, n in sorted(need.items()):
        if _left_bounded_count(text_norm, exp) < n:
            reasons.append(f"unit_not_expanded:{exp}")
    for u in declared_units:
        exp = UNIT_EXPANSION.get(u)
        if exp is None or _left_bounded_count(text_norm, exp) == 0:
            reasons.append(f"declared_unit_not_read:{u}")
    if abbrevs or units:
        checks["abbreviations"] = abbrevs
        checks["units"] = [u for u, _ in units]

    # --- category rules
    cc: dict = {}
    if cat == 1:
        og = [tok for tok, ws in toks_norm if any(h in ("o'", "g'") for w in ws for h in w["letters"])]
        cc["og_tokens"] = og
        if len(og) < 3:
            reasons.append("c01_lt3_og_tokens")
    elif cat == 2:
        tq = [tok for tok, ws in toks_norm if any(h == "'" for w in ws for h in w["letters"])]
        cc["tutuq_tokens"] = tq
        if len(tq) < 2:
            reasons.append("c02_lt2_tutuq_tokens")
    elif cat == 3:
        ngw = [(w["word"], _ng_kind(w["letters"])) for w in parts if _ng_kind(w["letters"])]
        has_f = any(k in ("final", "both") for _, k in ngw)
        has_i = any(k in ("internal", "both") for _, k in ngw)
        kind = "both" if has_f and has_i else "final" if has_f else "internal" if has_i else None
        cc["ng_words"] = [{"word": w, "kind": k} for w, k in ngw]
        cc["ng_kind_computed"] = kind
        cc["ng_kind_declared"] = extra.get("ng_kind")
        if len(ngw) < 2:
            reasons.append("c03_lt2_ng_words")
        if extra.get("ng_kind") != kind:
            reasons.append("c03_ng_kind_mismatch")
        computed = dict(ngw)
        for w, k in zip(extra.get("ng_words", []), extra.get("ng_word_kinds", [])):
            wl = w.lower()
            if wl not in computed:
                warnings.append(f"c03_declared_ng_word_not_found:{w}")
            elif computed[wl] != k:
                warnings.append(f"c03_declared_ng_word_kind:{w}:{k}!={computed[wl]}")
    elif cat == 4:
        hg = extra.get("homograph", "")
        present = any(w["word"] == hg for w in parts) or hg in [tok.strip("".join(PUNCT)) for tok, _ in toks_norm]
        cc.update(homograph=hg, reading=extra.get("reading"), pair_id=extra.get("pair_id"), present=present)
        if not present:
            reasons.append("c04_homograph_absent")
    elif cat == 5:
        typ = extra.get("type")
        ends_q = text_norm.rstrip().endswith("?")
        cc.update(type=typ, pair_id=extra.get("pair_id"), ends_with_question_mark=ends_q)
        if typ == "question" and not ends_q:
            reasons.append("c05_question_without_qmark")
        elif typ == "statement" and "?" in text:
            reasons.append("c05_statement_with_qmark")
        elif typ not in ("question", "statement"):
            reasons.append("c05_bad_type")
    elif cat == 6:
        cc["digits_in_text"] = has_digit
        if not has_digit:
            reasons.append("c06_no_digits_in_text")
    elif cat == 7:
        cc["n_abbrev_or_unit"] = len(abbrevs) + len(units)
        if not abbrevs and not units:
            reasons.append("c07_no_abbrev_or_unit")
    elif cat == 8:
        cl = [tok for tok, ws in toks_norm if any(_has_cc(sl) for w in ws for sl in w["syl_letters"])]
        cc["cluster_tokens"] = cl
        if len(cl) < 2:
            reasons.append("c08_lt2_cluster_tokens")
    elif cat == 9:
        cc["n_words"] = n_words
    elif cat == 10:
        raw = _raw_tokens(text)
        firsts = {n.split()[0] for n in extra.get("proper_names", []) if n.split()}
        names = []
        for i, tok in enumerate(raw):
            core = _core(tok)
            if not any(p[:1].isupper() for p in core.split("-")):
                continue
            initial = i == 0 or raw[i - 1].endswith(_SENT_END)
            if initial and not any(core.startswith(f) for f in firsts):
                continue
            names.append(core)
        cc["name_tokens"] = names
        if len(names) < 2:
            reasons.append("c10_lt2_name_tokens")
    elif cat == 11:
        present = sorted(t for t in types if t in TARGET_TYPES)
        cc["target_types"] = present
        cc["target_types_tutuq_ignored"] = sorted(
            {_syl_type(sl, False) for w in parts for sl in w["syl_letters"]} & set(TARGET_TYPES))
        if len(present) < C11_MIN_TYPES:
            reasons.append("c11_lt4_target_types")
    checks["category"] = cc
    if extra.get("text_norm") and extra["text_norm"] != text_norm:
        warnings.append("draft_text_norm_differs_from_frontend")
    return checks, reasons, warnings


def check_pairs(recs: list[dict]) -> None:
    """c04 / c05 pair structure (appends reasons in place)."""
    groups: dict = collections.defaultdict(list)
    for r in recs:
        if r["category_no"] in PAIR_CATEGORIES:
            groups[(r["category"], r["extra"].get("pair_id"))].append(r)
    for (cat, pid), rs in groups.items():
        ok = len(rs) == 2 and pid is not None
        if ok and rs[0]["category_no"] == 4:
            ok = (rs[0]["extra"].get("homograph") == rs[1]["extra"].get("homograph")
                  and rs[0]["extra"].get("reading") != rs[1]["extra"].get("reading"))
        if ok and rs[0]["category_no"] == 5:
            ok = sorted(r["extra"].get("type") for r in rs) == ["question", "statement"]
        if not ok:
            for r in rs:
                r["reasons"].append("pair_malformed")


def pair_key(r: dict):
    return (r["category"], r["extra"].get("pair_id")) if r["category_no"] in PAIR_CATEGORIES else None


# ----------------------------------------------------------------------------- overlap index

class QueryIndex:
    """Inverted index of 4-gram ranks over the TTS-Eval key forms, with prefix filtering."""

    def __init__(self, keys: list[str], t_jac: float, t_con: float):
        self.keys = keys
        self.sets = [grams(k) for k in keys]
        df = collections.Counter(g for s in self.sets for g in s)
        self.rank = {g: i for i, g in enumerate(sorted(df, key=lambda g: (df[g], g)))}
        self.rsets = [sorted(self.rank[g] for g in s) for s in self.sets]
        self.t_jac, self.t_con = t_jac, t_con
        self.jidx: dict[int, list[int]] = collections.defaultdict(list)
        self.cidx: dict[int, list[int]] = collections.defaultdict(list)
        for qi, rs in enumerate(self.rsets):
            n = len(rs)
            for r in rs[:n - _ceil(t_jac * n) + 1]:
                self.jidx[r].append(qi)
            for r in rs[:n - _ceil(t_con * n) + 1]:
                self.cidx[r].append(qi)

    def probe(self, g: frozenset[str]) -> tuple[list[tuple[int, float]], list[tuple[int, float, float]]]:
        """(Jaccard hits >= t_jac as (qi, J), containment hits as (qi, containment, J)) of one corpus set."""
        n = len(g)
        if not n:
            return [], []
        known = sorted(self.rank[x] for x in g if x in self.rank)
        unknown = n - len(known)
        jac: list[tuple[int, float]] = []
        p = n - _ceil(self.t_jac * n) + 1
        if p > unknown:
            cands: set[int] = set()
            for r in known[:p - unknown]:
                cands.update(self.jidx.get(r, ()))
            lo, hi = self.t_jac * n, n / self.t_jac
            for qi in cands:
                q = self.sets[qi]
                if not lo - 1e-9 <= len(q) <= hi + 1e-9:
                    continue
                inter = len(q & g)
                j = inter / (len(q) + n - inter)
                if j >= self.t_jac - 1e-12:
                    jac.append((qi, j))
        con: list[tuple[int, float, float]] = []
        cands = set()
        for r in known:
            cands.update(self.cidx.get(r, ()))
        for qi in cands:
            q = self.sets[qi]
            if n < self.t_con * len(q) - 1e-9:
                continue
            inter = len(q & g)
            c = inter / len(q)
            if c >= self.t_con - 1e-12:
                con.append((qi, c, inter / (len(q) + n - inter)))
        return jac, con

    def self_join(self) -> list[tuple[int, int, float]]:
        out = []
        for qi, rs in enumerate(self.rsets):
            n = len(rs)
            cands: set[int] = set()
            for r in rs[:n - _ceil(self.t_jac * n) + 1]:
                cands.update(self.jidx[r])
            for qj in cands:
                if qj <= qi:
                    continue
                a, b = self.sets[qi], self.sets[qj]
                inter = len(a & b)
                j = inter / (len(a) + len(b) - inter)
                if j >= self.t_jac - 1e-12:
                    out.append((qi, qj, j))
        return out


# ----------------------------------------------------------------------------- corpora

def iter_feruza(feruza: Path):
    csv.field_size_limit(1 << 24)
    for split in FERUZA_SPLITS:
        with open(feruza / f"{split}.tsv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                item = row.get("audio") or f"{split}:{row.get('', '')}"
                if row.get("text_latin"):
                    yield f"feruza_{split}", item, "text_latin", row["text_latin"]
                if row.get("text_cyrillic"):
                    yield f"feruza_{split}", item, "text_cyrillic>cyr2lat", cyr2lat(row["text_cyrillic"])


def iter_asr(manifests: Path):
    for name in ASR_MANIFESTS:
        with open(manifests / f"{name}.norm.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                t = (d.get("text_norm") or "").replace("ʻ", "'").replace("ʼ", "'")
                if t:
                    yield name, d["id"], "text_norm", t


def _group(corpus: str) -> str:
    return CORPUS_GROUP[corpus.split("_")[0]]


# ----------------------------------------------------------------------------- main

def run(args) -> dict:
    t0 = time.time()
    jsonl_mode = args.input_jsonl is not None
    files, recs = load_jsonl(args.input_jsonl) if jsonl_mode else load_drafts(args.drafts)
    by_id = {r["id"]: r for r in recs}
    for r in recs:
        r["checks"], r["reasons"], r["warnings"] = check_sentence(r)
    check_pairs(recs)

    # ---------------- overlap: query forms
    key2sids: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for r in recs:
        for form, s in (("text", r["text"]), ("text_norm", r["text_norm"])):
            k = key_form(s)
            if k and (r["id"], form) not in key2sids[k]:
                key2sids[k].append((r["id"], form))
    qkeys = sorted(key2sids)
    qindex = QueryIndex(qkeys, args.report_threshold, CONTAINMENT)
    qsids = [sorted({sid for sid, _ in key2sids[k]}) for k in qkeys]

    # (a) intra-set
    intra: dict[tuple[str, str], dict] = {}

    def _note_pair(a: str, b: str, j: float, exact: bool) -> None:
        if a == b:
            return
        a, b = sorted((a, b))
        cur = intra.get((a, b))
        if cur is None or j > cur["jaccard"]:
            intra[(a, b)] = {"a": a, "b": b, "jaccard": round(j, 4), "exact": exact or (cur or {}).get("exact", False)}
        elif exact:
            cur["exact"] = True

    for qi, sids in enumerate(qsids):
        for x in sids:
            for y in sids:
                if x < y:
                    _note_pair(x, y, 1.0, True)
    for qi, qj, j in qindex.self_join():
        for x in qsids[qi]:
            for y in qsids[qj]:
                _note_pair(x, y, j, False)
    intra_max: dict[str, tuple[float, str]] = {}
    for (a, b), h in intra.items():
        for s, o in ((a, b), (b, a)):
            if s not in intra_max or h["jaccard"] > intra_max[s][0]:
                intra_max[s] = (h["jaccard"], o)
    designed, intra_rejects = [], []
    for (a, b), h in sorted(intra.items()):
        if h["jaccard"] < NEAR_DUP:
            continue
        pk = pair_key(by_id[a])
        if pk is not None and pk == pair_key(by_id[b]):
            designed.append(h)
            continue
        by_id[b]["reasons"].append("exact_dup_intra" if h["exact"] else "near_dup_intra")
        by_id[b]["checks"].setdefault("intra_dup_of", []).append(a)
        intra_rejects.append(h)

    # (b, c) corpora: unique keys first
    corpus_rows: collections.Counter = collections.Counter()
    ckeys: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
    sources = [iter_feruza(args.feruza)]
    if args.asr_manifests is not None:
        sources.append(iter_asr(args.asr_manifests))
    for src in sources:
        for corpus, item, form, text in src:
            corpus_rows[corpus] += 1
            k = key_form(text)
            if k:
                ckeys[k].append((corpus, item, form))
    t_load = time.time() - t0
    jac_hits: list[dict] = []
    con_hits: list[dict] = []
    for k, items in ckeys.items():
        g = grams(k)
        jac, con = qindex.probe(g)
        for qi, j in jac:
            exact = qkeys[qi] == k
            for sid in qsids[qi]:
                forms = sorted({f for s, f in key2sids[qkeys[qi]] if s == sid})
                for corpus, item, cform in items:
                    jac_hits.append({"tts_id": sid, "tts_form": "+".join(forms), "corpus": corpus,
                                     "item_id": item, "corpus_form": cform, "jaccard": round(j, 4),
                                     "exact": exact})
        for qi, c, j in con:
            if j >= NEAR_DUP:
                continue
            for sid in qsids[qi]:
                for corpus, item, cform in items:
                    con_hits.append({"tts_id": sid, "corpus": corpus, "item_id": item, "corpus_form": cform,
                                     "containment": round(c, 4), "jaccard": round(j, 4)})
    t_probe = time.time() - t0 - t_load
    corpus_max: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for h in jac_hits:
        grp = _group(h["corpus"])
        cur = corpus_max[h["tts_id"]].get(grp, 0.0)
        corpus_max[h["tts_id"]][grp] = max(cur, h["jaccard"])
    near_corpus = [h for h in jac_hits if h["jaccard"] >= NEAR_DUP]
    for h in near_corpus:
        r = by_id[h["tts_id"]]
        reason = f"{'exact' if h['exact'] else 'near'}_dup_corpus:{_group(h['corpus'])}"
        if reason not in r["reasons"]:
            r["reasons"].append(reason)
        r["checks"].setdefault("corpus_dup_items", []).append({"corpus": h["corpus"], "item_id": h["item_id"],
                                                               "jaccard": h["jaccard"]})
    con_by_sid = collections.Counter(h["tts_id"] for h in con_hits)
    for r in recs:
        jm = intra_max.get(r["id"])
        r["checks"]["overlap"] = {
            "report_threshold": args.report_threshold,
            "intra_max_jaccard": jm[0] if jm else None,
            "intra_max_partner": jm[1] if jm else None,
            "corpus_max_jaccard": {grp: corpus_max[r["id"]].get(grp) for grp in sorted(set(CORPUS_GROUP.values()))},
            "containment_hits": con_by_sid.get(r["id"], 0),
        }
        if con_by_sid.get(r["id"]):
            r["warnings"].append("contained_in_corpus_item_review")

    # ---------------- pair cascade (c04, c05)
    groups: dict = collections.defaultdict(list)
    for r in recs:
        pk = pair_key(r)
        if pk is not None:
            groups[pk].append(r)
    for rs in groups.values():
        if any(r["reasons"] for r in rs):
            for r in rs:
                if not r["reasons"]:
                    r["reasons"].append("pair_partner_rejected")

    # ---------------- outputs
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    passing = [r for r in recs if not r["reasons"]]
    rejected = [r for r in recs if r["reasons"]]

    def _row(r: dict, with_reasons: bool) -> dict:
        checks = dict(r["checks"])
        checks["warnings"] = r["warnings"]
        checks["passed"] = not r["reasons"]
        row = {"id": r["id"], "category": r["category"], "category_no": r["category_no"], "text": r["text"],
               "text_norm": r["text_norm"], "flags": r["flags"], "checks": checks, "extra": r["extra"],
               "source": SOURCE}
        row.update(r.get("carry", {}))
        if with_reasons:
            row["reasons"] = r["reasons"]
        return row

    draft_path = out / "tts_eval_v1_draft.jsonl"
    rej_path = out / "tts_eval_v1_rejected.jsonl"
    if not jsonl_mode and draft_path.exists() and not args.overwrite_revised:
        with open(draft_path, encoding="utf-8") as f:
            n_revised = sum(1 for line in f if line.strip() and json.loads(line).get("revised"))
        if n_revised:
            raise SystemExit(f"{draft_path} holds {n_revised} revised rows that the per-category drafts do not have; "
                             f"rerun with --input-jsonl {draft_path} (or pass --overwrite-revised to discard them)")
    carried: list[dict] = []
    if jsonl_mode and rej_path.exists():
        ids_now = {r["id"] for r in recs}
        with open(rej_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d["id"] not in ids_now:
                        d["carried_over"] = True
                        carried.append(d)
    for path, rows, wr in ((draft_path, passing, False), (rej_path, rejected, True)):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            if wr:
                for d in carried:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            for r in rows:
                f.write(json.dumps(_row(r, wr), ensure_ascii=False) + "\n")

    # ---------------- report
    per_cat: dict = {}
    for fdesc in files:
        key = fdesc["key"]
        rs = [r for r in recs if r["category"] == key]
        cat = rs[0]["category_no"] if rs else None
        fails = collections.Counter(re.sub(r":.*", "", x) for r in rs for x in r["reasons"])
        fails_detail = collections.Counter(x for r in rs for x in r["reasons"])
        n_pass = sum(1 for r in rs if not r["reasons"])
        types = collections.Counter()
        for r in rs:
            if not r["reasons"]:
                types.update(r["checks"].get("syllable_types", {}))
        entry = {"category_no": cat, "drafted": len(rs), "passing": n_pass, "failing": len(rs) - n_pass,
                 "failures_by_rule": dict(sorted(fails.items())),
                 "failures_by_rule_detail": dict(sorted(fails_detail.items())),
                 "warnings": dict(sorted(collections.Counter(
                     re.sub(r":.*", "", w) for r in rs for w in r["warnings"]).items())),
                 "syllable_types_passing": dict(sorted(types.items()))}
        if cat in TARGETED:
            entry["min_required"] = TARGETED[cat]
            entry["meets_min"] = n_pass >= TARGETED[cat]
        if cat in CATEGORY_TARGETS:
            entry["target_n"] = CATEGORY_TARGETS[cat]
            entry["meets_target"] = n_pass >= CATEGORY_TARGETS[cat]
        if jsonl_mode:
            entry["revised_passing"] = sum(1 for r in rs if not r["reasons"] and r.get("carry", {}).get("revised"))
        if cat == 11:
            occ = {t: types.get(t, 0) for t in TARGET_TYPES}
            occ_ig = collections.Counter()
            for r in rs:
                if r["reasons"]:
                    continue
                occ_ig.update(_syl_type(sl, False) for tok in r["text_norm"].split()
                              for it in analyze(tok) if "word" in it for sl in it["syl_letters"])
            entry["c11_type_occurrences"] = occ
            entry["c11_type_occurrences_tutuq_ignored"] = {t: occ_ig.get(t, 0) for t in TARGET_TYPES}
            entry["c11_each_type_ge_30"] = all(v >= C11_MIN_OCC for v in occ.values())
            entry["c11_sentences_per_type"] = {t: sum(1 for r in rs if not r["reasons"]
                                                      and t in r["checks"]["category"]["target_types"])
                                               for t in TARGET_TYPES}
        per_cat[key] = entry
    all_types = collections.Counter()
    for r in passing:
        all_types.update(r["checks"].get("syllable_types", {}))
    by_corpus: dict = {}
    for grp in sorted(set(CORPUS_GROUP.values())):
        hs = [h for h in jac_hits if _group(h["corpus"]) == grp]
        by_corpus[grp] = {
            "rows": {c: n for c, n in sorted(corpus_rows.items()) if _group(c) == grp},
            "hits_ge_report_threshold": len(hs),
            "tts_sentences_ge_report_threshold": len({h["tts_id"] for h in hs}),
            "max_jaccard": max((h["jaccard"] for h in hs), default=None),
            "near_dup_hits": [{k: h[k] for k in ("tts_id", "corpus", "item_id", "jaccard", "exact")}
                              for h in sorted(hs, key=lambda h: (-h["jaccard"], h["tts_id"], h["item_id"]))
                              if h["jaccard"] >= NEAR_DUP],
            "top_hits_below_near_dup": [{k: h[k] for k in ("tts_id", "corpus", "item_id", "jaccard")}
                                        for h in sorted(hs, key=lambda h: (-h["jaccard"], h["tts_id"],
                                                                           h["item_id"]))
                                        if h["jaccard"] < NEAR_DUP][:25],
            "containment_hits": [{k: h[k] for k in ("tts_id", "corpus", "item_id", "containment", "jaccard")}
                                 for h in sorted(con_hits, key=lambda h: (-h["containment"], h["tts_id"],
                                                                          h["item_id"]))
                                 if _group(h["corpus"]) == grp],
        }
    failures_by_rule = collections.Counter(re.sub(r":.*", "", x) for r in recs for x in r["reasons"])
    report = {
        "generated_by": "tools/tts_eval_check.py",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": SOURCE,
        "inputs": ({"input_jsonl": {"path": files[0]["path"] if files else str(args.input_jsonl),
                                    "rows": len(recs), "sha256": files[0]["sha256"] if files else None},
                    "per_category": [{k: v for k, v in fd.items() if k not in ("path", "sha256")} for fd in files]}
                   if jsonl_mode else {"drafts": files}),
        "settings": {
            "ngram": NGRAM, "near_dup_jaccard": NEAR_DUP, "report_threshold": args.report_threshold,
            "containment_review_threshold": CONTAINMENT,
            "key_form": "NFC, apostrophes -> ', lowercase, non-[letter/digit/'] -> space, spaces collapsed; "
                        "both text and text_norm of each TTS-Eval sentence",
            "corpus_forms": {"feruzaspeech": "text_latin and cyr2lat(text_cyrillic)",
                             "usc/common_voice/fleurs": "text_norm (ʻ ʼ -> ')"},
            "index": "inverted index of 4-gram ranks over the TTS-Eval forms; prefix filtering (global order = "
                     "ascending TTS-Eval document frequency, unseen grams first), size filter, exact verification",
            "syllable_type": "letters of syllables.analyze syl_letters; V = a e i o u o'; tutuq and word-final ng "
                             "are single C letters",
            "word_count": "whitespace tokens of text with a letter or digit",
            "words_range": {"default": list(WORDS_DEFAULT), "c09": list(WORDS_RANGE[9])},
        },
        "counts": {"drafted": len(recs), "passing": len(passing), "rejected": len(rejected),
                   "rejected_carried_over": len(carried),
                   "revised_passing": sum(1 for r in passing if r.get("carry", {}).get("revised")),
                   "unique_tts_key_forms": len(qkeys), "unique_corpus_key_forms": len(ckeys)},
        "per_category": per_cat,
        "failures_by_rule": dict(sorted(failures_by_rule.items())),
        "overlap": {
            "intra": {"pairs_ge_report_threshold": len(intra),
                      "max_jaccard": max((h["jaccard"] for h in intra.values()), default=None),
                      "near_dup_rejected": intra_rejects,
                      "designed_pairs_ge_near_dup": designed,
                      "top_pairs": sorted(intra.values(), key=lambda h: (-h["jaccard"], h["a"], h["b"]))[:25]},
            "corpus": by_corpus,
        },
        "syllable_types_passing_total": dict(sorted(all_types.items())),
        "category_level": {
            "targeted_min_50": {k: v.get("meets_min") for k, v in per_cat.items() if "meets_min" in v},
            "targets_met": {k: v.get("meets_target") for k, v in per_cat.items() if "meets_target" in v},
            "c11_each_type_ge_30": next((v["c11_each_type_ge_30"] for v in per_cat.values()
                                         if "c11_each_type_ge_30" in v), None),
            "total_passing": len(passing),
        },
        "outputs": {
            "draft": {"path": draft_path.name, "rows": len(passing), "sha256": _sha256(draft_path)},
            "rejected": {"path": rej_path.name, "rows": len(rejected) + len(carried), "sha256": _sha256(rej_path)},
        },
        "runtime_s": {"load": round(t_load, 1), "probe": round(t_probe, 1), "total": round(time.time() - t0, 1)},
    }
    (out / "check_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drafts", type=Path, default=REPO / "data" / "tts_eval" / "drafts")
    ap.add_argument("--input-jsonl", type=Path, default=None,
                    help="check an assembled draft jsonl (ids kept) instead of the per-category draft files")
    ap.add_argument("--overwrite-revised", action="store_true",
                    help="drafts mode only: allow overwriting an output draft jsonl that holds revised rows")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "tts_eval")
    ap.add_argument("--feruza", type=Path, required=True, help="directory with FeruzaSpeech train/dev/test.tsv")
    ap.add_argument("--asr-manifests", type=Path,
                    default=Path(os.environ.get("UZTTS_ASR_ROOT") or "UZTTS_ASR_ROOT-not-set", "data", "manifests"),
                    help="the ASR project's manifests directory (read only; default: $UZTTS_ASR_ROOT/data/manifests; "
                         "the check stops when the directory is missing)")
    ap.add_argument("--report-threshold", type=float, default=0.5,
                    help="Jaccard from which overlaps are reported (rejection stays at 0.8)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rep = run(args)
    c = rep["counts"]
    print(f"drafted {c['drafted']}  passing {c['passing']}  rejected {c['rejected']}  "
          f"(carried over {c['rejected_carried_over']}; revised passing {c['revised_passing']}; "
          f"runtime {rep['runtime_s']['total']} s)")
    for key, v in rep["per_category"].items():
        extra = f"  min50={'ok' if v['meets_min'] else 'NO'}" if "meets_min" in v else ""
        if "meets_target" in v:
            extra += f"  target {v['target_n']}={'ok' if v['meets_target'] else 'NO'}"
        print(f"  {key:16s} drafted {v['drafted']:4d} passing {v['passing']:4d} failing {v['failing']:3d}"
              f"{extra}  {v['failures_by_rule']}")
    print("c11 each type >= 30:", rep["category_level"]["c11_each_type_ge_30"])
    for grp, v in rep["overlap"]["corpus"].items():
        print(f"  overlap {grp:13s} rows {sum(v['rows'].values()):7d}  hits>=thr {v['hits_ge_report_threshold']:4d}"
              f"  max {v['max_jaccard']}  near-dup {len(v['near_dup_hits'])}  containment {len(v['containment_hits'])}")
    print(f"  overlap intra pairs>=thr {rep['overlap']['intra']['pairs_ge_report_threshold']}  "
          f"max {rep['overlap']['intra']['max_jaccard']}  rejected {len(rep['overlap']['intra']['near_dup_rejected'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
