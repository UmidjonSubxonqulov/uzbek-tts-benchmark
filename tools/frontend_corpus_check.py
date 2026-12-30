"""Corpus check of the text frontend on the FeruzaSpeech transcripts (spec Appendix C, 7.3; CONTRACTS 1-2).

Usage (from the repo root):
    .venv/Scripts/python.exe tools/frontend_corpus_check.py --data <dir with train/dev/test.tsv> --out <dir>

Checks, over every row of train/dev/test (`text_cyrillic` is the source, as in the data pipeline):
1. Appendix C: `cyr2lat(text_cyrillic)` against the official `text_latin`, word by word, after apostrophe and
   case unification. Every mismatching word pair is classified:
   - `ambiguous`: the official text equals the output of the official converter's convention (re-implemented
     here as `_reference`: e for word-initial and post-vowel е, ts for every ц, ' for every ъ, ь dropped,
     mechanical month names, ўъ -> o''), and the word contains a context where that convention and the 1995
     rules implemented in `cyr2lat` legitimately differ;
   - `official_typo`: the official word is not what its own converter makes of the Cyrillic word (a manual
     edit, a typo, letters left untransliterated) while ours is;
   - `our_error`: everything else (the official converter and the 1995 rules agree, but `cyr2lat` differs).
2. Flag counts of `normalize_with_flags` (rows per flag), and exceptions.
3. Every row tokenizes in variants A/B/C with zero OOV against `build_vocab`.
4. Idempotency: `normalize(text_norm) == text_norm` for every row.
5. Syllable type coverage (V, CV, VC, CVC, CVCC, ...; the tutuq counts as a consonant) per split, and the share
   of test syllable tokens whose syllable never occurs in train.

A short summary is printed; details go only under `--out`, which must be outside the repository, because the
FeruzaSpeech licence forbids redistributing transcripts (the details contain word fragments).
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from frontend import tokenize as T  # noqa: E402
from frontend.normalize import normalize, normalize_with_flags  # noqa: E402
from frontend.syllables import VOWELS, analyze  # noqa: E402
from frontend.translit import cyr2lat  # noqa: E402

SPLITS = ("train", "dev", "test")
_APOS = str.maketrans(dict.fromkeys("ʻʼ‘’`´′ʹ‛＇", "'"))
_EDGE = re.compile(r"^[^\w']+|[^\w']+$")
_QUOTES = str.maketrans(dict.fromkeys("\"«»“”„", ""))

# ----------------------------------------------------------------------------- reference converter (official)
_REF_BASE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h", "э": "e", "ё": "yo", "ю": "yu",
    "я": "ya", "ц": "ts", "ъ": "'", "ь": "",
}
_CYR_VOWELS = set("аеёиоуўэюяыӯ")


def _reference(word: str, initial_ye: bool) -> str:
    """The official converter's behaviour on one lowercase Cyrillic token (reverse-engineered, frontend_notes 2.13)."""
    out = []
    for k, ch in enumerate(word):
        if ch == "е":
            # two converter settings exist (rows are internally consistent): word-initial е -> e or -> ye;
            # е after a vowel, after ъ/ь and after a hyphen is always e
            out.append("ye" if k == 0 and initial_ye else "e")
        else:
            out.append(_REF_BASE.get(ch, ch))
    return "".join(out)


def _contexts(word: str) -> list[str]:
    """Contexts of a lowercase Cyrillic token where the converter convention and the 1995 rules differ."""
    ctx = []
    if re.search(r"(?:^|[^\w])е", word):
        ctx.append("e_word_start")
    if re.search(f"[{''.join(_CYR_VOWELS)}]е", word):
        ctx.append("e_after_vowel")
    if "ц" in word:
        ctx.append("ts")
    if re.search(r"ъ(?:[еёюя]|$)|ўъ", word):
        ctx.append("hard_sign")
    if re.search(r"ь[еои]", word):
        ctx.append("soft_sign")
    if re.search(r"(?:сен|ок)тябр", word):
        ctx.append("month")
    if "сҳ" in word:
        ctx.append("s_h")
    if re.search(r"[a-zA-Z]", word) and re.search(r"[а-яёўқғҳ]", word):
        ctx.append("homoglyph")
    return ctx


def _erase(word: str) -> str:
    """Erase the letters on which the converter convention and the 1995 rules differ (ye/e, ts/s, ', glide y)."""
    word = word.replace("'", "").replace("ye", "e").replace("ts", "s")
    word = re.sub(r"s{2,}", "s", word)                  # цц -> one ц, сц -> s (pitsa, senariy)
    return re.sub(r"(?<=[bdfghjklmnpqrstvxz])y(?=[aeiou])", "", word)


def _unify(tok: str) -> str:
    """NFC, one apostrophe, lowercase, quotes removed (CSV-doubled `""` debris), edge punctuation removed."""
    tok = unicodedata.normalize("NFC", tok).translate(_APOS).lower().translate(_QUOTES)
    return _EDGE.sub("", tok)


def _words(text: str) -> list[str]:
    return [w for w in (_unify(t) for t in text.split()) if w]


def _classify(cyr: str, ours: str, official: str) -> tuple[str, str]:
    """(class, detail) of one mismatching word pair."""
    refs = {_reference(cyr, True), _reference(cyr, False)}
    ctx = _contexts(cyr)
    if re.search(r"[^\x00-\x7f']", official) and not re.search(r"[^\x00-\x7f']", ours):
        return "official_typo", "untransliterated_letters"
    if official in refs:
        if "homoglyph" in ctx:
            # the source has a Latin look-alike inside a Cyrillic word and the converter copied it
            return "official_typo", "source_homoglyph_passed_through"
        if ctx and _erase(ours) == _erase(official):
            return "ambiguous", "+".join(ctx)
        if ctx:
            return "our_error", "differs_beyond_convention"
        return "our_error", "rule_disagrees_with_converter"
    if ours in refs or ctx:
        # the official deviates from its own converter: a manual edit, a typo or a different word
        return "official_typo", "official_differs_from_converter"
    return "our_error", "unexplained"


# ----------------------------------------------------------------------------- syllables

def _syl_type(letters: list[str]) -> str:
    return "".join("V" if h in VOWELS else "C" for h in letters)


# ----------------------------------------------------------------------------- main

def _read_rows(data: Path) -> list[tuple[str, dict]]:
    rows = []
    for split in SPLITS:
        path = data / f"{split}.tsv"
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                rows.append((split, r))
    return rows


def run(data: Path, out: Path) -> dict:
    t0 = time.time()
    rows = _read_rows(data)
    vocabs = {v: T.build_vocab(v) for v in T.VARIANTS}
    vindex = {v: set(vocabs[v]) for v in T.VARIANTS}

    aligned = mismatched = unaligned = 0
    classes: collections.Counter = collections.Counter()
    details: collections.Counter = collections.Counter()
    pairs: collections.Counter = collections.Counter()
    flag_rows: collections.Counter = collections.Counter()
    flag_rows_train: collections.Counter = collections.Counter()
    flag_examples: dict[str, list[str]] = collections.defaultdict(list)
    exceptions: list[tuple[str, str]] = []
    oov: collections.Counter = collections.Counter()
    oov_examples: list[tuple[str, str, str]] = []
    idem_fail: list[tuple[str, str, str]] = []
    bad_chars: list[tuple[str, str]] = []
    syl_types = {s: collections.Counter() for s in SPLITS}
    syl_tokens = {s: collections.Counter() for s in SPLITS}

    for split, r in rows:
        rid = r["audio"]
        cyr_text = r["text_cyrillic"]
        try:
            lat = cyr2lat(cyr_text)
        except Exception as err:  # noqa: BLE001 - counted and reported
            exceptions.append((rid, f"cyr2lat: {err!r}"))
            continue
        # (1) Appendix C, word level
        cyr_words = [w for w in (_unify(t) for t in cyr_text.split()) if w]
        our_words = _words(lat)
        off_words = _words(r["text_latin"])
        if len(cyr_words) == len(our_words):
            if len(our_words) == len(off_words):
                blocks = [(0, 0, len(our_words))]
            else:
                sm = difflib.SequenceMatcher(None, our_words, off_words, autojunk=False)
                blocks = []
                for tag, a1, a2, b1, b2 in sm.get_opcodes():
                    if tag in ("equal", "replace") and a2 - a1 == b2 - b1:
                        blocks.append((a1, b1, a2 - a1))
                    else:
                        unaligned += max(a2 - a1, b2 - b1)
            for a1, b1, n in blocks:
                for k in range(n):
                    o, f = our_words[a1 + k], off_words[b1 + k]
                    aligned += 1
                    if o != f:
                        mismatched += 1
                        cls, det = _classify(cyr_words[a1 + k], o, f)
                        classes[cls] += 1
                        details[(cls, det)] += 1
                        pairs[(cls, det, cyr_words[a1 + k], o, f)] += 1
        else:
            unaligned += len(our_words)
        # (2) normalize and flags
        try:
            norm, flags = normalize_with_flags(lat)
        except Exception as err:  # noqa: BLE001
            exceptions.append((rid, f"normalize: {err!r}"))
            continue
        for fl in flags:
            flag_rows[fl] += 1
            if split == "train":
                flag_rows_train[fl] += 1
            if len(flag_examples[fl]) < 200:
                flag_examples[fl].append(rid)
        # the output alphabet: a-z without c (outside ch) and w, apostrophe, hyphen, space and PUNCT
        outside = re.findall(r"[^abd-vx-z' \-,.?!:;—]", norm.replace("ch", ""))
        if outside:
            bad_chars.append((rid, "".join(sorted(set(outside)))))
        elif re.search(r"\d", norm) or any(tok.strip(",.?!:;—") == "" for tok in norm.split()):
            bad_chars.append((rid, "digit or free-standing punctuation"))
        # (4) idempotency
        try:
            again = normalize(norm)
        except Exception as err:  # noqa: BLE001
            exceptions.append((rid, f"normalize(text_norm): {err!r}"))
            again = None
        if again != norm:
            idem_fail.append((rid, norm, again or ""))
        # (3) tokenization in A/B/C
        try:
            items = analyze(norm)
            for v in T.VARIANTS:
                toks = T.tokens(norm, v)
                missing = [t for t in toks if t not in vindex[v]]
                if missing:
                    oov[v] += 1
                    if len(oov_examples) < 50:
                        oov_examples.append((rid, v, " ".join(sorted(set(missing)))))
                T.encode(toks, vocabs[v]) if not missing else None
        except Exception as err:  # noqa: BLE001
            exceptions.append((rid, f"analyze/tokens: {err!r}"))
            continue
        # (5) syllable types
        for it in items:
            if "word" in it:
                for syl, lets in zip(it["syllables"], it["syl_letters"]):
                    syl_types[split][_syl_type(lets)] += 1
                    syl_tokens[split][syl] += 1

    # ------------------------------------------------------------------ write details
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "translit_mismatches.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["count", "class", "detail", "cyrillic", "ours", "official"])
        for (cls, det, c, o, fo), n in pairs.most_common():
            w.writerow([n, cls, det, c, o, fo])
    (out / "idempotency_failures.tsv").write_text(
        "".join(f"{a}\t{b}\t{c}\n" for a, b, c in idem_fail), encoding="utf-8")
    (out / "exceptions.tsv").write_text("".join(f"{a}\t{b}\n" for a, b in exceptions), encoding="utf-8")
    (out / "flag_examples.json").write_text(json.dumps(flag_examples, indent=1), encoding="utf-8")
    (out / "oov_examples.tsv").write_text("".join(f"{a}\t{b}\t{c}\n" for a, b, c in oov_examples),
                                          encoding="utf-8")
    train_syl = set(syl_tokens["train"])
    test_tokens = sum(syl_tokens["test"].values())
    unseen = sum(n for s, n in syl_tokens["test"].items() if s not in train_syl)
    summary = {
        "rows": len(rows),
        "seconds": round(time.time() - t0, 1),
        "translit": {
            "aligned_words": aligned, "unaligned_words": unaligned, "mismatched_words": mismatched,
            "mismatch_rate": round(mismatched / aligned, 5) if aligned else None,
            "by_class": dict(classes),
            "our_error_rate": round(classes["our_error"] / aligned, 5) if aligned else None,
            "by_detail": {f"{c}:{d}": n for (c, d), n in details.most_common()},
        },
        "normalize": {"flag_rows": dict(flag_rows), "flag_rows_train": dict(flag_rows_train),
                      "rows_with_bad_chars": len(bad_chars), "idempotency_failures": len(idem_fail)},
        "tokenize": {"oov_rows": {v: oov[v] for v in T.VARIANTS}, "vocab_sizes": {v: len(vocabs[v])
                                                                                 for v in T.VARIANTS}},
        "exceptions": len(exceptions),
        "syllables": {
            "types": {s: dict(syl_types[s].most_common()) for s in SPLITS},
            "distinct": {s: len(syl_tokens[s]) for s in SPLITS},
            "test_tokens_unseen_in_train": unseen, "test_tokens": test_tokens,
            "test_unseen_share": round(unseen / test_tokens, 5) if test_tokens else None,
            "top_train": syl_tokens["train"].most_common(30),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    summary["_top_pairs"] = pairs.most_common(25)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="directory with train.tsv, dev.tsv, test.tsv")
    ap.add_argument("--out", type=Path, required=True, help="details directory (must be outside the repo)")
    ap.add_argument("--top", type=int, default=25, help="mismatch pairs to print")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out == REPO or REPO in out.parents:
        ap.error(f"--out {out} is inside the repository; FeruzaSpeech text must not be written there")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    s = run(args.data, out)
    tr = s["translit"]
    print(f"rows {s['rows']} in {s['seconds']} s; exceptions {s['exceptions']}")
    print(f"[1] translit: {tr['aligned_words']} aligned words ({tr['unaligned_words']} unaligned), "
          f"mismatch {tr['mismatched_words']} = {tr['mismatch_rate']:.2%}; by class {tr['by_class']}; "
          f"our_error rate {tr['our_error_rate']:.3%}")
    for k, n in list(tr["by_detail"].items())[:12]:
        print(f"      {n:6d}  {k}")
    print("    top pairs (count class detail | cyrillic | ours | official):")
    for (cls, det, c, o, f), n in s["_top_pairs"][:args.top]:
        print(f"      {n:4d} {cls:13s} {det:32s} | {c} | {o} | {f}")
    nm = s["normalize"]
    print(f"[2] flags (rows): {nm['flag_rows']} (train: {nm['flag_rows_train']}); "
          f"rows with a digit, a free-standing mark or a character outside the inventory: "
          f"{nm['rows_with_bad_chars']}")
    print(f"[3] OOV rows per variant: {s['tokenize']['oov_rows']}; vocab sizes {s['tokenize']['vocab_sizes']}")
    print(f"[4] idempotency failures: {nm['idempotency_failures']}")
    sy = s["syllables"]
    print(f"[5] syllable types (train): {sy['types']['train']}")
    print(f"    distinct syllables {sy['distinct']}; test syllable tokens unseen in train: "
          f"{sy['test_tokens_unseen_in_train']} / {sy['test_tokens']} = {sy['test_unseen_share']:.3%}")
    print(f"details written to {out}")
    ok = s["exceptions"] == 0 and nm["idempotency_failures"] == 0 and not any(s["tokenize"]["oov_rows"].values()) \
        and nm["rows_with_bad_chars"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
