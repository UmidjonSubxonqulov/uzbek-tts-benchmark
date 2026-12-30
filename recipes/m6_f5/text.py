"""F5 input strings of the two variants, the shared vocabulary and the fixed duration rule (RQ3-F5).

Standard library plus `frontend.syllables` (itself stdlib only), so all of this is tested on the laptop.

Variants (D-F5-2):
- **A:** `text_norm` exactly as the frontend wrote it (CONTRACTS 1: lowercase Latin, ASCII apostrophe for o'/g' and
  tutuq, single spaces, punctuation attached to the preceding word, in-word hyphens kept).
- **Asyl (A+·):** the same string with `SYL_SEP` (U+00B7 MIDDLE DOT, `frontend.tokenize.SYL_SEP`) inserted between
  consecutive syllables inside each word, the syllables being those of `frontend.syllables.analyze`. Spaces,
  punctuation, hyphens and apostrophes stay where they are; a hyphenated word is two words, so its parts are
  syllabified separately and no `·` touches the hyphen (`ota-ona` -> `o·ta-o·na`). A word without a vowel gets one
  "syllable" per letter (adapter rule `letters_if_no_vowel`, as variant C does). Removing every `·` gives A back,
  character for character; `syllabified` asserts this.

F5 sees a string as a list of single Unicode characters (`raw.arrow` rows store `list(s)`; `CFM.sample` gets
`[list(ref + gen)]`). F5's own `convert_char_to_pinyin` is bypassed in training and inference for BOTH variants:
it inserts a space after `·` before every syllable of two or more letters (research notes #1).

Vocabulary (D-F5-3): one file for both variants, the pretrained F5 `vocab.txt` extended by every character of
either variant that it lacks. The candidates are the fixed inventory `F5_INVENTORY` (every character text_norm can
hold, plus `·`), so the vocab does not depend on the data; `prepare` checks that the data stays inside it. With
the pretrained 2545-entry vocab nothing is added (` `=0, `'`=7, `-`=13, `·`=1431, `—`=1838, a-z present).

Durations (D-006, D-F5-5): `fixed_total_frames` is F5's default duration (`infer_batch_process._infer_basic`,
UTF-8 bytes of the reference and generated text) computed on the **A** strings; the same integer is passed to
`CFM.sample(duration=...)` for both variants.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from recipes.m6_f5.common import HOP, SAMPLE_RATE, VARIANTS, RecipeError, check_variant, sha256_text

SYL_SEP = "·"
PUNCT = (",", ".", "?", "!", ":", ";", "—")  # frontend.normalize.PUNCT (CONTRACTS 1)
LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")
#: Every character `text_norm` may contain (CONTRACTS 1). `c` and `w` occur only inside foreign words / digraphs.
INVENTORY: tuple[str, ...] = (" ", *LETTERS, "'", "-", *PUNCT)
#: Characters of the F5 strings of both variants, in the order used to extend the vocabulary.
F5_INVENTORY: tuple[str, ...] = (*INVENTORY, SYL_SEP)
_INVENTORY_SET = frozenset(INVENTORY)
_WORD_CHARS = frozenset(LETTERS) | {"'"}


class SafeTextError(ValueError):
    """A text problem whose message holds no transcript text (code points and counts only), so it may be stored in
    export.json / synth.json. Other ValueErrors (e.g. from frontend.syllables, which quotes the word) are recorded
    by type name only."""


def error_detail(e: Exception) -> str:
    return str(e)[:160] if isinstance(e, SafeTextError) else type(e).__name__


def _frontend_check() -> None:
    """Our constants must equal the frontend's (fails loudly if the frontend changes)."""
    from frontend import normalize, tokenize

    if tuple(normalize.PUNCT) != PUNCT:
        raise RecipeError(f"frontend.normalize.PUNCT {normalize.PUNCT} != {PUNCT}")
    if tokenize.SYL_SEP != SYL_SEP:
        raise RecipeError(f"frontend.tokenize.SYL_SEP {tokenize.SYL_SEP!r} != {SYL_SEP!r}")


def check_text_norm(text: str) -> str:
    """Raise ValueError unless `text` is a canonical text_norm string inside `INVENTORY`."""
    if not isinstance(text, str) or not text:
        raise SafeTextError("empty text")
    if text != text.strip() or "  " in text:
        raise SafeTextError("text_norm must have single spaces and no leading/trailing space")
    bad = sorted({c for c in text if c not in _INVENTORY_SET})
    if bad:
        raise SafeTextError(f"characters outside the F5 inventory: {[f'U+{ord(c):04X}' for c in bad]}")
    if not any(c in _WORD_CHARS for c in text):
        raise SafeTextError("no letters")
    return text


def syllabified(text_norm: str) -> str:
    """A+·: `text_norm` with `SYL_SEP` between consecutive syllables inside each word (module docstring)."""
    from frontend.syllables import analyze

    check_text_norm(text_norm)
    out: list[str] = []
    pos = 0
    for item in analyze(text_norm):
        if "punct" in item:
            continue
        word, syls = item["word"], item["syllables"]
        if "".join(syls) != word:
            raise SafeTextError(f"syllables do not spell their word (word {len(word)} chars)")
        idx = text_norm.find(word, pos)
        if idx < 0:
            raise SafeTextError("a word of analyze() is not a verbatim substring of text_norm (not canonical?)")
        gap = text_norm[pos:idx]
        if any(c in LETTERS for c in gap):
            raise SafeTextError("analyze() skipped letters of text_norm")
        out.append(gap)
        out.append(SYL_SEP.join(syls))
        pos = idx + len(word)
    tail = text_norm[pos:]
    if any(c in LETTERS for c in tail):
        raise SafeTextError("analyze() skipped letters at the end of text_norm")
    out.append(tail)
    result = "".join(out)
    if result.replace(SYL_SEP, "") != text_norm:
        raise SafeTextError("A+· minus · differs from A")
    return result


def f5_string(text_norm: str, variant: str) -> str:
    check_variant(variant)
    return check_text_norm(text_norm) if variant == "A" else syllabified(text_norm)


def f5_strings(text_norm: str) -> dict[str, str]:
    """Both variants of one text (`{"A": ..., "Asyl": ...}`); raises ValueError if either cannot be built."""
    return {v: f5_string(text_norm, v) for v in VARIANTS}


# --------------------------------------------------------------------------------------------- vocabulary

def read_vocab(path: Path) -> list[str]:
    """Tokens of an F5 `vocab.txt` in id order, read as `get_tokenizer(..., "custom")` reads it (text mode, UTF-8,
    universal newlines, the last character of each line dropped). The HF/pretrained file is CRLF; text mode makes
    it identical to the LF copy. Refused: a last line without newline (upstream would cut a real character), an
    empty token, duplicates (they would shift `vocab_size` below the line count) and space not at id 0 (id 0 is
    also F5's unknown-character id)."""
    raw = Path(path).read_bytes()
    if not raw.endswith(b"\n"):
        raise RecipeError(f"{path}: the last line must end with a newline")
    with open(path, encoding="utf-8") as f:
        toks = [line[:-1] for line in f]
    if any(t == "" for t in toks):
        raise RecipeError(f"{path}: empty token")
    if len(set(toks)) != len(toks):
        raise RecipeError(f"{path}: duplicate tokens")
    if not toks or toks[0] != " ":
        raise RecipeError(f"{path}: space must be id 0")
    return toks


def extend_vocab(base: list[str], chars: Iterable[str] = F5_INVENTORY) -> tuple[list[str], list[str]]:
    """(base + every character of `chars` missing from base, in `chars` order; the added characters)."""
    have = set(base)
    added: list[str] = []
    for c in chars:
        if len(c) != 1:
            raise RecipeError(f"vocab extension expects single characters, got {c!r}")
        if c not in have:
            added.append(c)
            have.add(c)
    return list(base) + added, added


def vocab_text(vocab: list[str]) -> str:
    return "".join(t + "\n" for t in vocab)


def vocab_sha256(vocab: list[str]) -> str:
    """sha256 of the vocab file as `prepare` writes it (UTF-8, LF)."""
    return sha256_text(vocab_text(vocab))


def char_map(vocab: list[str]) -> dict[str, int]:
    return {t: i for i, t in enumerate(vocab)}


def check_in_vocab(s: str, cmap: dict[str, int]) -> None:
    """F5's `list_str_to_idx` maps an unknown character to 0 (= space) silently; we refuse instead."""
    missing = sorted({c for c in s if c not in cmap})
    if missing:
        raise SafeTextError(f"characters missing from the vocab: {[f'U+{ord(c):04X}' for c in missing]}")


# --------------------------------------------------------------------------------------------- durations

def upstream_ref_text(ref_text: str) -> str:
    """The reference text exactly as F5 1.2.0 builds it: `preprocess_ref_audio_text` makes it end with ". "
    (". " appended, or " " after a final "."), then `infer_batch_process` appends " " when the last character is
    one UTF-8 byte. A reference ending in "." therefore ends in ".  " (two spaces) before the generated text."""
    if not ref_text.endswith(". ") and not ref_text.endswith("。"):
        ref_text += " " if ref_text.endswith(".") else ". "
    if len(ref_text[-1].encode("utf-8")) == 1:
        ref_text += " "
    return ref_text


def fixed_total_frames(ref_samples: int, ref_text_a: str, gen_text_a: str, *, speed: float = 1.0
                       ) -> dict[str, Any]:
    """F5's default total duration (reference + generated mel frames) from the A strings (D-F5-5).

    `ref_samples` counts the 24 kHz reference samples; `ref_text_a` is the reference A string after
    `upstream_ref_text`; `gen_text_a` the A string to synthesize. Upstream (`_infer_basic`, e37d184):
        local_speed = speed if len(gen.encode()) >= 10 else speed * 0.3
        duration = ref_audio_len + int(ref_audio_len / len(ref.encode()) * len(gen.encode()) / local_speed)
    with `ref_audio_len = samples // hop_length`."""
    if ref_samples <= 0 or not ref_text_a or not gen_text_a or speed <= 0:
        raise RecipeError("fixed_total_frames: empty reference or text, or speed <= 0")
    ref_frames = int(ref_samples) // HOP
    ref_bytes = len(ref_text_a.encode("utf-8"))
    gen_bytes = len(gen_text_a.encode("utf-8"))
    local_speed = speed if gen_bytes >= 10 else speed * 0.3
    total = ref_frames + int(ref_frames / ref_bytes * gen_bytes / local_speed)
    return {"total_frames": total, "ref_frames": ref_frames, "gen_frames": total - ref_frames,
            "ref_bytes": ref_bytes, "gen_bytes": gen_bytes, "local_speed": local_speed,
            "total_s": round(total * HOP / SAMPLE_RATE, 4)}


def effective_duration(total_frames: int, n_text_chars: int, cond_frames: int) -> int:
    """What `CFM.sample` actually generates for `duration=total_frames`: it raises the duration to at least
    `max(len(text), cond_frames) + 1`. The fixed rule holds only if this equals `total_frames` for both variants."""
    return max(max(int(n_text_chars), int(cond_frames)) + 1, int(total_frames))


def durations_sha256(table: dict[str, dict[str, Any]]) -> str:
    """One hash of `{id: total_frames}` (sorted), to compare the A and A+· synthesis runs at a glance."""
    return sha256_text("".join(f"{k}\t{table[k]['total_frames']}\n" for k in sorted(table)))
