"""Model input tokens for the three input variants (CONTRACTS 2.5; spec 7.5).

- **A:** letters as `syllables.analyze` returns them (ch/sh/o'/g' and the word-final ng merged, lowercase).
- **B:** phones from `g2p` (spec Appendix B).
- **C:** B plus `SYL_SEP` between consecutive syllables inside a word (never at word edges).

Token order: a punctuation token directly follows its word; `WORD_SEP` goes between words (after a punctuation
token if there is one); no leading or trailing `WORD_SEP`. The parts of a hyphenated word are separate words.
Example, `singlim keldi.` in C: `s i n g · l i m ␣ k e l · d i .`

Vocabularies are fixed and independent of any data: `[PAD, WORD_SEP, *PUNCT, *inventory]`, with `SYL_SEP`
appended for C (so the B ids are a prefix of the C ids). `PAD` has id 0 (Matcha intersperses id 0 as a blank).
The inventory is the Uzbek letters (`LETTERS`) for A and `g2p.PHONES` for B/C.

`python -m frontend.tokenize --write-vocab` writes `frontend/vocab_{A,B,C}.txt` (one token per line, UTF-8, LF).
`python -m frontend.tokenize --variant C --text "singlim keldi."` prints the tokens of one normalized text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from frontend import g2p
from frontend.syllables import PUNCT, analyze

__all__ = ["PAD", "WORD_SEP", "SYL_SEP", "VARIANTS", "LETTERS", "tokens", "build_vocab", "encode", "decode",
           "write_vocabs"]

PAD = "<pad>"
WORD_SEP = "␣"
SYL_SEP = "·"
VARIANTS = ("A", "B", "C")
#: Letter inventory of variant A: the 1995 Uzbek Latin alphabet order (ALIFBO95), then the word-final ng and the
#: tutuq. These are exactly the letters `analyze` can return for `normalize` output.
LETTERS: tuple[str, ...] = ("a", "b", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
                            "s", "t", "u", "v", "x", "y", "z", "o'", "g'", "sh", "ch", "ng", "'")


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def tokens(text_norm: str, variant: str, *, glottal: str = "ʔ", final_devoicing: bool = False) -> list[str]:
    """Token sequence of one normalized text in variant A, B or C.

    `glottal` and `final_devoicing` are passed to `g2p` (B/C only); the defaults are the contract defaults.
    """
    _check_variant(variant)
    out: list[str] = []
    for item in analyze(text_norm):
        if "punct" in item:
            out.append(item["punct"])
            continue
        if out:
            out.append(WORD_SEP)
        if variant == "A":
            out.extend(item["letters"])
            continue
        syls = g2p.syllable_phones(item, glottal=glottal, final_devoicing=final_devoicing)
        if variant == "B":
            out.extend(p for s in syls for p in s)
        else:
            nonempty = [s for s in syls if s]
            for k, s in enumerate(nonempty):
                if k:
                    out.append(SYL_SEP)
                out.extend(s)
    return out


def build_vocab(variant: str) -> list[str]:
    """Fixed, data-independent vocabulary of a variant (`PAD` has id 0)."""
    _check_variant(variant)
    inventory = LETTERS if variant == "A" else g2p.PHONES
    vocab = [PAD, WORD_SEP, *PUNCT, *inventory]
    if variant == "C":
        vocab.append(SYL_SEP)
    if len(set(vocab)) != len(vocab):
        raise AssertionError(f"duplicate tokens in vocab {variant}")
    return vocab


def encode(toks: list[str], vocab: list[str]) -> list[int]:
    """Token ids; raises `KeyError` on a token outside `vocab`."""
    index = {t: i for i, t in enumerate(vocab)}
    return [index[t] for t in toks]


def decode(ids: list[int], vocab: list[str]) -> list[str]:
    """Tokens of a list of ids."""
    return [vocab[i] for i in ids]


def write_vocabs(out_dir: Path | None = None) -> list[Path]:
    """Write `vocab_{A,B,C}.txt` (one token per line) into `out_dir` (default: this package directory)."""
    out_dir = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parent
    paths = []
    for v in VARIANTS:
        path = out_dir / f"vocab_{v}.txt"
        path.write_text("".join(t + "\n" for t in build_vocab(v)), encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m frontend.tokenize", description=__doc__.split("\n")[0])
    ap.add_argument("--write-vocab", action="store_true", help="write frontend/vocab_{A,B,C}.txt")
    ap.add_argument("--out-dir", type=Path, default=None, help="directory for --write-vocab (default: frontend/)")
    ap.add_argument("--variant", choices=VARIANTS, default="A")
    ap.add_argument("--text", help="normalized text to tokenize and print")
    args = ap.parse_args(argv)
    if not args.write_vocab and args.text is None:
        ap.error("nothing to do: pass --write-vocab and/or --text")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.write_vocab:
        for p in write_vocabs(args.out_dir):
            print(f"wrote {p}")
    if args.text is not None:
        print(" ".join(tokens(args.text, args.variant)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
