"""Our tokens instead of Matcha's English symbols (CONTRACTS 4.1 "Text input").

Filelists carry space-joined tokens of `frontend.tokenize.tokens(text_norm, variant)`. Inside the Matcha process
this module's `text_to_sequence` replaces `matcha.text.text_to_sequence`:

- `compat.install_text_stub()` registers `make_stub_module()` as `sys.modules["matcha.text"]` BEFORE
  `matcha.data.text_mel_datamodule` is imported. That module binds the name at import time
  (`from matcha.text import text_to_sequence`), so the stub must be in place first; `compat` also rebinds and
  checks the module-level name afterwards. The real `matcha.text` would start espeak-ng at import time.
- The variant travels in Matcha's own `cleaners` config key as the single cleaner name `uz_tokens_<variant>`,
  so no global state is needed and DataLoader workers (fork or spawn) see the same mapping.
- Ids are `frontend.tokenize.encode(tokens, build_vocab(variant))`. PAD (`<pad>`) is id 0, which is the blank that
  Matcha's `intersperse(ids, 0)` inserts (`add_blank: True`, as in the official recipe). `n_vocab = len(vocab)`.

Standard library only (plus `frontend`), Python 3.11 compatible.
"""

from __future__ import annotations

import types
from collections.abc import Sequence
from typing import Any

from recipes.m4_matcha.common import VARIANTS, RecipeError, sha256_lines

CLEANER_PREFIX = "uz_tokens_"
PAD = "<pad>"
_FORBIDDEN = ("|",)  # Matcha's filelist separator
_VOCABS: dict[str, tuple[str, ...]] = {}


def _tokenize_module():
    from frontend import tokenize  # imported lazily: frontend is another module of this repo

    return tokenize


def cleaner_for(variant: str) -> str:
    if variant not in VARIANTS:
        raise RecipeError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return CLEANER_PREFIX + variant


def variant_of(cleaner_names: Sequence[str] | str) -> str:
    """The variant encoded in Matcha's `cleaners` list; exactly one `uz_tokens_<variant>` entry is accepted."""
    if isinstance(cleaner_names, str):
        cleaner_names = [cleaner_names]
    names = list(cleaner_names or [])
    if len(names) != 1 or not str(names[0]).startswith(CLEANER_PREFIX):
        raise RecipeError(f"cleaners must be exactly ['{CLEANER_PREFIX}<A|B|C>'], got {names!r} "
                          "(Matcha's English cleaners are not used in this benchmark)")
    variant = str(names[0])[len(CLEANER_PREFIX):]
    if variant not in VARIANTS:
        raise RecipeError(f"unknown token variant in cleaner {names[0]!r}")
    return variant


def get_vocab(variant: str) -> tuple[str, ...]:
    """`frontend.tokenize.build_vocab(variant)` (cached); checks PAD = id 0 and uniqueness."""
    if variant not in _VOCABS:
        vocab = tuple(_tokenize_module().build_vocab(variant))
        if not vocab or vocab[0] != PAD:
            raise RecipeError(f"vocab {variant}: id 0 must be {PAD!r} (Matcha's blank), got {vocab[:1]!r}")
        if len(set(vocab)) != len(vocab):
            raise RecipeError(f"vocab {variant} has duplicate tokens")
        _VOCABS[variant] = vocab
    return _VOCABS[variant]


def clear_cache() -> None:
    _VOCABS.clear()


def vocab_sha256(variant: str) -> str:
    """sha256 of the vocab file bytes `frontend/vocab_<variant>.txt` would have (one token per line, LF)."""
    return sha256_lines(get_vocab(variant))


def check_tokens(toks: Sequence[str]) -> None:
    if not toks:
        raise RecipeError("empty token sequence")
    for t in toks:
        if not isinstance(t, str) or not t:
            raise RecipeError("empty token")
        if any(c.isspace() for c in t):
            raise RecipeError(f"token contains whitespace: {t!r}")
        if any(f in t for f in _FORBIDDEN):
            raise RecipeError(f"token contains a filelist separator: {t!r}")
        if t == PAD:
            raise RecipeError("PAD must not occur inside a token sequence")


def token_string(text_norm: str, variant: str) -> str:
    """Filelist text column: `frontend.tokenize.tokens(text_norm, variant)` joined by single spaces.

    Raises KeyError (OOV) or RecipeError for a sequence that cannot be encoded, so export catches it early.
    """
    toks = list(_tokenize_module().tokens(text_norm, variant))
    check_tokens(toks)
    encode_tokens(toks, variant)  # OOV check now, not in a DataLoader worker hours later
    return " ".join(toks)


def split_token_string(text: str) -> list[str]:
    toks = text.split(" ")
    if any(t == "" for t in toks):
        raise RecipeError("token string has empty tokens (double, leading or trailing space)")
    return toks


def encode_tokens(toks: Sequence[str], variant: str) -> list[int]:
    return list(_tokenize_module().encode(list(toks), list(get_vocab(variant))))


def intersperse(lst: Sequence[int], item: int = 0) -> list[int]:
    """Same as `matcha.utils.utils.intersperse`: blank before, between and after the ids."""
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = list(lst)
    return result


# ------------------------------------------------------------------------------- the `matcha.text` replacement

def text_to_sequence(text: str, cleaner_names: Sequence[str]) -> tuple[list[int], str]:
    """Signature and return value of `matcha.text.text_to_sequence`: `(ids, cleaned_text)`.

    `text` is a filelist text column (space-joined tokens); `cleaned_text` is returned unchanged (Matcha only
    carries it through the batch as `x_texts`).
    """
    variant = variant_of(cleaner_names)
    toks = split_token_string(text)
    check_tokens(toks)
    return encode_tokens(toks, variant), text


def cleaned_text_to_sequence(cleaned_text: str, variant: str = "B") -> list[int]:
    return encode_tokens(split_token_string(cleaned_text), variant)


def sequence_to_text(sequence: Sequence[int], variant: str = "B") -> str:
    """Inverse mapping for logs; Matcha's own signature has no variant, so it must be passed explicitly here."""
    return " ".join(_tokenize_module().decode(list(sequence), list(get_vocab(variant))))


def make_stub_module() -> types.ModuleType:
    """A module object to register as `matcha.text`. It is deliberately NOT a package (no `__path__`): importing
    `matcha.text.cleaners` or `matcha.text.symbols` then fails loudly instead of starting espeak."""
    mod = types.ModuleType("matcha.text", doc="uzbek-tts-benchmark replacement of matcha.text (recipes.m4_matcha.tokens)")
    mod.text_to_sequence = text_to_sequence
    mod.cleaned_text_to_sequence = cleaned_text_to_sequence
    mod.sequence_to_text = sequence_to_text
    mod.UZTTS_STUB = True
    mod.__file__ = __file__
    return mod


def is_stub(mod: Any) -> bool:
    return bool(getattr(mod, "UZTTS_STUB", False))
