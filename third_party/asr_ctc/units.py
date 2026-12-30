# Copied from the authors' CTC ASR code base: src/units/base.py
#   source sha256: 83e3c90fb3e9a82c93ac8fc4faa819566d372a18d483d0a442a1bc490397fea3
# and: src/units/char.py
#   source sha256: 4b5b8db911b27dd842c08086441f99d573fe759c04ce71aff49ffb96da528042
# and `dir_sha256` from: src/train.py
#   source sha256: dff1af90b68996188f72878d5e686fd6405805c438b4ec8ba1a20f6caecfc66e
# Excerpt: the CHAR tokenizer (load / encode / decode), the wav2vec2 frame count and the tokenizer folder hash.
# Changes: `src.common.fsutil` helpers are replaced by the two-line equivalents below (`_read_json`,
# `_sha256_file`); save/build paths and the other tokenizer kinds are not copied. See third_party/asr_ctc/NOTICE.md.
"""CHAR CTC units of the authors' CTC ASR code base: `<blank>` (0), `|` (1, word boundary), then the train characters."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

BLANK = "<blank>"
WORD_SEP = "|"
UNK = "<unk>"
BLANK_ID = 0
META_FILE = "meta.json"
VOCAB_FILE = "vocab.json"
SAMPLE_RATE = 16000

# wav2vec2 / XLS-R feature encoder (config.conv_kernel, config.conv_stride; add_adapter is False).
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def _read_json(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conv_output_frames(num_samples: int) -> int:
    """Encoder frames for `num_samples` 16 kHz samples, exactly as Wav2Vec2's
    `_get_feat_extract_output_lengths`: L = floor((L - kernel) / stride) + 1 per conv layer."""
    n = int(num_samples)
    for kernel, stride in zip(CONV_KERNELS, CONV_STRIDES):
        n = (n - kernel) // stride + 1
    return max(n, 0)


def ctc_required_frames(ids: Sequence[int]) -> int:
    """Minimum frames for a CTC alignment: one per label plus one blank between equal neighbours."""
    repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return len(ids) + repeats


def decode_tokens(tokens: Iterable[str]) -> str:
    """Join unit strings into words at `|`; blank and `<unk>` are dropped; single spaces, stripped."""
    words: list[str] = []
    current: list[str] = []
    for tok in tokens:
        if tok == WORD_SEP:
            words.append("".join(current))
            current = []
        elif tok not in (BLANK, UNK):
            current.append(tok)
    words.append("".join(current))
    return " ".join(w for w in words if w)


class VocabTokenizer:
    """Shared part of the CHAR and SYL tokenizers: an explicit token list with blank 0 and `|` 1."""

    kind = "vocab"

    def __init__(self, name: str, tokens: Sequence[str], info: dict[str, Any] | None = None) -> None:
        tokens = list(tokens)
        if tokens[:2] != [BLANK, WORD_SEP] or len(set(tokens)) != len(tokens):
            raise ValueError(f"{name}: vocabulary must start with {BLANK!r}, {WORD_SEP!r} and be unique")
        self.name = name
        self.tokens = tokens
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.vocab_size = len(tokens)
        self.blank_id = BLANK_ID
        self.sep_id = 1
        self.info: dict[str, Any] = dict(info or {})

    @property
    def id_to_token(self) -> list[str]:
        return self.tokens

    def decode(self, ids: Sequence[int]) -> str:
        """Ids outside 1..vocab_size-1 (blank, -100 label padding) are ignored, never wrapped around."""
        n = self.vocab_size
        return decode_tokens(self.tokens[i] for i in ids if 0 < i < n)


class CharTokenizer(VocabTokenizer):
    kind = "char"

    def encode(self, text_norm: str) -> list[int]:
        ids: list[int] = []
        lookup = self.token_to_id
        for w, word in enumerate(text_norm.split()):
            if w:
                ids.append(self.sep_id)
            ids.extend(lookup[ch] for ch in word if ch in lookup)
        return ids

    def unknown_units(self, text_norm: str) -> int:
        """Characters that `encode` had to drop (not in the train alphabet)."""
        return sum(1 for ch in text_norm if ch != " " and ch not in self.token_to_id)

    @classmethod
    def load(cls, directory: Path) -> CharTokenizer:
        meta = read_meta(directory)
        if meta.get("kind") != "char":
            raise ValueError(f"{directory}: tokenizer kind {meta.get('kind')!r}, expected 'char'")
        info = {k: v for k, v in meta.items() if k not in ("name", "kind", "vocab_size", "blank_id", "word_sep")}
        tok = cls(meta["name"], read_vocab(directory), info)
        if tok.vocab_size != meta["vocab_size"]:
            raise ValueError(f"{directory}: vocab.json has {tok.vocab_size} tokens, meta says {meta['vocab_size']}")
        return tok


def read_meta(directory: Path) -> dict[str, Any]:
    meta = _read_json(Path(directory) / META_FILE)
    if not meta:
        raise FileNotFoundError(f"no {META_FILE} in {directory}")
    return meta


def read_vocab(directory: Path) -> list[str]:
    with open(Path(directory) / VOCAB_FILE, encoding="utf-8") as f:
        return json.load(f)


def dir_sha256(directory: Path) -> str:
    """sha256 over (relative POSIX path, file sha256) of every file, ordered by path string (src/train.py)."""
    directory = Path(directory)
    digest = hashlib.sha256()
    files = sorted((p for p in directory.rglob("*") if p.is_file()), key=lambda p: p.relative_to(directory).as_posix())
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(_sha256_file(path)))
    return digest.hexdigest()
