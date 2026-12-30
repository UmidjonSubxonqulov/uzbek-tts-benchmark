"""Filters and duplicate removal (CONTRACTS 3.2 steps 6-7).

- `segment_reasons`: duration outside [1, 20] s, clipping fraction > 0.001, WADA-SNR < 15 dB, ASR CER > 0.15
  (thresholds configurable; the values used go into the stats file).
- `exact_duplicates`: identical `text_norm` within one list -> keep the first by id.
- `near_duplicate_matches`: for every query text, a reference text that is identical or has char 4-gram Jaccard
  >= threshold. Exact all-pairs join with the prefix filter (Bayardo et al. 2007): under one global token order, two
  sets with Jaccard >= t share a token within their first |X| - ceil(t |X|) + 1 tokens, and their sizes are within a
  factor t of each other.
n-grams are taken from `text_norm` with the CONTRACTS punctuation marks removed and spaces collapsed, so texts that
differ only in punctuation count as near-duplicates.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

PUNCT_CHARS = ",.?!:;—"


@dataclass(frozen=True)
class FilterConfig:
    min_duration: float = 1.0
    max_duration: float = 20.0
    max_clip_frac: float = 0.001
    min_snr_db: float = 15.0
    max_asr_cer: float = 0.15
    near_dup_jaccard: float = 0.8
    near_dup_n: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def segment_reasons(seg: dict[str, Any], cfg: FilterConfig = FilterConfig()) -> list[str]:
    """Rejection reasons of one final segment (empty list = kept)."""
    reasons: list[str] = []
    d = seg.get("duration")
    if d is None or d < cfg.min_duration:
        reasons.append("duration_short")
    elif d > cfg.max_duration:
        reasons.append("duration_long")
    clip = seg.get("clip_frac")
    if clip is not None and clip > cfg.max_clip_frac:
        reasons.append("clipping")
    snr = seg.get("snr_db")
    if snr is None or snr < cfg.min_snr_db:
        reasons.append("low_snr")
    c = seg.get("asr_cer")
    if c is None:
        reasons.append("asr_missing")
    elif c > cfg.max_asr_cer:
        reasons.append("asr_cer")
    if not (seg.get("text_norm") or "").strip():
        reasons.append("empty_text")
    return reasons


# --------------------------------------------------------------------------------------------- duplicates

def dedup_text(text_norm: str) -> str:
    """Text the duplicate checks compare: punctuation marks removed, single spaces."""
    t = "".join(" " if ch in PUNCT_CHARS else ch for ch in text_norm.lower())
    return " ".join(t.split())


def char_ngrams(text: str, n: int = 4) -> frozenset[str]:
    t = dedup_text(text)
    if len(t) <= n:
        return frozenset([t]) if t else frozenset()
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def exact_duplicates(items: Sequence[tuple[str, str]]) -> dict[str, str]:
    """{dropped id: kept id} for identical `text_norm` (the smallest id of each text is kept)."""
    first: dict[str, str] = {}
    dropped: dict[str, str] = {}
    for item_id, text in sorted(items):
        if text in first:
            dropped[item_id] = first[text]
        else:
            first[text] = item_id
    return dropped


def near_duplicate_matches(queries: Sequence[tuple[str, str]], refs: Sequence[tuple[str, str]],
                           threshold: float = 0.8, n: int = 4) -> dict[str, tuple[str, float]]:
    """{query id: (matching ref id, similarity)} for queries identical to or near a reference text.

    Exact text equality gives similarity 1.0; otherwise the best char n-gram Jaccard >= threshold (ties: the
    smallest ref id).
    """
    if not queries or not refs:
        return {}
    exact: dict[str, str] = {}
    for rid, text in sorted(refs):
        exact.setdefault(text, rid)
    q_sets = {qid: char_ngrams(t, n) for qid, t in queries}
    r_sets = {rid: char_ngrams(t, n) for rid, t in refs}
    freq: Counter[str] = Counter()
    for s in list(q_sets.values()) + list(r_sets.values()):
        freq.update(s)

    def ordered(s: frozenset[str]) -> list[str]:
        return sorted(s, key=lambda g: (freq[g], g))

    def prefix_len(size: int) -> int:
        return size - math.ceil(threshold * size - 1e-9) + 1 if size else 0

    index: dict[str, list[str]] = defaultdict(list)
    r_ordered: dict[str, list[str]] = {}
    for rid in sorted(r_sets):
        toks = ordered(r_sets[rid])
        r_ordered[rid] = toks
        for g in toks[:prefix_len(len(toks))]:
            index[g].append(rid)
    out: dict[str, tuple[str, float]] = {}
    for qid, text in sorted(queries):
        if text in exact:
            out[qid] = (exact[text], 1.0)
            continue
        qs = q_sets[qid]
        if not qs:
            continue
        toks = ordered(qs)
        cands: set[str] = set()
        for g in toks[:prefix_len(len(toks))]:
            cands.update(index.get(g, ()))
        best: tuple[float, str] | None = None
        for rid in cands:
            rs = r_sets[rid]
            small, large = sorted((len(qs), len(rs)))
            if large == 0 or small < threshold * large - 1e-9:
                continue
            sim = jaccard(qs, rs)
            if sim >= threshold and (best is None or (sim, _neg(rid)) > (best[0], _neg(best[1]))):
                best = (sim, rid)
        if best is not None:
            out[qid] = (best[1], round(best[0], 4))
    return out


def _neg(s: str) -> tuple[int, ...]:
    """Sort key that reverses string order (so the max picks the smallest id on ties)."""
    return tuple(-ord(c) for c in s) + (0,)
