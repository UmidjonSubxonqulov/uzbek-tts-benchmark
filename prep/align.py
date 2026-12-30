"""CTC forced alignment and re-segmentation of long rows (CONTRACTS 3.2 step 4).

Time base: the XLS-R feature encoder has a total stride of 320 samples, so CTC frame `t` covers input samples
[320 t, 320 t + 320) of the 16 kHz signal (its 400-sample receptive field is centred 2.5 ms later; that bias is far
below every threshold used here). A token span [start, end) in frames is therefore [start * 0.02, end * 0.02) s.

Cut planning (`plan_cuts`), all times relative to the trimmed audio of the row:
1. every sentence boundary whose inter-word gap (first character of the next word minus the end of the last
   character of the previous word) is >= 0.15 s becomes a cut;
2. a piece still longer than 20 s is split at clause boundaries with gaps >= 0.25 s: among those candidates the
   subset that keeps the most audio in 1-20 s pieces, then uses the fewest cuts (then the largest gaps), is chosen;
3. pieces under 1 s are merged, shortest first, into the neighbour across the smaller gap (if the result stays
   <= 20 s);
4. a piece still over 20 s is dropped and flagged `too_long`; one still under 1 s is flagged `too_short`.

Cut position. The default `CutConfig.cut_at = "midpoint"` cuts at the midpoint of the CTC gap, as CONTRACTS 3.2
step 4 says. The option `"quietest"` (`--cut-at quietest`) cuts at the centre of the quietest 50 ms window that lies
inside the same gap (frame levels of 25 ms / 10 ms, as the trim) and falls back to the midpoint when the gap is
shorter than the window. It exists because CTC posteriors are peaky: the last character's spike comes early in the
final word, so the gap midpoint can lie in that word's tail (see prep/README.md, "Cut position", for a measurement).
In both modes, when the row audio is given, the level of a 50 ms window around the cut is compared with the row's
loudest frame; a cut that is not at least `silence_rel_db` below it is noted `cut_not_silent` (a flag, never a
rejection), so the cluster run shows how often the midpoint rule cuts into speech.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SAMPLES_PER_FRAME = 320
FRAME_S = SAMPLES_PER_FRAME / 16000.0          # 0.02 s
BLANK_ID = 0
SEP_ID = 1                                     # `|` word boundary of the ASR CHAR vocabulary
EPS = 1e-6                                     # tolerance of the gap / length comparisons (float seconds)
CUT_MODES = ("midpoint", "quietest")


class AlignError(ValueError):
    """The text cannot be aligned to the audio (empty, or more labels than CTC frames allow)."""


@dataclass(frozen=True)
class CutConfig:
    min_gap_sentence: float = 0.15
    min_gap_clause: float = 0.25
    min_piece: float = 1.0
    max_piece: float = 20.0
    cut_at: str = "midpoint"          # midpoint (CONTRACTS 3.2 step 4) | quietest
    quiet_window_s: float = 0.05
    silence_rel_db: float = 35.0

    def __post_init__(self) -> None:
        if self.cut_at not in CUT_MODES:
            raise ValueError(f"cut_at must be one of {CUT_MODES}, not {self.cut_at!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LEVEL_WIN_S = 0.025                            # frame levels for the cut position (same frames as the trim)
LEVEL_HOP_S = 0.010


def frame_levels(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    """RMS level (dBFS) of 25 ms frames every 10 ms of the row audio (cut silence check, `quietest_point`)."""
    from prep.audio import frame_levels_db

    return frame_levels_db(x, int(round(LEVEL_WIN_S * sr)), int(round(LEVEL_HOP_S * sr)))


def quietest_point(levels_db: np.ndarray, a: float, b: float, window_s: float = 0.05) -> tuple[float, float | None]:
    """(centre in s, mean level dB) of the quietest `window_s` run of frames lying fully inside [a, b];
    (midpoint, None) when no such window fits. Ties go to the window nearest the midpoint."""
    mid = (a + b) / 2.0
    n = max(1, int(round(window_s / LEVEL_HOP_S)))
    k0 = int(np.ceil(a / LEVEL_HOP_S - EPS))
    k1 = int(np.floor((b - LEVEL_WIN_S) / LEVEL_HOP_S + EPS)) - (n - 1)      # last window start fully inside
    k1 = min(k1, len(levels_db) - n)
    if k1 < k0:
        return mid, None
    power = 10.0 ** (np.asarray(levels_db[k0:k1 + n], dtype=np.float64) / 10.0)
    means = np.convolve(power, np.ones(n) / n, mode="valid")
    centres = (np.arange(k0, k1 + 1) + (n - 1) / 2.0) * LEVEL_HOP_S + LEVEL_WIN_S / 2.0
    db = 10.0 * np.log10(means + 1e-12)
    best = min(range(len(db)), key=lambda i: (round(float(db[i]), 6), abs(centres[i] - mid)))
    return float(centres[best]), float(db[best])


def level_around(levels_db: np.ndarray, t: float, window_s: float = 0.05) -> float | None:
    """Mean level (dB, power average) of the frames whose centres lie within `window_s / 2` of time `t`
    (at least the frame nearest to `t`); None without frames."""
    n = len(levels_db)
    if n == 0:
        return None
    centres = np.arange(n) * LEVEL_HOP_S + LEVEL_WIN_S / 2.0
    sel = np.nonzero(np.abs(centres - t) <= window_s / 2.0 + EPS)[0]
    if sel.size == 0:
        sel = np.array([int(np.clip(round((t - LEVEL_WIN_S / 2.0) / LEVEL_HOP_S), 0, n - 1))])
    power = 10.0 ** (np.asarray(levels_db, dtype=np.float64)[sel] / 10.0)
    return float(10.0 * np.log10(power.mean() + 1e-12))


# --------------------------------------------------------------------------------------------- alignment

def frames_to_seconds(frame: int | float) -> float:
    return float(frame) * FRAME_S


def required_frames(targets: Sequence[int]) -> int:
    return len(targets) + sum(1 for a, b in zip(targets, targets[1:]) if a == b)


def viterbi_spans(log_probs: np.ndarray, targets: Sequence[int], blank: int = BLANK_ID) -> list[tuple[int, int]]:
    """Pure-numpy CTC Viterbi forced alignment: [start, end) frame span of every target token, in order."""
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    L = len(targets)
    if L == 0:
        raise AlignError("empty target")
    if required_frames(targets) > T:
        raise AlignError(f"{L} labels need {required_frames(targets)} frames, audio has {T}")
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = np.asarray(targets, dtype=np.int64)
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -np.inf
    alpha = np.full(S, neg)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        c1 = np.concatenate(([neg], alpha[:-1]))
        c2 = np.concatenate(([neg, neg], alpha[:-2]))
        c2[~skip_ok] = neg
        stack = np.stack([alpha, c1, c2])
        choice = np.argmax(stack, axis=0)
        alpha = stack[choice, np.arange(S)] + lp[t, ext]
        back[t] = choice
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    if not np.isfinite(alpha[s]):
        raise AlignError("no valid alignment")
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(back[t, s])
    return _spans_from_states(states, L)


def _spans_from_states(states: np.ndarray, n_targets: int) -> list[tuple[int, int]]:
    spans: list[list[int]] = [[-1, -1] for _ in range(n_targets)]
    for t, s in enumerate(states.tolist()):
        if s % 2 == 1:
            k = (s - 1) // 2
            if spans[k][0] < 0:
                spans[k][0] = t
            spans[k][1] = t + 1
    if any(a < 0 for a, _ in spans):
        raise AlignError("alignment skipped a token")
    return [(a, b) for a, b in spans]


def torchaudio_spans(log_probs: np.ndarray, targets: Sequence[int], blank: int = BLANK_ID) -> list[tuple[int, int]]:
    """Same result via torchaudio.functional.forced_align (C++ on the CPU)."""
    import torch
    import torchaudio.functional as taf

    T = int(log_probs.shape[0])
    L = len(targets)
    if L == 0:
        raise AlignError("empty target")
    if required_frames(targets) > T:
        raise AlignError(f"{L} labels need {required_frames(targets)} frames, audio has {T}")
    lp = torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None]
    tg = torch.tensor([list(targets)], dtype=torch.int32)
    ali, scores = taf.forced_align(lp, tg, torch.tensor([T]), torch.tensor([L]), blank=blank)
    spans = taf.merge_tokens(ali[0], scores[0].exp(), blank=blank)
    if len(spans) != L or [int(s.token) for s in spans] != [int(t) for t in targets]:
        raise AlignError("forced_align returned an unexpected token sequence")
    return [(int(s.start), int(s.end)) for s in spans]


def align_spans(log_probs: np.ndarray, targets: Sequence[int], backend: str = "auto") -> list[tuple[int, int]]:
    """Token spans with torchaudio when available (`auto`), else the numpy Viterbi."""
    if backend in ("auto", "torchaudio"):
        try:
            import torchaudio.functional as taf

            if hasattr(taf, "forced_align"):
                return torchaudio_spans(log_probs, targets)
        except ImportError:
            if backend == "torchaudio":
                raise
    return viterbi_spans(log_probs, targets)


def word_frame_spans(token_spans: Sequence[tuple[int, int]], targets: Sequence[int],
                     sep_id: int = SEP_ID) -> list[tuple[int, int]]:
    """[start, end) frames of every word: first character start to last character end (separators excluded)."""
    words: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []
    for (a, b), tok in zip(token_spans, targets):
        if tok == sep_id:
            if cur:
                words.append((cur[0][0], cur[-1][1]))
            cur = []
        else:
            cur.append((a, b))
    if cur:
        words.append((cur[0][0], cur[-1][1]))
    return words


def word_times(word_frames: Sequence[tuple[int, int]]) -> list[tuple[float, float]]:
    return [(frames_to_seconds(a), frames_to_seconds(b)) for a, b in word_frames]


def alignment_score(log_probs: np.ndarray, token_spans: Sequence[tuple[int, int]], targets: Sequence[int]) -> float:
    """Mean per-token max log-prob over each token's span (a rough alignment confidence)."""
    lp = np.asarray(log_probs)
    vals = [float(lp[a:b, tok].max()) for (a, b), tok in zip(token_spans, targets) if b > a]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------------------------- planning

@dataclass
class Boundary:
    after_unit: int            # boundary between unit `after_unit` and `after_unit + 1`
    level: str                 # "sentence" | "clause"
    gap: float                 # seconds of inter-word gap
    time: float                # cut time, seconds (see "Cut position")
    quiet: bool = True         # False: the cut window is not clearly silent (`cut_not_silent`)


@dataclass
class Piece:
    start: float
    end: float
    first_unit: int
    last_unit: int
    left: str = "edge"         # edge | sentence | clause: what kind of cut bounds the piece
    right: str = "edge"
    merged: bool = False
    status: str = "ok"         # ok | too_long | too_short
    left_gap: float = float("inf")
    right_gap: float = float("inf")
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def unit_boundaries(units: Sequence[tuple[int, int, int]], words: Sequence[tuple[float, float]],
                    levels_db: np.ndarray | None = None, cfg: CutConfig = CutConfig()) -> list[Boundary]:
    """Boundaries between consecutive clause units (sentence index, clause index, n_words) with their gaps and
    cut times (the gap midpoint; with `cut_at="quietest"` and `levels_db`, the quietest window inside the gap).
    With `levels_db`, every cut is also checked for silence (`Boundary.quiet`)."""
    total = sum(n for _, _, n in units)
    if total != len(words):
        raise AlignError(f"units have {total} words, alignment has {len(words)}")
    out: list[Boundary] = []
    top = float(np.max(levels_db)) if levels_db is not None and len(levels_db) else None
    w = 0
    for i in range(len(units) - 1):
        w += units[i][2]
        if units[i][2] == 0 or units[i + 1][2] == 0:
            continue
        prev_end = words[w - 1][1]
        next_start = words[w][0]
        level = "sentence" if units[i][0] != units[i + 1][0] else "clause"
        time, quiet = (prev_end + next_start) / 2.0, True
        if levels_db is not None and top is not None:
            db: float | None = None
            if cfg.cut_at == "quietest" and next_start > prev_end:
                time, db = quietest_point(levels_db, prev_end, next_start, cfg.quiet_window_s)
            if db is None:
                db = level_around(levels_db, time, cfg.quiet_window_s)
            quiet = db is None or db <= top - cfg.silence_rel_db
        out.append(Boundary(i, level, next_start - prev_end, time, quiet))
    return out


def _pieces_from_cuts(cuts: Sequence[Boundary], first_unit: int, last_unit: int, start: float, end: float,
                      left: str, right: str, left_gap: float, right_gap: float) -> list[Piece]:
    pieces: list[Piece] = []
    cur_start, cur_unit, cur_left, cur_gap, cur_quiet = start, first_unit, left, left_gap, True
    for b in cuts:
        p = Piece(cur_start, b.time, cur_unit, b.after_unit, cur_left, b.level, left_gap=cur_gap, right_gap=b.gap)
        if not (cur_quiet and b.quiet):
            p.notes.append("cut_not_silent")
        pieces.append(p)
        cur_start, cur_unit, cur_left, cur_gap, cur_quiet = b.time, b.after_unit + 1, b.level, b.gap, b.quiet
    last = Piece(cur_start, end, cur_unit, last_unit, cur_left, right, left_gap=cur_gap, right_gap=right_gap)
    if not cur_quiet:
        last.notes.append("cut_not_silent")
    pieces.append(last)
    return pieces


def _best_clause_cuts(piece: Piece, candidates: Sequence[Boundary], cfg: CutConfig) -> list[Boundary]:
    """DP over candidate cuts: max kept seconds (pieces within [min, max]), then fewest cuts, then largest gaps."""
    pos = [piece.start] + [b.time for b in candidates] + [piece.end]
    n = len(pos)
    best: list[tuple[float, int, float] | None] = [None] * n
    prev = [-1] * n
    best[0] = (0.0, 0, 0.0)
    for j in range(1, n):
        for i in range(j):
            if best[i] is None:
                continue
            length = pos[j] - pos[i]
            kept = length if cfg.min_piece - EPS <= length <= cfg.max_piece + EPS else 0.0
            gap = candidates[j - 1].gap if j < n - 1 else 0.0
            cuts = 1 if j < n - 1 else 0
            bk, bc, bg = best[i]
            cand = (round(bk + kept, 6), bc + cuts, bg + gap)
            cur = best[j]
            if cur is None or (cand[0], -cand[1], cand[2]) > (cur[0], -cur[1], cur[2]):
                best[j] = cand
                prev[j] = i
    chosen: list[Boundary] = []
    j = n - 1
    while j > 0:
        i = prev[j]
        if j < n - 1:
            chosen.append(candidates[j - 1])
        j = i
    return sorted(chosen, key=lambda b: b.time)


def _merge_short(pieces: list[Piece], cfg: CutConfig) -> list[Piece]:
    stuck: set[int] = set()
    while True:
        short = [i for i, p in enumerate(pieces) if p.duration < cfg.min_piece - EPS and id(p) not in stuck]
        if not short or len(pieces) == 1:
            return pieces
        i = min(short, key=lambda k: (pieces[k].duration, k))
        p = pieces[i]
        options: list[tuple[float, int, int]] = []           # (gap, side order, neighbour index)
        if i > 0 and pieces[i - 1].duration + p.duration <= cfg.max_piece + EPS:
            options.append((p.left_gap, 0, i - 1))
        if i + 1 < len(pieces) and pieces[i + 1].duration + p.duration <= cfg.max_piece + EPS:
            options.append((p.right_gap, 1, i + 1))
        if not options:
            stuck.add(id(p))
            continue
        _, _, j = min(options)
        a, b = (pieces[j], p) if j < i else (p, pieces[j])
        merged = Piece(a.start, b.end, a.first_unit, b.last_unit, a.left, b.right, merged=True,
                       left_gap=a.left_gap, right_gap=b.right_gap, notes=sorted(set(a.notes) | set(b.notes)))
        lo = min(i, j)
        pieces = pieces[:lo] + [merged] + pieces[lo + 2:]


def plan_cuts(duration: float, units: Sequence[tuple[int, int, int]], words: Sequence[tuple[float, float]],
              cfg: CutConfig = CutConfig(), levels_db: np.ndarray | None = None) -> list[Piece]:
    """Pieces of a row of `duration` seconds (see the module docstring); every piece carries its status.

    `levels_db`: `frame_levels` of the row audio, for the silence check of the cuts and the quietest-window cut
    position (`cut_at="quietest"`; without `levels_db` every cut is at the gap midpoint)."""
    if not units:
        raise AlignError("no units")
    bounds = unit_boundaries(units, words, levels_db, cfg)
    last = len(units) - 1
    sentence_cuts = [b for b in bounds if b.level == "sentence" and b.gap >= cfg.min_gap_sentence - EPS]
    pieces = _pieces_from_cuts(sentence_cuts, 0, last, 0.0, float(duration), "edge", "edge", float("inf"),
                               float("inf"))
    refined: list[Piece] = []
    for p in pieces:
        if p.duration <= cfg.max_piece + EPS:
            refined.append(p)
            continue
        cands = [b for b in bounds if p.first_unit <= b.after_unit < p.last_unit and b.gap >= cfg.min_gap_clause - EPS
                 and p.start < b.time < p.end]
        chosen = _best_clause_cuts(p, cands, cfg) if cands else []
        if not chosen:
            refined.append(p)
            continue
        sub = _pieces_from_cuts(chosen, p.first_unit, p.last_unit, p.start, p.end, p.left, p.right, p.left_gap,
                                p.right_gap)
        for s in sub:
            s.notes.append("clause_fallback")
        refined.extend(sub)
    pieces = _merge_short(refined, cfg)
    for p in pieces:
        if p.duration > cfg.max_piece + EPS:
            p.status = "too_long"
        elif p.duration < cfg.min_piece - EPS:
            p.status = "too_short"
    return pieces
