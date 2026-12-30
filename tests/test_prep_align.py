"""CTC forced alignment and cut planning (CONTRACTS 3.2 step 4) with synthetic log-prob matrices."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import align as AL  # noqa: E402
from prep.align import CutConfig, plan_cuts  # noqa: E402
from prep.textunits import piece_texts  # noqa: E402
from third_party.asr_ctc.units import BLANK, WORD_SEP, CharTokenizer  # noqa: E402

VOCAB = [BLANK, WORD_SEP, *"abcdefghijklmnopqrstuvwxyz", "ʻ", "ʼ"]
TOK = CharTokenizer("char", VOCAB)


def lp_from_path(path: list[int], vocab: int = len(VOCAB), p: float = 0.97) -> np.ndarray:
    lp = np.full((len(path), vocab), np.log((1 - p) / (vocab - 1)), dtype=np.float32)
    lp[np.arange(len(path)), path] = np.log(p)
    return lp


def design(T: int, words: list[tuple[int, str]], seps: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
    """Frame path: word chars at start, start+2, ... (blank between), `|` at the given frames; returns path and the
    expected [start, end) frame span of every word."""
    path = [0] * T
    spans = []
    for start, word in words:
        for i, ch in enumerate(word):
            path[start + 2 * i] = TOK.token_to_id[ch]
        spans.append((start, start + 2 * (len(word) - 1) + 1))
    for f in seps:
        path[f] = 1
    return path, spans


@pytest.mark.parametrize("backend", ["numpy", "torchaudio"])
def test_alignment_recovers_designed_timing(backend):
    words = [(10, "salom"), (40, "dunyo"), (100, "keldi")]
    path, expect = design(140, words, seps=[25, 70])
    targets = TOK.encode("salom dunyo keldi")
    lp = lp_from_path(path)
    spans = AL.viterbi_spans(lp, targets) if backend == "numpy" else AL.torchaudio_spans(lp, targets)
    assert AL.word_frame_spans(spans, targets) == expect
    times = AL.word_times(AL.word_frame_spans(spans, targets))
    assert times[2][0] == pytest.approx(100 * 0.02)            # frame 100 starts at 2.00 s
    assert times[0][1] == pytest.approx((10 + 8 + 1) * 0.02)   # last char at frame 18 ends at 0.38 s


def test_numpy_viterbi_matches_torchaudio_on_random_matrices():
    rng = np.random.default_rng(0)
    for trial in range(5):
        T = 80
        targets = TOK.encode(["ab ba", "aab", "kitob olma", "ll ll"][trial % 4])
        logits = rng.standard_normal((T, len(VOCAB))).astype(np.float32) * 3
        lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        assert AL.viterbi_spans(lp, targets) == AL.torchaudio_spans(lp, targets)


def test_repeated_characters_need_a_blank():
    targets = TOK.encode("oo")                               # o, o: needs 3 frames
    lp = lp_from_path([TOK.token_to_id["o"], 0, TOK.token_to_id["o"]])
    assert AL.viterbi_spans(lp, targets) == [(0, 1), (2, 3)]
    with pytest.raises(AL.AlignError):
        AL.viterbi_spans(lp[:2], targets)
    with pytest.raises(AL.AlignError):
        AL.torchaudio_spans(lp[:2], targets)
    with pytest.raises(AL.AlignError):
        AL.viterbi_spans(lp, [])


# --------------------------------------------------------------------------------------------- planning

def words_at(spec: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in spec]


def test_sentence_cut_at_gap_midpoint_and_threshold():
    # three one-word sentences; gaps 0.30 s (cut) and 0.10 s (no cut)
    units = [(0, 0, 1), (1, 0, 1), (2, 0, 1)]
    words = words_at([(0.1, 3.0), (3.3, 6.0), (6.1, 9.0)])
    pieces = plan_cuts(9.1, units, words)
    assert [(p.start, p.end) for p in pieces] == [(0.0, pytest.approx(3.15)), (pytest.approx(3.15), 9.1)]
    assert [(p.first_unit, p.last_unit) for p in pieces] == [(0, 0), (1, 2)]
    assert pieces[0].right == "sentence" and pieces[1].left == "sentence"


@pytest.mark.parametrize("gap,cut", [(0.15, True), (0.14, False), (0.16, True)])
def test_sentence_gap_threshold(gap, cut):
    units = [(0, 0, 1), (1, 0, 1)]
    words = words_at([(0.1, 3.0), (3.0 + gap, 6.0)])
    assert (len(plan_cuts(6.1, units, words)) == 2) is cut


def test_clause_fallback_only_for_long_pieces_and_needs_025():
    # one sentence of three clauses, 24 s; clause gaps 0.20 s (too small) and 0.30 s (usable)
    units = [(0, 0, 1), (0, 1, 1), (0, 2, 1)]
    words = words_at([(0.1, 8.0), (8.2, 16.0), (16.3, 23.9)])
    pieces = plan_cuts(24.0, units, words)
    assert [(p.first_unit, p.last_unit) for p in pieces] == [(0, 1), (2, 2)]
    assert pieces[0].end == pytest.approx(16.15) and pieces[0].right == "clause"
    assert "clause_fallback" in pieces[0].notes and all(p.status == "ok" for p in pieces)
    # the same clauses in a short sentence are never cut
    short = plan_cuts(12.0, units, words_at([(0.1, 4.0), (4.2, 8.0), (8.3, 11.9)]))
    assert len(short) == 1 and short[0].status == "ok"


def test_clause_fallback_uses_fewest_cuts():
    # 30 s sentence, clause gaps all 0.3 s at ~6, 12, 18, 24 s: two cuts suffice (12 + 18 would be 3 pieces <= 20)
    units = [(0, i, 1) for i in range(5)]
    words = words_at([(0.1, 5.9), (6.2, 11.9), (12.2, 17.9), (18.2, 23.9), (24.2, 29.9)])
    pieces = plan_cuts(30.0, units, words)
    assert len(pieces) == 2 and all(p.duration <= 20 for p in pieces)


def test_merge_short_piece_into_smaller_gap_neighbour():
    # sentences: A 4 s | gap 0.5 | B 0.4 s | gap 0.2 | C 4 s  -> B merges into C (smaller gap)
    units = [(0, 0, 1), (1, 0, 1), (2, 0, 1)]
    words = words_at([(0.1, 4.0), (4.5, 4.9), (5.1, 9.0)])
    pieces = plan_cuts(9.1, units, words)
    assert [(p.first_unit, p.last_unit) for p in pieces] == [(0, 0), (1, 2)]
    assert pieces[1].merged and not pieces[0].merged
    assert all(p.status == "ok" for p in pieces)


def test_merge_respects_max_piece():
    # tiny first sentence next to a 19.5 s one: merging would pass 20 s -> stays and is flagged too_short
    units = [(0, 0, 1), (1, 0, 1)]
    words = words_at([(0.05, 0.4), (1.0, 20.5)])
    pieces = plan_cuts(20.6, units, words)
    assert [p.status for p in pieces] == ["too_short", "ok"]


def test_drop_pieces_over_20s():
    units = [(0, 0, 3)]
    assert plan_cuts(25.0, units, words_at([(0.1, 8), (8.1, 16), (16.1, 24.9)]))[0].status == "too_long"
    # two sentences whose only gap is too small and no clause candidates
    units2 = [(0, 0, 1), (1, 0, 1)]
    p2 = plan_cuts(26.0, units2, words_at([(0.1, 13.0), (13.1, 25.9)]))
    assert len(p2) == 1 and p2[0].status == "too_long"


def test_plan_from_alignment_end_to_end():
    # 2 sentences, frames: "ab cd" then a 0.5 s pause then "ef"; trimmed duration 3 s (150 frames)
    words = [(5, "ab"), (20, "cd"), (75, "ef")]
    path, _ = design(150, words, seps=[12, 50])
    targets = TOK.encode("ab cd ef")
    spans = AL.align_spans(lp_from_path(path), targets)
    wt = AL.word_times(AL.word_frame_spans(spans, targets))
    units = [(0, 0, 2), (1, 0, 1)]
    pieces = plan_cuts(3.0, units, wt, CutConfig(min_piece=0.5))
    # word "cd" ends at frame 23 (0.46 s), "ef" starts at frame 75 (1.50 s): cut at 0.98 s
    assert len(pieces) == 2 and pieces[0].end == pytest.approx((0.46 + 1.50) / 2)


def test_word_count_mismatch_is_an_error():
    with pytest.raises(AL.AlignError):
        plan_cuts(5.0, [(0, 0, 2)], words_at([(0.1, 1.0)]))


# --------------------------------------------------------------------------------------------- piece texts

def _unit(raw: str, norm: str) -> dict:
    return {"raw": raw, "lat": raw.lower(), "norm": norm, "flags": [], "asr": norm.strip(".,"), "n_words": 1,
            "dropped": {}}


def make_row(latin):
    s0 = {**_unit("Bir, ikki.", "bir, ikki."), "orig": [0],
          "clauses": [_unit("Bir,", "bir,"), _unit("ikki.", "ikki.")]}
    s1 = {**_unit("Uch.", "uch."), "orig": [1], "clauses": [_unit("Uch.", "uch.")]}
    return {"sentences": [s0, s1], "latin_sentences": latin}


def test_piece_texts_concatenate_units():
    row = make_row(["Bir, ikki.", "Uch."])
    whole = piece_texts(row, [(0, 0), (0, 1)])
    assert whole["text_norm"] == "bir, ikki." and whole["text_latin_official"] == "Bir, ikki."
    both = piece_texts(row, [(0, 0), (0, 1), (1, 0)], "Bir, ikki. Uch.")
    assert both["text_raw"] == "Bir, ikki. Uch." and both["text_norm"] == "bir, ikki. uch."
    part = piece_texts(row, [(0, 1), (1, 0)])
    assert part["text_norm"] == "ikki. uch." and part["text_latin_official"] is None
    assert not part["whole_sentences"]


def test_official_latin_only_when_sentence_counts_match():
    row = make_row(None)                                    # official Latin had another sentence count
    assert piece_texts(row, [(1, 0)])["text_latin_official"] is None
    # a piece that is the whole row keeps the row's official Latin as is
    assert piece_texts(row, [(0, 0), (0, 1), (1, 0)], "Bir ikki uch")["text_latin_official"] == "Bir ikki uch"


# --------------------------------------------------------------------------------------------- cut position

def test_quietest_point_finds_the_pause_inside_the_gap():
    levels = np.full(400, -20.0)                    # 4 s of speech-level frames (10 ms hop)
    levels[250:290] = -70.0                         # pause 2.50-2.90 s (frame starts)
    t, db = AL.quietest_point(levels, 2.0, 3.0)    # CTC gap 2.0-3.0 s, midpoint 2.5 s
    assert 2.5 <= t <= 2.95 and db == pytest.approx(-70.0)
    t2, db2 = AL.quietest_point(levels, 1.00, 1.05)
    assert t2 == pytest.approx(1.025) and db2 is None      # no 50 ms window fits: midpoint


def test_default_cut_is_the_gap_midpoint_and_its_silence_is_checked():
    units = [(0, 0, 1), (1, 0, 1)]
    words = words_at([(0.1, 3.0), (3.6, 6.0)])     # CTC gap 3.0-3.6 s, midpoint 3.3 s
    assert CutConfig().cut_at == "midpoint"
    levels = np.full(610, -20.0)
    levels[310:356] = -75.0                         # pause 3.10-3.60 s: the midpoint is silent
    p = plan_cuts(6.1, units, words, levels_db=levels)
    assert p[0].end == pytest.approx(3.3) and "cut_not_silent" not in p[0].notes + p[1].notes
    late = np.full(610, -20.0)
    late[340:356] = -75.0                           # pause only 3.40-3.60 s: the midpoint is in speech
    p2 = plan_cuts(6.1, units, words, levels_db=late)
    assert p2[0].end == pytest.approx(3.3)
    assert "cut_not_silent" in p2[0].notes and "cut_not_silent" in p2[1].notes
    with pytest.raises(ValueError):
        CutConfig(cut_at="nowhere")


def test_quietest_option_moves_cut_into_silence_and_flags_noisy_cuts():
    units = [(0, 0, 1), (1, 0, 1)]
    words = words_at([(0.1, 3.0), (3.6, 6.0)])     # CTC gap 3.0-3.6 s, midpoint 3.3 s
    levels = np.full(610, -20.0)
    levels[340:356] = -75.0                         # the real pause is 3.40-3.60 s
    quiet = CutConfig(cut_at="quietest")
    p = plan_cuts(6.1, units, words, quiet, levels_db=levels)
    assert 3.4 <= p[0].end <= 3.6 and "cut_not_silent" not in p[0].notes
    noisy = plan_cuts(6.1, units, words, quiet, levels_db=np.full(610, -20.0))
    assert "cut_not_silent" in noisy[0].notes and "cut_not_silent" in noisy[1].notes
    assert plan_cuts(6.1, units, words, quiet)[0].end == pytest.approx(3.3)    # no audio levels: midpoint


def test_level_around():
    levels = np.full(100, -60.0)
    levels[50] = -10.0
    assert AL.level_around(levels, 0.0125 + 0.30) == pytest.approx(-60.0)
    assert AL.level_around(levels, 0.0125 + 0.50) > -20.0                    # the loud frame dominates the mean
    assert AL.level_around(np.zeros(0), 0.1) is None
