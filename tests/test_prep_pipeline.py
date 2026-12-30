"""End-to-end run of prep.feruza and prep.usc on a tiny synthetic corpus (no network, no GPU, no real model).

Audio: steady harmonic "word" bursts with short word gaps and longer sentence pauses. The fake CTC model gives
letters high probability on energetic frames and blank / `|` on quiet frames, so forced alignment puts every word
on its burst and the cut planner sees the real pauses. Texts are our own Latin-letter sentences; the injected text
functions stand in for the frontend.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import feruza as FZ  # noqa: E402
from prep import usc as US  # noqa: E402
from prep.common import PrepError, read_jsonl, sha256_file  # noqa: E402
from prep.filters import FilterConfig  # noqa: E402
from prep.textunits import TextFns  # noqa: E402
from third_party.asr_ctc.units import BLANK, WORD_SEP, CharTokenizer, conv_output_frames, dir_sha256  # noqa: E402

SR = 16000
VOCAB = [BLANK, WORD_SEP, *"abcdefghijklmnopqrstuvwxyz", "ʻ", "ʼ"]
WORDS = ["salom", "kitob", "bola", "maktab", "shahar", "daryo", "tog", "yulduz", "olma", "non", "suv", "qalam",
         "daftar", "eshik", "deraza", "stol"]
FNS = TextFns(lambda t: t, lambda t: (" ".join(t.lower().split()), []), "test")


def burst(seconds: float, f0: float = 150.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum((0.5 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 8))
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.01)
    return (0.25 * x / np.max(np.abs(x)) * ramp).astype(np.float32)


def render(sentences: list[list[str]], word_s: float, word_gap: float = 0.06, pause: float = 0.5,
           edge: float = 0.3, seed: int = 0) -> np.ndarray:
    parts = [np.zeros(int(edge * SR), np.float32)]
    for si, words in enumerate(sentences):
        if si:
            parts.append(np.zeros(int(pause * SR), np.float32))
        for wi, _ in enumerate(words):
            if wi:
                parts.append(np.zeros(int(word_gap * SR), np.float32))
            parts.append(burst(word_s, 120 + 10 * wi))
    parts.append(np.zeros(int(edge * SR), np.float32))
    x = np.concatenate(parts)
    return x + 1e-4 * np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)


def text_of(sentences: list[list[str]]) -> str:
    return " ".join(" ".join(w.capitalize() if i == 0 else w for i, w in enumerate(s)) + "." for s in sentences)


class FakeCtc:
    """Energy-driven CTC posteriors in the real CHAR vocabulary; greedy text is a constant.

    Voiced frames: any letter (more likely than blank), `|` almost impossible. Quiet frames: blank or `|`, letters
    almost impossible. So the word separators must sit in the pauses, one word per burst, and every word spans its
    whole burst: the CTC gap between two words is the real pause (as with a trained model, up to frame resolution).
    """

    def __init__(self, hyp: str = "salom") -> None:
        import torch

        self.tokenizer = CharTokenizer("char", VOCAB)
        self.device = torch.device("cpu")
        self.precision = "fp32"
        self.model_sha256 = "fake"
        self.hyp = hyp

    def log_probs(self, waves):
        out = []
        for w in waves:
            T = conv_output_frames(len(w))
            idx = np.arange(400)[None, :] + 320 * np.arange(T)[:, None]
            rms = np.sqrt(np.mean(np.asarray(w, np.float64)[np.minimum(idx, len(w) - 1)] ** 2, axis=1))
            active = rms > 0.02
            lp = np.empty((T, len(VOCAB)), np.float32)
            lp[active] = np.log((1 - 0.01 - 1e-4) / 28)
            lp[active, 0] = np.log(0.01)
            lp[active, 1] = np.log(1e-4)
            lp[~active] = np.log(1e-5)
            lp[~active, 0] = np.log(0.7 - 28e-5)
            lp[~active, 1] = np.log(0.3)
            out.append(lp)
        return out

    def greedy_text(self, lp):
        return self.hyp


def make_corpus(root: Path) -> dict:
    base = root / "data" / "raw" / "feruzaspeech"
    rng = np.random.default_rng(5)

    def sentence(n, k):
        return [WORDS[(k * 7 + i * 3) % len(WORDS)] for i in range(n)]

    rows: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    long_sents = [sentence(8, 1), sentence(8, 2), sentence(8, 3)]
    spec = {
        "train": [("001-01", [sentence(4, 4)], 0.35), ("001-02", long_sents, 0.9), ("001-03", [sentence(5, 5)], 0.35),
                  ("002-01", [sentence(4, 4)], 0.35),                       # same text as 001-01 -> duplicate
                  ("002-02", [sentence(3, 6), sentence(3, 7)], 0.35),
                  ("002-03", [sentence(6, 9)], 0.35)],                      # equals a test text -> eval duplicate
        "dev": [("101-01", [sentence(4, 10)], 0.35), ("101-02", [sentence(5, 11)], 0.35)],
        "test": [("201-01", [sentence(6, 9)], 0.35), ("201-02", [sentence(4, 12)], 0.35),
                 ("201-03", [sentence(5, 13)], 0.35)],
    }
    for split, items in spec.items():
        for stem, sents, wdur in items:
            spk = stem.split("-")[0]
            rel = f"{split}/{spk}/{stem}.wav"
            x = render(sents, wdur, seed=int(rng.integers(1000)))
            (base / split / spk).mkdir(parents=True, exist_ok=True)
            sf.write(str(base / rel), np.round(x * 32767).astype(np.int16), SR, subtype="PCM_16")
            text = text_of(sents)
            rows[split].append({"audio": rel, "text_latin": text, "text_cyrillic": text,
                                "duration": f"{len(x) / SR:.3f}", "words_count": str(sum(map(len, sents)))})
    rows["train"].append({"audio": "train/003/003-01.wav", "text_latin": "Yo'q.", "text_cyrillic": "Yo'q.",
                          "duration": "3.0", "words_count": "1"})            # missing audio file
    for split, rs in rows.items():
        with open(base / f"{split}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["audio", "text_latin", "text_cyrillic", "duration", "words_count"],
                               delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
    (base / ".cache" / "huggingface").mkdir(parents=True)
    (base / ".cache" / "huggingface" / "x.lock").write_text("x")
    (base / "README.md").write_text("synthetic")
    return {"long_text": text_of(long_sents), "long_sents": long_sents}


def make_asr_run(asr_root: Path) -> Path:
    run = asr_root / "experiments" / "large_char_s1"
    (run / "tokenizer").mkdir(parents=True)
    (run / "tokenizer" / "vocab.json").write_text(json.dumps(VOCAB, ensure_ascii=False), encoding="utf-8")
    (run / "tokenizer" / "meta.json").write_text(json.dumps({"name": "char", "kind": "char", "vocab_size": 30,
                                                             "blank_id": 0, "word_sep": "|"}), encoding="utf-8")
    (run / "best_model.pt").write_bytes(b"not a real model")
    (run / "best.json").write_text(json.dumps({"step": 1, "sha256": sha256_file(run / "best_model.pt")}))
    rev = "1a640f32ac3e39899438a2931f9924c02f080a54"
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": "large_char_s1", "config": {"model": {"encoder": "facebook/wav2vec2-xls-r-300m", "encoder_revision": rev}},
        "tokenizer": {"dir": "data/units/large/char", "sha256": dir_sha256(run / "tokenizer"), "vocab_size": 30}}))
    snap = asr_root / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-xls-r-300m" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "wav2vec2"}')
    return run


@pytest.fixture()
def corpus(tmp_path):
    root = tmp_path / "repo"
    info = make_corpus(root)
    run = make_asr_run(tmp_path / "asr")
    return root, run, info


def make_ctx(root: Path, run: Path, workers: int = 1, **filters) -> FZ.Context:
    fcfg = FilterConfig(**{"min_snr_db": 0.0, "max_asr_cer": 10.0, **filters})
    cfg = FZ.Config(root=root, asr_src=run, device="cpu", workers=workers, batch_seconds=60.0, n_test=2,
                    val_frac=0.2, subsets={"train_2h": 0.002, "train_10h": 0.004}, filters=fcfg, shard_rows=3,
                    allow_bad_audio=True)
    return FZ.Context(cfg, text_fns=FNS, model_factory=lambda c: FakeCtc())


def test_feruza_pipeline_end_to_end(corpus):
    root, run, info = corpus
    ctx = make_ctx(root, run, workers=2)
    FZ.run(ctx, FZ.STEPS)
    man = root / "data" / "manifests"
    # sha256 list: sha256sum format, relative paths, C byte order, no HF cache files
    lines = (root / "data" / "raw" / "feruzaspeech.sha256").read_text(encoding="utf-8").splitlines()
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert paths == sorted(paths, key=lambda p: p.encode()) and "README.md" in paths
    assert not any(p.startswith(".cache") for p in paths) and len(lines[0].split("  ")[0]) == 64
    # the long row (24.6 s) is cut at its two sentence pauses into three pieces with sentence texts
    train = {r["id"]: r for r in read_jsonl(man / "feruza_train.jsonl")}
    pieces = sorted(i for i in train if i.startswith("fz_train_001-02_"))
    assert pieces == ["fz_train_001-02_0", "fz_train_001-02_1", "fz_train_001-02_2"]
    for k, pid in enumerate(pieces):
        rec = train[pid]
        expect = " ".join(info["long_sents"][k]) + "."
        assert rec["text_norm"] == expect and rec["resegmented"] is True
        assert rec["text_latin_official"] == info["long_text"].split(". ")[k].rstrip(".") + "."
        assert 7.0 < rec["duration"] < 8.5
        assert rec["orig_audio"] == "train/001/001-02.wav"
    spans = [train[p]["orig_span"] for p in pieces]
    assert spans[0][1] < spans[1][0] < spans[1][1] < spans[2][0]      # re-trim removed the pause around each cut
    assert not any("cut_not_silent" in train[p]["flags"] for p in pieces)
    # schema, key order, audio files
    rec = train["fz_train_001-01_0"]
    assert list(rec) == list(FZ.MANIFEST_KEYS) and rec["resegmented"] is False and rec["speaker"] == "feruza"
    sub = read_jsonl(man / "feruza_train_10h.jsonl")
    assert sub and all(r["split"] == "train" for r in sub)
    assert all(r["split"] == "val" for r in read_jsonl(man / "feruza_val.jsonl"))
    assert rec["audio"] == rec["audio_22k"] == "data/processed/feruza/wav22k/fz_train_001-01_0.wav"
    for key, sr in (("audio_16k", 16000), ("audio_22k", 22050), ("audio_24k", 24000)):
        i = sf.info(str(root / rec[key]))
        assert (i.samplerate, i.channels, i.subtype) == (sr, 1, "PCM_16")
    x, _ = sf.read(str(root / rec["audio_16k"]))
    assert abs(len(x) / SR - rec["duration"]) < 1e-3
    # duplicates and leakage
    rejected = {r["id"]: r for r in read_jsonl(man / "feruza_rejected.jsonl")}
    assert rejected["fz_train_002-01_0"]["reasons"] == ["duplicate_text"]
    assert rejected["fz_train_002-03_0"]["reasons"] == ["eval_duplicate"]
    assert rejected["fz_train_003-01_0"]["reasons"] == ["missing_audio"]
    assert "fz_train_002-01_0" not in train and "fz_train_002-03_0" not in train
    # splits: test 2 of 3, val round(0.2 * n_train) of dev, nested subsets inside train
    ids = [ln.split("\t") for ln in (man / "feruza_ids.txt").read_text().splitlines()]
    by = {}
    for split, i in ids:
        by.setdefault(split, []).append(i)
    assert len(by["test"]) == 2 and len(by["test_rest"]) == 1
    assert len(by["val"]) == round(0.2 * len(by["train"]))
    assert set(by["train_2h"]) <= set(by["train_10h"]) <= set(by["train"])
    stats = json.loads((man / "feruza_stats.json").read_text(encoding="utf-8"))
    assert stats["seed"] == 20261126 and stats["thresholds"]["max_asr_cer"] == 10.0
    assert stats["manifests"]["train"]["count"] == len(by["train"]) and stats["resample"]["length_mismatch"] == 0
    assert stats["align"]["resegmented_rows"] == 1
    # rerun: everything is skipped; changed thresholds without --redo are refused
    FZ.run(ctx, FZ.STEPS)
    with pytest.raises(PrepError, match="--redo filter"):
        FZ.run(make_ctx(root, run, max_asr_cer=0.5), ["filter"])
    # stricter CER via --redo: the constant fake hypothesis fails everything -> review list with listen picks
    ctx2 = make_ctx(root, run)
    ctx2.cfg.filters = FilterConfig(min_snr_db=0.0, max_asr_cer=0.5)
    FZ.run(ctx2, ["filter", "split"], redo=["filter"])
    review = read_jsonl(man / "feruza_review.jsonl")
    assert review and all(r["asr_cer"] > 0.5 for r in review) and sum(r["listen"] for r in review) == min(30, len(review))
    assert not read_jsonl(man / "feruza_train.jsonl")
    assert not ctx2.state.is_done("resample")


def test_copy_asr_checks_sha256(corpus):
    root, run, _ = corpus
    ctx = make_ctx(root, run)
    info = FZ.step_copy_asr(ctx)
    dst = root / "models" / "asr" / "large_char_s1"
    assert (dst / "encoder" / "config.json").is_file() and (dst / "tokenizer" / "vocab.json").is_file()
    assert info["best_model_sha256_ok"] and json.loads((dst / "COPY.json").read_text())["files_sha256"]
    (run / "best_model.pt").write_bytes(b"tampered")
    (dst / "best_model.pt").unlink()
    with pytest.raises(PrepError, match="sha256"):
        FZ.step_copy_asr(ctx)


def test_exclusive_lock_serializes_holders(tmp_path):
    import threading
    import time

    from prep.common import exclusive_lock

    lock = tmp_path / "state" / "x.lock"
    held, release, got = threading.Event(), threading.Event(), threading.Event()

    def holder():
        with exclusive_lock(lock):
            held.set()
            release.wait(10)

    def waiter():
        with exclusive_lock(lock, poll_s=0.02):
            got.set()

    threads = [threading.Thread(target=holder), threading.Thread(target=waiter)]
    threads[0].start()
    assert held.wait(10)
    threads[1].start()
    time.sleep(0.3)
    assert not got.is_set()                         # blocked while the first holder has the lock
    release.set()
    assert got.wait(10)
    for t in threads:
        t.join(10)


def test_copy_asr_in_two_lanes_at_once_after_a_crash(corpus):
    """Both queue lanes run copy_asr; a killed earlier copy left temporary files in the model folder."""
    import threading

    root, run, _ = corpus
    dst = root / "models" / "asr" / "large_char_s1"
    (dst / "tokenizer").mkdir(parents=True)
    (dst / "tokenizer" / "vocab.json.partial4242").write_text("half")
    (dst / "best_model.pt.partial4242").write_bytes(b"half")
    infos, errors = [], []

    def lane():
        try:
            infos.append(FZ.step_copy_asr(make_ctx(root, run)))
        except Exception as err:  # noqa: BLE001 - reported by the assertion below
            errors.append(err)

    # Threads share one pid, so without the lock they would even share the `.partial<pid>` names.
    threads = [threading.Thread(target=lane) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and len(infos) == 2
    assert not [p for p in dst.rglob("*") if ".partial" in p.name or ".tmp" in p.name]
    expected = json.loads((run / "run_manifest.json").read_text())["tokenizer"]["sha256"]
    assert dir_sha256(dst / "tokenizer") == expected and all(i["best_model_sha256_ok"] for i in infos)


def test_missing_audio_stops_inventory_by_default(corpus):
    root, run, _ = corpus
    ctx = make_ctx(root, run)
    ctx.cfg.allow_bad_audio = False
    with pytest.raises(PrepError, match="download incomplete"):
        FZ.run(ctx, ["inventory"])
    assert not ctx.state.is_done("inventory")


def test_wrong_rate_stops_inventory_or_is_rejected(corpus):
    root, run, _ = corpus
    base = root / "data" / "raw" / "feruzaspeech"
    sf.write(str(base / "dev/101/101-02.wav"), np.zeros(22050 * 3, dtype=np.int16), 22050, subtype="PCM_16")
    (base / "train" / "003").mkdir(parents=True)
    sf.write(str(base / "train/003/003-01.wav"), np.zeros(SR * 3, dtype=np.int16), SR, subtype="PCM_16")
    ctx = make_ctx(root, run)
    ctx.cfg.allow_bad_audio = False
    with pytest.raises(PrepError, match="not 16 kHz mono"):
        FZ.run(ctx, ["inventory"])
    ctx.cfg.allow_bad_audio = True
    FZ.run(ctx, ["inventory", "text", "audio"])
    audio = FZ.load_audio_recs(ctx)
    assert audio["dev/101-02"]["reason"] == "bad_format:sample_rate_22050"
    assert audio["train/003-01"]["reason"] == "silent"           # digital silence is never written


def test_cli_parser_defaults():
    args = FZ.build_parser().parse_args(["--root", ".", "--steps", "all", "--allow-missing-audio"])
    assert args.allow_bad_audio and args.cut_at == "midpoint" and args.device == "cuda"
    assert args.clause_dashes is False and FZ.Config(root=Path(".")).clause_dashes is False   # CONTRACTS 3.2 step 2
    assert FZ.build_parser().parse_args(["--root", ".", "--clause-dashes"]).clause_dashes is True
    assert FZ.parse_steps("all") == list(FZ.STEPS)
    assert FZ.parse_steps("resample,inventory,copy_asr") == ["resample", "inventory", "copy_asr"]


def test_steps_need_their_inputs(corpus):
    root, run, _ = corpus
    with pytest.raises(PrepError, match="needs"):
        FZ.run(make_ctx(root, run), ["split"])
    with pytest.raises(PrepError, match="unknown"):
        FZ.run(make_ctx(root, run), ["nope"])
    assert FZ.downstream("audio") == ["align", "asr", "filter", "split", "resample"]


# --------------------------------------------------------------------------------------------- USC

def asr_project_flac(path: Path, x: np.ndarray, sr: int = SR) -> str:
    """Write `x` the way src/data/convert.py of the authors' CTC ASR code base does (quantize, FLAC PCM_16) and
    return its manifest `audio_sha256`: the sha256 of the int16 little-endian samples, not of the file bytes."""
    ints = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), ints, sr, format="FLAC", subtype="PCM_16")
    return hashlib.sha256(ints.tobytes()).hexdigest()


def make_usc(asr_root: Path) -> list[dict]:
    rows = []
    for i, (n_words, wdur) in enumerate([(4, 0.35), (5, 0.35), (2, 0.2), (12, 1.3), (3, 0.35)]):
        rid = f"usc_train_{1000 + i}_1_{i}_1"
        rel = f"data/wav16k/usc/train/{rid}.flac"
        x = render([[WORDS[(i + k) % len(WORDS)] for k in range(n_words)]], wdur, seed=i)
        pcm_sha = asr_project_flac(asr_root / rel, x)
        assert pcm_sha != sha256_file(asr_root / rel)                      # the two conventions differ
        text = " ".join(WORDS[(i + k) % len(WORDS)] for k in range(n_words))
        rows.append({"id": rid, "audio_filepath": rel, "duration": round(len(x) / SR, 4), "text_raw": text,
                     "speaker_id": f"usc_{1000 + i}", "dataset": "usc", "split": "train",
                     "audio_sha256": pcm_sha, "text_norm": text + (" boʻldi" if i == 1 else "")})
    rows[4]["audio_sha256"] = "0" * 64                                      # corrupted copy
    (asr_root / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    with open(asr_root / "data" / "manifests" / "usc_train.norm.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def _usc_ctx(root: Path, asr_root: Path, **kw) -> US.UscContext:
    kw.setdefault("max_copy_problem_frac", 0.5)           # make_usc corrupts 1 of 5 rows on purpose
    cfg = US.UscConfig(root=root, asr_root=asr_root, device="cpu", workers=1,
                       filters=FilterConfig(min_duration=1.0, max_duration=15.0, min_snr_db=0.0, max_asr_cer=10.0),
                       **kw)
    return US.UscContext(cfg, model_factory=lambda c: FakeCtc())


def test_usc_copy_checks_the_decoded_pcm_sha256(tmp_path):
    asr_root, out = tmp_path / "asr", tmp_path / "out"
    x = render([["salom", "kitob"]], 0.35)
    good = asr_project_flac(asr_root / "a.flac", x)
    asr_project_flac(asr_root / "c.flac", x)
    asr_project_flac(asr_root / "r8k.flac", x[::2], sr=8000)
    items = [{"key": "a", "audio_filepath": "a.flac", "audio_sha256": good},
             {"key": "b", "audio_filepath": "a.flac", "audio_sha256": sha256_file(asr_root / "a.flac")},  # file bytes
             {"key": "c", "audio_filepath": "c.flac", "audio_sha256": "0" * 64},
             {"key": "d", "audio_filepath": "r8k.flac", "audio_sha256": good},
             {"key": "e", "audio_filepath": "nope.flac", "audio_sha256": good}]
    recs = {r["key"]: r for r in US._copy_shard(items, str(asr_root), str(out))}
    assert recs["a"] == {"key": "a", "copied": True}
    assert recs["b"]["reason"] == recs["c"]["reason"] == "sha256_mismatch"
    assert recs["d"]["reason"] == "bad_format:sample_rate_8000" and recs["e"]["reason"] == "missing_audio"
    assert sorted(p.name for p in out.iterdir()) == ["a.flac"]                       # no partial files left
    ints, sr = sf.read(str(out / "a.flac"), dtype="int16")
    assert sr == SR and hashlib.sha256(ints.astype("<i2").tobytes()).hexdigest() == good
    # Already copied: the existing copy is verified by its decoded PCM and kept (the source is not read again).
    (asr_root / "a.flac").write_bytes(b"garbage")
    assert US._copy_shard(items[:1], str(asr_root), str(out)) == [{"key": "a", "copied": True}]
    # A stale copy with other samples fails that check and is copied again (here from the broken source).
    asr_project_flac(out / "a.flac", x * 0.5)
    assert US._copy_shard(items[:1], str(asr_root), str(out))[0]["reason"].startswith("bad_format:unreadable")


def test_usc_copy_stops_on_systematic_failures(tmp_path):
    root, asr_root = tmp_path / "repo", tmp_path / "asr"
    make_usc(asr_root)
    ctx = _usc_ctx(root, asr_root, max_copy_problem_frac=0.01, feruza_check="skip")
    with pytest.raises(PrepError, match="1/5 rows failed"):
        US.run(ctx, ["copy"])
    assert not ctx.state.is_done("copy")


def test_usc_pipeline(tmp_path):
    root = tmp_path / "repo"
    asr_root = tmp_path / "asr"
    rows = make_usc(asr_root)
    ctx = _usc_ctx(root, asr_root)
    # the FeruzaSpeech leakage check is required by default: without the FeruzaSpeech filter step, filter stops
    with pytest.raises(PrepError, match="FeruzaSpeech filter step"):
        US.run(ctx, US.STEPS)
    assert ctx.state.is_done("asr") and not ctx.state.is_done("filter")
    ctx = _usc_ctx(root, asr_root, feruza_check="skip")
    US.run(ctx, US.STEPS)                         # copy/audio/asr are reused; filter runs with the check skipped
    man = root / "data" / "manifests"
    kept = {r["id"]: r for r in read_jsonl(man / "usc_pretrain.jsonl")}
    rej = {r["id"]: r for r in read_jsonl(man / "usc_rejected.jsonl")}
    assert set(kept) == {rows[0]["id"], rows[1]["id"]}
    assert rej[rows[2]["id"]]["reasons"] == ["duration_short"]       # ~1.0 s raw -> < 1 s after the trim
    assert rej[rows[3]["id"]]["reasons"] == ["duration_long"]        # > 15 s
    assert rej[rows[4]["id"]]["reasons"] == ["sha256_mismatch"]
    r1 = kept[rows[1]["id"]]
    assert "'" in r1["text_norm"] and "ʻ" not in r1["text_norm"]
    assert r1["source"] == "USC" and r1["license"] == "CC-BY-4.0" and r1["speaker"] == "usc_1001"
    assert r1["audio_24k"] is None and sf.info(str(root / r1["audio_22k"])).samplerate == 22050
    assert r1["orig_audio"].startswith("data/processed/usc/raw16k/")
    stats = json.loads((man / "usc_stats.json").read_text(encoding="utf-8"))
    assert stats["kept"] == 2 and stats["feruza_eval_text_check"].startswith("skipped")
    assert stats["resample"]["files"] == 2


def test_usc_drops_texts_of_feruza_eval_items(tmp_path):
    root = tmp_path / "repo"
    asr_root = tmp_path / "asr"
    rows = make_usc(asr_root)
    # a finished FeruzaSpeech filter step whose kept test item has the text of USC row 0 (ASCII apostrophes)
    from prep.common import StepState, write_jsonl

    cands = [{"id": "fz_test_201-01_0", "kept": True, "official_split": "test",
              "text_norm": US.to_ascii_apostrophe(rows[0]["text_norm"]) + "."},
             {"id": "fz_train_001-01_0", "kept": True, "official_split": "train",
              "text_norm": US.to_ascii_apostrophe(rows[1]["text_norm"])}]
    write_jsonl(root / US.FERUZA_CANDIDATES, cands)
    StepState(root, "feruza").mark_done("filter", {})
    ctx = _usc_ctx(root, asr_root, wait_feruza_s=1.0)
    US.run(ctx, US.STEPS)
    man = root / "data" / "manifests"
    kept = {r["id"] for r in read_jsonl(man / "usc_pretrain.jsonl")}
    rej = {r["id"]: r for r in read_jsonl(man / "usc_rejected.jsonl")}
    assert kept == {rows[1]["id"]}                        # a FeruzaSpeech train text is no leak
    assert rej[rows[0]["id"]]["reasons"] == ["feruza_eval_duplicate"]
    assert rej[rows[0]["id"]]["duplicate_of"] == "fz_test_201-01_0"
    stats = json.loads((man / "usc_stats.json").read_text(encoding="utf-8"))
    assert stats["feruza_eval_text_check"] == "done" and stats["feruza_eval_matches"] == 1


def test_usc_waits_for_the_feruza_filter_then_stops(tmp_path):
    ctx = _usc_ctx(tmp_path / "repo", tmp_path / "asr", wait_feruza_s=0.3)
    with pytest.raises(PrepError, match="--wait-feruza-filter"):
        US.wait_for_feruza(ctx, poll_s=0.1)
