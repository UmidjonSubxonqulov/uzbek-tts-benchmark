"""Cross-module integration test: frontend -> prep (FeruzaSpeech + USC) -> Matcha filelists / HiFi-GAN wav lists.

Laptop CPU only: no GPU, no network, no Matcha install, no real ASR model, no FeruzaSpeech data.

- A tiny FeruzaSpeech-shaped corpus (TSVs with our own Cyrillic sentences, harmonic-burst 16 kHz wavs) goes through
  every `prep.feruza` step with the REAL frontend (`cyr2lat` + `normalize_with_flags`). No row is longer than 20 s,
  so `align` has nothing for the GPU. `asr` runs a stub CTC model whose greedy transcript is each item's own CER
  reference, except one item that gets a wrong transcript and must end in the rejected and review lists.
- A tiny USC source (the ASR project's manifest layout, FLACs hashed by their int16 PCM) goes through `prep.usc`,
  including the USC-vs-FeruzaSpeech eval-text check and the frontend tokenizer check (`text_oov`).
- `recipes.m4_matcha.export` writes the filelists and mel statistics from those manifests (the librosa mel
  filterbank is replaced by the numpy port in `recipes.m4_matcha.testing`); the HiFi-GAN recipe reads the same
  manifests.

The checks are the module boundaries: manifest schema and relative POSIX paths written by prep are what the
recipes read; text_lat / text_norm / text_flags are exactly the frontend's output; filelist tokens are exactly
`frontend.tokenize.tokens(text_norm, variant)` and encode with the committed `frontend/vocab_<V>.txt`; USC
text_norm uses ASCII `'`; the committed stats / id files carry no transcript text.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from frontend import tokenize as TK  # noqa: E402
from frontend.normalize import normalize, normalize_with_flags  # noqa: E402
from frontend.translit import cyr2lat  # noqa: E402
from prep import feruza as FZ  # noqa: E402
from prep import usc as US  # noqa: E402
from prep.common import read_jsonl, sha256_file  # noqa: E402
from prep.filters import FilterConfig  # noqa: E402
from third_party.asr_ctc.units import BLANK, WORD_SEP, dir_sha256  # noqa: E402

SR = 16000
ASR_VOCAB = [BLANK, WORD_SEP, *"abcdefghijklmnopqrstuvwxyz", "ʻ", "ʼ"]
WRONG_HYP = "butunlay boshqa gap"

# Our own example sentences (not FeruzaSpeech text). They exercise digits, ordinals, a year, a time, a percent,
# quotes, a dash, an unknown abbreviation, a Latin word inside Cyrillic and a two-sentence row.
CORPUS = {
    "train": [("001-01", "Бугун ҳаво жуда иссиқ бўлди. Кечқурун ёмғир ёғди."),
              ("001-02", "Мен 2026-йилда 5-синфда ўқийман."),
              ("001-03", "«ҚВЗ» — Covid-19нинг таъсирида ишламади, деди у."),
              ("001-04", "Ёшлар соат 14:30 да учрашди.")],                 # gets WRONG_HYP -> asr_cer
    "dev": [("101-01", "Эрталаб қуёш чиқди, шамол эсди.")],
    "test": [("201-01", "Шаҳар маркази 80% янгиланди.")],
}
WRONG_ID = "fz_train_001-04_0"
# USC rows: (id suffix, ASR-project text_norm with U+02BB / U+02BC apostrophes)
USC_ROWS = [("1001_1_1_1", "u kitobni oʻqib boʻldi"), ("1002_1_2_1", "taʼlim sifati oshdi"),
            ("1003_1_3_1", "mcdonaldʼs yangi joy ochdi")]          # bare c: outside the frontend inventory
USC_OOV_ID = "usc_train_1003_1_3_1"
FERUZA_MANIFESTS = ("train", "val", "test", "test_rest", "dev_rest", "train_2h", "train_10h")
MATCHA_SUBSETS = {"full": "feruza_train", "10h": "feruza_train_10h", "2h": "feruza_train_2h", "val": "feruza_val"}


# --------------------------------------------------------------------------------------------- fixtures

def burst(seconds: float, f0: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum((0.5 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 8))
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.01)
    return (0.25 * x / np.max(np.abs(x)) * ramp).astype(np.float32)


def speech_like(n_words: int, edge: float, seed: int) -> np.ndarray:
    """Word bursts with short gaps between silent edges (a distinct `edge` gives every file its own length)."""
    parts = [np.zeros(int(edge * SR), np.float32)]
    for i in range(n_words):
        if i:
            parts.append(np.zeros(int(0.06 * SR), np.float32))
        parts.append(burst(0.3, 120 + 10 * i))
    parts.append(np.zeros(int(edge * SR), np.float32))
    x = np.concatenate(parts)
    return x + 1e-4 * np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)


def make_feruza(base: Path) -> None:
    k = 0
    for split, rows in CORPUS.items():
        tsv = []
        for stem, text in rows:
            spk = stem.split("-")[0]
            rel = f"{split}/{spk}/{stem}.wav"
            x = speech_like(len(text.split()), 0.3 + 0.013 * k, seed=k)
            k += 1
            (base / split / spk).mkdir(parents=True, exist_ok=True)
            sf.write(str(base / rel), np.round(x * 32767).astype(np.int16), SR, subtype="PCM_16")
            tsv.append({"audio": rel, "text_latin": cyr2lat(text), "text_cyrillic": text,
                        "duration": f"{len(x) / SR:.3f}", "words_count": str(len(text.split()))})
        with open(base / f"{split}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["audio", "text_latin", "text_cyrillic", "duration", "words_count"],
                               delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
            w.writeheader()
            w.writerows(tsv)


def make_asr_project(asr_root: Path) -> Path:
    """A fake ASR run folder (what copy_asr checks) plus a USC source in the ASR project's layout."""
    run = asr_root / "experiments" / "large_char_s1"
    (run / "tokenizer").mkdir(parents=True)
    (run / "tokenizer" / "vocab.json").write_text(json.dumps(ASR_VOCAB, ensure_ascii=False), encoding="utf-8")
    (run / "best_model.pt").write_bytes(b"stub weights")
    (run / "best.json").write_text(json.dumps({"step": 1, "sha256": sha256_file(run / "best_model.pt")}))
    rev = "0" * 40
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": "large_char_s1", "config": {"model": {"encoder": "facebook/wav2vec2-xls-r-300m", "encoder_revision": rev}},
        "tokenizer": {"dir": "data/units/large/char", "sha256": dir_sha256(run / "tokenizer")}}))
    snap = asr_root / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-xls-r-300m" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "wav2vec2"}')
    rows = []
    for i, (suffix, text) in enumerate(USC_ROWS):
        rid = f"usc_train_{suffix}"
        rel = f"data/wav16k/usc/train/{rid}.flac"
        ints = np.round(np.clip(speech_like(len(text.split()), 0.25 + 0.017 * i, seed=50 + i), -1, 1) * 32767).astype("<i2")
        (asr_root / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(asr_root / rel), ints, SR, format="FLAC", subtype="PCM_16")
        rows.append({"id": rid, "audio_filepath": rel, "duration": round(len(ints) / SR, 4), "text_raw": text,
                     "speaker_id": f"usc_{suffix.split('_')[0]}", "dataset": "usc", "split": "train",
                     "audio_sha256": hashlib.sha256(ints.tobytes()).hexdigest(), "text_norm": text})
    (asr_root / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    (asr_root / US.ASR_MANIFEST).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
    return run


class OracleCtc:
    """Stub CTC model: `log_probs` carries each wave's length; `greedy_text` returns the hypothesis registered for
    that length (prep then computes a real CER against its own reference)."""

    def __init__(self) -> None:
        import torch

        self.device = torch.device("cpu")
        self.precision = "fp32"
        self.model_sha256 = "stub"
        self.hyp_by_len: dict[int, str] = {}

    def register(self, wav: Path, hyp: str) -> None:
        n = sf.info(str(wav)).frames
        assert n not in self.hyp_by_len, "synthetic files must have distinct lengths"
        self.hyp_by_len[n] = hyp

    def log_probs(self, waves):
        return [np.full((1, 1), float(len(w))) for w in waves]

    def greedy_text(self, lp) -> str:
        return self.hyp_by_len[int(lp[0, 0])]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Run prep (FeruzaSpeech, USC) and the Matcha export once; the tests below check the results."""
    from recipes.m4_matcha import export, matcha_mel, testing
    from recipes.m4_matcha import tokens as T

    tmp = tmp_path_factory.mktemp("integration")
    root, asr_root = tmp / "repo", tmp / "asr"
    make_feruza(root / "data" / "raw" / "feruzaspeech")
    run = make_asr_project(asr_root)

    # FeruzaSpeech: real frontend (text_fns=None), CPU steps, stub ASR. SNR threshold 0: synthetic tones.
    fz_model = OracleCtc()
    cfg = FZ.Config(root=root, asr_src=run, device="cpu", workers=1, n_test=1, val_frac=0.34,
                    subsets={"train_2h": 0.0003, "train_10h": 0.0012}, filters=FilterConfig(min_snr_db=0.0))
    ctx = FZ.Context(cfg, model_factory=lambda c: fz_model)
    first = FZ.run(ctx, ["inventory", "text", "audio", "copy_asr", "align"])
    segs, early = FZ.build_segments(ctx)
    assert not early and len(segs) == sum(len(v) for v in CORPUS.values())
    for s in segs:
        fz_model.register(root / s["audio_16k"], WRONG_HYP if s["id"] == WRONG_ID else s["asr_ref"])
    second = FZ.run(ctx, ["asr", "filter", "split", "resample"])

    # USC: needs the FeruzaSpeech filter step (done above) for its eval-text check.
    usc_model = OracleCtc()
    ucfg = US.UscConfig(root=root, asr_root=asr_root, device="cpu", workers=1,
                        filters=replace(US.USC_FILTERS, min_snr_db=0.0))
    uctx = US.UscContext(ucfg, model_factory=lambda c: usc_model)
    US.run(uctx, ["copy", "audio"])
    src = {r["id"]: r for r in read_jsonl(asr_root / US.ASR_MANIFEST)}
    for r in read_jsonl(uctx.work / "audio.jsonl"):
        if r.get("written"):
            usc_model.register(uctx.path("wav16k", r["key"]), src[r["key"]]["text_norm"])
    US.run(uctx, ["asr", "filter", "resample"])

    # Matcha filelists + statistics with the real tokenizer (caches cleared: other tests install a fake one).
    T.clear_cache()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(matcha_mel, "librosa_mel_fn", testing.mel_basis_fn())
        mp.setattr(matcha_mel, "mel_basis", {})
        mp.setattr(matcha_mel, "hann_window", {})
        exp = export.export(root, ["A", "B", "C"], ["full", "10h", "2h"], workers=1)
        exp_usc = export.export(root, ["B", "C"], ["usc"], workers=1)
    T.clear_cache()
    return {"root": root, "asr_root": asr_root, "man": root / "data" / "manifests", "steps": {**first, **second},
            "export": exp, "export_usc": exp_usc, "usc_src": src}


def manifest(world, name: str) -> list[dict]:
    return read_jsonl(world["man"] / f"{name}.jsonl")


def tsv_rows() -> dict[str, dict]:
    return {f"fz_{split}_{stem}_0": {"split": split, "text": text, "audio": f"{split}/{stem.split('-')[0]}/{stem}.wav"}
            for split, rows in CORPUS.items() for stem, text in rows}


# --------------------------------------------------------------------------------------------- prep <-> frontend

def test_feruza_splits_and_rejects(world):
    by = {n: [r["id"] for r in manifest(world, f"feruza_{n}")] for n in FERUZA_MANIFESTS}
    assert sorted(by["train"]) == ["fz_train_001-01_0", "fz_train_001-02_0", "fz_train_001-03_0"]
    assert by["val"] == ["fz_dev_101-01_0"] and by["test"] == ["fz_test_201-01_0"]
    assert by["test_rest"] == [] and by["dev_rest"] == []
    assert by["train_2h"] and set(by["train_2h"]) <= set(by["train_10h"]) <= set(by["train"])
    rejected = {r["id"]: r for r in manifest(world, "feruza_rejected")}
    assert rejected[WRONG_ID]["reasons"] == ["asr_cer"] and rejected[WRONG_ID]["asr_cer"] > 0.15
    review = manifest(world, "feruza_review")
    assert [r["id"] for r in review] == [WRONG_ID] and review[0]["asr_hyp"] == WRONG_HYP
    ids = [ln.split("\t") for ln in (world["man"] / "feruza_ids.txt").read_text(encoding="utf-8").splitlines()]
    assert {(s, i) for s, i in ids} == {(n, i) for n in FERUZA_MANIFESTS for i in by[n]}
    assert world["steps"]["align"]["long_rows"] == 0          # nothing reached the GPU alignment


def test_feruza_texts_are_exactly_the_frontend_output(world):
    """CONTRACTS 1 pipeline: text_raw -> cyr2lat -> text_lat -> normalize -> text_norm (+ flags)."""
    tsv = tsv_rows()
    seen_flags: set[str] = set()
    for name in FERUZA_MANIFESTS:
        for rec in manifest(world, f"feruza_{name}"):
            src = tsv[rec["id"]]
            assert rec["text_raw"] == src["text"]
            assert rec["text_latin_official"] == cyr2lat(src["text"])          # the TSV's text_latin column
            assert rec["text_lat"] == cyr2lat(rec["text_raw"])
            norm, flags = normalize_with_flags(rec["text_lat"])
            assert rec["text_norm"] == norm and rec["text_flags"] == sorted(set(flags))
            assert normalize(rec["text_norm"]) == rec["text_norm"]               # idempotent on real output
            t = rec["text_norm"]
            assert t == t.lower() and not re.search(r"\d", t) and not set(t) & set("ʻʼ‘’`«»“”\"()[]")
            assert t == " ".join(t.split())
            seen_flags.update(rec["text_flags"])
    assert {"unknown_abbrev", "latin_foreign_word"} <= seen_flags


def test_feruza_manifest_schema_and_paths(world):
    root, tsv = world["root"], tsv_rows()
    for name in FERUZA_MANIFESTS:
        for rec in manifest(world, f"feruza_{name}"):
            assert list(rec) == list(FZ.MANIFEST_KEYS)
            assert re.fullmatch(r"fz_(train|dev|test)_\d{3}-\d{2}_0", rec["id"])
            assert rec["split"] == ("train" if name.startswith("train") else name.replace("_rest", ""))
            assert (rec["speaker"], rec["source"], rec["license"]) == ("feruza", "FeruzaSpeech", FZ.LICENSE)
            assert rec["orig_audio"] == tsv[rec["id"]]["audio"] and rec["resegmented"] is False
            assert rec["audio"] == rec["audio_22k"]
            for key, sr in (("audio_16k", 16000), ("audio_22k", 22050), ("audio_24k", 24000)):
                p = rec[key]
                assert p == f"data/processed/feruza/wav{sr // 1000}k/{rec['id']}.wav"     # relative, POSIX
                info = sf.info(str(root / p))
                assert (info.samplerate, info.channels, info.subtype) == (sr, 1, "PCM_16")
            assert abs(sf.info(str(root / rec["audio_16k"])).frames / SR - rec["duration"]) < 1e-3
            assert rec["asr_cer"] == 0.0 and rec["snr_db"] is not None and rec["lufs_in"] is not None


def test_committed_files_carry_no_transcripts(world):
    """feruza_ids.txt, feruza_stats.json and the sha256 list are committed (D-018): no text may leak into them."""
    root = world["root"]
    texts = set()
    for name in FERUZA_MANIFESTS + ("rejected", "review"):
        for rec in manifest(world, f"feruza_{name}"):
            texts.update(t for t in (rec.get("text_raw"), rec.get("text_lat"), rec.get("text_norm")) if t)
    words = {w for t in texts for w in re.findall(r"\w{6,}", t.lower())}
    for path in (world["man"] / "feruza_ids.txt", world["man"] / "feruza_stats.json",
                 root / "data" / "raw" / "feruzaspeech.sha256"):
        body = path.read_text(encoding="utf-8").lower()
        assert not [w for w in words if w in body], path.name


# --------------------------------------------------------------------------------------------- USC

def test_usc_manifest_ascii_apostrophe_and_tokenizer_check(world):
    kept = {r["id"]: r for r in manifest(world, "usc_pretrain")}
    rejected = {r["id"]: r for r in manifest(world, "usc_rejected")}
    assert set(kept) == {f"usc_train_{s}" for s, _ in USC_ROWS} - {USC_OOV_ID}
    assert rejected[USC_OOV_ID]["reasons"] == ["text_oov"]
    for rid, rec in kept.items():
        assert list(rec) == list(US.MANIFEST_KEYS)
        assert rec["text_norm"] == US.to_ascii_apostrophe(world["usc_src"][rid]["text_norm"])
        assert "'" in rec["text_norm"] and not set(rec["text_norm"]) & set("ʻʼ‘’")
        assert (rec["source"], rec["license"], rec["audio_24k"]) == ("USC", "CC-BY-4.0", None)
        assert rec["speaker"].startswith("usc_") and rec["asr_cer"] == 0.0
        assert sf.info(str(world["root"] / rec["audio_22k"])).samplerate == 22050
    stats = json.loads((world["man"] / "usc_stats.json").read_text(encoding="utf-8"))
    assert stats["feruza_eval_text_check"] == "done" and stats["reasons"] == {"text_oov": 1}


# --------------------------------------------------------------------------------------------- prep -> recipes

def vocab_file(variant: str) -> list[str]:
    return (REPO / "frontend" / f"vocab_{variant}.txt").read_text(encoding="utf-8").splitlines()


def test_vocab_files_equal_build_vocab():
    for v in TK.VARIANTS:
        assert vocab_file(v) == TK.build_vocab(v) and vocab_file(v)[0] == TK.PAD


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_matcha_filelists_are_frontend_tokens_of_the_manifests(world, variant):
    from recipes.m4_matcha import export
    from recipes.m4_matcha import tokens as T

    root = world["root"]
    vocab = vocab_file(variant)
    report = world["export"]["variants"][variant]["subsets"]
    T.clear_cache()
    try:
        for subset, name in MATCHA_SUBSETS.items():
            recs = manifest(world, name)
            lines = export.filelist_path(root, variant, subset).read_text(encoding="utf-8").splitlines()
            assert len(lines) == len(recs) > 0
            for rec, line in zip(recs, lines):
                path, tok = line.split("|")
                assert path == (root / rec["audio_22k"]).resolve().as_posix() and Path(path).is_file()
                assert tok.split(" ") == TK.tokens(rec["text_norm"], variant)
                ids, _ = T.text_to_sequence(tok, [T.cleaner_for(variant)])     # what the Matcha datamodule calls
                assert ids == TK.encode(tok.split(" "), vocab) and 0 not in ids and max(ids) < len(vocab)
            info = report[subset]
            assert info["skipped"] == [] and info["n_items"] == len(recs) and info["n_vocab"] == len(vocab)
            assert info["vocab_sha256"] == hashlib.sha256((REPO / "frontend" / f"vocab_{variant}.txt").read_bytes()).hexdigest()
        if variant == "C":
            assert any(TK.SYL_SEP in ln for ln in lines)
    finally:
        T.clear_cache()


def test_matcha_usc_filelist_and_mel_statistics(world):
    from recipes.m4_matcha import export

    root = world["root"]
    usc = manifest(world, "usc_pretrain")
    for variant in ("B", "C"):
        lines = export.filelist_path(root, variant, "usc").read_text(encoding="utf-8").splitlines()
        assert [ln.split("|")[1].split(" ") for ln in lines] == [TK.tokens(r["text_norm"], variant) for r in usc]
    for subset, name in (("full", "feruza_train"), ("10h", "feruza_train_10h"), ("2h", "feruza_train_2h"),
                         ("usc", "usc_pretrain")):
        st = json.loads(export.stats_path(root, subset).read_text(encoding="utf-8"))
        assert st["n_files"] == len(manifest(world, name))
        assert math.isfinite(st["mel_mean"]) and st["mel_std"] > 0


def test_synthesis_reads_the_test_manifest(world):
    """`run synth --texts data/manifests/feruza_test.jsonl` takes (id, text_norm) straight from the manifest."""
    from recipes.m4_matcha.synth import read_texts

    recs = manifest(world, "feruza_test") + manifest(world, "feruza_val")
    path = world["root"] / "eval_texts.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    assert read_texts(path) == [(r["id"], r["text_norm"]) for r in recs]


QUEUE_ENV = {"prep": "envs/data/.venv/bin/python", "recipes": "envs/matcha/.venv/bin/python"}
# stage-4 modules (docs/RUNBOOK_stage4-6.md): their own envs; eval.select synth runs in envs/matcha, score/pick in envs/eval
MODULE_ENV = {"recipes.m3m5_vits.run": "envs/vits/.venv/bin/python", "recipes.m6_f5.run": "envs/f5/.venv/bin/python",
              "eval.score": "envs/eval/.venv/bin/python", "eval.judges": "envs/eval/.venv/bin/python",
              "eval.metrics54": "envs/metrics/.venv/bin/python"}         # PREREG 5.4 metrics (D-046 E1)


def queue_lines() -> list[tuple[str, int, str]]:
    out = []
    for path in sorted((REPO / "queues").glob("*/gpu*.txt")):
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw, f"{path}: BOM or CR (submit.sh refuses)"
        for n, line in enumerate(raw.decode("ascii").splitlines(), 1):
            if line.strip() and not line.lstrip().startswith("#"):
                out.append((path.relative_to(REPO).as_posix(), n, line.strip()))
    return out


def test_queue_files_parse_with_the_real_clis(monkeypatch):
    """Every queue line names the right env and parses with the target module's own CLI (nothing is run)."""
    import shlex

    from recipes.m4_matcha import run as MR
    from recipes.vocoder_hifigan import run as VR

    lines = queue_lines()
    assert {f for f, _, _ in lines} >= {"queues/prep/gpu0.txt", "queues/prep/gpu1.txt",
                                        "queues/m4_smoke/gpu0.txt", "queues/m4_smoke/gpu1.txt"}
    calls: list[tuple] = []
    monkeypatch.setattr(US, "run", lambda ctx, steps, redo: calls.append(("usc", steps, redo)))
    for name in ("cmd_download", "cmd_train", "cmd_smoke"):
        monkeypatch.setattr(VR, name, lambda args, _n=name: calls.append(("voc", _n)) or 0)
    for where, n, line in lines:
        loop = re.match(r"^for (\w+) in (\S+); do (.*?)(?:\s*\|\|\s*exit 1)?; done$", line)
        if loop:                                         # e.g. the F5 val50 synthesis over every snapshot
            var, glob, body = loop.groups()
            sample = glob.replace("*", "00005000")
            body = re.sub(rf'\$\(basename "\${var}" (\.\w+)\)', lambda g: Path(sample).name[:-len(g.group(1))], body)
            line = body.replace(f'"${var}"', sample)
        line = re.sub(r'"\$\([^()]*\)"', "experiments/x/checkpoints/step=00005000.ckpt", line)   # "$(eval.select chosen ...)"
        argv = shlex.split(line)
        while argv and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[0]):    # `OMP_NUM_THREADS=16 <cmd>` (D-024 probe)
            argv = argv[1:]
        if len(argv) == 2 and argv[0] == "sleep" and argv[1].isdigit():  # lane stagger (D-029)
            continue
        if argv[:2] == ["bash", "tools/cluster/retry.sh"]:               # retry wrapper (D-029): check the command
            assert len(argv) > 4 and argv[2].isdigit() and argv[3].isdigit(), (where, n)
            argv = argv[4:]
        assert argv[1] == "-m", (where, n)
        module, args = argv[2], argv[3:]
        if module == "eval.select":
            assert argv[0] == ("envs/matcha/.venv/bin/python" if args[0] == "synth" else "envs/eval/.venv/bin/python"
                               if args[0] in ("score", "pick") else argv[0]), (where, n)
        elif module == "recipes.trackc.run":              # Track C (D-046): env by subcommand (recipes/trackc/run.py)
            from recipes.trackc import run as TR

            a = TR.build_parser().parse_args(args)
            want = {"download": "envs/eval", "levels": "envs/eval", "plan-queue": "envs/eval",
                    "check-env": "envs/trackc/omnivoice", "smoke": "envs/trackc/omnivoice",
                    "synth": "envs/trackc/omnivoice"}.get(a.cmd)
            assert want is None or argv[0] == f"{want}/.venv/bin/python", (where, n)
            continue
        elif module == "eval.perf54":                     # R3 (D-053): each system in its recipe's env
            from eval import perf54 as PF

            a = PF.build_parser().parse_args(args)
            assert argv[0] == PF.env_python(PF.SYSTEMS[a.system]["family"]), (where, n)
            continue
        else:
            assert argv[0] == MODULE_ENV.get(module, QUEUE_ENV.get(module.split(".")[0])), (where, n)
        if module in MODULE_ENV or module == "eval.select":
            import importlib

            importlib.import_module(module).build_parser().parse_args(args)
        elif module == "prep.feruza":
            a = FZ.build_parser().parse_args(args)
            assert set(FZ.parse_steps(a.steps)) <= set(FZ.STEPS) and a.root == Path("."), (where, n)
        elif module == "prep.usc":
            assert US.main(args) == 0 and set(calls[-1][1]) <= set(US.STEPS), (where, n)
        elif module == "recipes.m4_matcha.run":
            MR.build_parser().parse_args(args)
        elif module == "recipes.vocoder_hifigan.run":
            assert VR.main(args) == 0 and calls[-1][0] == "voc", (where, n)
        else:
            raise AssertionError(f"{where}:{n}: unexpected module {module}")


def test_vocoder_reads_the_same_wavs(world):
    from recipes.m4_matcha import export
    from recipes.vocoder_hifigan.train import manifest_wavs

    root = world["root"]
    for subset, name in (("full", "feruza_train"), ("val", "feruza_val")):
        wavs = manifest_wavs(world["man"] / f"{name}.jsonl", root=root)
        lines = export.filelist_path(root, "A", subset).read_text(encoding="utf-8").splitlines()
        assert wavs == [ln.split("|")[0] for ln in lines]
        assert all(sf.info(w).samplerate == 22050 for w in wavs)
