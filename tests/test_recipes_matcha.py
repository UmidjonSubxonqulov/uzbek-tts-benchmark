"""Unit tests of recipes/m4_matcha that do not need Matcha, Lightning or Hydra installed.

They use a fake `frontend.tokenize` (recipes.m4_matcha.testing) and our own example sentences.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha import common as C  # noqa: E402
from recipes.m4_matcha import compat, export, mas, plan as P, testing  # noqa: E402
from recipes.m4_matcha import tokens as T  # noqa: E402

LJSPEECH_DATA_YAML = {  # configs/data/ljspeech.yaml at Matcha 289ef51 (values verbatim)
    "_target_": "matcha.data.text_mel_datamodule.TextMelDataModule", "name": "ljspeech",
    "train_filelist_path": "data/LJSpeech-1.1/train.txt", "valid_filelist_path": "data/LJSpeech-1.1/val.txt",
    "batch_size": 32, "num_workers": 20, "pin_memory": True, "cleaners": ["english_cleaners2"],
    "add_blank": True, "n_spks": 1, "n_fft": 1024, "n_feats": 80, "sample_rate": 22050, "hop_length": 256,
    "win_length": 1024, "f_min": 0, "f_max": 8000,
    "data_statistics": {"mel_mean": -5.536622, "mel_std": 2.116101}, "seed": "${seed}", "load_durations": False,
}
ALLOWED_DATA_CHANGES = {"_target_", "name", "train_filelist_path", "valid_filelist_path", "cleaners",
                        "data_statistics"}


@pytest.fixture()
def fake_tok(monkeypatch):
    return testing.install_fake_tokenize(monkeypatch)


@pytest.fixture()
def mel_fn(monkeypatch):
    from recipes.m4_matcha import matcha_mel

    fn = testing.mel_basis_fn()
    monkeypatch.setattr(matcha_mel, "librosa_mel_fn", fn)
    monkeypatch.setattr(matcha_mel, "mel_basis", {})
    monkeypatch.setattr(matcha_mel, "hann_window", {})
    return fn


# --------------------------------------------------------------------------------------------- run ids

def test_run_id_convention():
    assert C.run_id("B", "full", 1) == "m4_matcha_B_full_s1"
    assert C.run_id("C", "2h", 3, "usc") == "m4_matcha_C_2h_s3_init-usc"
    assert C.parse_run_id("m4_matcha_A_10h_s2") == {"variant": "A", "subset": "10h", "seed": 2, "init": None}
    assert C.parse_run_id("m4_matcha_C_2h_s3_init-usc")["init"] == "usc"
    assert C.parse_run_id("voc_hifigan_ft") is None
    for bad in (("D", "full", 1), ("B", "5h", 1), ("B", "full", -1), ("B", "full", True)):
        with pytest.raises(C.RecipeError):
            C.run_id(*bad)
    with pytest.raises(C.RecipeError):
        C.run_id("B", "2h", 1, "us c")


def test_init_tag_from_init_path():
    from recipes.m4_matcha.run import init_tag_for

    ck = Path("experiments/m4_matcha_B_usc_s1/checkpoints/step=00100000.ckpt")
    assert init_tag_for(ck, None) == "usc"
    assert init_tag_for(Path("somewhere/model.ckpt"), None) == "init"
    assert init_tag_for(ck, "uscpre") == "uscpre"
    assert init_tag_for(None, None) is None


# --------------------------------------------------------------------------------------------- tokens

def test_cleaner_name_carries_the_variant():
    for v in C.VARIANTS:
        assert T.variant_of([T.cleaner_for(v)]) == v
    for bad in (["english_cleaners2"], [], ["uz_tokens_B", "uz_tokens_C"], ["uz_tokens_D"]):
        with pytest.raises(C.RecipeError):
            T.variant_of(bad)


def test_text_to_sequence_uses_vocab_ids(fake_tok):
    vocab = fake_tok.build_vocab("C")
    tokstr = T.token_string("salom dunyo.", "C")
    assert tokstr == "s a · l o · m ␣ d u · n y · o ."
    ids, cleaned = T.text_to_sequence(tokstr, ["uz_tokens_C"])
    assert cleaned == tokstr
    assert ids == [vocab.index(t) for t in tokstr.split(" ")]
    assert 0 not in ids  # PAD never inside the sequence
    blanked = T.intersperse(ids, 0)
    assert blanked[0::2] == [0] * (len(ids) + 1) and blanked[1::2] == ids
    assert T.sequence_to_text(ids, "C") == tokstr
    assert len(T.get_vocab("C")) == len(vocab) and T.get_vocab("C")[0] == "<pad>"
    assert T.vocab_sha256("C") == C.sha256_text("".join(t + "\n" for t in vocab))


def test_token_validation(fake_tok, monkeypatch):
    with pytest.raises(KeyError):  # OOV letter
        T.token_string("cwm", "A")
    for bad in ("a  b", " a", "a "):
        with pytest.raises(C.RecipeError):
            T.text_to_sequence(bad, ["uz_tokens_A"])
    monkeypatch.setattr(fake_tok, "tokens", lambda text, v: ["a", "b|c"])
    with pytest.raises(C.RecipeError):
        T.token_string("x", "A")
    monkeypatch.setattr(fake_tok, "tokens", lambda text, v: ["a", "<pad>"])
    with pytest.raises(C.RecipeError):
        T.token_string("x", "A")
    monkeypatch.setattr(fake_tok, "build_vocab", lambda v: ["a", "<pad>"])
    monkeypatch.setattr(T, "_VOCABS", {})
    with pytest.raises(C.RecipeError):  # PAD must be id 0 (Matcha's blank)
        T.get_vocab("A")


def _fake_matcha_package(tmp_path: Path) -> Path:
    """A minimal `matcha` package whose text module would fail like the espeak-backed original."""
    pkg = tmp_path / "fakematcha" / "matcha"
    (pkg / "data").mkdir(parents=True)
    (pkg / "text").mkdir()
    (pkg / "utils" / "monotonic_align").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "VERSION").write_text("0.0.7.2\n", encoding="utf-8")
    (pkg / "text" / "__init__.py").write_text("raise RuntimeError('failed to find espeak library')\n", encoding="utf-8")
    (pkg / "data" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "data" / "text_mel_datamodule.py").write_text(textwrap.dedent("""
        from matcha.text import text_to_sequence


        def get_text(text, cleaners):
            return text_to_sequence(text, cleaners)
    """), encoding="utf-8")
    (pkg / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "utils" / "monotonic_align" / "__init__.py").write_text(textwrap.dedent("""
        import numpy as np
        import torch

        from matcha.utils.monotonic_align.core import maximum_path_c


        def maximum_path(value, mask):
            value = value * mask
            device, dtype = value.device, value.dtype
            value = value.data.cpu().numpy().astype(np.float32)
            path = np.zeros_like(value).astype(np.int32)
            mask = mask.data.cpu().numpy()
            t_x_max = mask.sum(1)[:, 0].astype(np.int32)
            t_y_max = mask.sum(2)[:, 0].astype(np.int32)
            maximum_path_c(path, value, t_x_max, t_y_max)
            return torch.from_numpy(path).to(device=device, dtype=dtype)
    """), encoding="utf-8")
    root = pkg.parent
    (root / ".project-root").write_text("", encoding="utf-8")
    (root / "configs").mkdir()
    return root


@pytest.fixture()
def fake_matcha(tmp_path, monkeypatch):
    root = _fake_matcha_package(tmp_path)
    for name in [m for m in sys.modules if m == "matcha" or m.startswith("matcha.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("MATCHA_ROOT", str(root))
    monkeypatch.setattr(compat, "_state", {})
    yield root
    for name in [m for m in sys.modules if m == "matcha" or m.startswith("matcha.")]:
        del sys.modules[name]


def test_stub_takes_effect_where_the_name_is_bound(fake_matcha, fake_tok):
    import importlib

    with pytest.raises(RuntimeError, match="espeak"):  # what happens without the stub
        importlib.import_module("matcha.text")
    sys.modules.pop("matcha.text", None)
    assert compat.ensure_matcha_importable() == fake_matcha.resolve()
    compat.install_text_stub()
    tmd = importlib.import_module("matcha.data.text_mel_datamodule")
    assert tmd.text_to_sequence is T.text_to_sequence
    tokstr = T.token_string("choy issiq.", "B")
    assert tmd.get_text(tokstr, ["uz_tokens_B"]) == T.text_to_sequence(tokstr, ["uz_tokens_B"])
    compat.check_text_binding()
    # a module that bound something else before the stub was installed is rebound
    tmd.text_to_sequence = lambda text, cleaners: ([], text)
    with pytest.raises(C.RecipeError):
        compat.check_text_binding()
    compat.install_text_stub()
    assert tmd.text_to_sequence is T.text_to_sequence
    with pytest.raises(ImportError):  # the stub is not a package: Matcha's English cleaners stay unreachable
        importlib.import_module("matcha.text.cleaners")


def test_numpy_mas_is_installed_when_the_extension_is_missing(fake_matcha):
    import importlib

    import torch

    assert compat.install_mas("auto") == "numpy"
    ma = importlib.import_module("matcha.utils.monotonic_align")
    value = torch.randn(2, 4, 9)
    mask = torch.zeros(2, 4, 9)
    mask[0, :4, :9] = 1
    mask[1, :3, :6] = 1
    path = ma.maximum_path(value, mask)
    assert path.shape == (2, 4, 9)
    assert path[0].sum() == 9 and path[1].sum() == 6
    assert torch.equal(path, mas.maximum_path(value, mask))
    with pytest.raises(C.RecipeError):
        compat.install_mas("cython")


@pytest.mark.parametrize("seed", range(6))
def test_numpy_mas_equals_line_by_line_port(seed):
    rng = np.random.default_rng(seed)
    b, tx, ty = 3, int(rng.integers(1, 10)), int(rng.integers(10, 30))
    values = rng.normal(size=(b, tx, ty)).astype(np.float32)
    if seed % 2:
        values = np.round(values).astype(np.float32)  # many ties
    t_xs = rng.integers(1, tx + 1, size=b).astype(np.int32)
    t_ys = np.array([int(rng.integers(t, ty + 1)) for t in t_xs], dtype=np.int32)
    mask = np.zeros_like(values)
    for i in range(b):
        mask[i, : t_xs[i], : t_ys[i]] = 1
    values *= mask
    p1, p2 = np.zeros(values.shape, np.int32), np.zeros(values.shape, np.int32)
    v1, v2 = values.copy(), values.copy()
    mas.maximum_path_numpy(p1, v1, t_xs, t_ys)
    mas.maximum_path_reference(p2, v2, t_xs, t_ys)
    assert np.array_equal(p1, p2)
    for i in range(b):  # one text position per frame, monotonic, starts at 0 and ends at t_x - 1
        cols = p1[i, :, : t_ys[i]].argmax(0)
        assert p1[i].sum() == t_ys[i] and cols[0] == 0 and cols[-1] == t_xs[i] - 1
        assert np.all(np.diff(cols) >= 0) and np.all(np.diff(cols) <= 1)


# --------------------------------------------------------------------------------------------- export

def test_export_filelists(tmp_path, fake_tok, mel_fn):
    paths = testing.make_repo(tmp_path, n_train=5, n_val=2)
    rep = export.export_variant(tmp_path, "B", ["full", "2h"])
    fl = export.filelist_path(tmp_path, "B", "full")
    lines = fl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    wav, tok = lines[0].split("|")
    assert Path(wav).is_absolute() and Path(wav).is_file() and wav.endswith(".wav")
    assert tok == T.token_string(testing.EXAMPLE_SENTENCES[0], "B")
    assert rep["subsets"]["full"]["n_items"] == 5 and rep["subsets"]["val"]["n_items"] == 2
    assert rep["subsets"]["full"]["manifest"] == "data/manifests/feruza_train.jsonl"
    assert rep["subsets"]["full"]["manifest_sha256"] == C.sha256_file(paths["feruza_train"])
    assert rep["subsets"]["full"]["filelist_sha256"] == C.sha256_file(fl)
    report_text = (fl.parent / "export.json").read_text(encoding="utf-8")
    assert "maktabga" not in report_text and "salom" not in report_text  # no transcript text in reports
    # same content -> unchanged; changed manifest -> refuse unless forced
    assert export.export_variant(tmp_path, "B", ["full"])["subsets"]["full"]["status"] == "unchanged"
    rows = [json.loads(x) for x in paths["feruza_train"].read_text(encoding="utf-8").splitlines()]
    rows[0]["text_norm"] = "yangi gap."
    paths["feruza_train"].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(C.RecipeError, match="different content"):
        export.export_variant(tmp_path, "B", ["full"])
    assert export.export_variant(tmp_path, "B", ["full"], force=True)["subsets"]["full"]["status"] == "written"


def test_export_skips_and_missing_audio(tmp_path, fake_tok):
    bad = {"id": "fz_train_999-01_0", "audio_22k": "data/processed/feruza/wav22k/nope.wav", "duration": 1.0,
           "text_norm": "salom."}
    testing.make_repo(tmp_path, n_train=3, n_val=2, extra_train=[bad])
    with pytest.raises(C.RecipeError, match="cannot be exported"):
        export.export_variant(tmp_path, "A", ["full"])
    rep = export.export_variant(tmp_path, "A", ["full"], max_skip_frac=0.5)
    assert rep["subsets"]["full"]["skipped"] == [{"id": "fz_train_999-01_0", "reason": "missing_audio"}]
    oov = dict(bad, audio_22k=None)
    with pytest.raises(C.RecipeError, match="no audio_22k"):
        export.build_filelist_from_records([oov], "A", tmp_path)
    recs = [{"id": "x", "audio_22k": "a.wav", "duration": 1.0, "text_norm": "cw."}]
    _, info = export.build_filelist_from_records(recs, "A", tmp_path, check_audio=False)
    assert info["skipped"][0]["reason"] == "oov"


def test_stats_math_matches_matcha_batched_formula():
    import torch

    rng = np.random.default_rng(0)
    mels = [rng.normal(-5.0, 2.0, size=(80, n)).astype(np.float32) for n in (37, 120, 64)]
    parts = [(float(m.astype(np.float64).sum()), float((m.astype(np.float64) ** 2).sum()), m.shape[1]) for m in mels]
    ours = export.combine_mel_sums(parts)
    # matcha/utils/generate_data_statistics.py: zero-padded batch, true lengths in the denominator
    tmax = max(m.shape[1] for m in mels)
    y = torch.zeros(len(mels), 80, tmax)
    for i, m in enumerate(mels):
        y[i, :, : m.shape[1]] = torch.from_numpy(m)
    lengths = torch.tensor([m.shape[1] for m in mels])
    total_len, total_sum, total_sq = torch.sum(lengths), torch.sum(y), torch.sum(torch.pow(y, 2))
    mean = total_sum / (total_len * 80)
    std = torch.sqrt((total_sq / (total_len * 80)) - torch.pow(mean, 2))
    assert ours["mel_mean"] == pytest.approx(float(mean), rel=1e-5)
    assert ours["mel_std"] == pytest.approx(float(std), rel=1e-4)
    assert ours["n_frames"] == 221 and ours["n_files"] == 3


def test_stats_from_wavs_and_ensure_exported(tmp_path, fake_tok, mel_fn):
    import torch

    from recipes.m4_matcha import matcha_mel

    testing.make_repo(tmp_path, n_train=3, n_val=2, seconds=0.6)
    res = export.ensure_exported(tmp_path, "A", "2h", workers=0)
    wavs = [r[0] for r in export.read_filelist(res["train_filelist"])]
    s, sq, frames = export.file_mel_sums(wavs[0])
    import soundfile as sf

    audio, sr = sf.read(wavs[0], dtype="float32")
    mel = matcha_mel.mel_spectrogram(torch.from_numpy(audio)[None], 1024, 80, 22050, 256, 1024, 0, 8000).double()
    assert sr == 22050 and frames == mel.shape[-1] == len(audio) // 256
    assert s == pytest.approx(float(mel.sum())) and sq == pytest.approx(float((mel ** 2).sum()))
    st = res["stats"]
    assert st["n_files"] == 3 and -12 < st["mel_mean"] < 2 and st["mel_std"] > 0
    assert export.stats_path(tmp_path, "2h").is_file()
    assert export.ensure_exported(tmp_path, "A", "2h", workers=0)["stats"] == st  # cached
    assert res["train"]["status"] == "written" and res["val"]["n_items"] == 2


def test_smoke_records_seeded_sample(tmp_path):
    paths = testing.make_repo(tmp_path, n_train=40, n_val=2, seconds=1.0)
    recs = export.smoke_records(tmp_path, minutes=5.0 / 60)
    ids = [r["id"] for r in recs]
    total = sum(r["duration"] for r in recs)
    assert total >= 5.0 and total - recs[-1]["duration"] < 5.0  # the shortest prefix with >= 5 s
    assert ids == [r["id"] for r in export.smoke_records(tmp_path, minutes=5.0 / 60)]  # deterministic
    lowest = sorted(json.loads(x)["id"] for x in paths["feruza_train_2h"].read_text(encoding="utf-8").splitlines())
    assert ids != lowest[: len(ids)]  # a random sample, not the lowest ids of the id-sorted manifest
    assert ids != [r["id"] for r in export.smoke_records(tmp_path, minutes=5.0 / 60, seed=7)]
    # independent of the manifest's line order
    rows = paths["feruza_train_2h"].read_text(encoding="utf-8").splitlines()
    paths["feruza_train_2h"].write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
    assert ids == [r["id"] for r in export.smoke_records(tmp_path, minutes=5.0 / 60)]


# --------------------------------------------------------------------------------------------- configs

def _plan(tmp_path, **kw) -> P.TrainPlan:
    base = dict(variant="B", subset="full", seed=1, max_steps=1000, out_dir=tmp_path / "experiments" / "r",
                train_filelist=tmp_path / "tr.txt", val_filelist=tmp_path / "va.txt", mel_mean=-5.123456789,
                mel_std=2.25, n_vocab=57, run_name="m4_matcha_B_full_s1", root=tmp_path)
    base.update(kw)
    return P.TrainPlan(**base)


def test_overrides(tmp_path):
    o = P.overrides(_plan(tmp_path))
    assert o[0] == "experiment=uz_matcha"
    assert "seed=1" in o and "model.n_vocab=57" in o and "trainer.max_steps=1000" in o
    assert "data.cleaners=[uz_tokens_B]" in o
    assert "data.data_statistics.mel_mean=-5.123457" in o and "data.data_statistics.mel_std=2.250000" in o
    assert f"data.train_filelist_path='{(tmp_path / 'tr.txt').resolve().as_posix()}'" in o
    assert f"paths.output_dir='{(tmp_path / 'experiments' / 'r').resolve().as_posix()}'" in o
    assert "callbacks.model_checkpoint.every_n_train_steps=5000" in o
    assert not any(x.startswith(("data.batch_size", "model.optimizer.lr")) for x in o)
    assert P.deviations(_plan(tmp_path)) == []
    o2 = P.overrides(_plan(tmp_path, batch_size=64, lr=2e-4, ckpt_every=2500, extra_overrides=["data.num_workers=8"]))
    assert "data.batch_size=64" in o2 and "model.optimizer.lr=0.0002" in o2 and o2[-1] == "data.num_workers=8"
    assert "callbacks.model_checkpoint.every_n_train_steps=2500" in o2
    assert P.deviations(_plan(tmp_path, batch_size=64)) == ["data.batch_size=64 (official 32)"]
    for bad in (dict(max_steps=0), dict(mel_std=0.0), dict(extra_overrides=["nokey"]), dict(batch_size=0)):
        with pytest.raises(C.RecipeError):
            P.overrides(_plan(tmp_path, **bad))
    with pytest.raises(C.RecipeError):
        P.overrides(_plan(tmp_path, train_filelist=Path("it's.txt")))


def test_yaml_configs_mirror_the_ljspeech_recipe():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((ROOT / "recipes/m4_matcha/configs/data/uz.yaml").read_text(encoding="utf-8"))
    assert set(data) == set(LJSPEECH_DATA_YAML)
    changed = {k for k in data if data[k] != LJSPEECH_DATA_YAML[k]}
    assert changed == ALLOWED_DATA_CHANGES
    assert data["_target_"] == "recipes.m4_matcha.data.UzTextMelDataModule"
    assert data["data_statistics"] == {"mel_mean": "???", "mel_std": "???"} and data["cleaners"] == "???"
    exp_text = (ROOT / "recipes/m4_matcha/configs/experiment/uz_matcha.yaml").read_text(encoding="utf-8")
    assert exp_text.startswith("# @package _global_")
    exp = yaml.safe_load(exp_text)
    assert exp["defaults"] == [{"override /data": "uz.yaml"}]
    assert exp["test"] is False and exp["model"] == {"n_vocab": "???"} and exp["trainer"] == {"max_steps": "???"}
    mc = exp["callbacks"]["model_checkpoint"]
    assert mc["save_top_k"] == -1 and mc["monitor"] is None and mc["every_n_epochs"] is None
    assert mc["filename"] == "{step:08d}" and mc["_target_"] == "recipes.m4_matcha.callbacks.StepModelCheckpoint"
    assert exp["callbacks"]["on_exception_checkpoint"]["filename"] == "on_exception"
    assert set(exp) == {"defaults", "tags", "run_name", "test", "model", "trainer", "callbacks"}


def test_config_hash_ignores_paths_and_budget():
    cfg = {"seed": 1, "trainer": {"max_steps": 10, "precision": "16-mixed"}, "paths": {"output_dir": "/a"},
           "data": {"train_filelist_path": "/x", "batch_size": 32, "num_workers": 20}}
    h = C.config_hash(cfg, P.CONFIG_HASH_EXCLUDE)
    same = json.loads(json.dumps(cfg))
    same["trainer"]["max_steps"] = 99
    same["paths"]["output_dir"] = "/b"
    same["data"]["train_filelist_path"] = "/y"
    same["data"]["num_workers"] = 4
    assert C.config_hash(same, P.CONFIG_HASH_EXCLUDE) == h
    for key, val in (("seed", 2), ("data", {"train_filelist_path": "/x", "batch_size": 16, "num_workers": 20})):
        other = dict(cfg, **{key: val})
        assert C.config_hash(other, P.CONFIG_HASH_EXCLUDE) != h


# --------------------------------------------------------------------------------------------- resume / run.json

def test_resume_detection(tmp_path):
    d = tmp_path / "checkpoints"
    d.mkdir()
    assert C.matcha_resume_candidates(d) == [] and C.pick_resume({}) is None
    for name in ("step=00005000.ckpt", "step=00010000.ckpt", "last.ckpt", "on_exception.ckpt", "notes.txt"):
        (d / name).write_bytes(b"x")
    assert [s for s, _ in C.matcha_step_checkpoints(d)] == [5000, 10000]
    cands = C.matcha_resume_candidates(d)
    assert [p.name for p in cands] == ["on_exception.ckpt", "last.ckpt", "step=00010000.ckpt"]
    steps = {cands[0]: 10432, cands[1]: 10000, cands[2]: 10000}
    assert C.pick_resume(steps).name == "on_exception.ckpt"
    steps[cands[0]] = None  # torn write
    assert C.pick_resume(steps).name == "last.ckpt"
    steps[cands[0]] = 10000  # tie: the first candidate wins
    assert C.pick_resume(steps).name == "on_exception.ckpt"


def test_read_global_step(tmp_path):
    import torch

    good = tmp_path / "a.ckpt"
    torch.save({"global_step": 1234, "state_dict": {"w": torch.zeros(2)}}, good)
    assert compat.read_global_step(good) == 1234
    bad = tmp_path / "b.ckpt"
    bad.write_bytes(b"not a checkpoint")
    assert compat.read_global_step(bad) is None


def test_run_json_sessions(tmp_path):
    rj = C.RunJson(tmp_path)
    assert not rj.exists()
    rj.start_session({"run_id": "r", "seed": 1, "config_hash": "h1"}, {"start_step": 0})
    rj.finish_session("interrupted", end_step=500)
    rj.start_session({"run_id": "r", "seed": 1, "config_hash": "h1"}, {"start_step": 500})
    rj2 = C.RunJson(tmp_path)  # a killed process leaves a running session behind
    rj2.start_session({"run_id": "r", "seed": 1, "config_hash": "h1"}, {"start_step": 500})
    rj2.finish_session("completed", end_step=1000)
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in data["sessions"]] == ["interrupted", "lost", "completed"]
    assert data["status"] == "completed" and data["steps"] == 1000 and data["gpu_hours"] >= 0
    assert data["created_at"] and data["sessions"][0]["host"]
    assert C.check_resume_consistency(data, {"seed": 1, "config_hash": "h1"}, ("seed", "config_hash")) == []
    assert C.check_resume_consistency(data, {"seed": 2, "config_hash": "h1"}, ("seed", "config_hash")) == ["seed"]


# --------------------------------------------------------------------------------------------- synth helpers

def test_read_texts_formats(tmp_path):
    from recipes.m4_matcha.synth import read_texts, utterance_seed

    j = tmp_path / "t.jsonl"
    j.write_text(json.dumps({"id": "u1", "text_norm": "salom."}) + "\n\n" + json.dumps({"id": "u2", "text": "ha."})
                 + "\n", encoding="utf-8")
    assert read_texts(j) == [("u1", "salom."), ("u2", "ha.")]
    t = tmp_path / "t.tsv"
    t.write_text("a\tbir gap.\nb\tikki gap.\n", encoding="utf-8")
    assert read_texts(t) == [("a", "bir gap."), ("b", "ikki gap.")]
    p = tmp_path / "t.txt"
    p.write_text("bir.\n\nuch.\n", encoding="utf-8")
    assert read_texts(p) == [("00001", "bir."), ("00003", "uch.")]
    d = tmp_path / "d.tsv"
    d.write_text("a\tx.\na\ty.\n", encoding="utf-8")
    with pytest.raises(C.RecipeError, match="duplicate"):
        read_texts(d)
    s = tmp_path / "s.tsv"
    s.write_text("../x\ty.\n", encoding="utf-8")
    with pytest.raises(C.RecipeError):
        read_texts(s)
    assert utterance_seed(1234, "u1") == utterance_seed(1234, "u1") != utterance_seed(1234, "u2")
    assert 0 <= utterance_seed(1, "x") < 2**31


def test_audio_failure_labels():
    """PREREG 4 failure channel: empty / non-finite output writes no wav (listed in synth.json `failures`)."""
    from recipes.m4_matcha.synth import audio_failure

    assert audio_failure(np.zeros(16, dtype=np.float32)) is None
    assert audio_failure(np.zeros(0, dtype=np.float32)) == "empty"
    bad = np.zeros(16, dtype=np.float32)
    bad[3] = np.nan
    assert audio_failure(bad) == "non-finite output"
    bad[3] = np.inf
    assert audio_failure(bad) == "non-finite output"


# --------------------------------------------------------------------------------------------- environment files

def test_requirements_and_setup_script_pins():
    req = (ROOT / "envs/matcha/requirements.in").read_text(encoding="utf-8")
    for pin in ("numpy==1.26.4", "lightning==2.6.6", "hydra-core==1.3.2", "librosa==0.11.0", "diffusers==0.43.0",
                "matplotlib==3.9.4", "conformer==0.3.2", "cython==0.29.35"):
        assert re.search(rf"^{re.escape(pin)}\b", req, re.M), pin
    assert not re.search(r"^(torch|torchaudio)\b", req, re.M)  # pinned with +cu132 on the uv command line
    sh = (ROOT / "recipes/m4_matcha/setup_env.sh").read_text(encoding="utf-8")
    assert "\r" not in sh
    for needle in ('"torch==2.14.1+cu132"', '"torchaudio==2.11.1+cu132"', C.MATCHA_COMMIT,
                   "https://download.pytorch.org/whl/cu132", "-p 3.11", "requirements.lock", "uv pip freeze",
                   "--index-strategy unsafe-best-match", "matcha_289ef51.sha256", "UV_CACHE_DIR"):
        assert needle in sh, needle


def test_setup_script_parses():
    # Git Bash first on Windows (System32\bash.exe may be an uninitialised WSL launcher)
    cands = [r"C:\Program Files\Git\bin\bash.exe"] if sys.platform == "win32" else []
    cands.append(shutil.which("bash") or "")
    bash = next((c for c in cands if c and Path(c).exists()), None)
    if bash is None:
        pytest.skip("bash not available")
    r = subprocess.run([bash, "-n", str(ROOT / "recipes/m4_matcha/setup_env.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_matcha_checkout_hash_list():
    lines = (ROOT / "recipes/m4_matcha/matcha_289ef51.sha256").read_text(encoding="ascii").splitlines()
    table = {}
    for line in lines:
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        assert m, line
        table[m.group(2)] = m.group(1)
    assert table["matcha/utils/audio.py"] == "2f741064bfcc9485d19a42356496d8ae24dec80c3d6ef5ca7f4e8abfbf9c61ca"
    assert table["matcha/train.py"] == "78a159164692be675f30d84e01cbe9eb7929f96be3ffd204e3b980a78b071b18"
    assert table["matcha/data/text_mel_datamodule.py"] == \
        "682f542e5a76adee5f28187ac135ccb61eca169dfe922def388f44c0a7f29e10"
    assert table["configs/data/ljspeech.yaml"] == "9c3e55dafb0bd32e08021f46c7cb02ab2367aac100b955c26c9ab985cb2c7635"
    assert table["matcha/utils/monotonic_align/core.pyx"] == \
        "b768c96a6b256831a41599d685d510d2ab384f88239ed30e01748f32d65aab4c"
    assert "matcha/VERSION" in table and "configs/train.yaml" in table and ".project-root" in table


def test_copied_files_have_provenance_headers():
    for rel, sha in (("recipes/m4_matcha/matcha_mel.py", "2f741064bfcc9485d19a42356496d8ae24dec80c3d6ef5ca7f4e8abfbf9c61ca"),
                     ("recipes/m4_matcha/train.py", "78a159164692be675f30d84e01cbe9eb7929f96be3ffd204e3b980a78b071b18"),
                     ("recipes/m4_matcha/data.py", "682f542e5a76adee5f28187ac135ccb61eca169dfe922def388f44c0a7f29e10")):
        head = (ROOT / rel).read_text(encoding="utf-8")[:1500]
        assert sha in head and "289ef5157814b567400e26ed43b4d708d06a5cf6" in head, rel


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def tick(self, s):
        self.t += s


def _simulate(timer, clk, *, epochs, steps_per_epoch, step_s, compute_s, epoch_s, val_s, val_every, last_bs=1):
    """A synthetic loop: per epoch `epoch_s` start-up, steps of `step_s` (`compute_s` of it between batch start and
    end), a partial last batch, and a validation of `val_s` after the last batch of every `val_every`-th epoch."""
    timer.fit_start()
    clk.tick(30.0)  # start-up (sanity check)
    for e in range(epochs):
        timer.epoch_start()
        clk.tick(epoch_s)
        for k in range(steps_per_epoch):
            timer.batch_start(4 if k < steps_per_epoch - 1 else last_bs)
            clk.tick(compute_s)
            timer.batch_end()
            clk.tick(step_s - compute_s)  # data-loading wait for the next batch
        if (e + 1) % val_every == 0:
            timer.validation()
            clk.tick(val_s)
    timer.fit_end()


def test_step_timer_separates_step_epoch_and_validation_costs():
    clk = _Clock()
    t = C.StepTimer(warmup=6, clock=clk)
    _simulate(t, clk, epochs=12, steps_per_epoch=5, step_s=0.5, compute_s=0.3, epoch_s=4.0, val_s=20.0, val_every=3)
    s = t.summary()
    assert s["sec_per_step"] == pytest.approx(0.5) and s["it_per_s"] == pytest.approx(2.0)
    assert s["compute_sec_per_step"] == pytest.approx(0.3)  # full batches only
    assert s["warmup_steps_excluded"] == 6 and s["steps_total"] == 60 and s["full_batch_size"] == 4
    # epochs 0-1 contain warm-up steps, the last epoch is excluded: epochs 2..10, val after epochs 2, 5, 8
    assert s["epochs_timed"] == 6 and s["val_epochs_timed"] == 3
    assert s["epoch_overhead_s"] == pytest.approx(4.0) and s["val_overhead_s"] == pytest.approx(20.0)
    assert s["startup_s"] == pytest.approx(30.0) and s["steps_per_epoch_timed"] == pytest.approx(5.0)
    tiny = C.StepTimer(warmup=20, clock=clk)  # fewer steps than the warm-up: nothing excluded
    _simulate(tiny, clk, epochs=2, steps_per_epoch=2, step_s=1.0, compute_s=1.0, epoch_s=0.0, val_s=0.0,
              val_every=9)
    assert tiny.summary()["warmup_steps_excluded"] == 0 and tiny.summary()["sec_per_step"] == pytest.approx(1.0)
    direct = C.StepTimer(clock=clk)
    direct.validation(seconds=8.0, items=4)
    direct.validation(seconds=None, items=4)  # an interrupted validation is not timed
    assert direct.summary()["val_sec_per_item"] == pytest.approx(2.0) and direct.summary()["sec_per_step"] is None


def _matcha_smoke(**kw):
    base = {"model": "matcha", "variant": "B", "batch_size": 32, "val_items": 64, "step_intervals_timed": 400,
            "sec_per_step": 0.5, "epoch_overhead_s": 4.0, "val_overhead_s": 20.0, "val_epoch_overhead_s": 24.0,
            "startup_s": 60.0}
    base.update(kw)
    return base


def test_budget_model_charges_epoch_and_validation_overheads():
    full = C.smoke_budget_row(_matcha_smoke(), train_items=32 * 400, val_items=64)
    two = C.smoke_budget_row(_matcha_smoke(), train_items=32 * 20, val_items=64)
    assert full["steps_per_epoch"] == 400 and two["steps_per_epoch"] == 20
    assert full["sec_per_step_effective"] == pytest.approx(0.5 + 24.0 / 400)
    assert two["sec_per_step_effective"] == pytest.approx(0.5 + 24.0 / 20)  # small subsets pay per epoch
    assert C.smoke_budget_row(_matcha_smoke(), train_items=32 * 20 + 1, val_items=64)["steps_per_epoch"] == 21
    # validation every 2 epochs; a val set twice the smoke's in batches costs twice as much
    assert C.smoke_budget_row(_matcha_smoke(), train_items=640, val_items=64, val_every_epochs=2)[
        "sec_per_step_effective"] == pytest.approx(0.5 + (4.0 + 10.0) / 20)
    assert C.smoke_budget_row(_matcha_smoke(), train_items=640, val_items=128)[
        "sec_per_step_effective"] == pytest.approx(0.5 + (4.0 + 40.0) / 20)
    only_val = C.smoke_budget_row(_matcha_smoke(epoch_overhead_s=None, val_overhead_s=None), train_items=640,
                                  val_items=64)
    assert only_val["sec_per_step_effective"] == pytest.approx(0.5 + 24.0 / 20) and only_val["notes"]
    voc = {"model": "hifigan_v1", "batch_size": 16, "step_intervals_timed": 400, "sec_per_step": 0.3,
           "epoch_overhead_s": 2.0, "val_sec_per_item": 0.1, "val_items_full": 300, "train_items_full": 16000,
           "startup_s": 5.0}
    row = C.smoke_budget_row(voc, train_items=16000, val_every_steps=1000)
    assert row["steps_per_epoch"] == 1000 and row["sec_per_step_effective"] == pytest.approx(0.3 + 0.002 + 0.03)
    for bad in ({"it_per_s": 4.0, "model": "matcha"}, _matcha_smoke(val_epoch_overhead_s=None),
                _matcha_smoke(model="other")):
        with pytest.raises(C.RecipeError):
            C.smoke_budget_row(bad, train_items=640, val_items=64)


def test_budget_steps(tmp_path, capsys, monkeypatch):
    from recipes.m4_matcha import run

    assert C.steps_for_budget(4.0, 12, 5000) == 145000  # 4 it/s * 43200 s * 0.85 = 146880 -> 145000
    assert C.steps_for_budget(4.0, 12, 5000, fixed_s=1000) == 140000  # (36720 - 1000) * 4 = 142880
    assert C.steps_for_budget(0.01, 1, 5000) == 5000  # at least one checkpoint interval
    with pytest.raises(C.RecipeError):
        C.steps_for_budget(0, 1, 5000)
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    for v in ("A", "B"):
        rep = export.filelist_dir(tmp_path, v) / "export.json"
        C.write_json(rep, {"variant": v, "subsets": {"2h": {"n_items": 640}, "full": {"n_items": 12800},
                                                     "val": {"n_items": 64}}})
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    C.write_json(a, _matcha_smoke(variant="A", sec_per_step=0.4))
    C.write_json(b, _matcha_smoke(variant="B", sec_per_step=0.5, startup_s=0.0))
    assert run.main(["budget", "--smoke", str(a), str(b), "--hours", "3", "--subset", "2h"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["slowest"] == str(b) and res["smokes"][str(b)]["steps_per_epoch"] == 20
    assert res["slowest_sec_per_step_effective"] == pytest.approx(0.5 + 24.0 / 20)
    assert res["max_steps"] == 5000  # 3 h * 3600 * 0.85 / 1.7 s = 5400 -> 5000
    assert run.main(["budget", "--smoke", str(a), str(b), "--hours", "12", "--subset", "full"]) == 0
    assert json.loads(capsys.readouterr().out)["max_steps"] == 65000  # 36720 / 0.56 = 65571
    assert run.main(["budget", "--smoke", str(a), "--hours", "3"]) == 1  # Matcha needs --subset / --train-items
    assert run.main(["budget", "--smoke", str(a), "--hours", "3", "--subset", "usc"]) == 1  # not exported
    assert run.main(["budget", "--smoke", str(tmp_path / "none.json"), "--hours", "1"]) == 1
    old = tmp_path / "old.json"
    C.write_json(old, {"model": "matcha", "variant": "A", "it_per_s": 4.0})  # before the timing model
    assert run.main(["budget", "--smoke", str(old), "--hours", "1", "--subset", "2h"]) == 1


def _tree(root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_cli_print_overrides_and_dry_run_write_nothing(tmp_path, fake_tok, mel_fn, monkeypatch, capsys):
    from recipes.m4_matcha import run

    paths = testing.make_repo(tmp_path, n_train=3, n_val=2, seconds=0.5)
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    out = tmp_path / "experiments" / "m4_matcha_C_2h_s2"
    cmd = ["train", "--variant", "C", "--subset", "2h", "--seed", "2", "--max-steps", "100", "--out", str(out),
           "--workers", "0"]
    # not exported yet: both checks refuse, write nothing and compute no statistics (D-018)
    before = _tree(tmp_path)
    assert run.main(cmd + ["--print-overrides"]) == 1
    assert run.main(cmd + ["--dry-run"]) == 1
    assert "not exported yet" in capsys.readouterr().out
    assert _tree(tmp_path) == before

    export.export(tmp_path, ["C"], ["2h"], workers=0)  # what the export queue line does inside a job
    before = _tree(tmp_path)
    assert run.main(cmd + ["--print-overrides"]) == 0
    o = capsys.readouterr().out.splitlines()
    assert "data.cleaners=[uz_tokens_C]" in o and "seed=2" in o and "trainer.max_steps=100" in o
    assert f"model.n_vocab={len(fake_tok.build_vocab('C'))}" in o
    st = C.read_json(export.stats_path(tmp_path, "2h"))
    assert f"data.data_statistics.mel_mean={st['mel_mean']:.6f}" in o
    assert _tree(tmp_path) == before and not out.exists()

    # stale statistics or a stale filelist are refused (the train line would refuse them too), still read-only
    C.write_json(export.stats_path(tmp_path, "2h"), dict(st, audio_list_sha256="0" * 64))
    before = _tree(tmp_path)
    assert run.main(cmd + ["--print-overrides"]) == 1
    assert "different audio list" in capsys.readouterr().out
    rows = [json.loads(x) for x in paths["feruza_train_2h"].read_text(encoding="utf-8").splitlines()]
    rows[0]["text_norm"] = "yangi gap."
    paths["feruza_train_2h"].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = _tree(tmp_path)
    assert run.main(cmd + ["--print-overrides"]) == 1
    assert "differs from what the current manifest" in capsys.readouterr().out
    assert _tree(tmp_path) == before
    assert run.main(["run-id", "--variant", "C", "--subset", "2h", "--seed", "2"]) == 0
    assert capsys.readouterr().out.strip() == "m4_matcha_C_2h_s2"
