"""Tests of third_party/hifigan (torch 2.x patches) and recipes/vocoder_hifigan (no Matcha, no GPU, no weights).

The mel identity test compares the patched jik876 mel function with recipes/m4_matcha/matcha_mel.py, a verbatim
copy of Matcha's mel function. Both get the same filterbank (librosa if installed, else its exact numpy port).
"""

from __future__ import annotations

import functools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha import common as C  # noqa: E402
from recipes.m4_matcha import matcha_mel, testing  # noqa: E402
from recipes.vocoder_hifigan import model_io  # noqa: E402
from recipes.vocoder_hifigan import train as VT  # noqa: E402
from third_party.hifigan import CONFIG_V1, meldataset, utils as hutils  # noqa: E402
from third_party.hifigan.models import Generator  # noqa: E402

TINY = {"upsample_initial_channel": 32}


@pytest.fixture()
def mel_fns(monkeypatch):
    fn = testing.mel_basis_fn()
    for mod in (matcha_mel, meldataset):
        monkeypatch.setattr(mod, "librosa_mel_fn", fn)
        monkeypatch.setattr(mod, "mel_basis", {})
        monkeypatch.setattr(mod, "hann_window", {})
    return fn


def _audio(b=2, n=22050, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, n, generator=g) * 2 - 1) * 0.6


# --------------------------------------------------------------------------------------------- mel identity

@pytest.mark.parametrize("fmax", [8000, None])
@pytest.mark.parametrize("n", [22050, 8192, 1000])
def test_hifigan_mel_is_bit_identical_to_matcha(mel_fns, fmax, n):
    y = _audio(n=n)
    a = meldataset.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0, fmax, center=False)
    b = matcha_mel.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0, fmax, center=False)
    assert a.shape == (2, 80, n // 256) and a.dtype == torch.float32
    assert torch.equal(a, b)
    # single item, as MelDataset calls it ([1, T]); results can depend on the batch size, so compare like with like
    one = y[:1].clone()
    assert torch.equal(meldataset.mel_spectrogram(one, 1024, 80, 22050, 256, 1024, 0, fmax),
                       matcha_mel.mel_spectrogram(one, 1024, 80, 22050, 256, 1024, 0, fmax))


def test_benchmark_mel_parameters(mel_fns):
    cfg = json.loads(CONFIG_V1.read_text(encoding="utf-8"))
    p = matcha_mel.MEL_PARAMS
    assert (cfg["n_fft"], cfg["num_mels"], cfg["sampling_rate"], cfg["hop_size"], cfg["win_size"], cfg["fmin"],
            cfg["fmax"]) == (p["n_fft"], p["num_mels"], p["sampling_rate"], p["hop_size"], p["win_size"],
                             p["fmin"], p["fmax"])
    assert cfg["fmax_for_loss"] is None and cfg["segment_size"] == 8192 and cfg["batch_size"] == 16
    assert cfg["learning_rate"] == 0.0002 and cfg["upsample_rates"] == [8, 8, 2, 2]
    y = _audio(1, 4096)
    assert torch.equal(matcha_mel.benchmark_mel(y), meldataset.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0, 8000))


def test_librosa_available_matches_numpy_port():
    librosa = pytest.importorskip("librosa")
    for fmax in (8000, None):
        a = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=fmax)
        assert np.array_equal(a, testing.slaney_mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=fmax))


# --------------------------------------------------------------------------------------------- torch 2.x patches

def test_real_valued_stft_is_gone_in_torch2():
    """Why P-D2 exists: the upstream call (no return_complex) fails on this torch."""
    y = _audio(1, 4096)
    with pytest.raises(RuntimeError):
        torch.stft(y, 1024, hop_length=256, win_length=1024, window=torch.hann_window(1024), center=False,
                   pad_mode="reflect", normalized=False, onesided=True)


def test_filterbank_called_with_keywords_and_cached(monkeypatch):
    calls = []

    def keyword_only(*, sr, n_fft, n_mels, fmin, fmax):  # librosa >= 0.10 signature
        calls.append((sr, n_fft, n_mels, fmin, fmax))
        return testing.slaney_mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)

    monkeypatch.setattr(meldataset, "librosa_mel_fn", keyword_only)
    monkeypatch.setattr(meldataset, "mel_basis", {})
    monkeypatch.setattr(meldataset, "hann_window", {})
    y = _audio(1, 4096)
    for _ in range(3):
        meldataset.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0, 8000)
    meldataset.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0, None)
    assert calls == [(22050, 1024, 80, 0, 8000), (22050, 1024, 80, 0, None)]  # P-D3: built once per fmax
    assert set(meldataset.mel_basis) == {"8000_cpu", "None_cpu"}


def test_mel_without_librosa_raises(monkeypatch):
    monkeypatch.setattr(meldataset, "librosa_mel_fn", None)
    monkeypatch.setattr(meldataset, "mel_basis", {})
    with pytest.raises(ImportError):
        meldataset.mel_spectrogram(_audio(1, 4096), 1024, 80, 22050, 256, 1024, 0, 8000)


def test_load_checkpoint_weights_only(tmp_path):
    good = tmp_path / "g_00000001"
    hutils.save_checkpoint(str(good), {"generator": {"w": torch.ones(3)}, "steps": 5, "lr": [0.1]})
    assert hutils.load_checkpoint(str(good), "cpu")["steps"] == 5
    legacy = tmp_path / "do_legacy"  # the 2020 UNIVERSAL_V1 files use the pre-zip format
    torch.save({"mpd": {"w": torch.zeros(2)}, "steps": 2500000, "epoch": 3}, str(legacy),
               _use_new_zipfile_serialization=False)
    assert hutils.load_checkpoint(str(legacy), "cpu")["epoch"] == 3
    evil = tmp_path / "evil"
    torch.save({"f": functools.partial(print, "x")}, str(evil))
    with pytest.raises(pickle.UnpicklingError):
        hutils.load_checkpoint(str(evil), "cpu")  # default weights_only=True refuses arbitrary objects
    with pytest.raises(C.RecipeError, match="refusing"):
        model_io.load_trusted(evil)
    assert model_io.load_trusted(evil, trusted_sha256=(C.sha256_file(evil),))["f"].func is print


def test_generator_state_dict_keys_and_shapes():
    h = model_io.load_config()
    gen = Generator(h)
    keys = set(gen.state_dict())
    assert "conv_pre.weight_g" in keys and "conv_pre.weight_v" in keys  # UNIVERSAL_V1 key layout
    assert sum(p.numel() for p in gen.parameters()) == pytest.approx(13.9e6, rel=0.02)
    x = torch.randn(1, 80, 12)
    with torch.no_grad():
        y = gen(x)
    assert y.shape == (1, 1, 12 * 256) and float(y.abs().max()) <= 1.0
    gen.remove_weight_norm()
    assert "conv_pre.weight" in gen.state_dict()


def test_load_generator_for_synthesis(tmp_path):
    h = model_io.load_config(**TINY)
    gen = Generator(h)
    path = tmp_path / "g_00000010"
    torch.save({"generator": gen.state_dict()}, str(path))
    (tmp_path / "config.json").write_text(json.dumps(dict(h)), encoding="utf-8")
    loaded, h2 = model_io.load_generator(path)
    assert h2.upsample_initial_channel == 32 and not loaded.training
    with torch.no_grad():
        a, b = loaded(torch.ones(1, 80, 5)), gen.eval()(torch.ones(1, 80, 5))
    assert torch.allclose(a, b, atol=1e-5)
    with pytest.raises(C.RecipeError):
        model_io.load_config(no_such_key=1)


# --------------------------------------------------------------------------------------------- dataset

def test_meldataset_without_peak_normalisation(tmp_path, mel_fns):
    import soundfile as sf

    wav = tmp_path / "a.wav"
    testing.write_wav(wav, 0.5)
    raw, _ = sf.read(str(wav), dtype="int16")
    ds = meldataset.MelDataset([str(wav)], 8192, 1024, 80, 256, 1024, 22050, 0, 8000, split=False, shuffle=False,
                               n_cache_reuse=0, fmax_loss=None, peak_normalize=False)
    mel, audio, name, mel_loss = ds[0]
    assert torch.equal(audio, torch.from_numpy(raw.astype(np.float32) / 32768.0))
    assert torch.equal(mel, matcha_mel.mel_spectrogram(audio[None], 1024, 80, 22050, 256, 1024, 0, 8000).squeeze())
    assert mel_loss.shape == mel.shape
    ds_crop = meldataset.MelDataset([str(wav)], 4096, 1024, 80, 256, 1024, 22050, 0, 8000, split=True,
                                    shuffle=False, n_cache_reuse=0, peak_normalize=False)
    mel_c, audio_c, _, _ = ds_crop[0]
    assert audio_c.shape == (4096,) and mel_c.shape == (80, 16)
    up = meldataset.MelDataset([str(wav)], 8192, 1024, 80, 256, 1024, 22050, 0, 8000, split=False, shuffle=False,
                               n_cache_reuse=0)  # upstream default: peak normalisation
    if meldataset.normalize is None:
        with pytest.raises(ImportError):
            up[0]
    else:
        assert float(up[0][1].abs().max()) == pytest.approx(0.95, abs=1e-4)


def test_meldataset_rejects_non_pcm16(tmp_path):
    wav = tmp_path / "f.wav"
    testing.write_wav(wav, 0.3, subtype="FLOAT")
    ds = meldataset.MelDataset([str(wav)], 4096, 1024, 80, 256, 1024, 22050, 0, 8000, peak_normalize=False)
    with pytest.raises(ValueError, match="16-bit"):
        ds[0]


# --------------------------------------------------------------------------------------------- checkpoints

def test_resume_point_needs_both_files(tmp_path):
    d = tmp_path / "checkpoints"
    d.mkdir()
    assert C.hifigan_resume_point(d) is None
    for name in ("g_00005000", "do_00005000", "g_00010000", "do_00002000x", "config.json"):
        (d / name).write_bytes(b"x")
    step, g, do = C.hifigan_resume_point(d)
    assert step == 5000 and g.name == "g_00005000" and do.name == "do_00005000"
    (d / "do_00010000").write_bytes(b"x")
    assert C.hifigan_resume_point(d)[0] == 10000


def test_prune_keeps_newest_discriminator_files(tmp_path):
    for s in (1000, 2000, 3000):
        (tmp_path / f"g_{s:08d}").write_bytes(b"g")
        (tmp_path / f"do_{s:08d}").write_bytes(b"d")
    assert VT.prune_do(tmp_path, 2) == ["do_00001000"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["do_00002000", "do_00003000", "g_00001000",
                                                          "g_00002000", "g_00003000"]
    assert VT.prune_do(tmp_path, 0) == []


class _Tiny(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lin = torch.nn.Linear(n, n)


def test_init_from_universal(tmp_path, monkeypatch):
    init = tmp_path / "universal_v1"
    init.mkdir()
    g_src, mpd_src, msd_src = _Tiny(3), _Tiny(4), _Tiny(5)
    torch.save({"generator": g_src.state_dict()}, str(init / "g_02500000"), _use_new_zipfile_serialization=False)
    with pytest.raises(C.RecipeError, match="sha256"):
        VT.init_from_universal(_Tiny(3), _Tiny(4), _Tiny(5), init, "cpu")
    monkeypatch.setitem(model_io.UNIVERSAL_SHA256, "g_02500000", C.sha256_file(init / "g_02500000"))
    g, mpd, msd = _Tiny(3), _Tiny(4), _Tiny(5)
    info = VT.init_from_universal(g, mpd, msd, init, "cpu")
    assert info["discriminator_init"] == "random" and torch.equal(g.lin.weight, g_src.lin.weight)
    with pytest.raises(C.RecipeError):
        VT.init_from_universal(g, mpd, msd, init, "cpu", allow_random_discriminators=False)
    optim = {"state": {}, "param_groups": [{"lr": 0.00015, "params": [0, 1]}]}
    torch.save({"mpd": mpd_src.state_dict(), "msd": msd_src.state_dict(), "optim_g": optim, "optim_d": optim,
                "steps": 2500000, "epoch": 2799}, str(init / "do_02500000"), _use_new_zipfile_serialization=False)
    (init / "do_02500000.source").write_text("source=google_drive\n", encoding="utf-8")
    info = VT.init_from_universal(g, mpd, msd, init, "cpu")
    assert info["discriminator_init"] == "universal_v1" and info["universal_steps"] == 2500000
    assert info["universal_epoch"] == 2799 and info["universal_lr"] == 0.00015
    assert info["init_do_source"] == "source=google_drive" and info["init_do_matches_hf_mirror"] is False
    assert torch.equal(msd.lin.weight, msd_src.lin.weight)
    with pytest.raises(C.RecipeError, match="from scratch"):
        VT.init_from_universal(g, mpd, msd, None, "cpu")
    # a discriminator file that needs full unpickling is trusted only if its hash is a known UNIVERSAL_V1 hash
    torch.save({"mpd": mpd_src.state_dict(), "msd": msd_src.state_dict(), "optim_g": optim, "optim_d": optim,
                "steps": 2500000, "epoch": 2799, "f": functools.partial(print, "x")}, str(init / "do_02500000"))
    with pytest.raises(C.RecipeError, match="refusing"):
        VT.init_from_universal(g, mpd, msd, init, "cpu")
    monkeypatch.setitem(model_io.UNIVERSAL_SHA256, "do_02500000", C.sha256_file(init / "do_02500000"))
    assert VT.init_from_universal(g, mpd, msd, init, "cpu")["init_do_matches_hf_mirror"] is True


def test_existing_discriminator_file_is_checked(monkeypatch, tmp_path):
    from recipes.vocoder_hifigan import download

    monkeypatch.setitem(download.SIZES, "do_02500000", 8)
    do = tmp_path / "do_02500000"
    do.write_bytes(b"1234567")  # partial
    with pytest.raises(C.RecipeError, match="bytes"):
        download.fetch_discriminator(tmp_path, use_drive=False)
    do.write_bytes(b"12345678")
    rec = download.fetch_discriminator(tmp_path, use_drive=False)
    assert rec["matches_hf_mirror_sha256"] is False and "warning" in rec and rec["source"] == "existing file"
    monkeypatch.setitem(download.UNIVERSAL_SHA256, "do_02500000", C.sha256_file(do))
    rec = download.fetch_discriminator(tmp_path, use_drive=False)
    assert rec["matches_hf_mirror_sha256"] is True and "warning" not in rec


def test_download_refuses_on_the_laptop(monkeypatch, tmp_path):
    from recipes.vocoder_hifigan import download

    monkeypatch.setattr(download.sys, "platform", "win32")
    with pytest.raises(C.RecipeError, match="cluster"):
        download.download(tmp_path)
    assert not any(tmp_path.iterdir())


# --------------------------------------------------------------------------------------------- training loop

def test_smoke_cli_cpu(tmp_path, monkeypatch, mel_fns):
    """`run.py smoke` end to end with the full-size V1 generator on CPU (2 steps, batch 2)."""
    from recipes.vocoder_hifigan import run as vrun

    testing.make_repo(tmp_path, n_train=3, n_val=2, seconds=0.45)
    init = tmp_path / "models" / "universal_v1"
    init.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"generator": Generator(model_io.load_config()).state_dict()}, str(init / "g_02500000"))
    monkeypatch.setitem(model_io.UNIVERSAL_SHA256, "g_02500000", C.sha256_file(init / "g_02500000"))
    monkeypatch.setattr(vrun, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(VT, "REPO_ROOT", tmp_path)  # relative audio paths in the manifests
    out = tmp_path / "experiments" / "smoke_voc_hifigan"
    rc = vrun.main(["smoke", "--out", str(out), "--steps", "2", "--minutes", "0.01", "--batch-size", "2",
                    "--num-workers", "0", "--device", "cpu", "--init-dir", str(init), "--val-items", "1"])
    assert rc == 0
    s = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
    assert s["status"] == "completed" and s["steps_done"] == 2 and s["compute_it_per_s"] > 0
    # one batch per epoch (2 items, drop_last): no within-epoch interval, so no steady-state step time
    assert s["steps_total"] == 2 and s["sec_per_step"] is None and s["epochs_timed"] == 0
    assert s["val_timed_direct"] == 2 and s["val_sec_per_item"] > 0  # step 0 and the final step
    assert s["batch_size"] == 2 and s["train_items_full"] == 3 and s["val_items_full"] == 2
    assert s["mel_identical"] == {"fmax_8000": True, "fmax_None": True}
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["kind"] == "smoke" and run["train_manifest"].endswith("feruza_train_2h.jsonl")
    # 0.6 s of audio requested: any two of the records (0.45 s, 0.55 s, 0.65 s) of the seeded sample
    assert run["train_items"] == 2 and run["val_items"] == 1 and run["config"]["batch_size"] == 2


def _universal_tiny(init: Path, monkeypatch) -> None:
    init.mkdir(parents=True)
    h = model_io.load_config(**TINY)
    torch.manual_seed(0)
    torch.save({"generator": Generator(h).state_dict()}, str(init / "g_02500000"))
    monkeypatch.setitem(model_io.UNIVERSAL_SHA256, "g_02500000", C.sha256_file(init / "g_02500000"))


def test_training_loop_cpu_resume_and_stop(tmp_path, monkeypatch, mel_fns):
    paths = testing.make_repo(tmp_path, n_train=3, n_val=2, seconds=0.4, absolute_audio=True)
    init = tmp_path / "models" / "universal_v1"
    _universal_tiny(init, monkeypatch)
    out = tmp_path / "experiments" / "voc_test"
    base = dict(out=out, train_manifest=paths["feruza_train"], val_manifest=paths["feruza_val"], init_dir=init,
                ckpt_every=2, val_every=2, summary_every=1, stdout_every=1, batch_size=2, num_workers=0,
                segment_size=4096, device="cpu", generator_overrides=TINY)
    steps_seen = []
    res = VT.train(VT.VocoderRun(max_steps=2, **base), on_step=steps_seen.append, install_signal_handler=False)
    assert res["status"] == "completed" and res["exit_code"] == 0 and res["steps"] == 2
    ck = out / "checkpoints"
    assert {p.name for p in ck.iterdir()} >= {"g_00000002", "do_00000002", "config.json"}
    state = torch.load(str(ck / "do_00000002"), weights_only=True)
    # one batch per epoch: step 2 is written inside epoch index 1, after one per-epoch decay
    assert state["steps"] == 2 and state["epoch"] == 1 and "scheduler_g" in state
    assert state["optim_g"]["param_groups"][0]["lr"] == pytest.approx(2e-4 * 0.999)
    assert [s["step"] for s in steps_seen] == [1, 2]
    metrics = [json.loads(x) for x in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [m["step"] for m in metrics if "val_mel_l1" in m] == [0, 2]
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed" and run["steps"] == 2 and run["peak_normalize"] is False
    assert run["init_info"]["discriminator_init"] == "random" and run["config"]["upsample_initial_channel"] == 32
    assert "salom" not in (out / "filelists.json").read_text(encoding="utf-8")

    # resume to 3 steps: continues from the g_/do_ pair, one more update
    res = VT.train(VT.VocoderRun(max_steps=3, **base), install_signal_handler=False)
    assert res["steps"] == 3 and (ck / "g_00000003").is_file()
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert [s["start_step"] for s in run["sessions"]] == [0, 2] and run["sessions"][1]["resumed"] is True

    # a stop request (SIGTERM) after the next update: checkpoint at that step, exit 143
    flag = {"stop": False}
    res = VT.train(VT.VocoderRun(max_steps=50, **base), stop_flag=lambda: flag["stop"],
                   on_step=lambda s: flag.update(stop=True), install_signal_handler=False)
    assert res["status"] == "interrupted" and res["exit_code"] == C.EXIT_TERMINATED and res["steps"] == 4
    assert C.hifigan_resume_point(ck)[0] == 4
    assert sorted(p.name for p in ck.glob("do_*")) == ["do_00000003", "do_00000004"]  # keep_do=2
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "interrupted" and run["sessions"][-1]["end_step"] == 4

    # the run's facts are checked on resume
    other = dict(base, batch_size=1)
    with pytest.raises(C.RecipeError, match="differs"):
        VT.train(VT.VocoderRun(max_steps=50, **other), install_signal_handler=False)
