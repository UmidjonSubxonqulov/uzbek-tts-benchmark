"""eval.metrics54_models: the UTMOSv2 scorer with a fake `utmosv2` package (pins before torch.load, strict loads,
one build with state dicts swapped per fold), the offline environment, the picklable item dataset, and (where
speechbrain / utmosv2 are installed, i.e. envs/metrics) the real ECAPA loader and UTMOSv2 items.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import signal
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import huggingface_hub  # noqa: E402,F401 - imported with the normal environment before any test changes it
import torch  # noqa: E402

from eval import metrics54_download as DL  # noqa: E402
from eval import metrics54_models as MM  # noqa: E402
from eval.common import EvalError  # noqa: E402

OFFLINE_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DISABLE_SAFETENSORS_CONVERSION", "HF_HUB_CACHE",
                "UTMOSV2_CHACHE", "NUMBA_NUM_THREADS", "NUMBA_CACHE_DIR")


@pytest.fixture()
def env(monkeypatch):
    for k in OFFLINE_KEYS:
        monkeypatch.setenv(k, "before")
    return monkeypatch


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 1)

    def forward(self, x1, x2, d):
        return self.lin(x1.float())


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fold_sd(k: int) -> dict:
    g = torch.Generator().manual_seed(k)
    return {"lin.weight": torch.randn(1, 3, generator=g), "lin.bias": torch.randn(1, generator=g)}


@pytest.fixture()
def utmos_root(tmp_path, env):
    d = tmp_path / MM.UTMOS_DIR
    d.mkdir(parents=True)
    files = {}
    for k in (0, 1):
        p = d / MM.fold_file(k)
        torch.save(_fold_sd(k), p)
        files[p.name] = {"sha256": _sha(p), "size": p.stat().st_size}
    pin = dict(DL.PINS["utmosv2"], sha256={k: v["sha256"] for k, v in files.items()})
    env.setitem(DL.PINS, "utmosv2", pin)
    (d / "download.json").write_text(json.dumps({"repo": pin["repo"], "revision": pin["revision"], "files": files}))
    cache = tmp_path / "models/metrics/hf_hub"
    rev = "a" * 40
    snap = DL.repo_cache_dir(cache, "org/ssl") / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_bytes(b"{}")
    (DL.repo_cache_dir(cache, "org/ssl") / "refs").mkdir()
    (DL.repo_cache_dir(cache, "org/ssl") / "refs" / "main").write_text(rev)
    bsha = {"config.json": _sha(snap / "config.json")}
    env.setitem(DL.PINS, "backbones", {"cache_dir": "models/metrics/hf_hub",
                                       "repos": {"org/ssl": {"revision": rev, "license": "x", "sha256": bsha}}})
    (cache / DL.BACKBONES_RECORD).write_text(json.dumps(
        {"repos": {"org/ssl": {"revision": rev, "files": {"config.json": {"sha256": bsha["config.json"]}}}}}))
    calls: list = []
    fake = types.ModuleType("utmosv2")

    def create_model(pretrained=True, config="fusion_stage3", fold=0, checkpoint_path=None, seed=42, device="auto"):
        calls.append({"pretrained": pretrained, "config": config, "device": device,
                      "checkpoint_path": checkpoint_path})
        return Tiny()

    fake.create_model = create_model
    env.setitem(sys.modules, "utmosv2", fake)
    env.setattr(MM, "utmosv2_commit", lambda: DL.CODE_PINS["utmosv2_commit"])
    env.setattr(MM, "check_hub_constants", lambda root=None: None)
    env.setattr(MM, "_versions", lambda mods: {"torch": torch.__version__})
    loads: list = []
    real_load = torch.load

    def spy_load(*a, **kw):
        loads.append(kw)
        return real_load(*a, **kw)

    env.setattr(torch, "load", spy_load)
    return {"root": tmp_path, "dir": d, "calls": calls, "loads": loads}


def test_utmos_scorer_builds_once_verifies_pins_and_swaps_folds(utmos_root):
    s = MM.load_utmos(device="cpu", folds=(0, 1), verify=True, root=utmos_root["root"])
    assert utmos_root["calls"] == [{"pretrained": False, "config": "fusion_stage3", "device": "cpu",
                                    "checkpoint_path": None}]
    assert s.effective_precision() == "fp32"
    ident = s.identity()
    assert ident["device_type"] == "cpu" and ident["effective_precision"] == "fp32"
    assert ident["fold_sha256"] == {"0": DL.PINS["utmosv2"]["sha256"][MM.fold_file(0)],
                                    "1": DL.PINS["utmosv2"]["sha256"][MM.fold_file(1)]}
    assert ident["utmosv2_commit"] == DL.CODE_PINS["utmosv2_commit"] and "org/ssl" in ident["backbones"]
    assert utmos_root["loads"] == []                       # no fold is loaded at build time
    model = s.model
    s.load_fold(0)
    assert utmos_root["loads"] == [{"map_location": "cpu", "weights_only": True}]
    assert torch.equal(s.model.lin.weight, _fold_sd(0)["lin.weight"])
    x1 = torch.tensor([1.0, 2.0, 3.0])
    want = float((_fold_sd(0)["lin.weight"] @ x1 + _fold_sd(0)["lin.bias"])[0])
    assert s.forward(x1, torch.zeros(1), torch.zeros(1)) == pytest.approx(want, abs=1e-6)
    s.load_fold(1)
    s.load_fold(1)                                         # same fold: nothing reloaded
    assert s.model is model and len(utmos_root["loads"]) == 2
    assert torch.equal(s.model.lin.weight, _fold_sd(1)["lin.weight"])
    assert len(utmos_root["calls"]) == 1 and set(s.info()["fold_load_s"]) == {"0", "1"}
    with pytest.raises(EvalError, match="configured folds"):
        s.load_fold(3)
    (utmos_root["dir"] / MM.fold_file(0)).write_bytes(b"tampered")
    with pytest.raises(EvalError, match="pinned"):
        s.load_fold(0)
    assert len(utmos_root["loads"]) == 2                   # refused before torch.load


def test_utmos_fold_load_is_strict(utmos_root):
    p = utmos_root["dir"] / MM.fold_file(1)
    torch.save({**_fold_sd(1), "extra.weight": torch.zeros(1)}, p)
    DL.PINS["utmosv2"]["sha256"][p.name] = _sha(p)
    rec = json.loads((utmos_root["dir"] / "download.json").read_text())
    rec["files"][p.name]["sha256"] = _sha(p)
    (utmos_root["dir"] / "download.json").write_text(json.dumps(rec))
    s = MM.load_utmos(device="cpu", folds=(0, 1), verify=True, root=utmos_root["root"])
    with pytest.raises(RuntimeError, match="Unexpected key"):
        s.load_fold(1)


def test_load_utmos_refuses_another_utmosv2_commit(utmos_root, monkeypatch):
    monkeypatch.setattr(MM, "utmosv2_commit", lambda: "0" * 40)
    with pytest.raises(EvalError, match="pinned"):
        MM.load_utmos(device="cpu", folds=(0,), root=utmos_root["root"])


def test_offline_environment_and_hub_constants(env, tmp_path, monkeypatch):
    got = MM.apply_offline_env(tmp_path)
    import os

    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"
    assert Path(os.environ["HF_HUB_CACHE"]) == tmp_path / "models/metrics/hf_hub"
    assert Path(os.environ["UTMOSV2_CHACHE"]) == tmp_path / "models/metrics/utmosv2"
    assert os.environ["NUMBA_NUM_THREADS"] == "before"     # setdefault only
    assert set(got) == {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DISABLE_SAFETENSORS_CONVERSION", "HF_HUB_CACHE",
                        "UTMOSV2_CHACHE"}
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants",
                        SimpleNamespace(HF_HUB_CACHE=str(tmp_path / "elsewhere"), HF_HUB_OFFLINE=True))
    with pytest.raises(EvalError, match="imported before"):
        MM.check_hub_constants(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants",
                        SimpleNamespace(HF_HUB_CACHE=str(tmp_path / "models/metrics/hf_hub"), HF_HUB_OFFLINE=True))
    MM.check_hub_constants(tmp_path)


def test_items_pickle_and_worker_init(tmp_path):
    import soundfile as sf

    sf.write(str(tmp_path / "a.wav"), (0.1 * np.ones(4000)).astype(np.float32), 16000, subtype="PCM_16")
    items = [(0, 0, "a", str(tmp_path / "a.wav"), MM.utmos_seed(0, 0, "a"))]
    ds = MM.UtmosItems(items, None, builder="eval.metrics54_testing:fake_item",
                       cfg_builder="eval.metrics54_testing:fake_cfg")
    ds2 = pickle.loads(pickle.dumps(ds))
    assert ds2.items == ds.items and len(ds2) == 1
    x1, _x2, _d, k = ds2[0]
    assert k == 0 and x1[0] == MM.utmos_seed(0, 0, "a") and x1[1] == 4000
    prev_handler, prev_threads = signal.getsignal(signal.SIGTERM), torch.get_num_threads()
    try:
        MM.make_worker_init(1)(0)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN and torch.get_num_threads() == 1
    finally:
        signal.signal(signal.SIGTERM, prev_handler)
        torch.set_num_threads(prev_threads)
    (tmp_path / "a.wav").write_bytes(b"not audio")
    with pytest.raises(EvalError, match="unusable"):
        ds[0]


TINY_ECAPA = """\
n_mels: 80
pretrained_path: placeholder
compute_features: !new:speechbrain.lobes.features.Fbank
    n_mels: !ref <n_mels>
mean_var_norm: !new:speechbrain.processing.features.InputNormalization
    norm_type: sentence
    std_norm: False
embedding_model: !new:speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN
    input_size: !ref <n_mels>
    channels: [8, 8, 8, 8, 24]
    kernel_sizes: [5, 3, 3, 3, 1]
    dilations: [1, 2, 3, 4, 1]
    attention_channels: 4
    lin_neurons: 16
classifier: !new:speechbrain.lobes.models.ECAPA_TDNN.Classifier
    input_size: 16
    out_neurons: 3
modules:
    compute_features: !ref <compute_features>
    mean_var_norm: !ref <mean_var_norm>
    embedding_model: !ref <embedding_model>
    classifier: !ref <classifier>
"""


def _ecapa_dir(root: Path, monkeypatch, sd_edit=None) -> Path:
    from hyperpyyaml import load_hyperpyyaml

    d = root / MM.ECAPA_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "hyperparams.yaml").write_text(TINY_ECAPA, encoding="utf-8")
    torch.manual_seed(0)
    hp = load_hyperpyyaml(TINY_ECAPA)
    sd = hp["embedding_model"].state_dict()
    if sd_edit:
        sd = sd_edit(dict(sd))
    torch.save(sd, d / "embedding_model.ckpt")
    files = {f: {"sha256": _sha(d / f)} for f in ("hyperparams.yaml", "embedding_model.ckpt")}
    pin = dict(DL.PINS["ecapa"], sha256={k: v["sha256"] for k, v in files.items()})
    monkeypatch.setitem(DL.PINS, "ecapa", pin)
    (d / "download.json").write_text(json.dumps({"repo": pin["repo"], "revision": pin["revision"], "files": files}))
    return d


def test_ecapa_loader_with_a_tiny_model(tmp_path, env):
    pytest.importorskip("speechbrain")
    pytest.importorskip("hyperpyyaml")
    _ecapa_dir(tmp_path, env)
    enc = MM.load_ecapa(device="cpu", verify=True, root=tmp_path)
    rng = np.random.default_rng(0)
    w = (0.1 * rng.standard_normal(16000)).astype(np.float32)
    e1, e2 = enc.embed(w), enc.embed(w)
    assert e1.shape == (16,) and e1.dtype == np.float64 and np.array_equal(e1, e2)
    ident = enc.identity()
    assert ident["effective_precision"] == "fp32" and ident["device_type"] == "cpu"
    assert ident["embedding_model_sha256"] == DL.PINS["ecapa"]["sha256"]["embedding_model.ckpt"]
    enc.close()
    for edit in (lambda sd: {**sd, "extra.weight": torch.zeros(1)},
                 lambda sd: {k: v for i, (k, v) in enumerate(sd.items()) if i > 0}):
        _ecapa_dir(tmp_path / f"e{id(edit)}", env, edit)
        with pytest.raises(EvalError, match="missing and"):
            MM.load_ecapa(device="cpu", verify=True, root=tmp_path / f"e{id(edit)}")


def test_real_utmosv2_items():
    pytest.importorskip("utmosv2")
    pytest.importorskip("librosa")
    pytest.importorskip("torchvision")
    cfg = MM.utmos_cfg()
    assert cfg.dataset.remove_silent_section is False and cfg.phase == "prediction"
    rng = np.random.default_rng(0)
    wave = (0.1 * rng.standard_normal(2 * 16000)).astype(np.float32)
    x1, x2, d = MM.upstream_item(cfg, wave, 1234)
    assert tuple(x1.shape) == (48000,) and tuple(x2.shape) == (8, 3, 512, 512) and tuple(d.shape) == (10,)
    y1, y2, e = MM.upstream_item(cfg, wave, 1234)
    assert torch.equal(x1, y1) and torch.equal(x2, y2) and torch.equal(d, e)
    z1, _z2, _ = MM.upstream_item(cfg, wave, 4321)
    assert not torch.equal(x1, z1)
    assert int(torch.argmax(d)) == 1                       # the "sarulab" domain
    MM.upstream_item(cfg, wave, 1234, remove_silent_section=True)
    assert cfg.dataset.remove_silent_section is False      # U2 again after a True item
    ds = MM.UtmosItems([(0, 0, "a", "x.wav", 1)], None)
    assert pickle.loads(pickle.dumps(ds)).builder == MM.UTMOS_ITEM_BUILDER
