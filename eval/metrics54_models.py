"""Model adapters of eval.metrics54: UTMOSv2 (fusion_stage3, 5 folds) and ECAPA speaker embeddings, fully offline.

Offline rules (`apply_offline_env`, called before any hub library is imported): HF_HUB_OFFLINE=1,
TRANSFORMERS_OFFLINE=1, DISABLE_SAFETENSORS_CONVERSION=1, HF_HUB_CACHE=models/metrics/hf_hub (the two UTMOSv2
backbones, eval.metrics54_download) and UTMOSV2_CHACHE=models/metrics/utmosv2 (sic, upstream's spelling); NUMBA
threads / cache default to 4 / .cache/numba. UTMOSv2's `create_model(pretrained=True)` (its HF / wget download)
and `git clone` paths are never reached.

UTMOSv2 (decisions U1-U3, eval/README.md section 7):
- the model is built ONCE with `utmosv2.create_model(pretrained=False, config="fusion_stage3", device="cpu")` (the
  backbones load from the hub cache); fold f is then loaded with `torch.load(fold{f}_s42_best_model.pth,
  map_location="cpu", weights_only=True)` + strict `load_state_dict`, exactly what `create_model(pretrained=True,
  checkpoint_path=...)` does, after the file's sha256 is checked against its pin. State dicts are swapped per fold.
- an item (fold, rep, id) is what `model.predict(data=wave, ...)` builds (`upstream_item`): `np.random.seed(seed)`,
  then `utmosv2.utils.get_dataset(cfg, InMemoryData(wave, "sarulab"), cfg.phase)[0]`: a 3 s SSL crop (48000,),
  2 frames x 4 mel spectrograms with inner mixup resized to (8, 3, 512, 512), and the domain one-hot (10,).
  `cfg` is `utmos_cfg()`: the fusion_stage3 module as a SimpleNamespace with `configure_execution` applied and
  `dataset.remove_silent_section = False` (U2). seed = `utmos_seed(fold, rep, id)` (U3), so a value never depends
  on order, resume or worker.
- forward (main process, batch 1, as upstream `_predict_impl`): `torch.no_grad()` + CUDA fp16 autocast (upstream
  `torch.cuda.amp.autocast()`; disabled on the CPU, so fp32 there), `model(x1[None], x2[None], d[None]).squeeze(1)`.
- `UtmosItems` is the DataLoader dataset (picklable: item tuples, lufs and the builder names as strings, so tests
  inject `eval.metrics54_testing:fake_item`); `worker_init` ignores SIGTERM (tools/cluster/README.md) and sets the
  torch thread count of a spawned worker.

ECAPA (decision S1): speechbrain/spkrec-ecapa-voxceleb @ 0f99f2d0 from models/metrics/ecapa: the hyperparams are
loaded with `pretrained_path` pointing at that folder (the Pretrainer is never called), `embedding_model.ckpt` is
loaded with `weights_only=True` (missing or unexpected keys refuse), and `EncoderClassifier.encode_batch(wave,
normalize=False)[0, 0]` (Fbank 80, sentence mean normalisation, ECAPA-TDNN; the `verify_batch` path) gives the
(192,) embedding in float64.

Module import is standard library + numpy only; torch, utmosv2, speechbrain are imported inside functions.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import json
import os
import signal
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from eval.common import REPO_ROOT, SR, EvalError, log

UTMOS_CONFIG = "fusion_stage3"
UTMOS_DATASET = "sarulab"
UTMOS_FOLDS = (0, 1, 2, 3, 4)
UTMOS_ITEM_BUILDER = "eval.metrics54_models:upstream_item"
UTMOS_CFG_BUILDER = "eval.metrics54_models:utmos_cfg"
UTMOS_SEED_RULE = "sha256('metrics54|utmosv2|fold{f}|rep{r}|{id}')[:8]"
HUB_CACHE = "models/metrics/hf_hub"
UTMOS_DIR = "models/metrics/utmosv2"
ECAPA_DIR = "models/metrics/ecapa"


def fold_file(fold: int) -> str:
    return f"fold{int(fold)}_s42_best_model.pth"


def resolve_ref(ref: str) -> Any:
    """`"package.module:attr"` -> the attribute (functions are passed to spawned workers by name)."""
    mod, _, attr = str(ref).partition(":")
    if not mod or not attr:
        raise ValueError(f"expected 'module:attribute', got {ref!r}")
    return getattr(importlib.import_module(mod), attr)


# --------------------------------------------------------------------------------------------- environment

def apply_offline_env(root: Path = REPO_ROOT) -> dict[str, str]:
    """Force the offline hub settings and our caches (see the module docstring); returns what was set."""
    root = Path(root)
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DISABLE_SAFETENSORS_CONVERSION": "1",
           "HF_HUB_CACHE": str(root / HUB_CACHE), "UTMOSV2_CHACHE": str(root / UTMOS_DIR)}
    os.environ.update(env)
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(root / ".cache" / "numba"))
    return env


def check_hub_constants(root: Path = REPO_ROOT) -> None:
    """huggingface_hub reads its cache and offline settings at import: refuse if it was imported with others."""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return
    want = (Path(root) / HUB_CACHE).resolve()
    if Path(getattr(constants, "HF_HUB_CACHE", "")).resolve() != want or not getattr(constants, "HF_HUB_OFFLINE", 0):
        raise EvalError(f"huggingface_hub was imported before eval.metrics54 set HF_HUB_CACHE={want} and "
                        "HF_HUB_OFFLINE=1; start a fresh process")


def utmosv2_commit() -> str | None:
    """The git commit utmosv2 was installed from (its dist-info direct_url.json), or None."""
    from importlib import metadata

    try:
        raw = metadata.distribution("utmosv2").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    return ((json.loads(raw).get("vcs_info") or {}).get("commit_id")) or None


def _versions(mods: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in mods:
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception:  # noqa: BLE001 - a version that cannot be read is recorded as missing
            out[m] = None
    return out


def _torch_flags() -> dict[str, Any]:
    import torch

    return {"cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "cuda_build": torch.version.cuda}


# --------------------------------------------------------------------------------------------- UTMOSv2 items

def utmos_seed(fold: int, rep: int, uid: str) -> int:
    """Per-item crop seed (U3): int(sha256(f"metrics54|utmosv2|fold{fold}|rep{rep}|{uid}")[:8], 16)."""
    return int(hashlib.sha256(f"metrics54|utmosv2|fold{int(fold)}|rep{int(rep)}|{uid}".encode("utf-8"))
               .hexdigest()[:8], 16)


_CFG: Any = None


def utmos_cfg() -> Any:
    """The fusion_stage3 config as `create_model` builds it, with remove_silent_section False (cached per process;
    the upstream cfg holds the torchvision.transforms module and cannot be pickled, so each worker builds its own)."""
    global _CFG
    if _CFG is None:
        from utmosv2._settings import configure_execution

        mod = importlib.import_module(f"utmosv2.config.{UTMOS_CONFIG}")
        cfg = SimpleNamespace(**{k: v for k, v in mod.__dict__.items() if not k.startswith("__")})
        configure_execution(cfg)                       # phase "prediction", data_config None
        cfg.dataset.remove_silent_section = False      # U2
        _CFG = cfg
    return _CFG


def upstream_item(cfg: Any, wave: np.ndarray, seed: int, remove_silent_section: bool = False) -> tuple[Any, Any, Any]:
    """(x1 (48000,), x2 (8, 3, 512, 512), d (10,)) exactly as `predict(data=wave)` builds them after
    `np.random.seed(seed)` (the crops and the mixup weights come from the global numpy stream).

    The upstream dataset reads `cfg.dataset.remove_silent_section` lazily in `__getitem__`; the flag is set for the
    duration of `ds[0]` only (True is used by the smoke to measure what the heuristic would change) and is always
    False (U2) afterwards. Note that upstream `predict(remove_silent_section=...)` at cc2700db restores the flag
    BEFORE its DataLoader reads the items, so there the argument has no effect unless the namespace already held
    True; the smoke records both comparisons."""
    from utmosv2.dataset._schema import InMemoryData
    from utmosv2.utils import get_dataset

    cfg.dataset.remove_silent_section = bool(remove_silent_section)
    try:
        np.random.seed(int(seed))
        data = InMemoryData(data=np.asarray(wave).astype(np.float32, copy=False), dataset_name=UTMOS_DATASET)
        ds = get_dataset(cfg, data, cfg.phase)
        x1, x2, d, _ = ds[0]
    finally:
        cfg.dataset.remove_silent_section = False      # U2, also if a predict() call changed the shared namespace
    return x1, x2, d


class UtmosItems:
    """Map-style dataset of UTMOS items (fold, rep, id, wav path, seed); picklable for spawned workers."""

    def __init__(self, items: Sequence[tuple[int, int, str, str, int]], lufs: float | None,
                 builder: str = UTMOS_ITEM_BUILDER, cfg_builder: str = UTMOS_CFG_BUILDER):
        self.items = tuple((int(f), int(r), str(u), str(p), int(s)) for f, r, u, p, s in items)
        self.lufs = lufs
        self.builder = builder
        self.cfg_builder = cfg_builder

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> tuple[Any, Any, Any, int]:
        from eval.audio import load_clip

        _fold, _rep, uid, path, seed = self.items[k]
        clip = load_clip(Path(path), uid, lufs=self.lufs, pad=False)
        if clip.failure or clip.wave is None:
            raise EvalError(f"{uid}: the wav became unusable during the run ({clip.failure})")
        cfg = resolve_ref(self.cfg_builder)()
        x1, x2, d = resolve_ref(self.builder)(cfg, clip.wave, seed)
        return x1, x2, d, int(k)


def worker_init(worker_id: int, threads: int = 2) -> None:
    """DataLoader worker_init_fn: ignore SIGTERM (the main process saves and stops), set torch threads."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    import torch

    torch.set_num_threads(max(1, int(threads)))


def make_worker_init(threads: int) -> Any:
    return functools.partial(worker_init, threads=int(threads))


# --------------------------------------------------------------------------------------------- UTMOSv2 scorer

class UtmosScorer:
    """One UTMOSv2 model whose fold weights are swapped in place (`load_fold`); `forward` scores one item."""

    def __init__(self, model: Any, device: Any, folds: Sequence[int], records: dict[str, Any], *, root: Path,
                 verify: bool, commit: str | None, versions: dict[str, Any], build_s: float):
        self.model = model
        self.device = device
        self.folds = tuple(int(f) for f in folds)
        self.records = records
        self.root = Path(root)
        self.verify = verify
        self.commit = commit
        self.versions = versions
        self.current_fold: int | None = None
        self._info: dict[str, Any] = {"build_s": round(build_s, 2), "fold_load_s": {}}

    def effective_precision(self) -> str:
        return "fp16_autocast" if getattr(self.device, "type", str(self.device)) == "cuda" else "fp32"

    def identity(self) -> dict[str, Any]:
        from eval.metrics54_download import PINS

        pin = PINS["utmosv2"]
        return {"utmosv2_commit": self.commit, "weights_revision": pin["revision"],
                "fold_sha256": {str(f): pin["sha256"][fold_file(f)] for f in self.folds},
                "backbones": self.records.get("backbones"), "device_type": getattr(self.device, "type", "cpu"),
                "effective_precision": self.effective_precision(), **self.versions}

    def info(self) -> dict[str, Any]:
        out = dict(self._info)
        with contextlib.suppress(Exception):
            out["parameters"] = int(sum(p.numel() for p in self.model.parameters()))
            out.update(_torch_flags())
        out["config"] = UTMOS_CONFIG
        return out

    def load_fold(self, fold: int) -> None:
        import torch

        from eval.metrics54_download import verify_file

        fold = int(fold)
        if fold == self.current_fold:
            return
        if fold not in self.folds:
            raise EvalError(f"fold {fold} is not one of the configured folds {self.folds}")
        t0 = time.time()
        fname = fold_file(fold)
        verify_file("utmosv2", fname, self.root, self.verify)          # sha256 against the pin BEFORE loading
        sd = torch.load(self.root / UTMOS_DIR / fname, map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)                                 # strict: every parameter and buffer
        del sd
        self.model.eval().to(self.device)
        self.current_fold = fold
        self._info["fold_load_s"][str(fold)] = round(time.time() - t0, 2)
        log(f"metrics54 utmos: fold {fold} loaded ({fname})")

    def forward(self, x1: Any, x2: Any, d: Any) -> float:
        import torch

        if self.current_fold is None:
            raise EvalError("UtmosScorer.forward before load_fold")
        dev = self.device
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=getattr(dev, "type", "cpu") == "cuda"):
            out = self.model(x1[None].to(dev), x2[None].to(dev), d[None].to(dev)).squeeze(1)
        return float(out[0])

    # -- smoke helpers (upstream reference paths)
    def upstream_predict(self, wave: np.ndarray, seed: int, remove_silent_section: bool = False) -> float:
        """Upstream `predict(data=wave)` of the loaded fold right after `np.random.seed(seed)` (fidelity check)."""
        np.random.seed(int(seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = self.model.predict(data=np.asarray(wave, dtype=np.float32), sr=SR, num_repetitions=1,
                                      batch_size=1, num_workers=0, remove_silent_section=remove_silent_section,
                                      predict_dataset=UTMOS_DATASET, device=self.device, verbose=False)
        return float(np.asarray(pred).reshape(-1)[0])

    def silent_removed_share(self, wave: np.ndarray) -> float:
        """Share of samples upstream's `remove_silent_section` would drop from `wave`."""
        from utmosv2.preprocess._preprocess import remove_silent_section

        y = remove_silent_section(np.asarray(wave, dtype=np.float32))
        return 1.0 - len(y) / max(1, len(wave))

    def close(self) -> None:
        import torch

        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_utmos(device: str | None = None, folds: Sequence[int] = UTMOS_FOLDS, verify: bool = True,
               root: Path = REPO_ROOT) -> UtmosScorer:
    """Build UTMOSv2 offline from the pinned downloads (see the module docstring); no fold is loaded yet."""
    from eval.metrics54_download import CODE_PINS, verify_records

    root = Path(root)
    apply_offline_env(root)
    folds = tuple(sorted({int(f) for f in folds}))
    records = verify_records(["utmosv2"], verify=False, root=root, files={"utmosv2": [fold_file(f) for f in folds]})
    records.update(verify_records(["backbones"], verify=verify, root=root))
    commit = utmosv2_commit()
    if commit != CODE_PINS["utmosv2_commit"]:
        raise EvalError(f"utmosv2 is installed from {commit}, pinned {CODE_PINS['utmosv2_commit']} "
                        "(envs/metrics/setup_env.sh)")
    from eval.judges import deterministic, pick_device

    dev = pick_device(device)
    deterministic()
    import huggingface_hub  # noqa: F401 - imported here so that check_hub_constants sees the final constants
    import utmosv2

    check_hub_constants(root)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = utmosv2.create_model(pretrained=False, config=UTMOS_CONFIG, device="cpu")
    build_s = time.time() - t0
    versions = _versions(("torch", "torchvision", "timm", "librosa", "numba", "transformers"))
    log(f"metrics54 utmos: {UTMOS_CONFIG} built in {build_s:.1f} s on CPU; folds {list(folds)} on {dev}")
    return UtmosScorer(model, dev, folds, records, root=root, verify=verify, commit=commit, versions=versions,
                       build_s=build_s)


# --------------------------------------------------------------------------------------------- ECAPA

class EcapaEncoder:
    """`embed(wave)` -> (192,) float64 ECAPA embedding (encode_batch, normalize=False)."""

    def __init__(self, enc: Any, device: Any, record: dict[str, Any], versions: dict[str, Any], load_s: float):
        self.enc = enc
        self.device = device
        self.record = record
        self.versions = versions
        self._info: dict[str, Any] = {"load_s": round(load_s, 2)}

    def effective_precision(self) -> str:
        """fp32; on CUDA with PyTorch's default `cudnn.allow_tf32 = True` the ECAPA-TDNN convolutions may run in
        TF32 on Ampere GPUs (A100), which is recorded as such (and so is a TF32 matmul setting)."""
        if getattr(self.device, "type", "cpu") != "cuda":
            return "fp32"
        import torch

        tf32 = [name for name, on in (("cudnn", torch.backends.cudnn.allow_tf32),
                                      ("matmul", torch.backends.cuda.matmul.allow_tf32)) if on]
        return "fp32" + "".join(f"_{n}_tf32" for n in tf32)

    def identity(self) -> dict[str, Any]:
        sha = self.record.get("sha256") or {}
        return {"repo": self.record.get("repo"), "revision": self.record.get("revision"),
                "embedding_model_sha256": sha.get("embedding_model.ckpt"),
                "hyperparams_sha256": sha.get("hyperparams.yaml"), "device_type": getattr(self.device, "type", "cpu"),
                "effective_precision": self.effective_precision(), **self.versions}

    def info(self) -> dict[str, Any]:
        out = dict(self._info)
        with contextlib.suppress(Exception):
            out["parameters"] = int(sum(p.numel() for p in self.enc.mods["embedding_model"].parameters()))
            out.update(_torch_flags())
        return out

    def embed(self, wave: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))[None]
        with torch.no_grad():
            e = self.enc.encode_batch(x, normalize=False)
        return e[0, 0].detach().to("cpu", torch.float64).numpy()

    def close(self) -> None:
        import torch

        self.enc = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_ecapa(device: str | None = None, verify: bool = True, root: Path = REPO_ROOT,
               model_dir: Path | None = None) -> EcapaEncoder:
    """ECAPA from models/metrics/ecapa (pins checked; nothing fetched); see the module docstring."""
    from eval.metrics54_download import verify_records

    root = Path(root)
    apply_offline_env(root)
    record = verify_records(["ecapa"], verify=verify, root=root)["ecapa"]
    import torch
    from hyperpyyaml import load_hyperpyyaml
    from speechbrain.inference.classifiers import EncoderClassifier

    from eval.judges import deterministic, pick_device

    d = Path(model_dir) if model_dir is not None else root / ECAPA_DIR
    dev = pick_device(device)
    deterministic()
    t0 = time.time()
    with open(d / "hyperparams.yaml", encoding="utf-8") as f:
        hp = load_hyperpyyaml(f, overrides={"pretrained_path": str(d)})    # the Pretrainer is never called
    sd = torch.load(d / "embedding_model.ckpt", map_location="cpu", weights_only=True)
    res = hp["embedding_model"].load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise EvalError(f"{d}/embedding_model.ckpt: {len(res.missing_keys)} missing and {len(res.unexpected_keys)} "
                        "unexpected keys for the ECAPA-TDNN of hyperparams.yaml")
    enc = EncoderClassifier(modules=hp["modules"], hparams=hp, run_opts={"device": str(dev)}, freeze_params=True)
    enc.mods.eval()
    versions = _versions(("speechbrain", "torch"))
    log(f"metrics54 ecapa: {record.get('repo')}@{str(record.get('revision'))[:12]} on {dev}")
    return EcapaEncoder(enc, dev, record, versions, time.time() - t0)
