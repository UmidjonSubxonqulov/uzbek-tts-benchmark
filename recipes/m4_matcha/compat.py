"""Make the pinned Matcha-TTS checkout usable in our process (research notes section 0).

- `matcha_root()`: the source checkout at commit 289ef51 (`$MATCHA_ROOT`, else `envs/matcha/src/Matcha-TTS`).
  Training needs the checkout because the PyPI sdist/wheels lack `configs/` (notes #2).
- `install_text_stub()`: registers `recipes.m4_matcha.tokens` as `matcha.text` before any Matcha data module is
  imported (notes #3: the real `matcha.text` builds an espeak backend at import time), then rebinds and verifies
  the module-level names that `matcha.data.text_mel_datamodule` / `matcha.cli` bound at their import.
- `install_mas(impl)`: the compiled Cython MAS if importable, else the exact numpy port (`recipes.m4_matcha.mas`).
  It registers a `matcha.utils.monotonic_align.core` module before `matcha.utils.monotonic_align` is imported.
- `torch_load_trusted()`: our own Lightning checkpoints pickle DictConfig / functools.partial hyper-parameters, so
  they need `weights_only=False` on torch >= 2.6 (notes #5). Only for files this benchmark wrote itself.

Nothing here is imported by Matcha; Matcha source files are never modified.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

from recipes.m4_matcha import tokens as _tokens
from recipes.m4_matcha.common import MATCHA_COMMIT, MATCHA_VERSION, REPO_ROOT, RecipeError, log

DEFAULT_MATCHA_ROOT = REPO_ROOT / "envs" / "matcha" / "src" / "Matcha-TTS"
_BOUND_TEXT_NAMES = {
    "matcha.data.text_mel_datamodule": ("text_to_sequence",),
    "matcha.cli": ("text_to_sequence", "sequence_to_text"),
}
_state: dict[str, Any] = {}


def matcha_root(explicit: str | os.PathLike | None = None) -> Path | None:
    """The Matcha source checkout (`.project-root` + `matcha/VERSION` + `configs/`), or None."""
    cands = [explicit, os.environ.get("MATCHA_ROOT"), DEFAULT_MATCHA_ROOT]
    for c in cands:
        if not c:
            continue
        p = Path(c).resolve()
        if (p / ".project-root").is_file() and (p / "matcha" / "VERSION").is_file() and (p / "configs").is_dir():
            return p
    try:  # an editable install or a .pth entry pointing at the checkout
        spec = importlib.util.find_spec("matcha")
    except (ImportError, ValueError):
        spec = None
    if spec and spec.origin:
        p = Path(spec.origin).resolve().parents[1]
        if (p / ".project-root").is_file() and (p / "configs").is_dir():
            return p
    return None


def checkout_info(root: Path) -> dict[str, Any]:
    version = (root / "matcha" / "VERSION").read_text(encoding="utf-8").strip()
    marker = root / "UZTTS_COMMIT"  # written by setup_env.sh after verifying the per-file sha256 list
    commit = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    return {"matcha_root": str(root), "matcha_version": version, "matcha_commit": commit,
            "matcha_commit_expected": MATCHA_COMMIT, "matcha_commit_verified": commit == MATCHA_COMMIT}


def ensure_matcha_importable(root: Path | None = None) -> Path:
    root = root or matcha_root()
    if root is None:
        raise RecipeError("Matcha-TTS checkout not found: set MATCHA_ROOT or run recipes/m4_matcha/setup_env.sh "
                          f"(expected {DEFAULT_MATCHA_ROOT})")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module("matcha")
    found = Path(mod.__file__).resolve().parents[1] if getattr(mod, "__file__", None) else None
    if found is not None and found != root:
        raise RecipeError(f"`import matcha` resolves to {found}, expected the pinned checkout {root}")
    version = (root / "matcha" / "VERSION").read_text(encoding="utf-8").strip()
    if version != MATCHA_VERSION:
        raise RecipeError(f"Matcha checkout {root} has VERSION {version}, expected {MATCHA_VERSION}")
    return root


def install_text_stub() -> types.ModuleType:
    """Register our token mapping as `matcha.text` and rebind names already bound by imported Matcha modules."""
    existing = sys.modules.get("matcha.text")
    if existing is not None and not _tokens.is_stub(existing):
        log("WARNING: the real matcha.text was imported before the stub; rebinding module-level names")
    stub = existing if (existing is not None and _tokens.is_stub(existing)) else _tokens.make_stub_module()
    sys.modules["matcha.text"] = stub
    parent = sys.modules.get("matcha")
    if parent is not None:
        parent.text = stub
    rebind_text_names()
    return stub


def rebind_text_names() -> None:
    """`from matcha.text import text_to_sequence` copies the function into the importing module; replace those
    copies too, so the patch takes effect where the name is actually looked up."""
    for modname, names in _BOUND_TEXT_NAMES.items():
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        for name in names:
            if hasattr(mod, name):
                setattr(mod, name, getattr(_tokens, name))


def check_text_binding() -> None:
    for modname, names in _BOUND_TEXT_NAMES.items():
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        for name in names:
            if hasattr(mod, name) and getattr(mod, name) is not getattr(_tokens, name):
                raise RecipeError(f"{modname}.{name} is not the benchmark token mapping")


def install_mas(impl: str = "auto") -> str:
    """Choose the MAS implementation before `matcha.utils.monotonic_align` is imported. Returns "cython"/"numpy".

    `auto`: the compiled extension if it imports, else the numpy port (identical results, slower; logged).
    """
    if impl not in ("auto", "cython", "numpy"):
        raise RecipeError(f"mas must be auto|cython|numpy, got {impl!r}")
    if "mas_impl" in _state:
        if impl != "auto" and _state["mas_impl"] != impl:
            raise RecipeError(f"MAS already installed as {_state['mas_impl']}, cannot switch to {impl}")
        return _state["mas_impl"]
    if "matcha.utils.monotonic_align" in sys.modules and impl == "numpy":
        raise RecipeError("matcha.utils.monotonic_align was imported before install_mas('numpy')")
    chosen = None
    if impl in ("auto", "cython"):
        try:
            importlib.import_module("matcha.utils.monotonic_align.core")
            chosen = "cython"
        except ImportError as e:
            if impl == "cython":
                raise RecipeError(f"compiled monotonic_align extension not importable: {e}") from e
            log(f"WARNING: compiled monotonic_align not importable ({e}); using the exact numpy port (slower)")
    if chosen is None:
        from recipes.m4_matcha import mas

        core = types.ModuleType("matcha.utils.monotonic_align.core",
                                doc="uzbek-tts-benchmark: numpy port of the Cython MAS (recipes.m4_matcha.mas)")
        core.maximum_path_c = mas.maximum_path_numpy
        core.UZTTS_NUMPY_MAS = True
        sys.modules["matcha.utils.monotonic_align.core"] = core
        chosen = "numpy"
    _state["mas_impl"] = chosen
    return chosen


def prepare_matcha(mas: str = "auto", root: Path | None = None) -> dict[str, Any]:
    """Everything needed before importing Matcha modules: path, `matcha.text` stub, MAS. Idempotent."""
    root = ensure_matcha_importable(root)
    install_text_stub()
    mas_impl = install_mas(mas)
    return {**checkout_info(root), "mas_impl": mas_impl}


def torch_load_trusted(path: str | os.PathLike, map_location: Any = "cpu") -> Any:
    """torch.load for checkpoints written by this benchmark (pickled hyper-parameters need weights_only=False)."""
    import torch

    return torch.load(str(path), map_location=map_location, weights_only=False)


def read_global_step(path: str | os.PathLike) -> int | None:
    """`global_step` stored in a Lightning checkpoint, or None if the file is unreadable (e.g. a torn write)."""
    import torch

    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    except Exception as e:  # noqa: BLE001 - any unreadable file is just not a resume candidate
        log(f"WARNING: cannot read checkpoint {path}: {type(e).__name__}: {e}")
        return None
    step = ckpt.get("global_step") if isinstance(ckpt, dict) else None
    return int(step) if step is not None else None
