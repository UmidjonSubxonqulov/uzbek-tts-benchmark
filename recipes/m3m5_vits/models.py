"""Init folders, model loading and export of the RQ2 runs (envs/vits: torch, transformers 4.46.3, safetensors).

Init folders (`prepare-init`; CPU, a queue line; both are `VitsModelForPreTraining` save_pretrained folders with the
same config.json, tokenizer files and preprocessor_config.json):
- `models/m3m5_vits/init_mms/` (M5): the MMS generator (`facebook/mms-tts-uzb-script_cyrillic` @ a78336f1) plus
  the original MMS discriminator `D_100000.pth` (`facebook/mms-tts` @ 44cc7fb4), converted like finetune-hf-vits
  `convert_original_discriminator_checkpoint.py`
  (sha256 c9d2f1d262492fb4158592da4b079fff42f7a9dd4e17d7726f6aa37648ff20f1) with these differences: local files
  only (never `--language_code`, which downloads without a revision);
  `torch.load(..., weights_only=True)` (the file holds only tensors and an OrderedDict); the generator weights are
  loaded into the copied `VitsModelForPreTraining` with a strict key check instead of assigning transformers' own
  submodules; the parameter counts are checked; provenance goes to `init.json`.
- `models/m3m5_vits/init_scratch_s<seed>/` (M3): `VitsModelForPreTraining(config)` after `torch.manual_seed(seed)`,
  then re-initialised by `apply_vits_init` (rule `SCRATCH_INIT_RULE` = "vits"), the initialisation of the original
  VITS code for the generator AND the discriminator. The HF `_init_weights` of the pinned commit (rule "hf") is far
  from it where it matters for a scratch run: its flows are not the identity at init, its stochastic-duration
  spline projections are not zero, and its embeddings and Conv1d weights are on other scales (see
  `apply_vits_init`). The rule is recorded in init.json, and `init_ready` refuses a folder built with another rule.

Training loads an init folder like run_vits_finetuning.py (lines 803-818, 954-959): `from_pretrained` with our
config, weight norm on the decoder and on the flows' conv_pre / conv_post, the discriminator taken out of the model
with weight norm on its blocks. Inference turns a training checkpoint into a transformers `VitsModel` (vits_notes
2.10): same weight norms, load, remove them, strict state-dict load.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from recipes.m3m5_vits import pins
from recipes.m3m5_vits.plan import model_config_sha256
from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, read_json, sha256_file, utc_now, write_json

INIT_WEIGHTS = "model.safetensors"
# The scratch-init rule of M3 (init.json `init_rule`; record the choice in docs/DECISIONS.md with the RQ2 recipe).
# "vits": apply_vits_init (the original VITS initialisation); "hf": HF _init_weights only (finetune-hf-vits main).
SCRATCH_INIT_RULES = ("vits", "hf")
SCRATCH_INIT_RULE = "vits"
# VITS zero-initialises the coupling layers' output conv, so every flow is the identity at init. The shared training
# code (run_vits_finetuning.py lines 815-818) puts torch weight_norm on flow.conv_post, and a zero weight makes the
# weight-normed weight g * v / ||v|| = 0 / 0 = NaN. The rule therefore uses N(0, FLOW_POST_STD) with a zero bias:
# the identity up to about 1% at init (tests), and a finite weight norm.
FLOW_POST_STD = 1e-3
VITS_INIT_SOURCE = ("jaywalnut310/vits main: attentions.py (MultiHeadAttention xavier_uniform_ on conv_q/k/v), "
                    "models.py (TextEncoder emb N(0, hidden^-0.5)), modules.py (ResidualCouplingLayer.post and "
                    "ConvFlow.proj zero); every other layer PyTorch's default init")


def quiet_transformers() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import transformers

        transformers.utils.logging.set_verbosity_error()
    except ImportError:  # pragma: no cover
        pass


def check_transformers() -> str:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        raise RecipeError(f"transformers {transformers.__version__}: the copied VitsConfig needs transformers < 5 "
                          f"(pad_token_id, D-013); use envs/vits ({pins.TRANSFORMERS_VERSION})")
    return transformers.__version__


def vits_config(model_cfg: dict[str, Any]):
    from third_party.finetune_hf_vits.configuration_vits import VitsConfig

    return VitsConfig(**model_cfg)


def feature_extractor(model_cfg: dict[str, Any]):
    """The VitsFeatureExtractor of both runs (16 kHz, 80 mels, n_fft from spectrogram_bins, hop 256)."""
    from third_party.finetune_hf_vits.feature_extraction_vits import VitsFeatureExtractor

    return VitsFeatureExtractor(sampling_rate=model_cfg["sampling_rate"], feature_size=80,
                                hop_length=model_cfg["hop_length"], n_fft=(model_cfg["spectrogram_bins"] - 1) * 2)


def n_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def apply_training_weight_norm(model) -> None:
    """run_vits_finetuning.py lines 815-818 (the WaveNets carry weight norm from construction)."""
    import torch

    model.decoder.apply_weight_norm()
    for flow in model.flow.flows:
        torch.nn.utils.weight_norm(flow.conv_pre)
        torch.nn.utils.weight_norm(flow.conv_post)


def remove_training_weight_norm(model) -> None:
    """run_vits_finetuning.py lines 1473-1476 (final save)."""
    import torch

    model.decoder.remove_weight_norm()
    for flow in model.flow.flows:
        torch.nn.utils.remove_weight_norm(flow.conv_pre)
        torch.nn.utils.remove_weight_norm(flow.conv_post)


# --------------------------------------------------------------------------------------------- init folders

def _finish_init(model, tmp: Path, final: Path, model_cfg: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    model.save_pretrained(str(tmp), safe_serialization=True)
    pins.write_tokenizer_files(tmp)
    feature_extractor(model_cfg).save_pretrained(str(tmp))
    info = {**info, "created_at": utc_now(), "model_config_sha256": model_config_sha256(model_cfg),
            "weights_sha256": sha256_file(tmp / INIT_WEIGHTS),
            "config_json_sha256": sha256_file(tmp / "config.json"),
            "generator_params": n_params(model) - n_params(model.discriminator),
            "discriminator_params": n_params(model.discriminator),
            "transformers": check_transformers()}
    write_json(tmp / "init.json", info)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    log(f"init folder {final} ({info['generator_params']} + {info['discriminator_params']} parameters)")
    return info


def _tmp_for(final: Path) -> Path:
    tmp = final.with_name(f".{final.name}.tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def _weight_normed(module) -> bool:
    """True if `module.weight` is computed by a weight norm (parametrizations.weight_norm or the old hook), so an
    in-place init of `module.weight` would write into a recomputed tensor and change nothing."""
    from torch.nn.utils import parametrize

    return parametrize.is_parametrized(module, "weight") or hasattr(module, "weight_g")


def apply_vits_init(model) -> dict[str, Any]:
    """Re-initialise a freshly built `VitsModelForPreTraining` (generator and discriminator) the way the original
    VITS code initialises its modules (`VITS_INIT_SOURCE`); consumes the torch RNG in a fixed module order.

    1. Every Conv1d / Conv2d / ConvTranspose1d / Linear / Embedding that does not carry a weight norm gets
       `reset_parameters()`, PyTorch's default init, which is what VITS leaves on these layers (HF `_init_weights`
       puts kaiming-normal on Conv1d, about 2.4 times the default scale, and N(0, 0.02) on Linear, Conv2d and
       Embedding). This includes the HiFi-GAN decoder: VITS calls `init_weights` (N(0, 0.01)) on its upsampling and
       resblock convs, but only after `weight_norm`, so that call writes into a recomputed tensor and has no effect
       (tested); their effective init is PyTorch's default as well. The weight-normed WaveNet convs keep the
       default init they already have (HF's init does not reach them either).
    2. `text_encoder.embed_tokens` ~ N(0, hidden_size^-0.5) (VITS TextEncoder).
    3. The attention q/k/v projections: `xavier_uniform_` weights (VITS MultiHeadAttention); the output projection
       and all biases keep the default of step 1. The relative position embeddings are randn * head_dim^-0.5 in HF
       and VITS alike, and the duration predictor's elementwise affine layers are zeros in both; they are unchanged.
    4. Every coupling layer's `conv_post`: bias 0, weight N(0, FLOW_POST_STD) (VITS: exactly 0; see FLOW_POST_STD).
    5. Every stochastic-duration `VitsConvFlow.conv_proj` (flows and post flows): weight and bias 0 (VITS
       ConvFlow.proj); the spline is then the same fixed function for every input at init. This conv carries no
       weight norm, so the zero is exact.
    """
    import torch
    from torch import nn

    from third_party.finetune_hf_vits import modeling_vits_training as MV

    counts = {"reset_to_pytorch_default": 0, "weight_normed_kept": 0, "xavier_qkv": 0, "flow_conv_post": 0,
              "convflow_conv_proj_zero": 0}
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.Linear, nn.Embedding)):
                if _weight_normed(m):
                    counts["weight_normed_kept"] += 1
                else:
                    m.reset_parameters()
                    counts["reset_to_pytorch_default"] += 1
        nn.init.normal_(model.text_encoder.embed_tokens.weight, 0.0, model.config.hidden_size ** -0.5)
        for m in model.modules():
            if isinstance(m, MV.VitsAttention):
                for proj in (m.q_proj, m.k_proj, m.v_proj):
                    nn.init.xavier_uniform_(proj.weight)
                    counts["xavier_qkv"] += 1
            elif isinstance(m, MV.VitsResidualCouplingLayer):
                nn.init.normal_(m.conv_post.weight, 0.0, FLOW_POST_STD)
                nn.init.zeros_(m.conv_post.bias)
                counts["flow_conv_post"] += 1
            elif isinstance(m, MV.VitsConvFlow):
                nn.init.zeros_(m.conv_proj.weight)
                nn.init.zeros_(m.conv_proj.bias)
                counts["convflow_conv_proj_zero"] += 1
    return counts


def scratch_model(model_cfg: dict[str, Any], seed: int, rule: str = SCRATCH_INIT_RULE):
    """(VitsModelForPreTraining, rule facts) of a scratch init: `torch.manual_seed(seed)`, the HF constructor (its
    `_init_weights` runs in `post_init`), then `apply_vits_init` for rule "vits"."""
    import torch

    from third_party.finetune_hf_vits.modeling_vits_training import VitsModelForPreTraining

    if rule not in SCRATCH_INIT_RULES:
        raise RecipeError(f"scratch init rule must be one of {SCRATCH_INIT_RULES}, got {rule!r}")
    torch.manual_seed(int(seed))
    model = VitsModelForPreTraining(vits_config(model_cfg))
    facts: dict[str, Any] = {"init_rule": rule}
    if rule == "vits":
        facts["vits_init_counts"] = apply_vits_init(model)
        facts["rule"] = (f"torch.manual_seed(seed); VitsModelForPreTraining(config); apply_vits_init (original VITS "
                         f"init: {VITS_INIT_SOURCE}; flow conv_post N(0, {FLOW_POST_STD}) instead of 0 because "
                         "training puts weight_norm on it); discriminator random too")
        facts["flow_conv_post_std"] = FLOW_POST_STD
    else:
        facts["rule"] = ("torch.manual_seed(seed); VitsModelForPreTraining(config) (HF _init_weights at "
                         f"finetune-hf-vits {pins.FTVITS_COMMIT}; discriminator random too)")
    return model, facts


def build_scratch_init(final: Path, model_cfg: dict[str, Any], seed: int, rule: str = SCRATCH_INIT_RULE
                       ) -> dict[str, Any]:
    final = Path(final)
    model, facts = scratch_model(model_cfg, seed, rule)
    tmp = _tmp_for(final)
    return _finish_init(model, tmp, final, model_cfg, {"init": "scratch", "seed": int(seed), **facts})


def _verify(path: Path, size_sha: tuple[int, str]) -> str:
    size, want = size_sha
    if not path.is_file():
        raise RecipeError(f"{path} missing: run `python -m recipes.m3m5_vits.run download` on the login node")
    if path.stat().st_size != size:
        raise RecipeError(f"{path}: {path.stat().st_size} bytes != {size}")
    got = sha256_file(path)
    if got != want:
        raise RecipeError(f"{path}: sha256 {got} != pinned {want}")
    return got


def convert_mms_discriminator(d_path: Path, model_cfg: dict[str, Any]):
    """The MMS discriminator as a `VitsDiscriminator` (weight norm removed), from the original fairseq/VITS file."""
    import torch

    from third_party.finetune_hf_vits.modeling_vits_training import VitsDiscriminator

    discriminator = VitsDiscriminator(vits_config(model_cfg))
    for disc in discriminator.discriminators:
        disc.apply_weight_norm()
    checkpoint = torch.load(str(d_path), map_location=torch.device("cpu"), weights_only=True)
    state_dict = {k.replace("conv_post", "final_conv"): v for k, v in checkpoint["model"].items()}
    have = set(discriminator.state_dict())
    extra = {k for k in set(state_dict) - have if not k.endswith(".attn.bias")}
    missing = {k for k in have - set(state_dict) if not k.endswith(".attn.bias")}
    if extra or missing:
        raise RecipeError(f"{d_path}: extra keys {sorted(extra)[:5]}, missing keys {sorted(missing)[:5]}")
    discriminator.load_state_dict(state_dict, strict=False)
    for disc in discriminator.discriminators:
        disc.remove_weight_norm()
    return discriminator, {k: checkpoint.get(k) for k in ("iteration", "learning_rate") if k in checkpoint}


def build_mms_init(final: Path, model_cfg: dict[str, Any], *, hf_dir: Path, d_path: Path,
                   check_hashes: bool = True) -> dict[str, Any]:
    from transformers import VitsModel

    from third_party.finetune_hf_vits.modeling_vits_training import VitsModelForPreTraining

    hf_dir, d_path, final = Path(hf_dir), Path(d_path), Path(final)
    hashes = {}
    if check_hashes:
        for name, size_sha in pins.MMS_HF_FILES.items():
            if name != "README.md":
                hashes[f"hf/{name}"] = _verify(hf_dir / name, size_sha)
        hashes["D_100000.pth"] = _verify(d_path, pins.MMS_FULL_FILES[f"{pins.MMS_FULL_SUBDIR}/D_100000.pth"])
    hf_cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    diff = {k for k in set(hf_cfg) | set(model_cfg) if k not in pins.CONFIG_META_KEYS
            and k in hf_cfg and hf_cfg.get(k) != model_cfg.get(k)} - {"layerdrop"}
    if diff:
        raise RecipeError(f"{hf_dir}/config.json differs from the recipe's model config in {sorted(diff)}")
    tmp = _tmp_for(final)
    generator = VitsModel.from_pretrained(str(hf_dir))
    model = VitsModelForPreTraining(vits_config(model_cfg))
    res = model.load_state_dict(generator.state_dict(), strict=False)
    missing = [k for k in res.missing_keys if not k.startswith("discriminator.")]
    if missing or res.unexpected_keys:
        raise RecipeError(f"MMS generator does not fit VitsModelForPreTraining: missing {missing[:5]}, "
                          f"unexpected {list(res.unexpected_keys)[:5]}")
    discriminator, d_meta = convert_mms_discriminator(d_path, model_cfg)
    model.discriminator.load_state_dict(discriminator.state_dict(), strict=True)
    gen_params = n_params(model) - n_params(model.discriminator)
    if check_hashes and (gen_params != pins.MMS_GENERATOR_PARAMS
                         or n_params(model.discriminator) != pins.MMS_DISCRIMINATOR_PARAMS):
        raise RecipeError(f"parameter counts {gen_params} / {n_params(model.discriminator)} != pinned "
                          f"{pins.MMS_GENERATOR_PARAMS} / {pins.MMS_DISCRIMINATOR_PARAMS}")
    return _finish_init(model, tmp, final, model_cfg, {
        "init": "mms", "sources": {"generator": f"hf:{pins.MMS_HF_REPO}@{pins.MMS_HF_REVISION}",
                                   "discriminator": f"hf:{pins.MMS_FULL_REPO}@{pins.MMS_FULL_REVISION}/"
                                                    f"{pins.MMS_FULL_SUBDIR}/D_100000.pth"},
        "source_sha256": hashes, "discriminator_checkpoint": d_meta, "licence": pins.MMS_LICENSE,
        "rule": "MMS generator + converted original discriminator (convert_original_discriminator_checkpoint.py "
                "logic, local files only)"})


def init_ready(path: Path, model_cfg: dict[str, Any]) -> dict[str, Any] | None:
    info = read_json(Path(path) / "init.json", default=None)
    if not info or not (Path(path) / INIT_WEIGHTS).is_file():
        return None
    if info.get("model_config_sha256") != model_config_sha256(model_cfg):
        raise RecipeError(f"{path} was built with another model config; remove it and rerun prepare-init")
    if info.get("init") == "scratch":
        rule = info.get("init_rule", "hf")  # folders written before the rule was recorded used HF _init_weights
        if rule != SCRATCH_INIT_RULE:
            raise RecipeError(f"{path} was built with scratch init rule {rule!r}, the recipe uses "
                              f"{SCRATCH_INIT_RULE!r}; remove it and rerun prepare-init")
    return info


def ensure_init(init: str, model_cfg: dict[str, Any], *, seed: int = 1, root: Path = REPO_ROOT,
                path: Path | None = None) -> dict[str, Any]:
    """init.json of the init folder, building it under a lock when missing (both lanes may need it)."""
    from recipes.m3m5_vits.prepare import dir_lock

    path = Path(path) if path else Path(root) / pins.init_dir(init, seed)
    info = init_ready(path, model_cfg)
    if info:
        return info
    with dir_lock(path.with_name(f".{path.name}.lock")):
        info = init_ready(path, model_cfg)
        if info:
            return info
        if init == "scratch":
            return build_scratch_init(path, model_cfg, seed)
        return build_mms_init(path, model_cfg, hf_dir=Path(root) / pins.MMS_HF_DIR, d_path=Path(root) / pins.MMS_D_PATH)


# --------------------------------------------------------------------------------------------- training / inference

def load_for_training(init_path: Path, model_cfg: dict[str, Any]):
    """(generator model without discriminator, discriminator) as run_vits_finetuning.py sets them up."""
    from third_party.finetune_hf_vits.modeling_vits_training import VitsModelForPreTraining

    model, info = VitsModelForPreTraining.from_pretrained(str(init_path), config=vits_config(model_cfg),
                                                          output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    if bad:
        raise RecipeError(f"{init_path}: loading reported {bad}")
    apply_training_weight_norm(model)
    discriminator = model.discriminator
    del model.discriminator
    for disc in discriminator.discriminators:
        disc.apply_weight_norm()
    return model, discriminator


def is_training_checkpoint(path: Path) -> bool:
    from recipes.m3m5_vits.checkpoints import STATE

    return (Path(path) / STATE).is_file()


def _config_dict(path: Path) -> dict[str, Any]:
    return json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))


def inference_model(path: Path, device: str = "cpu"):
    """(transformers VitsModel in eval mode, info) from a training checkpoint folder or a from_pretrained folder
    (an export, the MMS hf folder, an init folder)."""
    import torch
    from safetensors.torch import load_file
    from transformers import VitsConfig as HFVitsConfig
    from transformers import VitsModel

    from third_party.finetune_hf_vits.modeling_vits_training import VitsModelForPreTraining

    path = Path(path)
    weights = path / INIT_WEIGHTS
    if not weights.is_file():
        raise RecipeError(f"{weights} not found")
    info: dict[str, Any] = {"path": str(path), "weights_sha256": sha256_file(weights)}
    cfg = {k: v for k, v in _config_dict(path).items() if k not in pins.CONFIG_META_KEYS}
    if is_training_checkpoint(path):
        from recipes.m3m5_vits.checkpoints import read_state

        st = read_state(path) or {}
        info.update({"source": "training_checkpoint", "global_step": st.get("global_step"), "run_id": st.get("run_id")})
        train_model = VitsModelForPreTraining(vits_config(cfg))
        del train_model.discriminator
        apply_training_weight_norm(train_model)
        res = train_model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        del res
        remove_training_weight_norm(train_model)
        model = VitsModel(HFVitsConfig(**cfg))
        model.load_state_dict(train_model.state_dict(), strict=True)
        del train_model
    else:
        info["source"] = "pretrained_folder"
        model = VitsModel.from_pretrained(str(path))
    vocab = path / "vocab.json"
    if vocab.is_file():
        info["vocab_sha256"] = sha256_file(vocab)
        if info["vocab_sha256"] != pins.MMS_HF_FILES["vocab.json"][1]:
            raise RecipeError(f"{vocab} is not the MMS uzb-script_cyrillic vocab")
    model.eval().to(torch.device(device))
    return model, info


def export(ckpt: Path, out: Path) -> dict[str, Any]:
    """A `VitsModel.from_pretrained` folder (weights without weight norm + tokenizer files) from a checkpoint."""
    model, info = inference_model(ckpt, "cpu")
    out = Path(out)
    tmp = _tmp_for(out)
    model.save_pretrained(str(tmp), safe_serialization=True)
    pins.write_tokenizer_files(tmp)
    rec = {**info, "exported_at": utc_now(), "export_weights_sha256": sha256_file(tmp / INIT_WEIGHTS)}
    write_json(tmp / "export.json", rec)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return rec


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
