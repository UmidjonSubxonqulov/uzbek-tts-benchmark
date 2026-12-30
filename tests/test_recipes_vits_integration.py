"""CPU integration tests of recipes/m3m5_vits with the real finetune-hf-vits code (no GPU, no weights, no network).

They need transformers < 5 (envs/vits pins 4.46.3) and safetensors; elsewhere (the laptop .venv has transformers
5.21) the module is skipped. envs/vits/setup_env.sh runs them on the cluster. A tiny model config (same code path,
hop 256, segment 8192, MMS vocab) and synthetic 16 kHz audio with our own sentences are used throughout.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
if int(transformers.__version__.split(".")[0]) >= 5:
    pytest.skip("finetune-hf-vits needs transformers < 5 (envs/vits)", allow_module_level=True)

import torch  # noqa: E402

from recipes.m3m5_vits import checkpoints as CK  # noqa: E402
from recipes.m3m5_vits import data as D  # noqa: E402
from recipes.m3m5_vits import models as M  # noqa: E402
from recipes.m3m5_vits import pins  # noqa: E402
from recipes.m3m5_vits import plan as PL  # noqa: E402
from recipes.m3m5_vits import prepare as PR  # noqa: E402
from recipes.m3m5_vits import synth as S  # noqa: E402
from recipes.m3m5_vits import text as TX  # noqa: E402
from recipes.m3m5_vits import train as TR  # noqa: E402
from recipes.m3m5_vits.testing import TINY_MODEL, TINY_TRAIN, make_repo  # noqa: E402
from recipes.m4_matcha.common import read_json  # noqa: E402
from recipes.m4_matcha.testing import EXAMPLE_SENTENCES  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")


@pytest.fixture()
def repo(tmp_path):
    make_repo(tmp_path, n_train=6, n_val=3)
    cfg = PL.load_train_config(**TINY_TRAIN)
    prep = PR.prepare(tmp_path, cfg)
    return tmp_path, cfg, prep


def tiny_cfg():
    return PL.load_model_config(**TINY_MODEL)


def plan_for(root, init="scratch", **kw):
    args = dict(init=init, seed=1, max_steps=4, out=root / "experiments" / pins.run_id(init, 1), ckpt_every=2,
                num_workers=0, val_workers=0, device="cpu", root=root, model_overrides=TINY_MODEL,
                train_overrides=TINY_TRAIN)
    args.update(kw)
    return TR.build_plan(**args)


def scratch_init(root, seed=1):
    return M.ensure_init("scratch", tiny_cfg(), seed=seed, root=root)


def weights(path):
    from safetensors.torch import load_file

    return load_file(str(path))


# --------------------------------------------------------------------------------------------- text / features

def test_encoder_equals_vits_tokenizer(tmp_path):
    from transformers import VitsTokenizer

    pins.write_tokenizer_files(tmp_path)
    tok = VitsTokenizer.from_pretrained(str(tmp_path))
    assert len(tok) == 46 and tok.pad_token_id == 0  # <unk> is an added token at id 45 (vits_notes 1.5)
    units = ["a", "b", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v",
             "x", "y", "z", "o'", "g'", "sh", "ch", "ng", "ye", "yo", "yu", "ya", "ts", "s'h"]
    rng = np.random.default_rng(0)
    synthetic = [" ".join("".join(rng.choice(units, size=int(rng.integers(1, 6)))) for _ in range(4))
                 for _ in range(200)]
    for s in list(EXAMPLE_SENTENCES) + list(TR.SAMPLE_SENTENCES) + synthetic:
        res = TX.check(s)
        if not res.ok:
            continue
        assert tok(res.text)["input_ids"] == res.ids, s
        # the tokenizer on the raw Cyrillic (with punctuation) gives the same ids unless a hyphen merged words
        if "-" not in s:
            from frontend.translit import lat2cyr

            assert tok(lat2cyr(s))["input_ids"] == res.ids, s


def test_fbank_equals_feature_extractor_and_upstream_prepare(repo):
    root, _cfg, _prep = repo
    fe = M.feature_extractor(tiny_cfg())
    x = torch.randn(3, 9000) * 0.2
    a, b = fe._torch_extract_fbank_features(x), D.fbank(x, fe.mel_filters)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    rows = PR.read_index(root / pins.PREP_DIR / "train.jsonl")
    ds = D.VitsIndexDataset(rows, root, fe.mel_filters)
    item = ds[0]
    # upstream prepare_dataset: feature_extractor(array, sampling_rate, return_attention_mask=False, do_normalize=False)
    import soundfile as sf

    arr, sr = sf.read(str(root / rows[0]["audio"]))  # float64, as datasets decodes
    up = fe(arr, sampling_rate=sr, return_attention_mask=False, do_normalize=False)
    assert torch.equal(torch.as_tensor(up["input_features"][0]), item["labels"])
    assert torch.equal(torch.as_tensor(up["mel_scaled_input_features"][0]), item["mel_scaled_input_features"])
    assert item["labels"].shape == (513, rows[0]["n_samples"] // 256)


def test_collate_equals_upstream_collator(repo, tmp_path):
    from transformers import VitsTokenizer

    from third_party.finetune_hf_vits.run_vits_parts import DataCollatorTTSWithPadding

    root, _cfg, _prep = repo
    pins.write_tokenizer_files(tmp_path / "tok")
    tok = VitsTokenizer.from_pretrained(str(tmp_path / "tok"))
    fe = M.feature_extractor(tiny_cfg())
    ds = D.VitsIndexDataset(PR.read_index(root / pins.PREP_DIR / "train.jsonl"), root, fe.mel_filters)
    feats = [ds[i] for i in (0, 1, 2)]
    up = DataCollatorTTSWithPadding(tokenizer=tok, feature_extractor=fe, forward_attention_mask=True)(
        [{k: v for k, v in f.items() if k != "id"} for f in feats])
    ours = D.collate(feats)
    for key in ("input_ids", "attention_mask", "waveform", "labels", "labels_attention_mask",
                "mel_scaled_input_features"):
        assert ours[key].dtype == up[key].dtype, key
        assert torch.equal(ours[key], up[key]), key
    assert ours["speaker_id"] is None and up["speaker_id"] is None


# --------------------------------------------------------------------------------------------- init folders

def _fake_mms(root: Path, cfg: dict) -> None:
    """A tiny stand-in for the two MMS downloads: an HF VitsModel folder and an original D_100000.pth."""
    from transformers import VitsConfig, VitsModel

    from third_party.finetune_hf_vits.modeling_vits_training import VitsDiscriminator

    hf = root / pins.MMS_HF_DIR
    torch.manual_seed(5)
    VitsModel(VitsConfig(**{**cfg, "layerdrop": 0.1})).save_pretrained(str(hf))
    pins.write_tokenizer_files(hf)
    disc = M.vits_config(cfg)
    d = VitsDiscriminator(disc)
    for blk in d.discriminators:
        blk.apply_weight_norm()
    sd = {k.replace("final_conv", "conv_post"): v for k, v in d.state_dict().items()}
    (root / pins.MMS_D_PATH).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd, "iteration": 100000, "learning_rate": 0.0002}, root / pins.MMS_D_PATH)
    return d


def test_init_folders_share_config_and_tokenizer(tmp_path):
    cfg = tiny_cfg()
    d = _fake_mms(tmp_path, cfg)
    mms = M.build_mms_init(tmp_path / pins.init_dir("mms"), cfg, hf_dir=tmp_path / pins.MMS_HF_DIR,
                           d_path=tmp_path / pins.MMS_D_PATH, check_hashes=False)
    scratch = M.build_scratch_init(tmp_path / pins.init_dir("scratch", 1), cfg, seed=1)
    a, b = tmp_path / pins.init_dir("mms"), tmp_path / pins.init_dir("scratch", 1)
    for name in ("config.json", "vocab.json", "tokenizer_config.json", "special_tokens_map.json",
                 "preprocessor_config.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert json.loads((a / "config.json").read_text())["layerdrop"] == 0.0
    assert mms["model_config_sha256"] == scratch["model_config_sha256"]
    assert mms["weights_sha256"] != scratch["weights_sha256"]
    # the converted discriminator equals the fake original (weight norm removed on both sides)
    for blk in d.discriminators:
        blk.remove_weight_norm()
    w = weights(a / "model.safetensors")
    for k, v in d.state_dict().items():
        assert torch.allclose(w[f"discriminator.{k}"], v, atol=1e-6), k
    # the generator equals the fake MMS generator
    from transformers import VitsModel

    gen = VitsModel.from_pretrained(str(tmp_path / pins.MMS_HF_DIR)).state_dict()
    for k, v in gen.items():
        assert torch.equal(w[k], v), k
    # a scratch init is a function of the seed
    again = M.build_scratch_init(tmp_path / "again", cfg, seed=1)
    assert again["weights_sha256"] == scratch["weights_sha256"]


def test_mms_init_refuses_a_different_architecture(tmp_path):
    cfg = tiny_cfg()
    _fake_mms(tmp_path, cfg)
    with pytest.raises(PL.RecipeError, match="differs from the recipe's model config"):
        M.build_mms_init(tmp_path / "x", {**cfg, "hidden_size": 32}, hf_dir=tmp_path / pins.MMS_HF_DIR,
                         d_path=tmp_path / pins.MMS_D_PATH, check_hashes=False)


def test_scratch_init_follows_the_vits_rule(tmp_path):
    """M3's init (models.apply_vits_init) against the HF `_init_weights` it replaces: flows the identity at init (up
    to FLOW_POST_STD), zero stochastic-duration spline projections, VITS embedding / attention scales, PyTorch's
    default on every other layer that has no weight norm, the weight-normed WaveNets untouched, finite with the
    training weight norms; init_ready refuses a folder built with another rule."""
    from torch import nn

    from third_party.finetune_hf_vits import modeling_vits_training as MV

    cfg = tiny_cfg()
    vits, facts = M.scratch_model(cfg, 1, "vits")
    hf, hf_facts = M.scratch_model(cfg, 1, "hf")
    assert M.SCRATCH_INIT_RULE == "vits" and facts["init_rule"] == "vits" and hf_facts["init_rule"] == "hf"
    convflows = [m for m in vits.modules() if isinstance(m, MV.VitsConvFlow)]
    attn = [m for m in vits.modules() if isinstance(m, MV.VitsAttention)]
    assert len(convflows) == facts["vits_init_counts"]["convflow_conv_proj_zero"] == 2  # flows + post flows
    for m in convflows:
        assert torch.count_nonzero(m.conv_proj.weight) == 0 and torch.count_nonzero(m.conv_proj.bias) == 0
    for layer in vits.flow.flows:
        assert torch.count_nonzero(layer.conv_post.bias) == 0
        assert 0 < float(layer.conv_post.weight.abs().max()) < 6 * M.FLOW_POST_STD
    h = cfg["hidden_size"]
    assert float(vits.text_encoder.embed_tokens.weight.std()) == pytest.approx(h ** -0.5, rel=0.15)
    special = ({id(l.conv_post) for l in vits.flow.flows} | {id(m.conv_proj) for m in convflows}
               | {id(p) for m in attn for p in (m.q_proj, m.k_proj, m.v_proj)})
    for m in attn:
        for p in (m.q_proj, m.k_proj, m.v_proj):
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(p.weight)
            assert float(p.weight.abs().max()) <= (6 / (fan_in + fan_out)) ** 0.5 + 1e-7
    layers = (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.Linear)

    def beyond_default(model, name):
        m = model.get_submodule(name)
        bound = nn.init._calculate_fan_in_and_fan_out(m.weight)[0] ** -0.5  # kaiming_uniform(a=sqrt(5)) bound
        return float(m.weight.abs().max()) > bound * (1 + 1e-6)

    checked = 0
    for name, m in vits.named_modules():
        if isinstance(m, layers) and id(m) not in special and not M._weight_normed(m):
            assert not beyond_default(vits, name), name
            checked += 1
    assert checked > 20 and beyond_default(hf, "decoder.conv_pre")  # HF: kaiming-normal, outside that bound
    # the weight-normed WaveNets keep their (default) init: same seed, same construction
    a, b = vits.state_dict(), hf.state_dict()
    wn = [k for k in a if "wavenet" in k and "parametrizations" in k]
    assert wn and all(torch.equal(a[k], b[k]) for k in wn)
    # the coupling layers are the identity at init (VITS zero-inits conv_post), HF's are far from it; the block
    # flips the channels after each layer, so the identity block maps x to x flipped num_flows times
    x, mask = torch.randn(2, cfg["flow_size"], 20), torch.ones(2, 1, 20)
    ident = x.flip(1) if len(vits.flow.flows) % 2 else x
    with torch.no_grad():
        rel = float((vits.flow(x, mask) - ident).norm() / x.norm())
        rel_hf = float((hf.flow(x, mask) - ident).norm() / x.norm())
    assert rel < 0.02 and rel_hf > 10 * rel
    M.apply_training_weight_norm(vits)
    with torch.no_grad():
        assert torch.isfinite(vits.flow(x, mask)).all()
    # init.json records the rule; a folder built with another rule is refused
    info = M.ensure_init("scratch", cfg, seed=1, root=tmp_path)
    assert info["init_rule"] == "vits" and info["flow_conv_post_std"] == M.FLOW_POST_STD
    M.build_scratch_init(tmp_path / pins.init_dir("scratch", 2), cfg, seed=2, rule="hf")
    with pytest.raises(PL.RecipeError, match="scratch init rule 'hf'"):
        M.ensure_init("scratch", cfg, seed=2, root=tmp_path)


# --------------------------------------------------------------------------------------------- training

EXACT_RESUME = r"""
import json, sys
from pathlib import Path
import torch
torch.set_num_threads(1)
root = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
from safetensors.torch import load_file
from recipes.m3m5_vits import models as M, plan as PL, prepare as PR, train as TR
from recipes.m3m5_vits.testing import TINY_MODEL, TINY_TRAIN
prep = PR.load_prepared(root)
info = M.ensure_init("scratch", PL.load_model_config(**TINY_MODEL), seed=1, root=root)
def plan(name, steps):
    return TR.build_plan(init="scratch", seed=1, max_steps=steps, out=root / "experiments" / name, ckpt_every=2,
                         keep_full=5, num_workers=0, val_workers=0, device="cpu", root=root,
                         model_overrides=TINY_MODEL, train_overrides=TINY_TRAIN)
run = lambda p: TR.run_training(p, prep=prep, init_info=info, mas_impl="numpy", root=root,
                                install_signal_handler=False)
r1 = run(plan("straight", 4))
run(plan("split", 2))
r2 = run(plan("split", 4))
a = load_file(str(root / "experiments/straight/checkpoints/checkpoint-4/model.safetensors"))
b = load_file(str(root / "experiments/split/checkpoints/checkpoint-4/model.safetensors"))
print(json.dumps({"r1": [r1["status"], r1["steps"]], "r2": [r2["status"], r2["steps"], r2["resumed_from"]],
                  "differing": [k for k in a if not torch.equal(a[k], b[k])]}))
"""


def test_resume_continues_the_uninterrupted_run_exactly(repo):
    """2 steps + resume + 2 steps == 4 steps, bit for bit (CPU, fp32). TorchScript is off in the subprocess: the
    `@torch.jit.script` WaveNet gate switches to an optimized graph after its first calls in a process, which alone
    makes two fresh runs in one process differ in the last bits; one thread for reproducible reductions."""
    import os
    import subprocess

    root, _cfg, _prep = repo
    env = {**os.environ, "PYTORCH_JIT": "0", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", EXACT_RESUME, str(root), str(ROOT)], capture_output=True, text=True,
                       env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["r1"] == ["completed", 4] and res["r2"] == ["completed", 4, "checkpoint-2"]
    assert res["differing"] == []


def test_train_run_json_and_resume_refusal(repo):
    root, _cfg, prep = repo
    info = scratch_init(root)
    split = plan_for(root, out=root / "experiments" / "split", max_steps=2, keep_full=5)
    TR.run_training(split, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    split = plan_for(root, out=root / "experiments" / "split", max_steps=4, keep_full=5)  # extend: resumes at 2
    r2 = TR.run_training(split, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    assert r2["resumed_from"] == "checkpoint-2" and r2["steps"] == 4 and r2["status"] == "completed"
    rj = read_json(split.out / "run.json")
    assert [s["status"] for s in rj["sessions"]] == ["completed", "completed"]
    assert rj["sessions"][1]["start_step"] == 2 and rj["steps"] == 4 and rj["gpu_hours"] >= 0
    for key in PL.RESUME_KEYS:
        assert key in rj, key
    assert rj["init"] == "scratch" and rj["model"] == "vits" and rj["mas_impl"] == "numpy"
    assert rj["steps_per_epoch"] == 3 and rj["vocab_sha256"] == pins.MMS_HF_FILES["vocab.json"][1]
    assert rj["init_weights_sha256"] == info["weights_sha256"] and rj["transformers"] == transformers.__version__
    st = CK.read_state(split.out / "checkpoints" / "checkpoint-4")
    assert st["resumable"] and st["epoch"] == 1 and "scaler.pt" in st["files"]
    metrics = [json.loads(x) for x in (split.out / "metrics.jsonl").read_text().splitlines()]
    assert any("val_loss_mel" in m for m in metrics) and any("loss_disc" in m for m in metrics)
    # a changed configuration refuses to resume into the same directory
    other = plan_for(root, out=root / "experiments" / "split", max_steps=6, keep_full=5, lr=1e-4)
    with pytest.raises(PL.RecipeError, match="config_hash"):
        TR.run_training(other, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    # so does another checkpoint grid (the PREREG 4 candidate set), and a budget off the grid is refused
    regrid = plan_for(root, out=root / "experiments" / "split", max_steps=6, keep_full=5, ckpt_every=3)
    with pytest.raises(PL.RecipeError, match="ckpt_every"):
        TR.run_training(regrid, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    off = plan_for(root, out=root / "experiments" / "split", max_steps=5, keep_full=5)
    with pytest.raises(PL.RecipeError, match="not a multiple"):
        TR.run_training(off, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)


def _val_steps(out):
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    return [r["step"] for r in rows if "val_loss_mel" in r]


def test_stop_flag_writes_checkpoint_and_resume_finishes(repo):
    """A stop between two grid steps (here at step 2, also a validation step: TINY_TRAIN val_every 2) writes a
    resume-only checkpoint: never a selection candidate, deleted once superseded. The validation the stop skipped
    runs on resume, and every grid step is validated before its save."""
    root, _cfg, prep = repo
    info = scratch_init(root)
    plan = plan_for(root, max_steps=6, ckpt_every=3)
    ck = plan.out / "checkpoints"
    seen = []
    res = TR.run_training(plan, prep=prep, init_info=info, mas_impl="numpy", root=root,
                          stop_flag=lambda: len(seen) >= 2, on_step=seen.append, install_signal_handler=False)
    assert res["status"] == "interrupted" and res["exit_code"] == 143 and res["steps"] == 2
    assert CK.resume_point(ck)[0] == 2
    st = CK.read_state(ck / "checkpoint-2")
    assert st["on_interval"] is False and st["validated"] is False and st["ckpt_every"] == 3
    assert CK.synthesizable(ck) == [] and [s for s, _ in CK.synthesizable(ck, include_off_interval=True)] == [2]
    with pytest.raises(PL.RecipeError, match="no complete checkpoint on the --ckpt-every grid"):
        S.synthesize_run(run_dir=plan.out, texts=root / "data/manifests/feruza_val.jsonl", out_root=root / "sel")
    assert _val_steps(plan.out) == []
    res = TR.run_training(plan, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    assert res["status"] == "completed" and res["steps"] == 6 and res["resumed_from"] == "checkpoint-2"
    assert _val_steps(plan.out) == [2, 3, 4, 6]   # 2: caught up on resume; 3 and 6: grid steps; 4: val_every
    names = [p.name for _, p, _ in CK.list_checkpoints(ck)]
    assert names == ["checkpoint-3", "checkpoint-6"] and not list(ck.glob(".checkpoint-*"))
    for step in (3, 6):
        st = CK.read_state(ck / f"checkpoint-{step}")
        assert st["on_interval"] and st["validated"] and st["resumable"]
    assert [s for s, _ in CK.synthesizable(ck)] == [3, 6]


def test_spawned_workers_train(repo):
    root, _cfg, prep = repo
    info = scratch_init(root)
    plan = plan_for(root, max_steps=2, num_workers=1, val_workers=1)
    res = TR.run_training(plan, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    assert res["status"] == "completed"
    loader = res["trainer"].train_loader
    assert loader.multiprocessing_context.get_start_method() == "spawn" and loader.persistent_workers


# --------------------------------------------------------------------------------------------- synthesis / export

def test_synth_reproducible_and_export(repo):
    import soundfile as sf

    root, _cfg, prep = repo
    info = scratch_init(root)
    plan = plan_for(root, max_steps=2)
    TR.run_training(plan, prep=prep, init_info=info, mas_impl="numpy", root=root, install_signal_handler=False)
    ck = plan.out / "checkpoints" / "checkpoint-2"
    texts = root / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": f"u{i}", "text_norm": s}) + "\n"
                             for i, s in enumerate(EXAMPLE_SENTENCES[:3])), encoding="utf-8")
    s1 = S.synthesize(ckpt=ck, texts=texts, out=root / "syn1", device="cpu")
    s2 = S.synthesize(ckpt=ck, texts=texts, out=root / "syn2", device="cpu")
    assert s1["n_written"] == 3 and s1["global_step"] == 2 and s1["params"]["noise_scale"] == 0.667
    for i in range(3):
        a, b = (root / "syn1" / f"u{i}.wav").read_bytes(), (root / "syn2" / f"u{i}.wav").read_bytes()
        assert a == b
        info_ = sf.info(str(root / "syn1" / f"u{i}.wav"))
        assert info_.samplerate == 16000 and info_.subtype == "PCM_16" and info_.channels == 1
    again = S.synthesize(ckpt=ck, texts=texts, out=root / "syn1", device="cpu")
    assert again["n_skipped"] == 3
    with pytest.raises(PL.RecipeError, match="another model or parameter set"):
        S.synthesize(ckpt=ck, texts=texts, out=root / "syn1", device="cpu", noise_scale=0.5)
    exp = M.export(ck, root / "exported")
    from transformers import VitsModel

    m = VitsModel.from_pretrained(str(root / "exported")).eval()
    s3 = S.synthesize(ckpt=root / "exported", texts=texts, out=root / "syn3", device="cpu")
    assert s3["kind"] == "synth" and exp["global_step"] == 2
    assert (root / "syn3" / "u0.wav").read_bytes() == (root / "syn1" / "u0.wav").read_bytes()
    assert m.config.vocab_size == 45
    # every checkpoint of a run, val50-style id filter
    ids = root / "ids.txt"
    ids.write_text("u2\nu0\n", encoding="utf-8")
    res = S.synthesize_run(run_dir=plan.out, texts=texts, out_root=plan.out / "selection", ids_file=ids,
                           device="cpu")
    step2 = plan.out / "selection" / "step00000002"  # the layout eval/select.py scores
    assert res["written"] == {2: 2} and sorted(p.name for p in step2.glob("*.wav")) == ["u0.wav", "u2.wav"]
    done = read_json(step2 / "done.json")
    assert done["step"] == 2 and done["n_wavs"] == 2 and done["ckpt_sha256"] == s1["weights_sha256"]
    assert done["run_state"]["status"] == "completed" and done["failures"] == [] and done["missing_ids"] == []
    again = S.synthesize_run(run_dir=plan.out, texts=texts, out_root=plan.out / "selection", ids_file=ids,
                             device="cpu")
    assert again["skipped"] == [2] and again["written"] == {}
    # the TensorBoard tag eval/select.py reads for the PREREG 4 tie-break (when tensorboard is installed)
    if list((plan.out / "tensorboard").glob("events.out.tfevents.*")):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        acc = EventAccumulator(str(plan.out / "tensorboard"))
        acc.Reload()
        assert "loss/val" in acc.Tags()["scalars"]


def test_synth_refuses_out_of_vocab_text(repo):
    root, _cfg, prep = repo
    info = scratch_init(root)
    texts = root / "bad.tsv"
    texts.write_text("a\tsalom 2026\n", encoding="utf-8")
    with pytest.raises(PL.RecipeError, match="outside the MMS vocab"):
        S.synthesize(ckpt=root / pins.init_dir("scratch", 1), texts=texts, out=root / "bad", device="cpu")
    res = S.synthesize(ckpt=root / pins.init_dir("scratch", 1), texts=texts, out=root / "drop", device="cpu",
                       oov="drop")
    assert res["n_written"] == 1 and res["utterances"][0]["oov_dropped"] == ["0", "2", "6"]
    del info


# --------------------------------------------------------------------------------------------- smoke

def test_smoke_json_feeds_budget(repo, monkeypatch):
    from recipes.m3m5_vits.budget import budget

    root, _cfg, _prep = repo
    res = TR.run_smoke(init="scratch", steps=6, minutes=0.05, out=root / "experiments" / "smoke_m3m5_vits_scratch",
                       num_workers=0, val_workers=0, mas_impl="numpy", device="cpu", root=root,
                       model_overrides=TINY_MODEL, train_overrides={**TINY_TRAIN, "val_every": 1000})
    s = read_json(root / "experiments" / "smoke_m3m5_vits_scratch" / "smoke.json")
    assert res["status"] == "completed" and s["model"] == "vits" and s["init"] == "scratch"
    for key in ("sec_per_step", "it_per_s", "step_intervals_timed", "epoch_overhead_s", "val_sec_per_item",
                "startup_s", "train_items_full", "val_items_full", "val_every_steps_full", "batch_size",
                "mas_sec_per_call", "longest_batch_probe", "subset_items"):
        assert key in s, key
    assert s["train_items_full"] == 6 and s["val_every_steps_full"] == 1000 and s["longest_batch_probe"]["ok"]
    lp = s["loader_probe"]
    assert lp["ok"] and lp["batch_size"] == 2 and lp["full_index_items"] == 6 and lp["sec_per_batch"] > 0
    assert s["loss_trajectory"] and s["loss_kl_first10_mean"] is not None and s["subset_items_rejected"] == 0
    if s["sec_per_step"]:
        b = budget({"s": s}, hours=0.01, ckpt_every=1)
        assert b["max_steps"] >= 1 and math.isfinite(b["slowest_sec_per_step_effective"])
        assert b["smokes"]["s"]["loader_sec_per_batch"] == lp["sec_per_batch"]


def test_smoke_subset_rejects_follow_max_reject_frac(repo):
    """One record outside the MMS vocab in the smoke subset: the smoke stops like prepare, unless the allowed
    fraction covers it (then the record is dropped and counted)."""
    from recipes.m4_matcha.export import smoke_records

    root, _cfg, _prep = repo
    man = root / "data" / "manifests"
    bad_id = smoke_records(root, 0.05)[0]["id"]
    recs = [json.loads(x) for x in (man / "feruza_train_2h.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in recs:
        if r["id"] == bad_id:
            r["text_norm"] = "'salom' dunyo"      # word-edge apostrophes: outside the MMS vocab
    for name in ("feruza_train", "feruza_train_10h", "feruza_train_2h"):
        (man / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (root / pins.PREP_DIR / "prepare.json").unlink()   # the index is rebuilt from the changed manifests
    kw = dict(init="scratch", steps=2, minutes=0.05, out=root / "experiments" / "smoke_m3m5_vits_scratch",
              num_workers=0, val_workers=0, mas_impl="numpy", device="cpu", root=root, probe=False,
              loader_probe_batches=0, model_overrides=TINY_MODEL, train_overrides={**TINY_TRAIN, "val_every": 1000})
    with pytest.raises(PL.RecipeError, match="rejected"):
        TR.run_smoke(**kw)
    res = TR.run_smoke(**kw, max_reject_frac=0.5)
    assert res["status"] == "completed" and res["summary"]["subset_items_rejected"] == 1
