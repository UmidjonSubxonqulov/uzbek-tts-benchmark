"""End-to-end CPU check of the M4 recipe against the real Matcha-TTS code (train, resume, stop, init, synth, smoke).

Runs only where Matcha's stack is importable (envs/matcha on the cluster; setup_env.sh runs it on the login node).
It skips in the laptop venv. The Matcha checkout is found through $MATCHA_ROOT or envs/matcha/src/Matcha-TTS.
Data: a few synthetic wavs with our own example sentences; tokens from a fake frontend.tokenize unless the real
one works for all variants. Takes about a minute on a CPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _mod in ("lightning", "hydra", "omegaconf", "librosa", "diffusers", "conformer", "einops", "matplotlib",
             "tensorboard", "soxr"):
    pytest.importorskip(_mod)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # Matcha's validation-end plots; no GUI toolkit (Tk on Windows is flaky, the cluster headless)

from recipes.m4_matcha import common as C  # noqa: E402
from recipes.m4_matcha import compat, export, testing  # noqa: E402
from recipes.m4_matcha import tokens as T  # noqa: E402

if compat.matcha_root() is None:
    pytest.skip("Matcha-TTS checkout not found (MATCHA_ROOT)", allow_module_level=True)

CPU = ["data.num_workers=0", "data.pin_memory=false", "trainer.accelerator=cpu", "trainer.devices=1",
       "trainer.precision=32", "+trainer.log_every_n_steps=1"]


def _tokenizer(monkeypatch):
    try:
        from frontend import tokenize

        for v in C.VARIANTS:
            tokenize.encode(tokenize.tokens(testing.EXAMPLE_SENTENCES[1], v), tokenize.build_vocab(v))
        T.clear_cache()
        return "frontend.tokenize"
    except Exception:  # noqa: BLE001 - not finished yet: use the fake
        testing.install_fake_tokenize(monkeypatch)
        return "fake"


class _StopAfter:
    """Simulate SIGTERM: Lightning's signal connector flag, set at a batch end (what its handler does)."""

    def __init__(self, n: int):
        from lightning.pytorch.callbacks import Callback

        outer = self

        class _CB(Callback):
            def on_train_batch_end(self, trainer, *args, **kwargs):
                outer.seen += 1
                if outer.seen >= n:
                    trainer._signal_connector.received_sigterm = True  # pylint: disable=protected-access

        self.seen = 0
        self.callback = _CB()


def test_matcha_recipe_end_to_end(tmp_path, monkeypatch):
    import torch

    from recipes.m4_matcha import train as TR
    from recipes.m4_matcha.synth import synthesize

    which = _tokenizer(monkeypatch)
    testing.make_repo(tmp_path, n_train=4, n_val=2, seconds=0.8)
    exported = export.ensure_exported(tmp_path, "B", "2h", workers=0)
    out = tmp_path / "experiments" / "m4_matcha_B_2h_s1"

    def plan(max_steps, **kw):
        return TR.build_plan(variant="B", subset="2h", seed=1, max_steps=max_steps, out=out, exported=exported,
                             run_name=out.name, ckpt_every=2, batch_size=kw.get("batch_size", 2), lr=None,
                             extra_overrides=CPU, root=tmp_path)

    # 0. dry run: composes the real Hydra config, creates nothing
    dry = TR.run_training(plan=plan(3), exported=exported, dry_run=True)
    assert dry["resume"] is None and not out.exists()
    cfg = dry["config"]
    assert cfg["model"]["n_vocab"] == len(T.get_vocab("B")) and cfg["data"]["cleaners"] == ["uz_tokens_B"]
    assert cfg["model"]["optimizer"]["lr"] == 1e-4 and cfg["trainer"]["gradient_clip_val"] == 5.0
    assert cfg["model"]["encoder"]["encoder_params"]["n_channels"] == 192 and cfg["test"] is False

    # 1. fresh run: 3 steps, checkpoints at 2 and (final) 3
    res = TR.run_training(plan=plan(3), exported=exported)
    assert res["status"] == "completed" and res["exit_code"] == 0 and res["end_step"] == 3, which
    ck = out / "checkpoints"
    names = {p.name for p in ck.iterdir()}
    assert {"step=00000002.ckpt", "step=00000003.ckpt", "last.ckpt"} <= names and "on_exception.ckpt" not in names
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed" and run["steps"] == 3 and run["matcha"]["mas_impl"] in ("cython", "numpy")
    assert run["n_vocab"] == len(T.get_vocab("B")) and run["deviations_from_official_recipe"] == [
        "data.batch_size=2 (official 32)"] + [f"override {o}" for o in CPU]
    assert (out / "config.yaml").is_file() and (out / "hydra_configs" / "data" / "uz.yaml").is_file()
    ckpt = compat.torch_load_trusted(ck / "step=00000002.ckpt")
    assert ckpt["global_step"] == 2 and list(ckpt["datamodule_hyper_parameters"]["cleaners"]) == ["uz_tokens_B"]
    assert ckpt["hyper_parameters"]["n_vocab"] == len(T.get_vocab("B"))
    assert float(ckpt["state_dict"]["mel_mean"]) == pytest.approx(exported["stats"]["mel_mean"], abs=1e-6)

    # 2. resume to 4 steps
    res = TR.run_training(plan=plan(4), exported=exported)
    assert res["end_step"] == 4
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert [s["start_step"] for s in run["sessions"]] == [0, 3]

    # 3. stop request after one more step -> on_exception.ckpt, exit 143; the next run resumes from it
    stop = _StopAfter(1)
    res = TR.run_training(plan=plan(20), exported=exported, extra_callbacks=[stop.callback])
    assert res["status"] == "interrupted" and res["exit_code"] == C.EXIT_TERMINATED
    assert compat.read_global_step(ck / "on_exception.ckpt") == 5
    res = TR.run_training(plan=plan(6), exported=exported)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert res["end_step"] == 6 and run["sessions"][-1]["resumed_from"] == "on_exception.ckpt"
    assert not (ck / "on_exception.ckpt").exists()  # removed after a normal finish

    # 4. changed hyper-parameters are refused in the same run directory
    with pytest.raises(C.RecipeError, match="config_hash"):
        TR.run_training(plan=plan(8, batch_size=1), exported=exported)

    # 5. --init: weights from another run, fresh optimizer, the new run's statistics
    out2 = tmp_path / "experiments" / "m4_matcha_B_2h_s1_init-2h"
    p2 = TR.build_plan(variant="B", subset="2h", seed=1, max_steps=1, out=out2, exported=exported,
                       run_name=out2.name, ckpt_every=1, batch_size=2, lr=None, extra_overrides=CPU, root=tmp_path)
    res = TR.run_training(plan=p2, exported=exported, init=ck / "step=00000006.ckpt")
    run2 = json.loads((out2 / "run.json").read_text(encoding="utf-8"))
    assert res["end_step"] == 1 and run2["init_sha256"] == C.sha256_file(ck / "step=00000006.ckpt")
    assert run2["sessions"][0]["init_info"]["init_global_step"] == 6

    # 6. synthesis with a (tiny, random) HiFi-GAN generator
    from recipes.vocoder_hifigan import model_io
    from third_party.hifigan.models import Generator

    voc_dir = tmp_path / "voc"
    voc_dir.mkdir()
    h = model_io.load_config(upsample_initial_channel=32)
    torch.save({"generator": Generator(h).state_dict()}, str(voc_dir / "g_00000001"))
    (voc_dir / "config.json").write_text(json.dumps(dict(h)), encoding="utf-8")
    texts = tmp_path / "texts.tsv"
    texts.write_text("u1\tsalom dunyo.\nu2\tchoy issiq, non yangi.\n", encoding="utf-8")
    syn = tmp_path / "synth"
    s = synthesize(ckpt=ck / "last.ckpt", vocoder=voc_dir / "g_00000001", texts=texts, out=syn, sr=16000,
                   device="cpu")
    import soundfile as sf

    info = sf.info(str(syn / "u1.wav"))
    assert info.samplerate == 16000 and info.subtype == "PCM_16" and info.frames > 0
    assert s["variant"] == "B" and s["n_written"] == 2 and s["params"]["n_timesteps"] == 10
    assert s["params"]["temperature"] == 0.667 and s["params"]["denoiser_strength"] == 0.00025
    assert synthesize(ckpt=ck / "last.ckpt", vocoder=voc_dir / "g_00000001", texts=texts, out=syn,
                      device="cpu")["n_skipped"] == 2
    with pytest.raises(C.RecipeError):
        synthesize(ckpt=ck / "last.ckpt", vocoder=voc_dir / "g_00000001", texts=texts, out=syn, temperature=0.5,
                   device="cpu")
    assert s["failures"] == []

    # 6b. integration with eval.select (PREREG 4): the real Lightning TensorBoard tag, the real step=*.ckpt names,
    #     the real synthesize() and a g_ vocoder file
    from eval import select as SEL
    from eval import tbevents as TB

    assert "loss/val_epoch" in TB.tags_in(out / "tensorboard")       # the tie-break tag eval.select reads first
    src, vls = SEL.val_losses(out, [2, 6])
    assert src == "tensorboard:loss/val_epoch" and vls[6][0] is not None and vls[6][1] <= 6
    assert SEL.detect_layout(out) == "matcha" and set(SEL.checkpoints(out, "matcha")) >= {2, 3, 4, 6}
    sel_ids = tmp_path / "sel_ids.txt"
    sel_ids.write_text("u1\nu2\n", encoding="utf-8")
    sel_val = tmp_path / "sel_val.jsonl"
    sel_val.write_text("".join(json.dumps({"id": i, "text_norm": t}) + "\n" for i, t in
                               (("u1", "salom dunyo."), ("u2", "choy issiq, non yangi."))), encoding="utf-8")
    argv = ["synth", "--run", str(out), "--ids", str(sel_ids), "--manifest", str(sel_val), "--allow-unfrozen",
            "--vocoder", str(voc_dir / "g_00000001"), "--ckpts", "2", "step=00000006.ckpt", "--device", "cpu"]
    assert SEL.main(argv) == 0
    for step in (2, 6):
        d = out / "selection" / f"step{step:08d}"
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        assert done["ckpt_global_step"] == step and done["n_wavs"] == 2 and done["failed_ids"] == []
        assert done["params"]["n_timesteps"] == 10 and sf.info(str(d / "u2.wav")).samplerate == 16000
    mtime = (out / "selection" / "step00000002" / "done.json").stat().st_mtime_ns
    assert SEL.main(argv) == 0                                         # done steps are skipped
    assert (out / "selection" / "step00000002" / "done.json").stat().st_mtime_ns == mtime

    # 7. the copied reference mel equals the installed Matcha mel
    assert TR.check_mel_identity()["mel_identical_to_installed_matcha"] is True


def test_matcha_smoke_cpu(tmp_path, monkeypatch):
    from recipes.m4_matcha import train as TR

    _tokenizer(monkeypatch)
    testing.make_repo(tmp_path, n_train=4, n_val=2, seconds=0.8)
    out = tmp_path / "experiments" / "smoke_m4_matcha_B"
    res = TR.run_smoke(variant="B", steps=3, minutes=0.05, out=out, workers=0, val_items=0, probe_batch=2,
                       batch_size=2, extra_overrides=CPU, root=tmp_path, probe_device="cpu")
    s = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
    assert res["exit_code"] == 0 and s["status"] == "completed" and s["steps_done"] == 3
    assert len(s["loss_per_step"]) == 3 and s["it_per_s"] > 0 and s["mel_identical_to_installed_matcha"]
    assert s["val_items"] == 2 and s["steps_per_epoch"] == 2 and s["subset_items"] == 4  # whole val manifest
    assert s["steps_total"] == 3 and s["step_intervals_timed"] == 1 and s["subset_seed"] == export.SMOKE_SEED
    # the probe runs after Lightning's teardown; on this CPU run it exercises the path without memory figures
    probe = s["longest_batch_probe"]
    assert probe["device"] == "cpu" and probe["batch_size"] == 2 and probe["autocast_dtype"] is None
    assert probe["max_duration_s"] == pytest.approx(1.0) and probe["optimizer_state_tensors_on_device"] > 0
    model = res["objects"]["model"]
    assert next(model.parameters()).device.type == "cpu" and all(p.grad is None for p in model.parameters())
