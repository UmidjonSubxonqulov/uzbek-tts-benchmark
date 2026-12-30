"""End-to-end CPU check of the M6 recipe against the real F5-TTS 1.2.0 code with a tiny DiT: export with
`datasets.ArrowWriter`, the soundfile dataset, upstream batching, train / stop / resume / snapshots, spawned
workers, vocab extension, deterministic val loss, fixed-duration synthesis of both variants and the smoke.

Runs only where F5's stack is importable (envs/f5 on the cluster; setup_env.sh runs it on the login node) and skips
in the laptop venv. Data: synthetic 24 kHz wavs with our own sentences.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _mod in ("datasets", "ema_pytorch", "x_transformers", "torchdiffeq", "librosa", "vocos", "safetensors", "soxr"):
    pytest.importorskip(_mod)

from recipes.m6_f5 import common as C  # noqa: E402
from recipes.m6_f5 import compat  # noqa: E402

try:
    compat.prepare_f5()
except C.RecipeError as _e:  # no F5 source checkout
    pytest.skip(f"F5-TTS not importable: {_e}", allow_module_level=True)

import torch  # noqa: E402

from recipes.m6_f5 import data as D  # noqa: E402
from recipes.m6_f5 import prepare as PR  # noqa: E402
from recipes.m6_f5 import synth as SY  # noqa: E402
from recipes.m6_f5 import testing as TT  # noqa: E402
from recipes.m6_f5 import text as TX  # noqa: E402
from recipes.m6_f5 import train as TR  # noqa: E402

DOT = TX.SYL_SEP


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A prepared repo (real ArrowWriter) with a tiny pretrained DiT and a tiny Vocos."""
    root = tmp_path_factory.mktemp("f5repo")
    TT.make_repo(root, n_train=12, n_val=3)
    base = root / "models/f5/F5TTS_v1_Base/vocab.txt"
    TT.write_base_vocab(base)
    PR.prepare(root, base_vocab=base, base_vocab_sha256=None)
    vocab = PR.export_root(root) / "vocab.txt"
    pre = TT.make_tiny_pretrained(root / "models/f5/F5TTS_v1_Base/model_1250000.safetensors", vocab)
    voc = TT.write_tiny_vocos(root / "models/f5/vocos-mel-24khz")
    return {"root": root, "vocab": vocab, "pretrained": pre, "vocos": voc}


def _cfg(repo, out: Path, variant: str = "Asyl", **kw) -> TR.TrainConfig:
    base = dict(out=out, variant=variant, seed=1, max_steps=6, train_dir=PR.split_dir(repo["root"], variant, "train"),
                vocab_path=repo["vocab"], root=repo["root"], pretrained=repo["pretrained"], pretrained_sha256=None,
                ckpt_every=3, last_every=2, batch_frames=400, max_samples=4, warmup=2, precision="fp32",
                num_workers=0, device="cpu", log_every=1, arch=TT.TINY_ARCH)
    base.update(kw)
    return TR.TrainConfig(**base)


def test_dataset_reads_our_arrow_and_batches_like_common(repo):
    root = repo["root"]
    man = [json.loads(x) for x in (root / "data/manifests/feruza_train.jsonl").read_text("utf-8").splitlines()]
    for v in C.VARIANTS:
        ds = D.load_split(PR.split_dir(root, v, "train"), root=root)
        assert len(ds) == len(man)
        item = ds[3]
        assert item["mel_spec"].shape[0] == 100 and item["mel_spec"].dim() == 2
        assert item["text"] == list(TX.f5_string(man[3]["text_norm"], v))
        samples = int(round(ds.durations[3] * 24000))
        assert item["mel_spec"].shape[1] == samples // 256 + 1  # vocos mel, center=True
        for frames, ms in ((400, 4), (1000, 64), (38400, 64)):
            up = D.frame_sampler(ds, frames=frames, max_samples=ms, random_seed=None).batches
            assert up == C.dynamic_batches(ds.durations, frames, ms)
    a = D.load_split(PR.split_dir(root, "A", "train"), root=root)
    s = D.load_split(PR.split_dir(root, "Asyl", "train"), root=root)
    assert torch.equal(a[5]["mel_spec"], s[5]["mel_spec"])  # same audio, only the text differs
    batch = D.collate_fn([s[i] for i in range(3)])
    assert batch["mel"].shape[:2] == (3, 100) and isinstance(batch["text"][0], list)


def test_train_stop_resume_and_snapshots(repo, tmp_path):
    out = tmp_path / "m6_f5_Asyl_s1"
    seen: list[int] = []

    def stop():
        return len(seen) >= 4

    def rec(r):
        seen.append((r["batch_size"], round(r["lr"], 20)))

    r1 = TR.train(_cfg(repo, out), stop_flag=stop, on_update=rec, install_signal_handler=False)
    assert (r1["status"], r1["update"], r1["exit_code"]) == ("interrupted", 4, C.EXIT_TERMINATED)
    r2 = TR.train(_cfg(repo, out), on_update=rec, install_signal_handler=False)
    assert (r2["status"], r2["update"], r2["exit_code"]) == ("completed", 6, 0)
    names = sorted(p.name for p in (out / "checkpoints").iterdir())
    assert names == ["model_last.pt", "step=00000003.pt", "step=00000006.pt"]
    last = torch.load(out / "checkpoints/model_last.pt", weights_only=True)
    assert set(last) >= {"model_state_dict", "optimizer_state_dict", "ema_model_state_dict",
                         "scheduler_state_dict", "update"}
    assert last["update"] == 6 and last["uztts"]["variant"] == "Asyl"
    assert last["uztts"]["license"] == C.DERIVED_LICENSE
    assert last["scheduler_state_dict"]["last_epoch"] == 6
    snap = torch.load(out / "checkpoints/step=00000003.pt", weights_only=True)
    assert set(snap) == {"model_state_dict", "ema_model_state_dict", "update", "epoch", "uztts"}
    assert int(last["ema_model_state_dict"]["step"]) == C.PRETRAINED_EMA_STEP + 6
    rj = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in rj["sessions"]] == ["interrupted", "completed"] and rj["steps"] == 6
    for key in ("config_hash", "train_arrow_sha256", "duration_sha256", "vocab_sha256", "pretrained_sha256",
                "f5", "deviations_from_upstream", "init_info", "gpu_hours", "batches_per_epoch", "warmup"):
        assert key in rj, key
    assert rj["init_info"]["pretrained_ema_step"] == C.PRETRAINED_EMA_STEP
    assert rj["init_info"]["ema_decay_at_start"] == pytest.approx(0.9999)
    # the interrupted + resumed run saw the same batches and learning rates as an uninterrupted one
    ref: list = []
    TR.train(_cfg(repo, tmp_path / "uninterrupted"),
             on_update=lambda r: ref.append((r["batch_size"], round(r["lr"], 20))), install_signal_handler=False)
    assert seen == ref and len(ref) == 6
    # a completed run is a no-op; the schedule cannot be extended in place
    assert TR.train(_cfg(repo, out), install_signal_handler=False)["update"] == 6
    with pytest.raises(C.RecipeError, match="max-steps"):
        TR.train(_cfg(repo, out, max_steps=9), install_signal_handler=False)
    with pytest.raises(C.RecipeError, match="differs"):
        TR.train(_cfg(repo, out, learning_rate=2e-5), install_signal_handler=False)


def test_failure_while_stopping_keeps_the_progress(repo, tmp_path):
    out = tmp_path / "m6_f5_A_s1"
    state = {"stop": False}

    def boom(r):
        if r["update"] == 3:  # e.g. a DataLoader worker killed by the group-wide TERM
            state["stop"] = True
            raise RuntimeError("DataLoader worker exited unexpectedly")

    res = TR.train(_cfg(repo, out, variant="A", last_every=100), stop_flag=lambda: state["stop"], on_update=boom,
                   install_signal_handler=False)
    assert (res["status"], res["exit_code"], res["update"]) == ("interrupted", C.EXIT_TERMINATED, 3)
    assert torch.load(out / "checkpoints/model_last.pt", weights_only=True)["update"] == 3
    with pytest.raises(ZeroDivisionError):  # not stopping: a real failure propagates and is recorded
        TR.train(_cfg(repo, tmp_path / "other", variant="A"), on_update=lambda r: 1 / 0 if r["update"] == 2 else None,
                 install_signal_handler=False)
    assert json.loads((tmp_path / "other/run.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert TR.train(_cfg(repo, out, variant="A", last_every=100), install_signal_handler=False)["update"] == 6


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM to self terminates the process on Windows")
def test_sigterm_writes_model_last_and_exits_143(repo, tmp_path):
    import os
    import signal

    out = tmp_path / "m6_f5_Asyl_s1"

    def term(r):
        if r["update"] == 3:
            os.kill(os.getpid(), signal.SIGTERM)

    res = TR.train(_cfg(repo, out, last_every=100), on_update=term, install_signal_handler=True)
    assert (res["exit_code"], res["update"]) == (C.EXIT_TERMINATED, 3)
    assert torch.load(out / "checkpoints/model_last.pt", weights_only=True)["update"] == 3
    assert signal.getsignal(signal.SIGTERM) is not None and "StopFlag" not in repr(signal.getsignal(signal.SIGTERM))


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_mixed_precision_paths(repo, tmp_path, precision):
    """bf16 autocast (the default) and fp16 with a GradScaler, on CPU here and on the A100 in the smoke."""
    out = tmp_path / f"m6_f5_A_s{precision}"
    res = TR.train(_cfg(repo, out, variant="A", max_steps=3, ckpt_every=3, last_every=3, precision=precision),
                   install_signal_handler=False)
    assert res["status"] == "completed"
    last = torch.load(out / "checkpoints/model_last.pt", weights_only=True)
    assert ("scaler_state_dict" in last) == (precision == "fp16")
    assert all(v.dtype == torch.float32 for v in last["model_state_dict"].values() if v.is_floating_point())


def test_spawned_persistent_workers(repo, tmp_path):
    res = TR.train(_cfg(repo, tmp_path / "m6_f5_A_s1", variant="A", max_steps=4, num_workers=2, ckpt_every=4,
                        last_every=4), install_signal_handler=False)
    assert res["status"] == "completed" and res["update"] == 4
    rj = json.loads((tmp_path / "m6_f5_A_s1/run.json").read_text(encoding="utf-8"))
    assert rj["num_workers"] == 2 and "num_workers" in rj["config_hash_excludes"]


def test_vocab_extension_adds_seeded_embedding_rows(tmp_path):
    root = tmp_path / "r"
    TT.make_repo(root, n_train=4, n_val=2)
    base = root / "models/f5/F5TTS_v1_Base/vocab.txt"
    TT.write_base_vocab(base, missing=(DOT,))
    PR.prepare(root, base_vocab=base, base_vocab_sha256=None)
    vocab = PR.export_root(root) / "vocab.txt"
    assert TX.read_vocab(vocab)[-1] == DOT
    pre = TT.make_tiny_pretrained(root / "pre.safetensors", base)  # pretrained embedding lacks the `·` row
    rows = []
    for k in range(2):
        out = tmp_path / f"run{k}"
        cfg = TR.TrainConfig(out=out, variant="Asyl", seed=1, max_steps=2,
                             train_dir=PR.split_dir(root, "Asyl", "train"), vocab_path=vocab, root=root,
                             pretrained=pre, pretrained_sha256=None, ckpt_every=2, last_every=2, batch_frames=400,
                             max_samples=4, warmup=1, precision="fp32", num_workers=0, device="cpu",
                             arch=TT.TINY_ARCH)
        TR.train(cfg, install_signal_handler=False)
        assert json.loads((out / "run.json").read_text(encoding="utf-8"))["init_info"]["embedding_rows_added"] == 1
        ema = torch.load(out / "checkpoints/step=00000002.pt", weights_only=True)["ema_model_state_dict"]
        rows.append(ema["ema_model.transformer.text_embed.text_embed.weight"])
    assert rows[0].shape[0] == len(TX.read_vocab(vocab)) + 1 and torch.equal(rows[0], rows[1])


def test_val_loss_is_deterministic(repo, tmp_path):
    out = tmp_path / "m6_f5_Asyl_s1"
    TR.train(_cfg(repo, out), install_signal_handler=False)
    kw = dict(val_dir=PR.split_dir(repo["root"], "Asyl", "val"), vocab_path=repo["vocab"], weights="online",
              device="cpu", precision="fp32", num_workers=0, root=repo["root"], arch=TT.TINY_ARCH)
    # deterministic_loss itself leaves the global RNGs untouched (it may run next to training)
    ds = D.load_split(PR.split_dir(repo["root"], "Asyl", "val"), root=repo["root"])
    loader = D.make_loader(ds, D.frame_sampler(ds, random_seed=None), num_workers=0, pin_memory=False, val=True,
                           generator=torch.Generator().manual_seed(0))
    model, _, _ = compat.build_cfm(repo["vocab"], arch=TT.TINY_ARCH)
    compat.load_weights(model, out / "checkpoints/step=00000006.pt", use_ema=False)
    state = (torch.get_rng_state(), random.getstate())
    one = TR.deterministic_loss(model, loader, torch.device("cpu"), "fp32")
    assert torch.equal(torch.get_rng_state(), state[0]) and random.getstate() == state[1]
    assert TR.deterministic_loss(model, loader, torch.device("cpu"), "fp32") == one
    assert model.audio_drop_prob == 0.3 and model.cond_drop_prob == 0.2  # restored
    a = TR.run_val_loss(out, **kw)
    assert a["steps"]["6"]["val_loss"] == one["val_loss"]
    (out / "val_loss.json").unlink()
    b = TR.run_val_loss(out, **kw)
    assert a["steps"].keys() == {"3", "6"}
    assert all(a["steps"][k]["val_loss"] == b["steps"][k]["val_loss"] for k in a["steps"])
    with pytest.raises(C.RecipeError):
        TR.run_val_loss(out, **{**kw, "precision": "bf16"})  # another setting in the same file
    with pytest.raises(C.RecipeError):
        TR.run_val_loss(out, **{**kw, "weights": "averaged"})


def test_synth_both_variants_get_identical_durations(repo, tmp_path):
    root = repo["root"]
    texts = tmp_path / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": f"t{i}", "text_norm": s}) + "\n"
                             for i, s in enumerate(TT.EXAMPLE_SENTENCES[:3])) + json.dumps(
        {"id": "bad", "text_norm": "raqam 5."}) + "\n", encoding="utf-8")
    res = {}
    for v in C.VARIANTS:  # the tiny "pretrained" file: EMA weights, no run metadata, so --variant is required
        res[v] = SY.synthesize(ckpt=repo["pretrained"], texts=texts, out=tmp_path / f"synth_{v}", root=root,
                               variant=v, vocab=repo["vocab"], vocoder_dir=repo["vocos"], weights="ema",
                               device="cpu", arch=TT.TINY_ARCH, nfe_step=4)
    da = json.loads((tmp_path / "synth_A/durations.json").read_text(encoding="utf-8"))
    ds = json.loads((tmp_path / "synth_Asyl/durations.json").read_text(encoding="utf-8"))
    assert da == ds
    assert da["sha256"] == res["A"]["params"]["durations_sha256"] == res["Asyl"]["params"]["durations_sha256"]
    import soundfile as sf

    for i in range(3):
        ia, is_ = sf.info(str(tmp_path / f"synth_A/t{i}.wav")), sf.info(str(tmp_path / f"synth_Asyl/t{i}.wav"))
        assert ia.samplerate == is_.samplerate == 16000 and ia.subtype == "PCM_16" and ia.frames == is_.frames
    assert res["Asyl"]["failures"] == {"bad": "text"} and res["Asyl"]["n_written"] == 3
    rows = {r["id"]: r for r in res["Asyl"]["utterances"]}
    assert rows["t0"]["total_frames"] == da["items"]["t0"]["total_frames"]
    assert rows["t0"]["n_chars"] == len(TX.syllabified(TT.EXAMPLE_SENTENCES[0]))
    assert res["Asyl"]["status"] == "completed" and res["Asyl"]["license"] == C.DERIVED_LICENSE
    # rerun skips existing files; other settings in the same directory are refused
    again = SY.synthesize(ckpt=repo["pretrained"], texts=texts, out=tmp_path / "synth_Asyl", root=root,
                          variant="Asyl", vocab=repo["vocab"], vocoder_dir=repo["vocos"], weights="ema",
                          device="cpu", arch=TT.TINY_ARCH, nfe_step=4)
    assert again["n_skipped_existing"] == 3
    with pytest.raises(C.RecipeError, match="another checkpoint"):
        SY.synthesize(ckpt=repo["pretrained"], texts=texts, out=tmp_path / "synth_Asyl", root=root, variant="Asyl",
                      vocab=repo["vocab"], vocoder_dir=repo["vocos"], weights="ema", device="cpu",
                      arch=TT.TINY_ARCH, nfe_step=8)
    # the A run's durations file drives the A+· run exactly
    viafile = SY.synthesize(ckpt=repo["pretrained"], texts=texts, out=tmp_path / "synth_Asyl_file", root=root,
                            variant="Asyl", vocab=repo["vocab"], vocoder_dir=repo["vocos"], weights="ema",
                            device="cpu", arch=TT.TINY_ARCH, nfe_step=4,
                            durations_file=tmp_path / "synth_A/durations.json")
    assert viafile["params"]["durations_sha256"] == da["sha256"]
    with pytest.raises(C.RecipeError, match="EMA weights only"):
        SY.synthesize(ckpt=repo["pretrained"], texts=texts, out=tmp_path / "x", root=root, variant="A",
                      vocab=repo["vocab"], vocoder_dir=repo["vocos"], weights="online", device="cpu",
                      arch=TT.TINY_ARCH)


def test_smoke_cpu_writes_a_budgetable_smoke_json(repo, tmp_path):
    out = tmp_path / "smoke_m6_f5_A"
    res = TR.run_smoke(variant="A", steps=26, minutes=0.3, out=out, root=repo["root"], workers=0, probe=True,
                       synth_items=1, precision="fp32", device="cpu", pretrained=repo["pretrained"],
                       pretrained_sha256=None, arch=TT.TINY_ARCH, warmup=2, vocoder_dir=repo["vocos"],
                       batch_frames=150, max_samples=2)
    s = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
    assert res["exit_code"] == 0 and s["status"] == "completed" and s["steps_done"] == 26
    missing = [k for k in TT.SMOKE_KEYS if k not in s]
    assert not missing, missing
    assert s["sec_per_step"] and s["save_snapshot_s"] and s["save_last_s"] and s["steps_per_epoch_full"] >= 1
    assert s["startup_s"] > 0  # train() start -> first batch (model and checkpoint load included)
    assert s["synth_probe"]["n_written"] == 1 and not (out / "checkpoints").exists()
    probe = s["longest_batch_probe"]
    assert probe["device"] == "cpu" and probe["batch_items"] >= 1 and probe["padded_frames"] <= 150 * 2
    # frame timing for the budget: the full set's padded batches, the loader's rate, the lane's memory (D-023)
    assert s["sec_per_frame"] > 0 and s["padded_frames_per_batch_full"] > 0 and s["skipped_updates"] == 0
    lp = s["loader_probe"]
    assert lp["num_workers"] == 0 and lp["n_batches"] == s["steps_per_epoch_full"] and lp["sec_per_batch"] > 0
    assert s["lane_memory"]["limit_gib"] == C.LANE_COMMIT_LIMIT_GIB
    if sys.platform.startswith("linux"):
        assert s["lane_memory"]["peak_vmdata_gib"] > 0
    row = C.budget_row(s, ckpt_every=5000, last_every=2000)
    assert row["sec_per_step"] >= row["sec_per_step_full_compute"] > 0
    plan = C.plan_budget({"A": s}, hours=15, ckpt_every=5000, last_every=2000)
    assert plan["max_steps"] >= 5000


def _nan_norm_after(monkeypatch, bad_calls):
    """clip_grad_norm_ that poisons the gradients and reports a NaN norm on the given calls (0-based)."""
    orig = torch.nn.utils.clip_grad_norm_
    calls = {"n": 0}

    def fake(params, max_norm, *a, **k):
        params = list(params)
        norm = orig(params, max_norm, *a, **k)
        i = calls["n"]
        calls["n"] += 1
        if bad_calls is None or i in bad_calls:
            for q in params:
                if q.grad is not None:
                    q.grad.fill_(float("nan"))
            return torch.tensor(float("nan"))
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", fake)


def _all_finite(sd) -> bool:
    return all(torch.isfinite(v).all() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())


def test_nonfinite_update_is_skipped_in_bf16(repo, tmp_path, monkeypatch):
    """bf16 has no GradScaler: a NaN gradient must not reach the weights, the EMA or the schedule."""
    _nan_norm_after(monkeypatch, {2})
    out = tmp_path / "m6_f5_A_s1"
    seen = []
    res = TR.train(_cfg(repo, out, variant="A", precision="bf16"), on_update=seen.append,
                   install_signal_handler=False)
    assert (res["status"], res["update"], res["skipped_updates"]) == ("completed", 6, 1)
    assert [r["skipped"] for r in seen] == [False, False, True, False, False, False]
    last = torch.load(out / "checkpoints/model_last.pt", weights_only=True)
    assert _all_finite(last["model_state_dict"]) and _all_finite(last["ema_model_state_dict"])
    assert last["scheduler_state_dict"]["last_epoch"] == 5  # the skipped update did not step the schedule
    assert int(last["ema_model_state_dict"]["step"]) == C.PRETRAINED_EMA_STEP + 5
    for _, snap in C.snapshot_checkpoints(out / "checkpoints"):
        assert _all_finite(torch.load(snap, weights_only=True)["model_state_dict"])
    rj = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert rj["sessions"][-1]["skipped_updates"] == 1
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["skipped_updates"] for r in rows) == 1


def test_consecutive_nonfinite_updates_stop_the_run(repo, tmp_path, monkeypatch):
    _nan_norm_after(monkeypatch, None)  # every update
    out = tmp_path / "m6_f5_A_s1"
    with pytest.raises(C.RecipeError, match="3 consecutive non-finite"):
        TR.train(_cfg(repo, out, variant="A", precision="bf16", last_every=100, max_consecutive_skips=3),
                 install_signal_handler=False)
    last = torch.load(out / "checkpoints/model_last.pt", weights_only=True)
    assert last["update"] == 3 and _all_finite(last["model_state_dict"])
    assert last["scheduler_state_dict"]["last_epoch"] == 0
    rj = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert rj["status"] == "failed" and rj["sessions"][-1]["skipped_updates"] == 3


def test_synth_dir_is_resumable_only_with_its_provenance(repo, tmp_path, monkeypatch):
    """synth.json is on disk before the first wav and after each one: a run stopped mid-way (TERM at the job
    limit) resumes with the same checkpoint and parameters; wavs without a synth.json are refused."""
    root = repo["root"]
    texts = tmp_path / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": f"t{i}", "text_norm": s}) + "\n"
                             for i, s in enumerate(TT.EXAMPLE_SENTENCES[:3])), encoding="utf-8")
    kw = dict(ckpt=repo["pretrained"], texts=texts, root=root, variant="A", vocab=repo["vocab"],
              vocoder_dir=repo["vocos"], weights="ema", device="cpu", arch=TT.TINY_ARCH, nfe_step=4)
    out = tmp_path / "synth_A"
    real = SY.write_wav
    n = {"calls": 0}

    def dies_on_second(path, audio, sr):
        n["calls"] += 1
        if n["calls"] == 2:
            raise KeyboardInterrupt  # what a TERM does to a process without a handler
        real(path, audio, sr)

    monkeypatch.setattr(SY, "write_wav", dies_on_second)
    with pytest.raises(KeyboardInterrupt):
        SY.synthesize(out=out, **kw)
    monkeypatch.setattr(SY, "write_wav", real)
    mid = json.loads((out / "synth.json").read_text(encoding="utf-8"))
    assert mid["status"] == "running" and [r["id"] for r in mid["utterances"]] == ["t0"]
    (out / "t1.tmp4242.wav").write_bytes(b"partial")  # what a TERM inside write_wav leaves behind
    assert mid["params"]["weights"] == "ema" and mid["license"] == C.DERIVED_LICENSE
    with pytest.raises(C.RecipeError, match="another checkpoint"):
        SY.synthesize(out=out, **{**kw, "nfe_step": 8})
    done = SY.synthesize(out=out, **kw)
    assert done["status"] == "completed" and done["n_skipped_existing"] == 1 and done["n_written"] == 2
    assert [r["id"] for r in done["utterances"]] == ["t0", "t1", "t2"]
    assert sorted(p.name for p in out.glob("*.wav")) == ["t0.wav", "t1.wav", "t2.wav"]
    (out / "synth.json").unlink()
    with pytest.raises(C.RecipeError, match="no synth.json"):
        SY.synthesize(out=out, **kw)
    again = SY.synthesize(out=out, overwrite=True, **{**kw, "nfe_step": 8})
    assert again["n_written"] == 3 and again["params"]["nfe_step"] == 8


def test_loader_probe_with_spawned_workers(repo):
    """The smoke's full-set loader probe: 2 spawned persistent workers, timed from the second wave."""
    ds = D.load_split(PR.split_dir(repo["root"], "A", "train"), root=repo["root"])
    n_batches = len(C.dynamic_batches(ds.durations, 150, 2))
    lp = TR.probe_loader(ds, frames=150, max_samples=2, num_workers=2)
    assert lp["n_batches"] == n_batches >= 5 and lp["num_workers"] == 2
    assert lp["batches_timed"] == ((n_batches - 1) // 2) * 2 - 2 and lp["sec_per_batch"] > 0
    assert lp["mean_padded_frames"] > 0
    with pytest.raises(C.RecipeError):
        TR.probe_loader(ds, num_workers=9)  # D-023 cap
