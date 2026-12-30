"""eval.select (PREREG 4 checkpoint selection) and eval.tbevents, with a fake synthesiser and a fake selection ASR.

The fake synthesiser writes a wav whose length encodes (step, id); the fake ASR answers from a table keyed by that
length, so each checkpoint's CER is set by the test. TensorBoard files are written with a minimal encoder of the
TFRecord / Event format (the reader was also checked once against torch.utils.tensorboard's SummaryWriter).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import judges as J  # noqa: E402
from eval import select as SEL  # noqa: E402
from eval import tbevents as TB  # noqa: E402
from eval.common import EvalError  # noqa: E402


class FakeJudge(J.Judge):
    """Answers from a table keyed by the wave length (the fake synthesiser encodes (step, id) in it)."""

    def __init__(self, name: str, table: dict[int, str], batch: int = 1):
        super().__init__("cpu", batch, "fake", {"model_sha256": "f" * 64})
        self.name = name
        self.table = table
        self.calls: list[int] = []

    def transcribe_waves(self, waves, batch=None):
        self.calls.append(len(waves))
        return [self.table.get(len(w), "?") for w in waves]


TEXTS = {"v1": "salom dunyo.", "v2": "kitob o'qidim.", "v3": "ota-ona keldi."}
STEPS = (1000, 2000, 3000)


# --------------------------------------------------------------------------------------------- tie rules

def _r(step, err, vl=None, ref=100):
    return {"step": step, "char_errors": err, "ref_chars": ref, "val_loss": vl}


def test_lowest_cer_wins():
    res = SEL.choose([_r(1000, 9, 0.1), _r(2000, 7, 0.9), _r(3000, 8, 0.1)])
    assert res["chosen"]["step"] == 2000 and res["decided_by"] == "cer" and res["cer_tie_steps"] == [2000]


def test_cer_tie_goes_to_lower_val_loss_then_later_step():
    res = SEL.choose([_r(1000, 7, 0.5), _r(2000, 7, 0.4), _r(3000, 7, 0.6), _r(4000, 9, 0.1)])
    assert res["chosen"]["step"] == 2000 and res["decided_by"] == "val_loss"
    res = SEL.choose([_r(1000, 7, 0.4), _r(2000, 7, 0.4), _r(3000, 8, 0.1)])
    assert res["chosen"]["step"] == 2000 and res["decided_by"] == "step"
    res = SEL.choose([_r(1000, 7, None), _r(2000, 7, 0.4), _r(3000, 7, None)])
    assert res["chosen"]["step"] == 2000                          # a missing val loss sorts last
    res = SEL.choose([_r(1000, 7, None), _r(3000, 7, None)])
    assert res["chosen"]["step"] == 3000 and res["decided_by"] == "step"


def test_choice_needs_one_reference_set():
    with pytest.raises(EvalError, match="different references"):
        SEL.choose([_r(1000, 1, ref=100), _r(2000, 1, ref=99)])
    with pytest.raises(EvalError):
        SEL.choose([])


# --------------------------------------------------------------------------------------------- TensorBoard events

def _varint(n: int) -> bytes:
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _ld(field: int, data: bytes) -> bytes:
    return _key(field, 2) + _varint(len(data)) + data


def event(step: int, wall: float, tag: str, value: float, tensor: bool = False, image: bool = False) -> bytes:
    if tensor:
        val = _ld(1, tag.encode()) + _ld(8, _key(1, 0) + _varint(1) + _ld(4, struct.pack("<f", value)))
    elif image:
        val = _ld(1, tag.encode()) + _ld(4, _key(1, 0) + _varint(32) + _ld(4, b"\x89PNG..."))
    else:
        val = _ld(1, tag.encode()) + _key(2, 5) + struct.pack("<f", value)
    return _key(1, 1) + struct.pack("<d", wall) + _key(2, 0) + _varint(step) + _ld(5, _ld(1, val))


def record(data: bytes) -> bytes:
    return struct.pack("<Q", len(data)) + b"\0" * 4 + data + b"\0" * 4


def write_events(path: Path, events: list[bytes], torn_tail: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = record(_key(1, 1) + struct.pack("<d", 1.0) + _ld(3, b"brain.Event:2"))
    blob += b"".join(record(e) for e in events)
    if torn_tail:
        blob += record(event(99999, 9e9, "loss/val_epoch", 0.0))[:-7]
    path.write_bytes(blob)


def test_event_reader(tmp_path):
    run = tmp_path / "run"
    write_events(run / "tensorboard" / "version_0" / "events.out.tfevents.1.host.1.0", [
        event(50, 10.0, "loss/train", 2.0), event(900, 11.0, "loss/val_epoch", 0.70),
        event(900, 11.0, "img", 0.0, image=True), event(1900, 12.0, "loss/val_epoch", 0.50, tensor=True),
        event(2950, 13.0, "loss/val_epoch", 0.65)], torn_tail=True)
    write_events(run / "tensorboard" / "version_1" / "events.out.tfevents.2.host.1.0", [
        event(2950, 20.0, "loss/val_epoch", 0.45)])            # a resumed run re-logged step 2950
    assert TB.tags_in(run) == {"loss/train", "loss/val_epoch"}
    series = TB.scalar_series(run, "loss/val_epoch")
    assert sorted(series) == [900, 1900, 2950] and series[2950][0] == pytest.approx(0.45)
    assert TB.value_at_or_before(series, 2000) == (pytest.approx(0.5), 1900)
    assert TB.value_at_or_before(series, 899) == (None, None)
    tag, vls = SEL.val_losses(run, [1000, 3000])
    assert tag == "tensorboard:loss/val_epoch" and vls[1000] == (pytest.approx(0.7), 900)
    tag, vls = SEL.val_losses(run, [1000], "tensorboard:nope,loss/train")
    assert tag == "tensorboard:loss/train" and vls[1000] == (pytest.approx(2.0), 50)


# --------------------------------------------------------------------------------------------- synth + score

def make_run(tmp: Path, status: str = "completed") -> tuple[Path, Path, Path, Path]:
    run = tmp / "experiments" / "m4_matcha_B_2h_s1"
    (run / "checkpoints").mkdir(parents=True)
    for s in STEPS:
        (run / "checkpoints" / f"step={s:08d}.ckpt").write_bytes(f"ckpt {s}".encode())
    (run / "checkpoints" / "last.ckpt").write_bytes(b"last")
    (run / "run.json").write_text(json.dumps({"status": status, "max_steps": 3000, "steps": 3000}))
    write_events(run / "tensorboard" / "version_0" / "events.out.tfevents.1", [
        event(990, 1.0, "loss/val_epoch", 0.9), event(1990, 2.0, "loss/val_epoch", 0.4),
        event(2990, 3.0, "loss/val_epoch", 0.6)])
    ids = tmp / "ids.txt"
    ids.write_text("v1\nv2\nv3\n", encoding="utf-8")
    manifest = tmp / "val.jsonl"
    manifest.write_text("".join(json.dumps({"id": k, "text_norm": v, "audio_16k": "x"}, ensure_ascii=False) + "\n"
                                for k, v in [*TEXTS.items(), ("v9", "boshqa gap.")]), encoding="utf-8")
    voc = tmp / "g_00200000"
    voc.write_bytes(b"vocoder")
    return run, ids, manifest, voc


def wav_len(step: int, uid: str) -> int:
    return 8000 + 16 * (STEPS.index(step) * 10 + int(uid[1:]))


class FakeSynth:
    def __init__(self):
        self.calls = []

    def __call__(self, *, ckpt, vocoder, texts, out, sr, device):
        step = int(Path(ckpt).name[5:13])
        self.calls.append(step)
        out.mkdir(parents=True, exist_ok=True)
        for line in Path(texts).read_text(encoding="utf-8").splitlines():
            uid = json.loads(line)["id"]
            sf.write(str(out / f"{uid}.wav"), np.full(wav_len(step, uid), 0.05, dtype=np.float32), sr,
                     subtype="PCM_16")
        return {"ckpt_sha256": "c" * 64, "ckpt_global_step": step, "params": {"n_timesteps": 10}}


# what the fake ASR "hears": step 1000 has 3 char errors, steps 2000 and 3000 have 1 each (a CER tie)
HEARD = {1000: {"v1": "salom dunya", "v2": "kitob oqidm", "v3": "ota ona keldi"},
         2000: {"v1": "salom dunyo", "v2": "kitob o'qidim", "v3": "ota ona keld"},
         3000: {"v1": "salom dunya", "v2": "kitob o'qidim", "v3": "ota ona keldi"}}


def fake_asr() -> FakeJudge:
    table = {wav_len(s, uid): text for s, d in HEARD.items() for uid, text in d.items()}
    return FakeJudge("large_char", table)


def args_for(cmd: str, run: Path, ids: Path, manifest: Path, voc: Path | None = None, extra: list[str] = (),
             unfrozen: bool = True):
    argv = [cmd, "--run", str(run), "--ids", str(ids), "--manifest", str(manifest), *extra]
    if unfrozen:                                    # the test sets are not the frozen 50 val ids
        argv.append("--allow-unfrozen")
    if voc is not None:
        argv += ["--vocoder", str(voc)]
    return SEL.build_parser().parse_args(argv)


def test_synth_score_pick_with_tie_rules_and_resume(tmp_path):
    run, ids, manifest, voc = make_run(tmp_path)
    synth = FakeSynth()
    assert SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=synth) == 0
    assert synth.calls == list(STEPS)                                     # last.ckpt takes no part
    texts = (run / "selection" / "texts.jsonl").read_text(encoding="utf-8")
    assert "v9" not in texts and texts.count("\n") == 3
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=synth)
    assert synth.calls == list(STEPS)                                     # done checkpoints are not redone
    asr = fake_asr()
    assert SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr) == 0
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    by_step = {r["step"]: r for r in sel["checkpoints"]}
    assert [by_step[s]["char_errors"] for s in STEPS] == [3, 1, 1]
    assert sel["chosen_step"] == 2000 and sel["decided_by"] == "val_loss" and sel["cer_tie_steps"] == [2000, 3000]
    assert by_step[2000]["val_loss_step"] == 1990 and by_step[3000]["val_loss"] == pytest.approx(0.6)
    assert sel["chosen_ckpt"].endswith("step=00002000.ckpt") and sel["val_loss_tag"] == "tensorboard:loss/val_epoch"
    assert "salom" not in json.dumps(sel)                                 # no text in selection.json
    assert sel["selection_asr_identity"]["model_sha256"] == "f" * 64 and sel["layout"] == "matcha"
    assert sel["selection_set"]["allow_unfrozen"] and not sel["selection_set"]["frozen"]
    n_calls = len(asr.calls)
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr)
    assert len(asr.calls) == n_calls                                      # scores are reused
    (run / "selection.json").unlink()
    assert SEL.cmd_pick(args_for("pick", run, ids, manifest)) == 0
    assert json.loads((run / "selection.json").read_text(encoding="utf-8"))["chosen_step"] == 2000
    # a restricted secondary selection (e.g. the RQ2 equal-steps contrast) goes to its own file
    primary = (run / "selection.json").read_bytes()
    side = run / "selection_upto1000.json"
    assert SEL.cmd_pick(args_for("pick", run, ids, manifest, extra=["--ckpts", "1000", "--out", str(side)])) == 0
    assert json.loads(side.read_text(encoding="utf-8"))["chosen_step"] == 1000
    assert (run / "selection.json").read_bytes() == primary


def test_chosen_reads_another_selection_file(tmp_path, capsys):
    run, ids, manifest, voc = make_run(tmp_path)
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=FakeSynth())
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=fake_asr())
    side = run / "selection_upto1000.json"
    SEL.cmd_pick(args_for("pick", run, ids, manifest, extra=["--ckpts", "1000", "--out", str(side)]))
    capsys.readouterr()
    assert SEL.main(["chosen", "--run", str(run), "--selection", str(side)]) == 0
    assert capsys.readouterr().out.strip().endswith("checkpoints/step=00001000.ckpt")
    assert SEL.main(["chosen", "--run", str(run)]) == 0
    assert capsys.readouterr().out.strip().endswith("checkpoints/step=00002000.ckpt")


class FailingSynth(FakeSynth):
    """Like recipes.m4_matcha.synth on a non-finite output: no wav for `fail_id`, listed in synth.json `failures`."""

    def __init__(self, fail_id: str = "v2"):
        super().__init__()
        self.fail_id = fail_id

    def __call__(self, *, ckpt, vocoder, texts, out, sr, device):
        summary = super().__call__(ckpt=ckpt, vocoder=vocoder, texts=texts, out=out, sr=sr, device=device)
        (out / f"{self.fail_id}.wav").unlink()
        summary["failures"] = [{"id": self.fail_id, "reason": "non-finite output"}]
        (out / "synth.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary


def test_declared_synthesis_failures_count_as_cer_1(tmp_path):
    """Integration with the Matcha failure channel: a declared failure is not a missing wav; it scores CER 1.0."""
    run, ids, manifest, voc = make_run(tmp_path)
    synth = FailingSynth()
    assert SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000"]), synthesize=synth) == 0
    done = json.loads((run / "selection" / "step00001000" / "done.json").read_text(encoding="utf-8"))
    assert done["failed_ids"] == ["v2"] and done["n_wavs"] == 2
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000"]), synthesize=synth)
    assert synth.calls == [1000]                                          # a done step with a failure is not redone
    assert SEL.cmd_score(args_for("score", run, ids, manifest, extra=["--ckpts", "1000"]), judge=fake_asr()) == 0
    row = json.loads((run / "selection.json").read_text(encoding="utf-8"))["checkpoints"][0]
    assert row["audio_failures"] == 1
    utt = [json.loads(ln) for ln in (run / "selection" / "step00001000" / "score_large_char" / "utterances.jsonl")
           .read_text(encoding="utf-8").splitlines() if ln.strip()]
    v2 = next(r for r in utt if r["id"] == "v2")
    assert v2["audio_failure"] == "synth_failed" and v2["hyp_raw"] == v2["hyp"] == ""
    assert v2["char_errors"] == v2["ref_chars"] > 0 and v2["cer"] == 1.0
    assert row["char_errors"] == 1 + v2["ref_chars"]                      # v1 as heard (1), v3 (0), v2 all of it

    class Undeclared(FakeSynth):
        def __call__(self, **kw):
            summary = super().__call__(**kw)
            (kw["out"] / "v3.wav").unlink()
            return summary

    with pytest.raises(EvalError, match="not declared failed"):
        SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "2000"]), synthesize=Undeclared())


def test_chosen_prints_only_the_checkpoint(tmp_path, capsys):
    run, ids, manifest, voc = make_run(tmp_path)
    assert SEL.main(["chosen", "--run", str(run)]) == 1
    assert capsys.readouterr().out == ""                                 # errors go to stderr only
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=FakeSynth())
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=fake_asr())
    capsys.readouterr()
    assert SEL.main(["chosen", "--run", str(run)]) == 0
    assert capsys.readouterr().out.strip().endswith("checkpoints/step=00002000.ckpt")


def test_a_new_checkpoint_or_vocoder_is_synthesised_again(tmp_path):
    run, ids, manifest, voc = make_run(tmp_path)
    synth = FakeSynth()
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000", "step=00002000.ckpt"]),
                  synthesize=synth)
    assert synth.calls == [1000, 2000]
    voc.write_bytes(b"another vocoder")
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000"]), synthesize=synth)
    assert synth.calls == [1000, 2000, 1000]
    with pytest.raises(EvalError, match="step=00004000"):
        SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "4000"]), synthesize=synth)


def test_score_refuses_unsynthesised_checkpoints_and_incomplete_runs(tmp_path):
    run, ids, manifest, voc = make_run(tmp_path, status="interrupted")
    with pytest.raises(EvalError, match="not 'completed'"):
        SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=FakeSynth())
    synth = FakeSynth()
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--allow-incomplete", "--ckpts", "1000"]),
                  synthesize=synth)
    with pytest.raises(EvalError, match="not synthesised"):
        SEL.cmd_score(args_for("score", run, ids, manifest, extra=["--allow-incomplete"]), judge=fake_asr())
    assert SEL.cmd_score(args_for("score", run, ids, manifest, extra=["--allow-incomplete", "--ckpts", "1000"]),
                         judge=fake_asr()) == 0
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    assert sel["allow_incomplete"] and sel["run_state"]["status"] == "interrupted"


def test_changed_selection_texts_are_refused(tmp_path):
    run, ids, manifest, voc = make_run(tmp_path)
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000"]), synthesize=FakeSynth())
    ids.write_text("v1\nv2\n", encoding="utf-8")
    with pytest.raises(EvalError, match="another selection text set"):
        SEL.cmd_synth(args_for("synth", run, ids, manifest, voc, ["--ckpts", "1000"]), synthesize=FakeSynth())


def test_main_reports_errors_as_exit_1(tmp_path):
    assert SEL.main(["pick", "--run", str(tmp_path / "nope")]) == 1


# --------------------------------------------------------------------------------------------- fixes (review round 1)

def test_frozen_selection_set_is_required(tmp_path):
    ids50 = [f"v{i}" for i in range(1, 51)]
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(ids50) + "\n", encoding="utf-8")
    manifest = tmp_path / "val.jsonl"
    manifest.write_text("".join(json.dumps({"id": i, "text_norm": "salom dunyo."}) + "\n" for i in ids50),
                        encoding="utf-8")
    from eval.common import sha256_file

    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"selection_val50_ids.txt": sha256_file(ids),
                                  "manifests": {"val.jsonl": sha256_file(manifest)}}), encoding="utf-8")
    rec = SEL.check_frozen(ids, manifest, False, freeze)
    assert rec["frozen"] and rec["n_ids"] == 50 and rec["ids_file_sha256"] == sha256_file(ids)
    ids.write_text("\n".join(ids50[:49]) + "\n", encoding="utf-8")            # another file, 49 ids
    with pytest.raises(EvalError, match="not the frozen one"):
        SEL.check_frozen(ids, manifest, False, freeze)
    rec = SEL.check_frozen(ids, manifest, True, freeze)
    assert not rec["frozen"] and rec["allow_unfrozen"] and len(rec["problems"]) == 2
    repo = SEL.check_frozen(ROOT / SEL.SELECTION_IDS, manifest, True)          # the real frozen ids file
    assert not any("selection_val50_ids" in p or "selection ids" in p for p in repo["problems"])


def write_step(d: Path, step: int, skip: tuple[str, ...] = ()) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for uid in TEXTS:
        if uid not in skip:
            sf.write(str(d / f"{uid}.wav"), np.full(wav_len(step, uid), 0.05, dtype=np.float32), 16000,
                     subtype="PCM_16")


def base_run(tmp: Path, name: str) -> tuple[Path, Path, Path]:
    run = tmp / "experiments" / name
    (run / "checkpoints").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"status": "completed", "max_steps": 3000, "steps": 3000}))
    ids = tmp / "ids.txt"
    ids.write_text("v1\nv2\nv3\n", encoding="utf-8")
    manifest = tmp / "val.jsonl"
    manifest.write_text("".join(json.dumps({"id": k, "text_norm": v}, ensure_ascii=False) + "\n"
                                for k, v in TEXTS.items()), encoding="utf-8")
    return run, ids, manifest


def test_vits_layout_with_synth_failures(tmp_path, capsys):
    run, ids, manifest = base_run(tmp_path, "m5_mms_ft_s1")
    for s in STEPS:
        c = run / "checkpoints" / f"checkpoint-{s}"
        c.mkdir()
        (c / "model.safetensors").write_bytes(b"w" * 10)
        (c / "state.json").write_text(json.dumps({"files": {"model.safetensors": 10}, "resumable": False}))
        d = run / "selection" / f"step{s:08d}"
        write_step(d, s, skip=("v3",) if s == 3000 else ())
        fails = [{"id": "v3", "reason": "non-finite output"}] if s == 3000 else []
        (d / "synth.json").write_text(json.dumps({"failures": fails, "params": {}}))
        (d / "done.json").write_text(json.dumps({"step": s, "ckpt": f"checkpoints/checkpoint-{s}",
                                                 "ckpt_sha256": "a" * 64, "failures": fails}))
    (run / "checkpoints" / "checkpoint-4000").mkdir()                 # incomplete: no state.json, not a candidate
    write_events(run / "tensorboard" / "events.out.tfevents.1", [event(2000, 1.0, "loss/val", 0.5),
                                                                  event(3000, 2.0, "loss/val", 0.4)])
    with pytest.raises(EvalError, match="Matcha checkpoints only"):
        SEL.cmd_synth(args_for("synth", run, ids, manifest, tmp_path / "g"), synthesize=FakeSynth())
    asr = fake_asr()
    assert SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr) == 0
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    by = {r["step"]: r for r in sel["checkpoints"]}
    assert sel["layout"] == "vits" and sorted(by) == list(STEPS)
    assert by[3000]["audio_failures"] == 1 and by[3000]["char_errors"] == 1 + len("ota ona keldi")
    assert sel["chosen_step"] == 2000 and sel["val_loss_tag"] == "tensorboard:loss/val"
    assert by[2000]["val_loss"] == pytest.approx(0.5) and by[1000]["val_loss"] is None
    capsys.readouterr()
    assert SEL.main(["chosen", "--run", str(run)]) == 0
    assert capsys.readouterr().out.strip().endswith("checkpoints/checkpoint-2000")
    rows = [json.loads(x) for x in (run / "selection" / "step00003000" / SEL.SCORE_DIR / "utterances.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    v3 = next(r for r in rows if r["id"] == "v3")
    assert v3["audio_failure"] == "synth_failed" and v3["audio_flags"] == ["synth_reason=non_finite_output"]


def test_f5_layout_and_overrides(tmp_path):
    run, ids, manifest = base_run(tmp_path, "m6_f5_A_s1")
    for s in STEPS:
        (run / "checkpoints" / f"step={s:08d}.pt").write_bytes(b"f5")
        d = run / "synth" / f"val50_step={s:08d}"
        write_step(d, s)
        (d / "synth.json").write_text(json.dumps({"failures": {}, "ckpt_sha256": "b" * 64}))
    (run / "checkpoints" / "model_last.pt").write_bytes(b"last")
    (run / "val_loss.json").write_text(json.dumps({"setting": {}, "steps": {"2000": {"val_loss": 0.5},
                                                                           "3000": {"val_loss": 0.3}}}))
    assert SEL.cmd_score(args_for("score", run, ids, manifest), judge=fake_asr()) == 0
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    assert sel["layout"] == "f5" and sel["chosen_step"] == 3000 and sel["decided_by"] == "val_loss"
    assert sel["chosen_ckpt"].endswith("checkpoints/step=00003000.pt") and sel["val_loss_tag"] == "json:val_loss.json"
    # the same folders through the generic overrides, with the tie broken by a metrics.jsonl key instead
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        {"step": 1900, "val_loss_mel_kl": 0.2}, {"step": 2950, "val_loss_mel_kl": 0.9}, {"step": 2950, "x": 1}]))
    assert SEL.cmd_pick(args_for("pick", run, ids, manifest, extra=[
        "--layout", "f5", "--step-dirs", str(run / "synth"), "--val-loss", "jsonl:metrics.jsonl:val_loss_mel_kl"])) == 0
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    assert sel["chosen_step"] == 2000 and sel["checkpoints"][1]["val_loss_step"] == 1900
    with pytest.raises(EvalError, match="layout"):
        SEL.detect_layout(tmp_path / "nothing")
    # an F5 synthesis interrupted after its first wav (synth.json status "running") is not a synthesised step
    d = run / "synth" / f"val50_step={STEPS[0]:08d}"
    (d / "synth.json").write_text(json.dumps({"failures": {}, "status": "running"}))
    with pytest.raises(EvalError, match="not synthesised"):
        SEL.cmd_score(args_for("score", run, ids, manifest), judge=fake_asr())
    (d / "synth.json").write_text(json.dumps({"failures": {}, "ckpt_sha256": "b" * 64, "status": "completed"}))
    assert SEL.Plan(run).synthesised(STEPS[0])


def test_missing_summary_is_rebuilt_and_changed_audio_is_rescored(tmp_path):
    import os

    run, ids, manifest, voc = make_run(tmp_path)
    SEL.cmd_synth(args_for("synth", run, ids, manifest, voc), synthesize=FakeSynth())
    asr = fake_asr()
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr)
    n_calls = len(asr.calls)
    s1 = SEL.step_dir(run, 1000) / SEL.SCORE_DIR
    (s1 / "summary.json").unlink()                     # killed between the last row and write_json
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr)
    assert len(asr.calls) == n_calls and (s1 / "summary.json").is_file()   # rebuilt, nothing rescored
    loaded: list[int] = []
    lazy = SEL._LazyJudge(lambda: loaded.append(1) or fake_asr())
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=lazy)
    assert loaded == []                                 # every step done: the ASR is never loaded
    wav = SEL.step_dir(run, 2000) / "v1.wav"
    st = wav.stat()
    os.utime(wav, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))      # re-synthesised audio
    SEL.cmd_score(args_for("score", run, ids, manifest), judge=asr)
    assert len(asr.calls) == n_calls + 3                # step 2000 scored again
    assert len(list(SEL.step_dir(run, 2000).glob(f"{SEL.SCORE_DIR}.stale-*"))) == 1
    cfg_path = SEL.step_dir(run, 3000) / SEL.SCORE_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["judges"]["large_char"]["identity"]["device_type"] = "cuda"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(EvalError, match="different selection ASR"):
        SEL.cmd_pick(args_for("pick", run, ids, manifest))
