"""F5 dataset export for both variants, the shared vocabulary and the fixed reference clip (run.py prepare).

Layout (git-ignored: the strings are derived from FeruzaSpeech transcripts):

    data/processed/f5/vocab.txt                    pretrained F5 vocab + missing characters (shared by A and A+·)
    data/processed/f5/<variant>/vocab.txt          byte-identical copy (F5 dataset format)
    data/processed/f5/<variant>/<split>/raw.arrow  rows {audio_path, text: list of characters, duration}
    data/processed/f5/<variant>/<split>/duration.json   {"duration": [...]} in row order (drives the batch sampler)
    data/processed/f5/<variant>/export.json        counts, hours, sha256s, skipped ids (never text)
    data/processed/f5/export.json                  both variants: vocab, ids and durations hashes (pairing check)
    data/processed/f5/reference.json               the fixed reference clip: id, audio sha256, rule (no text)

Rules:
- Source: `data/manifests/feruza_{train,val}.jsonl`, fields `id`, `audio_24k`, `text_norm`, `duration`
  (CONTRACTS 3.3). Audio paths in raw.arrow stay repo-relative; `data.SoundfileDataset` resolves them.
- Both variants are built from the same records in one pass: a record whose A or A+· string cannot be built, whose
  audio is missing / not 24 kHz mono, or whose duration is outside F5's 0.3-30 s window is skipped in BOTH (the
  item order, the durations and hence the frame batches are identical; `export.json` holds the hashes). Any skip
  stops the export unless `--max-skip-frac` allows it.
- Durations come from the 24 kHz file header (`soundfile.info`, as upstream prepare_csv_wavs.py), not from the
  manifest; the largest difference to the manifest value is recorded.
- `raw.arrow` is written with `datasets.arrow_writer.ArrowWriter`, as upstream prepare_csv_wavs.py does, and is
  never replaced by different content without `--force` (a run may be training on it).
- Our own writer replaces `prepare_csv_wavs.py`, whose `convert_char_to_pinyin` would corrupt A+· (notes #1).
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable

from recipes.m6_f5 import text as TX
from recipes.m6_f5.common import (BASE_VOCAB, EXPORT_DIR, HOP, SAMPLE_RATE, VARIANT_DESCRIPTIONS, VARIANTS, WEIGHTS,
                                  RecipeError, atomic_write_text, iter_jsonl, log, manifest_path, read_json, rel_to,
                                  sha256_file, sha256_lines, utc_now, write_json)

BASE_VOCAB_SHA256 = WEIGHTS["f5tts_v1_base"]["files"]["F5TTS_v1_Base/vocab.txt"]["sha256"]
# Our LF vocab.txt when nothing is added = upstream src/f5_tts/infer/examples/vocab.txt (the LF copy of the same
# 2545 tokens), sha256 below; verified on the pinned source.
UNEXTENDED_VOCAB_SHA256 = "4e173934be56219eb38759fa8d4c48132d5a34454f0c44abce409bcf6a07ec46"
MIN_S, MAX_S = 0.3, 30.0  # CustomDataset.__getitem__ substitutes the next row outside this window: never let it
REF_RULE = {
    "source": "feruza_train.jsonl (never val or test)",
    "duration_s": [4.0, 8.0],
    "text": "one sentence: text_norm ends with '.', no other '.', '?' or '!'",
    "quality": "asr_cer == 0, clip_frac == 0, snr_db >= 30, resegmented false, no text_flags / flags",
    "choice": "speaking rate (ref frames per byte of the F5 reference string) closest to the median over all "
              "exported train items; ties: smallest id",
}


def export_root(root: Path) -> Path:
    return Path(root) / EXPORT_DIR


def variant_dir(root: Path, variant: str) -> Path:
    return export_root(root) / variant


def split_dir(root: Path, variant: str, split: str) -> Path:
    return variant_dir(root, variant) / split


# --------------------------------------------------------------------------------------------- rows

def audio_info(path: Path) -> tuple[int, int, int]:
    """(samplerate, channels, frames) of a wav header."""
    import soundfile as sf

    info = sf.info(str(path))
    return int(info.samplerate), int(info.channels), int(info.frames)


def build_rows(records, root: Path, cmap: dict[str, int], *, label: str = "records"
               ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per usable record with both F5 strings, the repo-relative 24 kHz path and the header duration."""
    root = Path(root).resolve()
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    max_diff = 0.0
    n_rows = 0
    for rec in records:
        n_rows += 1
        rid = str(rec.get("id"))
        audio = rec.get("audio_24k")
        if not audio:
            raise RecipeError(f"{label}: record {rid} has no audio_24k")
        try:
            strings = TX.f5_strings(str(rec.get("text_norm") or ""))
            for s in strings.values():
                TX.check_in_vocab(s, cmap)
        except ValueError as e:  # only code-point messages are kept (SafeTextError); never transcript text
            skipped.append({"id": rid, "reason": "text", "detail": TX.error_detail(e)})
            continue
        wav = root / audio
        if not wav.is_file():
            skipped.append({"id": rid, "reason": "missing_audio"})
            continue
        sr, ch, frames = audio_info(wav)
        if sr != SAMPLE_RATE or ch != 1:
            skipped.append({"id": rid, "reason": f"audio_format_{sr}Hz_{ch}ch"})
            continue
        dur = frames / sr
        if not MIN_S <= dur <= MAX_S:
            skipped.append({"id": rid, "reason": "duration_range"})
            continue
        if rec.get("duration") is not None:
            max_diff = max(max_diff, abs(dur - float(rec["duration"])))
        rows.append({"id": rid, "audio_path": rel_to(wav, root), "duration": dur, "samples": frames,
                     "strings": strings})
    info = {"n_rows": n_rows, "n_items": len(rows), "skipped": skipped,
            "hours": round(sum(r["duration"] for r in rows) / 3600.0, 4),
            "max_duration_s": round(max((r["duration"] for r in rows), default=0.0), 3),
            "max_manifest_duration_diff_s": round(max_diff, 4),
            "ids_sha256": sha256_lines(r["id"] for r in rows),
            "durations_sha256": sha256_lines(repr(r["duration"]) for r in rows)}
    return rows, info


def check_skips(info: dict[str, Any], max_skip_frac: float, label: str) -> None:
    n_skip = len(info["skipped"])
    if n_skip and n_skip > max_skip_frac * max(1, info["n_rows"]):
        reasons: dict[str, int] = {}
        for s in info["skipped"]:
            reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
        raise RecipeError(f"{label}: {n_skip} of {info['n_rows']} items cannot be exported {reasons} "
                          f"(allowed fraction {max_skip_frac})")


# --------------------------------------------------------------------------------------------- writers

def write_raw_arrow(path: Path, rows: list[dict[str, Any]]) -> None:
    """Upstream `prepare_csv_wavs.save_prepped_dataset`: `ArrowWriter(path).write(row)` per row, `finalize()`."""
    from datasets.arrow_writer import ArrowWriter

    with ArrowWriter(path=str(path)) as writer:
        for row in rows:
            writer.write(row)
        writer.finalize()


def arrow_rows(rows: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    return [{"audio_path": r["audio_path"], "text": list(r["strings"][variant]), "duration": r["duration"]}
            for r in rows]


def _replace_checked(tmp: Path, dst: Path, *, force: bool) -> str:
    """Move `tmp` to `dst` unless an identical file exists; a different existing file needs `force`."""
    if dst.is_file():
        if sha256_file(dst) == sha256_file(tmp):
            tmp.unlink()
            return "unchanged"
        if not force:
            tmp.unlink()
            raise RecipeError(f"{dst} exists with different content (manifest, frontend or vocab changed). Runs "
                              "may be using it; re-export deliberately with `prepare --force` and start new runs")
    os.replace(tmp, dst)
    return "written"


def write_split(out_dir: Path, rows: list[dict[str, Any]], variant: str, *, force: bool,
                writer: Callable[[Path, list[dict[str, Any]]], None] | None = None) -> dict[str, Any]:
    """raw.arrow + duration.json of one (variant, split) into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"raw.arrow.tmp{os.getpid()}"
    (writer or write_raw_arrow)(tmp, arrow_rows(rows, variant))
    status = _replace_checked(tmp, out_dir / "raw.arrow", force=force)
    dur_text = json.dumps({"duration": [r["duration"] for r in rows]}, ensure_ascii=False)
    dtmp = out_dir / f"duration.json.tmp{os.getpid()}"
    atomic_write_text(dtmp, dur_text)
    dstatus = _replace_checked(dtmp, out_dir / "duration.json", force=force)
    n_chars = sum(len(r["strings"][variant]) for r in rows)
    return {"raw_arrow_sha256": sha256_file(out_dir / "raw.arrow"),
            "duration_json_sha256": sha256_file(out_dir / "duration.json"), "status": status,
            "duration_status": dstatus, "n_chars": n_chars,
            "n_syl_sep": sum(r["strings"][variant].count(TX.SYL_SEP) for r in rows)}


def write_vocab_files(root: Path, vocab: list[str], *, force: bool) -> dict[str, Any]:
    """The shared vocab plus one byte-identical copy per variant directory."""
    text = TX.vocab_text(vocab)
    paths = [export_root(root) / "vocab.txt"] + [variant_dir(root, v) / "vocab.txt" for v in VARIANTS]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"vocab.txt.tmp{os.getpid()}")
        atomic_write_text(tmp, text)
        _replace_checked(tmp, p, force=force)
    shas = {rel_to(p, root): sha256_file(p) for p in paths}
    if len(set(shas.values())) != 1:
        raise RecipeError(f"vocab copies differ: {shas}")
    return {"vocab": rel_to(paths[0], root), "vocab_sha256": TX.vocab_sha256(vocab), "copies": shas}


# --------------------------------------------------------------------------------------------- reference clip

def speaking_rate(row: dict[str, Any]) -> float:
    """Mel frames per UTF-8 byte of the F5 reference string: what the duration rule would use with this clip."""
    return (row["samples"] // HOP) / len(TX.upstream_ref_text(row["strings"]["A"]).encode("utf-8"))


def _ref_ok(rec: dict[str, Any], row: dict[str, Any]) -> bool:
    lo, hi = REF_RULE["duration_s"]
    t = str(rec.get("text_norm") or "")
    return (lo <= row["duration"] <= hi and t.endswith(".") and t.count(".") == 1 and "?" not in t
            and "!" not in t and rec.get("asr_cer") == 0 and rec.get("clip_frac") == 0
            and float(rec.get("snr_db") or 0.0) >= 30.0 and rec.get("resegmented") is False
            and not rec.get("text_flags") and not rec.get("flags"))


def pick_reference(records: list[dict[str, Any]], rows: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    """The fixed F5 reference clip (D-F5-6), chosen by `REF_RULE` without looking at any model output."""
    if not rows:
        raise RecipeError("no exported train rows to choose a reference from")
    by_id = {str(r.get("id")): r for r in records}
    median = statistics.median(speaking_rate(r) for r in rows)
    cands = [r for r in rows if _ref_ok(by_id[r["id"]], r)]
    if not cands:
        raise RecipeError(f"no train clip satisfies the reference rule {REF_RULE}")
    best = min(cands, key=lambda r: (abs(speaking_rate(r) - median), r["id"]))
    wav = Path(root) / best["audio_path"]
    rec = by_id[best["id"]]
    return {"id": best["id"], "audio_24k": best["audio_path"], "audio_sha256": sha256_file(wav),
            "samples": best["samples"], "duration_s": round(best["duration"], 4),
            "speaking_rate_frames_per_byte": round(speaking_rate(best), 4),
            "median_rate_frames_per_byte": round(median, 4), "n_candidates": len(cands),
            "snr_db": rec.get("snr_db"), "asr_cer": rec.get("asr_cer"), "rule": REF_RULE, "chosen_at": utc_now()}


# --------------------------------------------------------------------------------------------- driver

def load_base_vocab(path: Path, expected_sha256: str | None = BASE_VOCAB_SHA256) -> tuple[list[str], str]:
    path = Path(path)
    if not path.is_file():
        raise RecipeError(f"base vocab {path} missing: run `python -m recipes.m6_f5.run download` first")
    sha = sha256_file(path)
    if expected_sha256 and sha != expected_sha256:
        raise RecipeError(f"base vocab {path} sha256 {sha} != pinned {expected_sha256}")
    return TX.read_vocab(path), sha


def prepare(root: Path, *, base_vocab: Path = BASE_VOCAB, base_vocab_sha256: str | None = BASE_VOCAB_SHA256,
            splits: tuple[str, ...] = ("train", "val"), force: bool = False, max_skip_frac: float = 0.0,
            writer: Callable[[Path, list[dict[str, Any]]], None] | None = None,
            reference: bool = True) -> dict[str, Any]:
    """Export both variants of `splits`; returns the summary written to data/processed/f5/export.json."""
    root = Path(root).resolve()
    TX._frontend_check()
    base, base_sha = load_base_vocab(base_vocab, base_vocab_sha256)
    vocab, added = TX.extend_vocab(base, TX.F5_INVENTORY)
    cmap = TX.char_map(vocab)
    vinfo = write_vocab_files(root, vocab, force=force)
    vinfo.update({"base_vocab": rel_to(base_vocab, root), "base_vocab_sha256": base_sha, "base_size": len(base),
                  "size": len(vocab), "added": [f"U+{ord(c):04X}" for c in added],
                  "ids": {f"U+{ord(c):04X}": cmap[c] for c in TX.F5_INVENTORY},
                  "equals_upstream_lf_vocab": vinfo["vocab_sha256"] == UNEXTENDED_VOCAB_SHA256})
    if added:
        log(f"WARNING: vocab extended by {vinfo['added']}: the text embedding gains {len(added)} rows (seed 666)")
    summary: dict[str, Any] = {"exported_at": utc_now(), "vocab": vinfo, "splits": {}, "variants": {}}
    reports = {v: read_json(variant_dir(root, v) / "export.json", default={}) or {} for v in VARIANTS}
    train_rows: list[dict[str, Any]] | None = None
    train_records: list[dict[str, Any]] | None = None
    for split in splits:
        man = manifest_path(root, split)
        if not man.is_file():
            raise RecipeError(f"manifest not found: {man}")
        records = list(iter_jsonl(man))
        rows, info = build_rows(records, root, cmap, label=man.name)
        check_skips(info, max_skip_frac, split)
        info.update({"manifest": rel_to(man, root), "manifest_sha256": sha256_file(man)})
        summary["splits"][split] = {k: info[k] for k in ("n_rows", "n_items", "hours", "ids_sha256",
                                                         "durations_sha256", "manifest_sha256")}
        for v in VARIANTS:
            res = write_split(split_dir(root, v, split), rows, v, force=force, writer=writer)
            reports[v].setdefault("splits", {})[split] = {
                **info, **res, "dir": rel_to(split_dir(root, v, split), root), "exported_at": utc_now()}
            log(f"prepare {v}/{split}: {info['n_items']} items, {info['hours']} h, {len(info['skipped'])} skipped, "
                f"raw.arrow {res['status']}")
        if split == "train":
            train_rows, train_records = rows, records
    for v in VARIANTS:
        reports[v].update({"variant": v, "description": VARIANT_DESCRIPTIONS[v], "vocab": vinfo})
        write_json(variant_dir(root, v) / "export.json", reports[v])
        summary["variants"][v] = {s: {k: reports[v]["splits"][s][k] for k in ("raw_arrow_sha256",
                                                                               "duration_json_sha256", "n_chars",
                                                                               "n_syl_sep")}
                                  for s in reports[v].get("splits", {})}
    for s in splits:  # pairing: identical durations files for A and A+·
        shas = {summary["variants"][v][s]["duration_json_sha256"] for v in VARIANTS}
        if len(shas) != 1:
            raise RecipeError(f"{s}: duration.json differs between variants")
    if reference and train_rows is not None:
        ref = pick_reference(train_records or [], train_rows, root)
        old = read_json(export_root(root) / "reference.json", default=None)
        if old and old.get("id") != ref["id"] and not force:
            raise RecipeError(f"reference.json holds {old.get('id')}, the rule now gives {ref['id']} (data "
                              "changed?); use --force deliberately, before any synthesis")
        if not old or old.get("id") != ref["id"] or old.get("audio_sha256") != ref["audio_sha256"]:
            write_json(export_root(root) / "reference.json", ref)
        summary["reference"] = {"id": ref["id"], "audio_sha256": ref["audio_sha256"]}
        log(f"reference clip: {ref['id']} ({ref['duration_s']} s, {ref['n_candidates']} candidates)")
    write_json(export_root(root) / "export.json", summary)
    return summary


def peek_export(root: Path, variant: str, split: str = "train") -> dict[str, Any]:
    """Read-only view of an existing export for `train` (raises if missing)."""
    root = Path(root).resolve()
    d = split_dir(root, variant, split)
    rep = read_json(variant_dir(root, variant) / "export.json", default=None) or {}
    info = (rep.get("splits") or {}).get(split)
    missing = [rel_to(p, root) for p in (d / "raw.arrow", d / "duration.json", export_root(root) / "vocab.txt")
               if not p.is_file()]
    if missing or not info:
        raise RecipeError(f"{variant}/{split} is not exported (missing {missing or ['export.json entry']}): run "
                          "`python -m recipes.m6_f5.run prepare` inside a job first")
    for name, key in (("raw.arrow", "raw_arrow_sha256"), ("duration.json", "duration_json_sha256")):
        if sha256_file(d / name) != info[key]:
            raise RecipeError(f"{d / name} changed after export.json was written; re-run prepare")
    return {"dir": d, "info": info, "vocab_path": export_root(root) / "vocab.txt",
            "vocab_sha256": sha256_file(export_root(root) / "vocab.txt")}


def export_records(records: list[dict[str, Any]], root: Path, out_dir: Path, variant: str, vocab_path: Path, *,
                   writer: Callable[[Path, list[dict[str, Any]]], None] | None = None) -> dict[str, Any]:
    """raw.arrow + duration.json of an arbitrary record list (smoke subsets) with an existing vocab."""
    cmap = TX.char_map(TX.read_vocab(vocab_path))
    rows, info = build_rows(records, root, cmap, label=str(out_dir))
    check_skips(info, 0.0, str(out_dir))
    res = write_split(out_dir, rows, variant, force=True, writer=writer)
    return {**info, **res, "dir": str(out_dir)}
