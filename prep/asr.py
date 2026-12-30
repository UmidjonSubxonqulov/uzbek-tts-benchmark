"""ASR model access for alignment and the CER check (CONTRACTS 3.2 steps 4-5, 3.4).

The model is the ASR project's LARGE char CTC run, loaded with `third_party.asr_ctc.model.load_char_model` from
`models/asr/large_char_s1/` (written by the copy_asr step) or, for the laptop plumbing test, from the ASR experiment
folder in place. Batches are formed by duration (sorted, padded seconds <= budget) and run on one device; an
out-of-memory batch is split in halves down to single utterances.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prep.common import PrepError, log
from prep.textunits import ASR_CHARS


def batches_by_duration(durations: Sequence[float], budget_s: float, max_items: int = 64) -> list[list[int]]:
    """Index batches, longest first, with max duration x batch size <= budget (an over-budget item is alone)."""
    order = sorted(range(len(durations)), key=lambda i: (-float(durations[i]), i))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0.0
    for i in order:
        d = float(durations[i])
        new_max = max(cur_max, d)
        if cur and (new_max * (len(cur) + 1) > budget_s or len(cur) >= max_items):
            batches.append(cur)
            cur, cur_max = [], 0.0
            new_max = d
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def load_model(model_dir: Path, device: str, *, encoder_config: Path | None = None, precision: str = "auto",
               verify_sha256: bool = True) -> Any:
    """Load the CHAR CTC model and check that its alphabet is the one `to_asr_alphabet` produces.

    Configuration problems (no CUDA, missing or mismatching model files) are raised as PrepError."""
    import torch

    from third_party.asr_ctc.model import AsrModelError, load_char_model

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise PrepError(f"--device {device}: CUDA is not available (torch {torch.__version__}); run inside the "
                        "Slurm job or pass --device cpu")
    try:
        model = load_char_model(Path(model_dir), device, encoder_config=encoder_config, precision=precision,
                                verify_sha256=verify_sha256)
    except (AsrModelError, FileNotFoundError) as err:
        raise PrepError(f"ASR model in {model_dir}: {err}") from None
    letters = set(model.tokenizer.tokens[2:])
    if letters != set(ASR_CHARS):
        raise PrepError(f"ASR vocab {sorted(letters)} differs from the expected alphabet {sorted(ASR_CHARS)}")
    log(f"asr model: {model.info.get('run_id')} step {model.info.get('best_step')} on {model.device} "
        f"({model.precision}), vocab {model.tokenizer.vocab_size}, sha256 {model.model_sha256[:12]}")
    return model


def run_batches(model: Any, keys: Sequence[str], load_wave: Callable[[str], np.ndarray], durations: Sequence[float],
                budget_s: float) -> Iterator[tuple[str, np.ndarray | None]]:
    """(key, log-probs (T, V) float32) for every key, batch by batch; None for an item that ran out of memory alone."""
    import gc

    import torch

    def forward(idx: list[int], waves: list[np.ndarray]) -> Iterator[tuple[int, np.ndarray | None]]:
        try:
            out = model.log_probs(waves)
        except torch.OutOfMemoryError:
            # Only note the failure here. While the handler runs, the exception's traceback keeps the failed call's
            # frames, and with them its GPU inputs and activations, alive; retrying inside it would run every
            # smaller batch with that memory still allocated (PyTorch FAQ, "out of memory exception handler").
            out = None
        if out is not None:
            yield from zip(idx, out)
            return
        gc.collect()                                 # frames in reference cycles, if any
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        if len(idx) == 1:
            log("asr: out of memory on a single utterance; marked as failed")
            yield idx[0], None
            return
        half = (len(idx) + 1) // 2
        yield from forward(idx[:half], waves[:half])
        yield from forward(idx[half:], waves[half:])

    for batch in batches_by_duration(durations, budget_s):
        waves = [load_wave(keys[i]) for i in batch]
        for i, lp in forward(batch, waves):
            yield keys[i], lp


# --------------------------------------------------------------------------------------------- CER

def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings (rapidfuzz when installed, else an exact numpy DP)."""
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        return _edit_distance_np(a, b)
    return int(Levenshtein.distance(a, b))


def _edit_distance_np(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    ref = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    hyp = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    m = len(ref)
    ar = np.arange(m + 1, dtype=np.int64)
    row = ar.copy()
    for i, ch in enumerate(hyp, start=1):
        sub = row[:-1] + (ref != ch)
        dele = row[1:] + 1
        tmp = np.empty(m + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(sub, dele)
        # insertions along the row: new[j] = min_k<=j tmp[k] + (j - k)
        row = np.minimum.accumulate(tmp - ar) + ar
    return int(row[-1])


def cer(ref: str, hyp: str) -> float:
    """Character error rate with spaces counted (as jiwer.cer); an empty reference gives 0.0 / 1.0."""
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)
