"""Scalars from TensorBoard event files without TensorFlow / tensorboard (standard library only).

Used for the PREREG 4 tie rule (lower validation loss) of checkpoint selection: Matcha's Lightning TensorBoardLogger
writes `<run>/tensorboard/version_N/events.out.tfevents.*`; a resumed run adds a new version folder.

Format: TFRecord framing (uint64 length, uint32 masked CRC of the length, `length` bytes, uint32 masked CRC of the
data; little-endian) around `tensorflow.Event` protobufs: `wall_time` (field 1, double), `step` (2, int64),
`summary` (5) -> repeated `value` (1) -> `tag` (1, string) and `simple_value` (2, float) or `tensor` (8, a
TensorProto: dtype (1), tensor_content (4), float_val (5), double_val (6)). Only those fields are decoded; every
other field (images, histograms, graphs, metadata) is skipped by its wire type. CRCs are not verified; a truncated
last record (a run killed while writing) is ignored.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator
from pathlib import Path


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def _fields(buf: bytes) -> Iterator[tuple[int, int, object]]:
    """(field number, wire type, value) of one protobuf message: int (varint), bytes (length-delimited / fixed)."""
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            ln, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + ln], pos + ln
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:                                           # groups (3, 4) are not used by Event
            raise ValueError(f"unsupported wire type {wire}")
        if pos > n:
            raise ValueError("truncated field")
        yield field, wire, val


def _tensor_value(buf: bytes) -> float | None:
    dtype = 0
    content = b""
    floats: list[float] = []
    for f, w, v in _fields(buf):
        if f == 1 and w == 0:
            dtype = int(v)  # type: ignore[arg-type]
        elif f == 4 and w == 2:
            content = bytes(v)  # type: ignore[arg-type]
        elif f == 5:
            if w == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))  # type: ignore[arg-type]
            elif w == 5:
                floats.append(struct.unpack("<f", v)[0])  # type: ignore[arg-type]
        elif f == 6:
            if w == 2:
                floats.extend(struct.unpack(f"<{len(v) // 8}d", v))  # type: ignore[arg-type]
            elif w == 1:
                floats.append(struct.unpack("<d", v)[0])  # type: ignore[arg-type]
    if floats:
        return float(floats[0])
    if content:
        if dtype == 1 and len(content) >= 4:            # DT_FLOAT
            return float(struct.unpack("<f", content[:4])[0])
        if dtype == 2 and len(content) >= 8:            # DT_DOUBLE
            return float(struct.unpack("<d", content[:8])[0])
    return None


def records(path: Path) -> Iterator[bytes]:
    """Payloads of the TFRecord file `path` (a truncated last record is dropped)."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (length,) = struct.unpack("<Q", head[:8])
            data = f.read(length)
            tail = f.read(4)
            if len(data) < length or len(tail) < 4:
                return
            yield data


def scalars_in_file(path: Path, tags: Iterable[str] | None = None) -> Iterator[tuple[str, int, float, float]]:
    """(tag, step, wall_time, value) of every scalar summary value in one event file."""
    want = set(tags) if tags is not None else None
    for rec in records(path):
        step = 0
        wall = 0.0
        summary = None
        try:
            for f, w, v in _fields(rec):
                if f == 1 and w == 1:
                    wall = struct.unpack("<d", v)[0]  # type: ignore[arg-type]
                elif f == 2 and w == 0:
                    step = int(v)  # type: ignore[arg-type]
                    if step >= 1 << 63:
                        step -= 1 << 64
                elif f == 5 and w == 2:
                    summary = v
            if summary is None:
                continue
            for f, w, v in _fields(summary):  # type: ignore[arg-type]
                if f != 1 or w != 2:
                    continue
                tag = None
                value = None
                for f2, w2, v2 in _fields(v):  # type: ignore[arg-type]
                    if f2 == 1 and w2 == 2:
                        tag = bytes(v2).decode("utf-8", errors="replace")  # type: ignore[arg-type]
                    elif f2 == 2 and w2 == 5:
                        value = float(struct.unpack("<f", v2)[0])  # type: ignore[arg-type]
                    elif f2 == 8 and w2 == 2 and value is None:
                        value = _tensor_value(v2)  # type: ignore[arg-type]
                if tag is not None and value is not None and (want is None or tag in want):
                    yield tag, step, wall, value
        except (ValueError, struct.error):
            continue                                    # a corrupt record: skip it


def event_files(run_dir: Path) -> list[Path]:
    return sorted(p for p in Path(run_dir).rglob("events.out.tfevents.*") if p.is_file())


def scalar_series(run_dir: Path, tag: str) -> dict[int, tuple[float, float]]:
    """{step: (value, wall_time)} of one tag over every event file under `run_dir`; a step logged twice (a resumed
    run that repeated steps) keeps the value with the later wall time."""
    out: dict[int, tuple[float, float]] = {}
    for path in event_files(run_dir):
        for _tag, step, wall, value in scalars_in_file(path, [tag]):
            if step not in out or wall >= out[step][1]:
                out[step] = (value, wall)
    return out


def tags_in(run_dir: Path) -> set[str]:
    found: set[str] = set()
    for path in event_files(run_dir):
        for tag, _s, _w, _v in scalars_in_file(path):
            found.add(tag)
    return found


def value_at_or_before(series: dict[int, tuple[float, float]], step: int) -> tuple[float | None, int | None]:
    """The value logged at the largest step <= `step` (the latest validation the checkpoint had passed)."""
    best = None
    for s in series:
        if s <= step and (best is None or s > best):
            best = s
    return (series[best][0], best) if best is not None else (None, None)
