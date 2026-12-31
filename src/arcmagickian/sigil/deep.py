"""Cheap per-tensor statistics for a local safetensors file.

One tensor is read at a time and dropped. Huge tensors are sampled.
NumPy is used only when the numeric backend already selected it.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

from arcmagickian.numeric import backend_name
from arcmagickian.sigil.inspect import read_safetensors_header, tensor_table

_MAX_TENSORS = 48
_MAX_ELEMS = 2_000_000
_SAMPLE_CAP = 200_000

_STRUCT = {
    "F32": ("f", 4),
    "F64": ("d", 8),
    "I8": ("b", 1),
    "U8": ("B", 1),
    "I16": ("h", 2),
    "I32": ("i", 4),
    "I64": ("q", 8),
}


def inspect_weights(path: Path, *, hidden_size: int | None = None, num_heads: int | None = None) -> dict[str, Any]:
    header = read_safetensors_header(path)
    rows = tensor_table(header)
    data_start = 8 + _header_len(path)
    layers: list[dict[str, Any]] = []
    outlier_layers = 0
    inspected = 0
    with Path(path).open("rb") as handle:
        for row in rows:
            if inspected >= _MAX_TENSORS:
                break
            if not row["shape"] or row["params"] <= 0:
                continue
            offsets = row.get("offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                continue
            start, end = int(offsets[0]), int(offsets[1])
            handle.seek(data_start + start)
            raw = handle.read(max(0, end - start))
            stats = tensor_stats(raw, row["dtype"], int(row["params"]))
            if stats is None:
                continue
            inspected += 1
            record = {"name": row["name"], "shape": row["shape"], **stats}
            if (
                hidden_size
                and num_heads
                and len(row["shape"]) == 2
                and row["shape"][0] == hidden_size
                and "query" in row["name"].lower()
            ):
                record["head-similarity"] = _head_similarity(raw, row["dtype"], hidden_size, num_heads)
            layers.append(record)
            if stats["quant-risk"]:
                outlier_layers += 1
    return {
        "inspected-tensors": inspected,
        "outlier-layers": outlier_layers,
        "layers": layers,
        "deep-mode": True,
    }


def tensor_stats(raw: bytes, dtype: str, count: int) -> dict[str, Any] | None:
    values = _decode(raw, dtype, count)
    if not values:
        return None
    n = len(values)
    peak = 0.0
    total = 0.0
    sq = 0.0
    zeros = 0
    for value in values:
        ax = abs(value)
        if ax > peak:
            peak = ax
        total += value
        sq += value * value
        if ax < 1e-8:
            zeros += 1
    mean = total / n
    rms = math.sqrt(sq / n)
    var = max(0.0, sq / n - mean * mean)
    std = math.sqrt(var)
    outliers = 0
    thresh = 6.0 * std if std > 0 else peak
    if thresh > 0:
        for value in values:
            if abs(value) > thresh:
                outliers += 1
    sparsity = zeros / n
    outlier_frac = outliers / n
    risk = bool(rms > 0 and (peak / rms > 12.0 or outlier_frac > 0.01))
    return {
        "l2": math.sqrt(sq),
        "max-abs": peak,
        "rms": rms,
        "sparsity": sparsity,
        "outlier-frac": outlier_frac,
        "quant-risk": risk,
        "sampled": n < count,
    }


def _header_len(path: Path) -> int:
    with Path(path).open("rb") as handle:
        prefix = handle.read(8)
    return int.from_bytes(prefix, "little")


def _decode(raw: bytes, dtype: str, count: int) -> list[float]:
    if count <= 0 or not raw:
        return []
    step = 1
    limit = count
    if count > _MAX_ELEMS:
        step = max(1, count // _SAMPLE_CAP)
        limit = count
    if dtype == "F16":
        return _decode_f16(raw, count, step)
    if dtype == "BF16":
        return _decode_bf16(raw, count, step)
    spec = _STRUCT.get(dtype)
    if spec is None:
        if backend_name() == "numpy":
            return _decode_numpy(raw, dtype, count, step)
        return []
    fmt, size = spec
    values: list[float] = []
    unpack = struct.Struct("<" + fmt).unpack_from
    for index in range(0, min(count, limit), step):
        offset = index * size
        if offset + size > len(raw):
            break
        values.append(float(unpack(raw, offset)[0]))
        if len(values) >= _SAMPLE_CAP:
            break
    return values


def _decode_f16(raw: bytes, count: int, step: int) -> list[float]:
    values: list[float] = []
    for index in range(0, count, step):
        offset = index * 2
        if offset + 2 > len(raw):
            break
        bits = int.from_bytes(raw[offset : offset + 2], "little")
        values.append(_f16_to_float(bits))
        if len(values) >= _SAMPLE_CAP:
            break
    return values


def _decode_bf16(raw: bytes, count: int, step: int) -> list[float]:
    values: list[float] = []
    for index in range(0, count, step):
        offset = index * 2
        if offset + 2 > len(raw):
            break
        bits = int.from_bytes(raw[offset : offset + 2], "little") << 16
        values.append(struct.unpack("<f", bits.to_bytes(4, "little"))[0])
        if len(values) >= _SAMPLE_CAP:
            break
    return values


def _f16_to_float(bits: int) -> float:
    sign = -1.0 if bits & 0x8000 else 1.0
    exp = (bits >> 10) & 0x1F
    frac = bits & 0x3FF
    if exp == 0:
        return sign * (frac / 1024.0) * (2 ** -14)
    if exp == 31:
        return sign * (math.inf if frac == 0 else math.nan)
    return sign * (1.0 + frac / 1024.0) * (2 ** (exp - 15))


def _decode_numpy(raw: bytes, dtype: str, count: int, step: int) -> list[float]:
    import numpy as np

    mapping = {"F16": np.float16, "F32": np.float32, "BF16": None}
    np_dtype = mapping.get(dtype)
    if np_dtype is None:
        return []
    array = np.frombuffer(raw, dtype=np_dtype, count=min(count, len(raw) // np.dtype(np_dtype).itemsize))
    sampled = array[::step][:_SAMPLE_CAP]
    return [float(item) for item in sampled.astype(np.float32)]


def _head_similarity(raw: bytes, dtype: str, hidden: int, heads: int) -> float | None:
    if heads <= 1 or hidden % heads:
        return None
    width = hidden // heads
    values = _decode(raw, dtype, hidden * hidden)
    if len(values) < hidden * min(hidden, width * 2):
        return None
    # Compare the first two heads on a square projection when the sample is dense.
    if len(values) < hidden * hidden:
        return None
    head_a = values[0:width]
    head_b = values[width : 2 * width]
    dot = sum(a * b for a, b in zip(head_a, head_b))
    na = math.sqrt(sum(a * a for a in head_a))
    nb = math.sqrt(sum(b * b for b in head_b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
