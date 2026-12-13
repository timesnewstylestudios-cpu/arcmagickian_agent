"""Read a safetensors file with the standard library and NumPy.

The Rust ``safetensors`` wheel is not used. Some of those builds enable AVX
and would crash on a Celeron N4020.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Return every tensor in ``path``. The caller owns the arrays."""

    blob = Path(path).read_bytes()
    if len(blob) < 8:
        raise ValueError("safetensors file is too small")
    header_len = int.from_bytes(blob[:8], "little")
    if header_len <= 0 or 8 + header_len > len(blob):
        raise ValueError("safetensors header length is invalid")
    header = json.loads(blob[8 : 8 + header_len])
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    body = blob[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"tensor {name} has no metadata")
        dtype = _DTYPES.get(str(meta.get("dtype")))
        if dtype is None:
            raise ValueError(f"unsupported dtype for {name}: {meta.get('dtype')}")
        shape = tuple(int(item) for item in meta["shape"])
        start, end = (int(item) for item in meta["data_offsets"])
        if start < 0 or end > len(body) or end < start:
            raise ValueError(f"tensor {name} offsets are outside the file")
        count = 1
        for dim in shape:
            count *= dim
        raw = body[start:end]
        array = np.frombuffer(raw, dtype=dtype, count=count).reshape(shape).copy()
        tensors[name] = array
    return tensors


def dump_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a minimal safetensors file. Tests use this; it is not a general exporter."""

    blobs: list[bytes] = []
    header: dict[str, object] = {}
    offset = 0
    reverse = {np.dtype(value): key for key, value in _DTYPES.items()}
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        key = reverse.get(array.dtype)
        if key is None:
            raise ValueError(f"cannot store dtype {array.dtype} for {name}")
        raw = array.tobytes()
        header[name] = {
            "dtype": key,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path = Path(path)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))
