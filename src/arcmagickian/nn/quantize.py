"""Per-tensor symmetric int8 storage.

Weights stay int8 on disk and in RAM. A forward pass dequantizes one matrix
at a time into float32 so the N4020 does not hold a second full-precision copy.
"""

from __future__ import annotations

import numpy as np


def quantize_symmetric(array: np.ndarray) -> tuple[np.ndarray, float]:
    """Return int8 values and the positive scale that reconstructs ``array``."""

    values = np.asarray(array, dtype=np.float32)
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    scale = peak / 127.0 if peak > 0 else 1.0
    quantized = np.clip(np.round(values / scale), -127, 127).astype(np.int8)
    return quantized, scale


def dequantize(quantized: np.ndarray, scale: float) -> np.ndarray:
    return np.asarray(quantized, dtype=np.float32) * np.float32(scale)
