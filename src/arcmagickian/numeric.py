"""Tiny numeric helpers with a NumPy path and a pure-Python path.

Importing this module does not import NumPy until the NumPy backend is
selected. If the NumPy probe dies (illegal instruction, missing wheel),
callers stay on the pure-Python backend.
"""

from __future__ import annotations

import math
import os
from typing import Protocol, Sequence

from arcmagickian.cpu import probe_numpy

Number = float | int
Vector = Sequence[Number]


class NumericError(ValueError):
    """The vectors cannot be combined."""


class Backend(Protocol):
    name: str

    def dot(self, left: Vector, right: Vector) -> float: ...

    def softmax(self, values: Sequence[Number]) -> list[float]: ...

    def argmax(self, values: Sequence[Number]) -> int: ...

    def cosine(self, left: Vector, right: Vector) -> float: ...


def _as_floats(values: Sequence[Number], *, name: str) -> list[float]:
    try:
        return [float(item) for item in values]
    except (TypeError, ValueError) as exc:
        raise NumericError(f"{name} must be a sequence of numbers") from exc


def _check_pair(left: list[float], right: list[float]) -> None:
    if len(left) != len(right):
        raise NumericError(f"length mismatch: {len(left)} and {len(right)}")


class PythonBackend:
    """List arithmetic. Safe on CPUs without AVX."""

    name = "python"

    def dot(self, left: Vector, right: Vector) -> float:
        a = _as_floats(left, name="left")
        b = _as_floats(right, name="right")
        _check_pair(a, b)
        return float(sum(x * y for x, y in zip(a, b)))

    def softmax(self, values: Sequence[Number]) -> list[float]:
        data = _as_floats(values, name="values")
        if not data:
            return []
        peak = max(data)
        exps = [math.exp(item - peak) for item in data]
        total = sum(exps)
        if total == 0:
            return [0.0 for _ in data]
        return [item / total for item in exps]

    def argmax(self, values: Sequence[Number]) -> int:
        data = _as_floats(values, name="values")
        if not data:
            raise NumericError("argmax of an empty sequence")
        best = 0
        for index, value in enumerate(data):
            if value > data[best]:
                best = index
        return best

    def cosine(self, left: Vector, right: Vector) -> float:
        denom = math.sqrt(self.dot(left, left) * self.dot(right, right))
        if denom == 0:
            return 0.0
        return self.dot(left, right) / denom


class NumpyBackend:
    """NumPy ufuncs. Imported only after ``probe_numpy`` succeeds, or when forced."""

    name = "numpy"

    def __init__(self) -> None:
        import numpy as np

        self._np = np

    def dot(self, left: Vector, right: Vector) -> float:
        a = self._np.asarray(list(left), dtype=self._np.float64)
        b = self._np.asarray(list(right), dtype=self._np.float64)
        if a.shape != b.shape or a.ndim != 1:
            raise NumericError(f"length mismatch: {a.shape} and {b.shape}")
        return float(self._np.dot(a, b))

    def softmax(self, values: Sequence[Number]) -> list[float]:
        if len(values) == 0:
            return []
        data = self._np.asarray(list(values), dtype=self._np.float64)
        shifted = data - self._np.max(data)
        exps = self._np.exp(shifted)
        total = float(self._np.sum(exps))
        if total == 0:
            return [0.0 for _ in data]
        return [float(item) for item in (exps / total)]

    def argmax(self, values: Sequence[Number]) -> int:
        if len(values) == 0:
            raise NumericError("argmax of an empty sequence")
        data = self._np.asarray(list(values), dtype=self._np.float64)
        return int(self._np.argmax(data))

    def cosine(self, left: Vector, right: Vector) -> float:
        denom = math.sqrt(self.dot(left, left) * self.dot(right, right))
        if denom == 0:
            return 0.0
        return self.dot(left, right) / denom


_cache: tuple[str, Backend] | None = None


def reset() -> None:
    """Drop the cached backend. Tests use this after changing the environment."""

    global _cache
    _cache = None


def _forced_name() -> str:
    return os.environ.get("ARCMAGICKIAN_FORCE_BACKEND", "auto").strip().lower() or "auto"


def get_backend() -> Backend:
    """Select NumPy when it survives a subprocess probe, otherwise pure Python."""

    global _cache
    forced = _forced_name()
    if _cache is not None and _cache[0] == forced:
        return _cache[1]
    if forced == "python":
        backend: Backend = PythonBackend()
    elif forced == "numpy":
        backend = NumpyBackend()
    elif forced == "auto":
        backend = NumpyBackend() if probe_numpy() else PythonBackend()
    else:
        raise NumericError(
            "ARCMAGICKIAN_FORCE_BACKEND must be auto, numpy, or python. "
            "Example: ARCMAGICKIAN_FORCE_BACKEND=python arcmagickian cpu"
        )
    _cache = (forced, backend)
    return backend


def backend_name() -> str:
    name = get_backend().name
    if name not in {"numpy", "python"}:
        return "python"
    return name


def dot(left: Vector, right: Vector) -> float:
    return get_backend().dot(left, right)


def softmax(values: Sequence[Number]) -> list[float]:
    return get_backend().softmax(values)


def argmax(values: Sequence[Number]) -> int:
    return get_backend().argmax(values)


def cosine(left: Vector, right: Vector) -> float:
    native = _native_cosine()
    if native is not None:
        return float(native(list(left), list(right)))
    return get_backend().cosine(left, right)


def _native_cosine():
    if os.environ.get("ARCMAGICKIAN_DISABLE_CYTHON") == "1":
        return None
    try:
        from arcmagickian import _native_speed as native
    except ImportError:
        return None
    return native.cosine
