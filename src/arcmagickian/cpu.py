"""Detect CPU features without executing AVX instructions.

Official PyTorch and some ONNX Runtime builds run AVX opcodes during
import. On an Intel Celeron N4020 that is an illegal-instruction crash,
and Python cannot catch it. This module reads feature flags from the OS
and, when a native library is optional, probes it in a child process.
"""

from __future__ import annotations

import os
import subprocess
import sys

from arcmagickian.models.config import CpuFeatures

# kernel32.IsProcessorFeaturePresent values from processthreadsapi.h.
_PF_XMMI64_INSTRUCTIONS_AVAILABLE = 10  # SSE2
_PF_AVX_INSTRUCTIONS_AVAILABLE = 39
_PF_AVX2_INSTRUCTIONS_AVAILABLE = 40


def parse_cpuinfo(text: str) -> dict[str, bool | None]:
    """Parse a ``/proc/cpuinfo`` snapshot. Missing flags stay unknown."""

    flags: set[str] = set()
    saw_flags = False
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        name = key.strip().lower()
        if name in {"flags", "features"}:
            saw_flags = True
            flags.update(rest.lower().split())
    if not saw_flags:
        return {"avx": None, "avx2": None, "sse2": None}
    return {
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "sse2": "sse2" in flags,
    }


def _windows_features() -> dict[str, bool | None]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.IsProcessorFeaturePresent.argtypes = [wintypes.DWORD]
    kernel32.IsProcessorFeaturePresent.restype = wintypes.BOOL

    def present(feature: int) -> bool:
        return bool(kernel32.IsProcessorFeaturePresent(feature))

    return {
        "avx": present(_PF_AVX_INSTRUCTIONS_AVAILABLE),
        "avx2": present(_PF_AVX2_INSTRUCTIONS_AVAILABLE),
        "sse2": present(_PF_XMMI64_INSTRUCTIONS_AVAILABLE),
    }


def _linux_features() -> dict[str, bool | None]:
    try:
        text = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
    except OSError:
        return {"avx": None, "avx2": None, "sse2": None}
    return parse_cpuinfo(text)


def detect_features() -> dict[str, bool | None]:
    """Return AVX / AVX2 / SSE2 flags. Never raises; unknown is ``None``."""

    forced_off = os.environ.get("ARCMAGICKIAN_ASSUME_NO_AVX", "")
    if forced_off in {"1", "true", "yes"}:
        return {"avx": False, "avx2": False, "sse2": True, "source": "env"}
    try:
        if sys.platform.startswith("linux"):
            found = _linux_features()
            found["source"] = "procfs"
            return found
        if sys.platform == "win32":
            found = _windows_features()
            found["source"] = "IsProcessorFeaturePresent"
            return found
    except Exception:
        return {"avx": None, "avx2": None, "sse2": None, "source": "unavailable"}
    return {"avx": None, "avx2": None, "sse2": None, "source": "unknown"}


def probe_import(module: str, *, statement: str | None = None, timeout: float = 60) -> bool:
    """Import ``module`` in a child process.

    A SIGILL in the child becomes a non-zero exit and this function returns
    False. The parent stays up.
    """

    code = statement or f"import {module}"
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def probe_numpy() -> bool:
    """True when NumPy imports and a tiny dot product succeeds."""

    return probe_import(
        "numpy",
        statement=(
            "import numpy as np\n"
            "value = float(np.dot(np.ones(8, dtype=np.float64), np.ones(8, dtype=np.float64)))\n"
            "assert value == 8.0\n"
        ),
    )


def native_ml_allowed() -> bool:
    """Whether an AVX-bearing library such as ONNX Runtime may be imported.

    The default is no. Set ``ARCMAGICKIAN_ALLOW_NATIVE_ML=1`` only after the
    subprocess probe succeeds and the CPU reports AVX. This package does not
    import PyTorch or ONNX Runtime on the normal path.
    """

    if os.environ.get("ARCMAGICKIAN_ALLOW_NATIVE_ML") != "1":
        return False
    features = detect_features()
    if features.get("avx") is not True:
        return False
    return probe_import("onnxruntime")


def cpu_report() -> CpuFeatures:
    from arcmagickian.numeric import backend_name

    features = detect_features()
    return CpuFeatures(
        avx=features.get("avx"),
        avx2=features.get("avx2"),
        sse2=features.get("sse2"),
        source=str(features.get("source") or "unknown"),
        backend=backend_name(),  # type: ignore[arg-type]
        native_ml=native_ml_allowed(),
    )
