"""Text cleaning and tokenising.

The pure-Python functions are the default. When the optional Cython
extension is importable and ``ARCMAGICKIAN_DISABLE_CYTHON`` is unset, the
same names dispatch to it. Both implementations must return the same tokens.
"""

from __future__ import annotations

import os
import re

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SPACE = re.compile(r"\s+")

_native = None
_native_state: str | None = None


def _require_str(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return text


def _pure_normalize(text: str) -> str:
    return _SPACE.sub(" ", _require_str(text).replace("\x00", " ")).strip()


def _pure_clean(text: str) -> str:
    return _pure_normalize(text).lower()


def _pure_tokenize(text: str) -> list[str]:
    return _TOKEN.findall(_pure_clean(text))


def _load_native():
    global _native, _native_state
    if os.environ.get("ARCMAGICKIAN_DISABLE_CYTHON") == "1":
        return None
    state = "on"
    if _native_state == state:
        return _native
    _native_state = state
    try:
        from arcmagickian import _native_speed as native
    except ImportError:
        _native = None
    else:
        _native = native
    return _native


def normalize_space(text: str) -> str:
    """Collapse whitespace and drop NUL bytes. Case is preserved."""

    native = _load_native()
    if native is not None and hasattr(native, "normalize_space"):
        return native.normalize_space(text)
    return _pure_normalize(text)


def clean_text(text: str) -> str:
    native = _load_native()
    if native is not None:
        return native.clean_text(text)
    return _pure_clean(text)


def tokenize(text: str) -> list[str]:
    native = _load_native()
    if native is not None:
        return list(native.tokenize(text))
    return _pure_tokenize(text)


def reset_native() -> None:
    """Forget a cached extension import. Tests call this."""

    global _native, _native_state
    _native = None
    _native_state = None
