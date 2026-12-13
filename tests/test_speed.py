import os

import pytest

from arcmagickian.numeric import PythonBackend, cosine, reset
from arcmagickian.textutil import clean_text, normalize_space, reset_native, tokenize


def test_disable_flag_uses_python(monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_DISABLE_CYTHON", "1")
    reset_native()
    reset()
    assert clean_text("  Hello\tWORLD \x00") == "hello world"
    assert normalize_space("A  B") == "A B"
    assert tokenize("Hello, world's #1!") == ["hello", "world's", "1"]
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_extension_matches_python_when_it_is_built():
    try:
        import arcmagickian._native_speed as native
    except ImportError:
        pytest.skip("Cython extension is not built")
    samples = [
        "  Hello\tWORLD \x00",
        "Cats hunt at dusk.",
        "a''b can't 123",
        "",
    ]
    previous = os.environ.get("ARCMAGICKIAN_DISABLE_CYTHON")
    os.environ["ARCMAGICKIAN_DISABLE_CYTHON"] = "1"
    reset_native()
    pure_clean = [clean_text(sample) for sample in samples]
    pure_norm = [normalize_space(sample) for sample in samples]
    pure_tokens = [tokenize(sample) for sample in samples]
    if previous is None:
        os.environ.pop("ARCMAGICKIAN_DISABLE_CYTHON", None)
    else:
        os.environ["ARCMAGICKIAN_DISABLE_CYTHON"] = previous
    reset_native()
    for sample, cleaned, norm, tokens in zip(samples, pure_clean, pure_norm, pure_tokens):
        assert native.clean_text(sample) == cleaned
        assert native.normalize_space(sample) == norm
        assert list(native.tokenize(sample)) == tokens
    backend = PythonBackend()
    pairs = [([1.0, 0.0], [0.0, 1.0]), ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), ([0.0, 0.0], [1.0, 1.0])]
    for left, right in pairs:
        assert native.cosine(left, right) == pytest.approx(backend.cosine(left, right))
