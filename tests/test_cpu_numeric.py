import os

import pytest

from arcmagickian.cpu import cpu_report, detect_features, native_ml_allowed, parse_cpuinfo, probe_numpy
from arcmagickian.numeric import NumpyBackend, PythonBackend, get_backend, reset
from arcmagickian.textutil import clean_text, reset_native, tokenize


def test_parse_cpuinfo_flags():
    text = "processor : 0\nflags : fpu sse2 avx avx2\n"
    flags = parse_cpuinfo(text)
    assert flags == {"avx": True, "avx2": True, "sse2": True}
    assert parse_cpuinfo("processor : 0\n")["avx"] is None


def test_assume_no_avx(monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_ASSUME_NO_AVX", "1")
    found = detect_features()
    assert found["avx"] is False
    assert found["avx2"] is False
    assert found["source"] == "env"


def test_detect_features_does_not_raise():
    found = detect_features()
    assert "source" in found
    assert found["avx"] in {True, False, None}


def test_backends_agree_and_python_backend_is_selectable(monkeypatch):
    py = PythonBackend()
    npb = NumpyBackend()
    left = [0.5, -1.0, 2.0, 3.0]
    right = [1.0, 2.0, 3.0, 4.0]
    assert py.dot(left, right) == pytest.approx(npb.dot(left, right))
    assert py.argmax([1, 3, 2]) == npb.argmax([1, 3, 2]) == 1
    assert py.softmax([1, 2, 3]) == pytest.approx(npb.softmax([1, 2, 3]))
    assert py.cosine([1, 0], [0, 1]) == 0
    assert py.cosine([1, 0], [1, 0]) == pytest.approx(1)
    with pytest.raises(Exception):
        py.dot([1], [1, 2])
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "python")
    reset()
    assert get_backend().name == "python"
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    reset()
    assert get_backend().name == "numpy"


def test_auto_backend_falls_back_when_probe_fails(monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "auto")
    monkeypatch.setattr("arcmagickian.numeric.probe_numpy", lambda: False)
    reset()
    assert get_backend().name == "python"
    reset()


def test_numpy_probe_succeeds_here():
    assert probe_numpy() is True


def test_native_ml_stays_off(monkeypatch):
    monkeypatch.delenv("ARCMAGICKIAN_ALLOW_NATIVE_ML", raising=False)
    assert native_ml_allowed() is False
    report = cpu_report()
    assert report.native_ml is False
    assert report.backend in {"numpy", "python"}


def test_text_helpers_and_cython_switch(monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_DISABLE_CYTHON", "1")
    reset_native()
    assert clean_text("  Hello\tWORLD \x00") == "hello world"
    assert tokenize("Hello, world's #1!") == ["hello", "world's", "1"]
    assert os.environ["ARCMAGICKIAN_DISABLE_CYTHON"] == "1"
