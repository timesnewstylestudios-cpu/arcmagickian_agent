"""The Windows spec does not pull in an AVX machine-learning stack."""

from pathlib import Path


def test_spec_excludes_torch_and_launcher_opens_the_gui():
    spec = Path("packaging/arcmagickian.spec").read_text(encoding="utf-8")
    launcher = Path("packaging/windows_main.py").read_text(encoding="utf-8")
    assert "torch" in spec
    assert "onnxruntime" in spec
    assert "excludes" in spec
    assert "gui" in launcher
    assert "import torch" not in launcher
    assert "import torch" not in spec
