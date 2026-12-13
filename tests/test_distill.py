"""The student is smaller than the teacher and tracks its embeddings."""

from arcmagickian.nn.distill import distill
from arcmagickian.nn.minilm import save_int8, tiny_minilm
from arcmagickian.workspace import Workspace


def test_distill_reports_quality_and_prefers_the_student(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    teacher, _tokenizer = tiny_minilm()
    workspace = Workspace(tmp_path / "ws")
    save_int8(workspace.private_path("weights", "minilm"), teacher)
    texts = ["w5 w6", "w7 w8", "w5 w7", "w6 w8"]
    report = distill(workspace, epochs=8, texts=texts, teacher=teacher, hidden=8, layers=1, lr=0.4)
    assert report["student_parameters"] < report["teacher_parameters"]
    assert report["student_layers"] == 1
    assert report["cosine_after"] > report["cosine_before"]
    assert report["speedup"] > 0
    from arcmagickian.nn.runtime import neural_summary

    _summary, backend = neural_summary(workspace, "w5 w6. w7 w8. w9.")
    assert backend == "minilm-student"
    monkeypatch.setenv("ARCMAGICKIAN_ENCODER", "teacher")
    _summary, backend = neural_summary(workspace, "w5 w6. w7 w8. w9.")
    assert backend == "minilm"
    numeric.reset()
