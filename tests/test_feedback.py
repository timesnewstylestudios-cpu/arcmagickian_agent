"""Good and bad marks are replayed. The JSONL replace is atomic."""

from arcmagickian.cli import main
from arcmagickian.feedback import load_feedback, record_feedback
from arcmagickian.nn.finetune import sentence_score
from arcmagickian.nn.minilm import save_int8, tiny_minilm
from arcmagickian.train.checkpoint import load_user
from arcmagickian.workspace import Workspace


def test_feedback_appends_and_replays_the_linear_ranker(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    text = "Cats sleep. Cats hunt. A short note."
    record_feedback(workspace, text, "Cats hunt.", "good")
    record_feedback(workspace, text, "A short note.", "bad")
    rows = load_feedback(workspace)
    assert [row.label for row in rows] == ["good", "bad"]
    assert not workspace.private_path("feedback", "feedback.jsonl.partial").exists()
    saved = load_user(workspace, "research")
    assert saved is not None
    assert saved.step >= 42
    raw = workspace.private_path("feedback", "feedback.jsonl").read_bytes()
    assert b"\r" not in raw


def test_feedback_cli_and_neural_head(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    workspace = Workspace(tmp_path / "ws")
    model, _tokenizer = tiny_minilm()
    save_int8(workspace.private_path("weights", "minilm"), model)
    text = "w5 w6. w7 w8."
    code = main(
        [
            "feedback",
            "--workspace",
            str(workspace.root),
            "--good",
            "--text",
            text,
            "--reply",
            "w5 w6.",
        ]
    )
    assert code == 0
    assert "saved: 1" in capsys.readouterr().out
    from arcmagickian.nn.finetune import load_tune

    tune = load_tune(workspace)
    assert tune is not None and tune.step >= 2
    assert sentence_score(model, tune, "w5 w6") > sentence_score(model, tune, "w7 w8")
    assert load_user(workspace, "research") is None
