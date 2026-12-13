"""Head and LoRA fine-tunes on the tiny encoder. No pretrained download."""

import numpy as np

from arcmagickian.agents.tasks import run_task
from arcmagickian.cli import main
from arcmagickian.errors import ValidationFailure
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.nn.finetune import load_tune, sentence_score, train_minilm
from arcmagickian.nn.minilm import save_int8, tiny_minilm
from arcmagickian.workspace import Workspace


def _install(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    workspace = Workspace(tmp_path / "ws")
    model, _tokenizer = tiny_minilm()
    save_int8(workspace.private_path("weights", "minilm"), model)
    return workspace, model


def test_head_separates_a_positive_sentence(tmp_path, monkeypatch):
    workspace, model = _install(tmp_path, monkeypatch)
    rows = [{"text": "w5 w6. w7 w8.", "summary": "w5 w6."}]
    tune = train_minilm(
        workspace, rows, epochs=8, resume=False, from_scratch=True, lora=False, lr=0.8
    )
    assert tune.epoch == 8
    assert tune.rank == 0
    assert sentence_score(model, tune, "w5 w6") > sentence_score(model, tune, "w7 w8")
    again = train_minilm(
        workspace, rows, epochs=8, resume=True, from_scratch=False, lora=False
    )
    assert again.step == tune.step
    assert again.epoch == 8


def test_resume_continues_and_saves_atomically(tmp_path, monkeypatch):
    workspace, _model = _install(tmp_path, monkeypatch)
    rows = [{"text": "w5 w6. w7 w8.", "summary": "w5 w6."}]
    data = tmp_path / "sum.jsonl"
    data.write_text('{"text": "w5 w6. w7 w8.", "summary": "w5 w6."}\n', encoding="utf-8")
    assert (
        main(
            [
                "train",
                "--niche",
                "research",
                "--data",
                str(data),
                "--workspace",
                str(workspace.root),
                "--epochs",
                "1",
                "--neural",
                "--from-scratch",
            ]
        )
        == 0
    )
    first = load_tune(workspace)
    assert first is not None and first.epoch == 1
    assert (
        main(
            [
                "train",
                "--niche",
                "research",
                "--data",
                str(data),
                "--workspace",
                str(workspace.root),
                "--epochs",
                "2",
                "--neural",
                "--resume",
            ]
        )
        == 0
    )
    second = load_tune(workspace)
    assert second is not None
    assert second.epoch == 2
    assert second.step > first.step
    assert not workspace.private_path("checkpoints", "minilm.json.partial").exists()
    result = run_task(
        workspace,
        TaskSpec(id="ft", kind=TaskKind.research, text="w5 w6. w7 w8. w9 w10."),
        agent="research1",
    )
    assert result.data["summary_backend"] == "minilm-head"
    del rows


def test_lora_gradient_matches_a_finite_difference(tmp_path, monkeypatch):
    workspace, model = _install(tmp_path, monkeypatch)
    rows = [{"text": "w5 w6.", "summary": "w5 w6."}]
    tune = train_minilm(
        workspace, rows, epochs=1, resume=False, from_scratch=True, lora=True, rank=4, lr=0.0
    )
    # A zero learning rate still runs the graph; bump the head so the pooled
    # gradient is not the zero vector that a fresh head would produce.
    tune.head = [0.05] * tune.hidden
    value_b = np.asarray(tune.lora["value_b"], dtype=np.float64)
    center = value_b.copy()
    eps = 1e-3
    value_b[0, 0] = center[0, 0] + eps
    tune.lora["value_b"] = value_b.astype(np.float32).tolist()
    high = sentence_score(model, tune, "w5 w6")
    value_b[0, 0] = center[0, 0] - eps
    tune.lora["value_b"] = value_b.astype(np.float32).tolist()
    low = sentence_score(model, tune, "w5 w6")
    tune.lora["value_b"] = center.astype(np.float32).tolist()
    score = sentence_score(model, tune, "w5 w6")
    from arcmagickian.nn.finetune import _loss_and_grads

    _loss, grads = _loss_and_grads(model, tune, "w5 w6", 1.0)
    numeric_score = (high - low) / (2 * eps)
    pred = 1.0 / (1.0 + np.exp(-score))
    expected = float(pred - 1.0) * numeric_score
    assert abs(float(grads["value_b"][0, 0]) - expected) < 0.05 * max(1.0, abs(expected))


def test_lora_step_moves_the_adapter(tmp_path, monkeypatch):
    workspace, _model = _install(tmp_path, monkeypatch)
    rows = [{"text": "w5 w6.", "summary": "w5 w6."}]
    tune = train_minilm(
        workspace, rows, epochs=2, resume=False, from_scratch=True, lora=True, rank=4, lr=0.5
    )
    value_b = np.asarray(tune.lora["value_b"], dtype=np.float32)
    assert float(np.max(np.abs(value_b))) > 0
    assert tune.rank == 4


def test_neural_train_without_weights_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    data = tmp_path / "sum.jsonl"
    data.write_text('{"text": "w5.", "summary": "w5."}\n', encoding="utf-8")
    try:
        train_minilm(
            Workspace(tmp_path / "ws"),
            [{"text": "w5.", "summary": "w5."}],
            epochs=1,
            resume=False,
            from_scratch=True,
            lora=False,
        )
    except ValidationFailure as exc:
        assert "MiniLM" in str(exc)
    else:
        raise AssertionError("expected a missing-weights error")
    del data
