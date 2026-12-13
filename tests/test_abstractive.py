"""The tiny GRU saves a checkpoint and does not replace a grounded extractive summary with junk."""

from arcmagickian.agents.tasks import run_task
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.nlp.abstractive import _grounded, generate, train_abstractive
from arcmagickian.workspace import Workspace


def test_training_saves_and_research_stays_readable(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    workspace = Workspace(tmp_path / "ws")
    report = train_abstractive(
        workspace,
        [{"text": "Cats sleep. Cats hunt.", "summary": "Cats hunt."}],
        epochs=2,
    )
    assert report["hidden"] == 16
    assert workspace.private_path("checkpoints", "abstractive.npz").is_file()
    assert _grounded("unrelated", "cats hunt") is False
    result = run_task(
        workspace,
        TaskSpec(id="abs", kind=TaskKind.research, text="Cats sleep. Cats hunt at dusk."),
        agent="research1",
    )
    assert result.ok is True
    assert "cat" in result.summary.lower() or "Cats" in result.summary
    made = generate(workspace, "Cats sleep. Cats hunt at dusk.")
    if made is not None:
        assert _grounded(made, "Cats sleep. Cats hunt at dusk.")
    numeric.reset()
