"""A worse held-out score restores the previous checkpoint."""

from arcmagickian.train.checkpoint import save
from arcmagickian.train.guard import commit_update, history, rollback_previous
from arcmagickian.train.models import SummaryModel
from arcmagickian.workspace import Workspace


def test_drop_rolls_back_and_previous_restores(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    ranker = SummaryModel()
    ranker.weights = [1.0, 0.0, 0.0, 0.0]
    save(workspace, ranker.to_checkpoint())
    path = workspace.private_path("checkpoints", "research.json")
    original = path.read_bytes()
    state = {"score": 0.8}

    def score() -> float:
        return state["score"]

    def apply() -> None:
        state["score"] = 0.1
        broken = SummaryModel()
        broken.weights = [0.0, 0.0, 0.0, 0.0]
        save(workspace, broken.to_checkpoint())

    assert commit_update(workspace, apply, score, threshold=0.05) == "rolled-back"
    assert path.read_bytes() == original
    broken = SummaryModel()
    broken.weights = [0.2, 0.0, 0.0, 0.0]
    save(workspace, broken.to_checkpoint())
    stamp = rollback_previous(workspace)
    assert stamp in history(workspace)
    assert path.read_bytes() == original
