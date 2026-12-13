"""Hybrid rank fusion and per-agent notes."""

from arcmagickian.agents.tasks import run_task
from arcmagickian.memory import recall, remember
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.search.index import _fuse
from arcmagickian.workspace import Workspace


def test_fusion_promotes_a_document_both_lists_agree_on():
    lexical = [{"path": "b.txt", "score": 3}, {"path": "a.txt", "score": 1}]
    dense = [{"path": "b.txt", "score": 0.9}, {"path": "c.txt", "score": 0.2}]
    fused = _fuse(lexical, dense, limit=2)
    assert fused[0]["path"] == "b.txt"
    assert fused[0]["fused"] is True


def test_agent_recalls_an_earlier_note(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    remember(workspace, "research1", "Cats hunt at dusk.", "Cats hunt.")
    assert "Cats hunt." in recall(workspace, "research1", "where do cats hunt")
    first = run_task(
        workspace,
        TaskSpec(id="m1", kind=TaskKind.research, text="Cats sleep. Cats hunt at dusk."),
        agent="research1",
    )
    assert first.ok is True
    second = run_task(
        workspace,
        TaskSpec(id="m2", kind=TaskKind.research, text="Cats sleep. Cats hunt at dusk."),
        agent="research1",
    )
    assert second.data["memory"]
    assert not workspace.private_path("memory", "research1.jsonl.partial").exists()
