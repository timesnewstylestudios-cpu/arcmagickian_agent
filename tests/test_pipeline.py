"""Pipeline specs run in order and can cross the wire."""

import json

from arcmagickian.agents.dispatch import message_handler
from arcmagickian.agents.pipeline import run_pipeline
from arcmagickian.cli import main
from arcmagickian.models import AgentRole, TaskKind, WireMessage, dump_wire, load_wire
from arcmagickian.models.pipeline import PipelineSpec, PipelineStep
from arcmagickian.workspace import Workspace


def test_pipeline_research_then_extract_writes_a_report(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    spec = PipelineSpec(
        id="brief",
        steps=[
            PipelineStep(kind=TaskKind.research, text="Cats sleep. Cats hunt at dusk."),
            PipelineStep(kind=TaskKind.extract),
        ],
    )
    result = run_pipeline(workspace, spec, agent="hub")
    assert result.ok is True
    assert len(result.steps) == 2
    report = json.loads(workspace.read_text(result.report_path))
    assert report["id"] == "brief"
    assert "Cats" in report["steps"][0]["summary"]


def test_pipeline_refuses_a_report_outside_the_workspace(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    spec = PipelineSpec(
        id="brief",
        steps=[PipelineStep(kind=TaskKind.research, text="Cats sleep.")],
        report_path="../outside.json",
    )
    result = run_pipeline(workspace, spec, agent="hub")
    assert result.ok is False
    assert not (tmp_path / "outside.json").exists()


def test_code_review_step_does_not_write_source(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("mod.py", "import sys\n\ndef f(xs):\n    return xs\n")
    before = (workspace.root / "mod.py").read_bytes()
    spec = PipelineSpec(
        id="look",
        steps=[PipelineStep(kind=TaskKind.code_review, path="mod.py")],
    )
    result = run_pipeline(workspace, spec, agent="hub")
    assert result.ok is True
    assert (workspace.root / "mod.py").read_bytes() == before
    assert result.steps[0].suggestions


def test_pipeline_round_trips_on_the_wire_and_the_handler(tmp_path):
    spec = PipelineSpec(
        id="brief",
        steps=[PipelineStep(kind=TaskKind.research, text="Cats sleep. Cats hunt.")],
    )
    message = WireMessage(msg_id="m1", sender="client", recipient="hub", kind="pipeline", pipeline=spec)
    restored = load_wire(dump_wire(message))
    assert restored.pipeline is not None
    assert restored.pipeline.steps[0].kind is TaskKind.research

    class Node:
        name = "hub"
        role = AgentRole.coordinator
        workspace = Workspace(tmp_path / "ws")

        def peers(self):
            return []

        def queue_forward(self, _message):
            raise AssertionError("pipelines run on the receiver")

    reply = message_handler(Node())(restored)
    assert reply is not None
    assert reply.kind == "pipeline_result"
    assert reply.pipeline_result is not None
    assert reply.pipeline_result.ok is True


def test_pipeline_cli(tmp_path, capsys):
    spec = tmp_path / "pipeline.json"
    spec.write_text(
        json.dumps(
            {
                "id": "brief",
                "steps": [{"kind": "research", "text": "Cats sleep. Cats hunt."}],
            }
        ),
        encoding="utf-8",
    )
    code = main(["pipeline", "--workspace", str(tmp_path / "ws"), "--spec", str(spec)])
    assert code == 0
    assert "report: reports/brief.json" in capsys.readouterr().out
