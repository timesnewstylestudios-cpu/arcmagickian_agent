"""Specialists write Sigil facts, and shared knowledge waits as a proposal."""

from arcmagickian.agents.dispatch import message_handler
from arcmagickian.agents.tasks import run_task
from arcmagickian.models import TaskKind, TaskResult, TaskSpec, WireMessage, load_wire, dump_wire
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.writer import SigilWriter
from arcmagickian.workspace import Workspace


class _Node:
    def __init__(self, workspace, name="research1"):
        self.workspace = workspace
        self.name = name
        self.role = None

    def peers(self):
        return []

    def queue_forward(self, message):
        raise AssertionError("should not forward")


def test_each_specialist_writes_facts_and_leaves_core_alone(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("note.txt", "Mail ada@example.com about the invoice.\n")
    workspace.write_text("mod.py", "import sys\n\ndef f():\n    return 1\n")
    before = (workspace.root / "mod.py").read_bytes()

    research = run_task(
        workspace,
        TaskSpec(id="r1", kind=TaskKind.research, text="Cats sleep. Cats hunt."),
        agent="research1",
    )
    review = run_task(
        workspace,
        TaskSpec(id="c1", kind=TaskKind.code_review, path="mod.py"),
        agent="review1",
    )
    extracted = run_task(
        workspace,
        TaskSpec(id="e1", kind=TaskKind.extract, path="note.txt", fields=["email"]),
        agent="extract1",
    )
    sorted_files = run_task(
        workspace,
        TaskSpec(id="s1", kind=TaskKind.sort),
        agent="sorter1",
    )
    assert research.ok and review.ok and extracted.ok and sorted_files.ok
    assert (workspace.root / "mod.py").read_bytes() == before
    store = SymbolStore(workspace)
    assert store.facts(agent="research1")
    assert store.facts(agent="review1")
    assert store.facts(agent="extract1")
    assert store.facts(agent="sorter1")
    assert store.symbols() == []
    assert "sigil" in research.data


def test_writer_proposes_shared_forms_and_drafts(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    writer = SigilWriter(workspace, "research1")
    ident = writer.correspond("gato", "cat", lang="es")
    store = SymbolStore(workspace)
    assert store.proposals()
    assert store.correspondences() == []
    store.approve(ident)
    assert store.correspondences(lang="es")
    writer.rule("warm", when="(likes ?x)", then="(seeks-sun ?x)")
    writer.will("nap", seek="(rest cat)", done_when='(file-exists "notes/nap.txt")')
    writer.ritual("mark", ['(research :text "Cats sleep.")'])
    assert len(store.proposals()) == 3
    saved = writer.draft("drafts/note.sigil", "(fact cat :confidence 0.5 :source \"draft\" :agent research1)\n")
    assert saved == "drafts/note.sigil"
    assert "fact" in workspace.read_text("drafts/note.sigil")


def test_wire_sigil_is_validated_and_stored(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    text = '(fact (likes cat) :confidence 0.8 :source "mesh" :agent research1)\n'
    message = WireMessage(msg_id="m1", sender="research1", recipient="hub", kind="sigil", sigil=text)
    loaded = load_wire(dump_wire(message))
    assert loaded.sigil == text
    reply = message_handler(_Node(workspace, "hub"))(loaded)
    assert reply is not None and reply.kind == "pong"
    assert SymbolStore(workspace).facts(agent="research1")

    bad = WireMessage.model_construct(
        msg_id="m2",
        sender="research1",
        kind="sigil",
        sigil="(fact",
    )
    # Construction through the model rejects broken Sigil.
    try:
        WireMessage(msg_id="m2", sender="research1", kind="sigil", sigil="(fact")
    except Exception as exc:
        assert "sigil" in str(exc).lower() or "line" in str(exc).lower()
    else:
        raise AssertionError("broken Sigil was accepted")
    assert bad.sigil == "(fact"

    result = run_task(
        workspace,
        TaskSpec(id="r2", kind=TaskKind.research, text="Birds fly. Birds nest."),
        agent="research1",
    )
    reply = message_handler(_Node(workspace, "research1"))(
        WireMessage(
            msg_id="m3",
            sender="client",
            recipient="research1",
            kind="task",
            task=TaskSpec(id="r2", kind=TaskKind.research, text="Birds fly. Birds nest."),
        )
    )
    assert result.ok
    assert reply is not None and reply.sigil
    assert isinstance(reply.result, TaskResult)
