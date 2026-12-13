import ast
import os

import pytest

from arcmagickian.agents.dispatch import message_handler
from arcmagickian.agents.review import review_source
from arcmagickian.agents.tasks import run_task
from arcmagickian.models import AgentRole, TaskKind, TaskSpec, WireMessage
from arcmagickian.nlp.classify import classify_name
from arcmagickian.nlp.extract import extract_fields
from arcmagickian.nlp.summarize import summarize
from arcmagickian.workspace import Workspace


def test_summarize_keeps_repeated_terms_and_order():
    text = (
        "Cats sleep. "
        "A short note. "
        "Cats hunt cats and cats rest in the sun. "
        "Nothing else. "
        "Done now."
    )
    summary = summarize(text, max_sentences=2)
    assert "Cats hunt cats" in summary
    assert summary.index("Cats") < summary.index("hunt")
    assert summary.count(".") >= 1


def test_extract_fields():
    text = "Mail ada@example.com on 2024-01-02 about https://example.com/a and $12.50.\n# Invoice"
    found = extract_fields(text)
    assert found["email"] == ["ada@example.com"]
    assert found["date"] == ["2024-01-02"]
    assert found["url"] == ["https://example.com/a"]
    assert found["money"] == ["$12.50"]
    assert found["heading"] == ["Invoice"]
    assert extract_fields(text, ["email"]) == {"email": ["ada@example.com"]}


def test_classify_extension_and_keywords():
    assert classify_name("pic.png", "") == "image"
    assert classify_name("notes.txt", "Invoice for March") == "document"
    assert classify_name("app.py", "") == "code"
    assert classify_name("blob.bin", "hello") == "other"


def test_review_suggestions_do_not_touch_the_file(tmp_path):
    source = "import sys\n\ndef scan(items):\n    for i in range(len(items)):\n        for j in range(len(items)):\n            items[i] += 'x'\n    try:\n        pass\n    except:\n        pass\n"
    path = tmp_path / "ws" / "mod.py"
    ws = Workspace(tmp_path / "ws")
    ws.write_text("mod.py", source)
    before = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    suggestions = review_source(source, filename="mod.py")
    result = run_task(
        ws,
        TaskSpec(id="rev1", kind=TaskKind.code_review, path="mod.py"),
        agent="review1",
    )
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == stamp
    joined = " ".join(suggestions)
    assert "unused import: sys" in joined
    assert "nested loop" in joined
    assert "range(len" in joined
    assert "join" in joined
    assert "bare except" in joined
    assert result.ok is True
    assert result.suggestions
    ast.parse(source)


def test_review_reports_syntax_errors_without_writing(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.write_text("bad.py", "def (\n")
    before = (ws.root / "bad.py").read_bytes()
    result = run_task(ws, TaskSpec(id="bad", kind=TaskKind.code_review, path="bad.py"), agent="review1")
    assert result.ok is False
    assert result.suggestions[0].startswith("does not parse")
    assert (ws.root / "bad.py").read_bytes() == before


def test_research_and_extract_and_sort(tmp_path):
    ws = Workspace(tmp_path / "ws")
    research = run_task(
        ws,
        TaskSpec(
            id="sum1",
            kind=TaskKind.research,
            text="Alpha is the topic. Beta is filler. Alpha appears again with alpha details.",
        ),
        agent="research1",
    )
    assert research.ok is True
    assert "Alpha" in research.summary
    assert (ws.root / "notes" / "sum1.txt").is_file()

    extracted = run_task(
        ws,
        TaskSpec(id="ex1", kind=TaskKind.extract, text="Pay $9.00 to sam@example.com by 2020-05-01."),
        agent="extract1",
    )
    assert extracted.data["fields"]["email"] == ["sam@example.com"]

    ws.write_text("readme.md", "Chapter one of the minutes.")
    ws.write_text("app.py", "def ready():\n    return 1\n")
    dry = run_task(ws, TaskSpec(id="sort1", kind=TaskKind.sort, apply=False), agent="sorter1")
    assert dry.ok is True
    assert (ws.root / "app.py").is_file()
    assert (ws.root / "readme.md").is_file()
    applied = run_task(ws, TaskSpec(id="sort2", kind=TaskKind.sort, apply=True), agent="sorter1")
    assert applied.ok is True
    assert (ws.root / "sorted" / "code" / "app.py").is_file()
    assert not (ws.root / "app.py").exists()
    assert (ws.root / "sort_report.json").is_file()
    again = run_task(ws, TaskSpec(id="sort3", kind=TaskKind.sort, apply=True), agent="sorter1")
    assert again.ok is True
    assert (ws.root / "sorted" / "code" / "app.py").is_file()


def test_coordinator_forwards_to_the_specialist(tmp_path):
    ws = Workspace(tmp_path / "ws")

    class Peer:
        name = "research1"
        role = AgentRole.research

    class Node:
        name = "hub"
        role = AgentRole.coordinator
        workspace = ws
        forwarded: list = []

        def peers(self):
            return [Peer()]

        def queue_forward(self, message):
            self.forwarded.append(message)

    node = Node()
    message = WireMessage(
        msg_id="m1",
        sender="client",
        recipient="hub",
        kind="task",
        task=TaskSpec(id="t1", kind=TaskKind.research, text="Hello world."),
    )
    assert message_handler(node)(message) is None
    assert node.forwarded[0].recipient == "research1"
    assert node.forwarded[0].sender == "client"


def test_sort_refuses_to_escape(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("nope")
    ws = Workspace(tmp_path / "ws")
    try:
        os.symlink(secret, ws.root / "leak.txt")
    except OSError:
        pytest.skip("symlinks are not available")
    result = run_task(ws, TaskSpec(id="s", kind=TaskKind.sort, apply=True), agent="sorter1")
    assert secret.read_text() == "nope"
    assert result.ok is True
