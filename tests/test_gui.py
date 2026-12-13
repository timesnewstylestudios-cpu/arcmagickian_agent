"""The desk can chat, mark, and stop a process without opening a window."""

import json

from arcmagickian.feedback import load_feedback
from arcmagickian.gui.app import Desk
from arcmagickian.workspace import Workspace


class _Process:
    def __init__(self):
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9


def test_hub_command_stays_on_loopback(tmp_path):
    desk = Desk(Workspace(tmp_path / "ws"))
    command = desk.hub_command()
    assert "127.0.0.1:4242" in command
    assert "--allow-remote" not in command
    assert desk.agent_command("research1", "research")[-1] == "127.0.0.1:4242"


def test_chat_mark_and_stop(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    desk = Desk(workspace)
    created = []

    def fake_popen(command):
        created.append(command)
        return _Process()

    desk.start("hub", desk.hub_command(), popen=fake_popen)
    reply = desk.chat("research", "Cats sleep. Cats hunt.")
    assert "Cats" in reply
    desk.mark("good")
    assert load_feedback(workspace)[0].label == "good"
    desk.stop("hub")
    assert created[0][1:5] == ["-m", "arcmagickian", "run", "node"]
    assert desk.processes["hub"].terminated is True


def test_pipeline_from_the_desk(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    spec = tmp_path / "pipeline.json"
    spec.write_text(
        json.dumps({"id": "brief", "steps": [{"kind": "research", "text": "Cats sleep. Cats hunt."}]}),
        encoding="utf-8",
    )
    report = Desk(workspace).run_spec(str(spec))
    assert report == "reports/brief.json"
    assert workspace.read_text(report)


def test_window_builds_when_a_display_exists(tmp_path):
    pytest = __import__("pytest")
    try:
        import tkinter as tk
    except Exception as exc:
        pytest.skip(f"Tkinter is not installed: {exc}")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    from arcmagickian.gui.app import _build

    try:
        _build(root, Desk(Workspace(tmp_path / "ws")))
        root.update_idletasks()
    finally:
        root.destroy()
