"""Start and stop local processes, chat, run a pipeline, and mark a reply.

The window is Tkinter. The actions below do not import Tk, so tests can run
them on a machine with no display. Chat runs the task in this process. The
hub and agent buttons start the same commands the CLI uses, on loopback.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from arcmagickian.agents.pipeline import run_pipeline
from arcmagickian.agents.tasks import run_task
from arcmagickian.errors import ValidationFailure
from arcmagickian.feedback import record_feedback
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.models.pipeline import PipelineSpec
from arcmagickian.workspace import Workspace


class Desk:
    """Process list and the last reply, shared by the window and the tests."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.processes: dict[str, subprocess.Popen] = {}
        self.last_text = ""
        self.last_reply = ""

    def hub_command(self) -> list[str]:
        return [
            sys.executable,
            "-m",
            "arcmagickian",
            "run",
            "node",
            "--workspace",
            str(self.workspace.root),
            "--listen",
            "127.0.0.1:4242",
        ]

    def agent_command(self, name: str, role: str) -> list[str]:
        return [
            sys.executable,
            "-m",
            "arcmagickian",
            "run",
            "agent",
            "--workspace",
            str(self.workspace.root),
            "--name",
            name,
            "--role",
            role,
            "--hub",
            "127.0.0.1:4242",
        ]

    def start(self, name: str, command: list[str], popen=subprocess.Popen) -> None:
        current = self.processes.get(name)
        if current is not None and current.poll() is None:
            return
        self.processes[name] = popen(command)

    def stop(self, name: str) -> None:
        current = self.processes.get(name)
        if current is None or current.poll() is not None:
            return
        current.terminate()
        try:
            current.wait(timeout=3)
        except subprocess.TimeoutExpired:
            current.kill()

    def stop_all(self) -> None:
        for name in list(self.processes):
            self.stop(name)

    def chat(self, kind: str, text: str) -> str:
        result = run_task(
            self.workspace,
            TaskSpec(id="gui", kind=TaskKind(kind), text=text),
            agent="gui",
        )
        self.last_text = text
        self.last_reply = result.summary if result.ok else (result.error or "")
        return self.last_reply

    def mark(self, label: str) -> None:
        if not self.last_text or not self.last_reply:
            raise ValidationFailure("send a message before marking it good or bad")
        record_feedback(self.workspace, self.last_text, self.last_reply, label)

    def run_spec(self, path: str) -> str:
        spec = PipelineSpec.model_validate_json(Path(path).read_bytes())
        result = run_pipeline(self.workspace, spec, agent="gui")
        if not result.ok:
            raise ValidationFailure(result.error or "pipeline failed")
        return result.report_path


def register_gui(sub) -> None:
    import argparse

    command = sub.add_parser(
        "gui",
        help="Open the Tkinter window.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian gui --workspace ./ws"
    command.add_argument("--workspace", required=True)
    command.set_defaults(func=cmd_gui)
    command.epilog = "Examples:\n  arcmagickian gui --workspace ./ws"


def cmd_gui(args) -> int:
    launch(Workspace(args.workspace))
    return 0


def launch(workspace: Workspace) -> None:
    try:
        import tkinter as tk
    except Exception as exc:
        raise ValidationFailure(
            "Tkinter is not available. The python.org Windows installer includes it. "
            f"Import failed: {exc}"
        ) from exc
    desk = Desk(workspace)
    root = tk.Tk()
    root.title("arcmagickian")
    root.protocol("WM_DELETE_WINDOW", lambda: (_shutdown(desk), root.destroy()))
    _build(root, desk)
    root.mainloop()


def _shutdown(desk: Desk) -> None:
    desk.stop_all()


def _build(root, desk: Desk) -> None:
    import tkinter as tk
    from tkinter import ttk

    bar = ttk.Frame(root, padding=8)
    bar.pack(fill="x")
    ttk.Button(bar, text="Start hub", command=lambda: desk.start("hub", desk.hub_command())).pack(side="left")
    ttk.Button(bar, text="Stop hub", command=lambda: desk.stop("hub")).pack(side="left")
    ttk.Button(
        bar,
        text="Start research",
        command=lambda: desk.start("research1", desk.agent_command("research1", "research")),
    ).pack(side="left")
    ttk.Button(bar, text="Stop research", command=lambda: desk.stop("research1")).pack(side="left")

    transcript = tk.Text(root, height=16, width=80, wrap="word")
    transcript.pack(fill="both", expand=True, padx=8)

    kind = tk.StringVar(value="research")
    row = ttk.Frame(root, padding=8)
    row.pack(fill="x")
    ttk.Combobox(row, textvariable=kind, values=["research", "code_review", "extract", "sort"], width=14).pack(
        side="left"
    )
    entry = ttk.Entry(row)
    entry.pack(side="left", fill="x", expand=True, padx=6)

    def send() -> None:
        text = entry.get().strip()
        if not text:
            return
        reply = desk.chat(kind.get(), text)
        transcript.insert("end", f"> {text}\n{reply}\n\n")
        transcript.see("end")
        entry.delete(0, "end")

    def mark(label: str) -> None:
        try:
            desk.mark(label)
        except ValidationFailure as exc:
            transcript.insert("end", f"{exc}\n")
            return
        transcript.insert("end", f"marked {label}\n")

    ttk.Button(row, text="Send", command=send).pack(side="left")
    ttk.Button(row, text="Good", command=lambda: mark("good")).pack(side="left")
    ttk.Button(row, text="Bad", command=lambda: mark("bad")).pack(side="left")

    def rollback() -> None:
        from arcmagickian.train.guard import rollback_previous

        try:
            stamp = rollback_previous(desk.workspace)
        except ValueError as exc:
            transcript.insert("end", f"{exc}\n")
            return
        transcript.insert("end", f"restored {stamp}\n")

    ttk.Button(row, text="Rollback", command=rollback).pack(side="left")

    pipe = ttk.Frame(root, padding=8)
    pipe.pack(fill="x")
    spec = ttk.Entry(pipe)
    spec.pack(side="left", fill="x", expand=True)

    def run_pipe() -> None:
        try:
            report = desk.run_spec(spec.get().strip())
        except (OSError, ValidationFailure, ValueError) as exc:
            transcript.insert("end", f"pipeline: {exc}\n")
            return
        transcript.insert("end", f"report: {report}\n")

    ttk.Button(pipe, text="Run pipeline", command=run_pipe).pack(side="left", padx=6)

    def run_jobs() -> None:
        from arcmagickian.jobs import run_due

        done = run_due(desk.workspace)
        transcript.insert("end", "jobs: " + (", ".join(done) if done else "none") + "\n")

    ttk.Button(pipe, text="Run jobs", command=run_jobs).pack(side="left")
