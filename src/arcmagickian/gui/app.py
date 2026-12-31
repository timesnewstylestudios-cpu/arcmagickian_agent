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

    def sigil_check(self, text: str) -> str:
        from arcmagickian.sigil.errors import SigilError
        from arcmagickian.sigil.validate import validate_source

        try:
            validate_source(text)
        except SigilError as exc:
            return str(exc)
        return "ok"

    def sigil_load(self, layer: str) -> str:
        from arcmagickian.sigil.format import format_document
        from arcmagickian.sigil.store import SymbolStore

        return format_document(SymbolStore(self.workspace).read_layer(layer))

    def sigil_save(self, layer: str, text: str) -> str:
        from arcmagickian.sigil.store import SymbolStore
        from arcmagickian.sigil.validate import validate_source

        document = validate_source(text)
        return SymbolStore(self.workspace).write_layer(layer, document, author="user", message="gui edit")

    def sigil_history(self) -> list[str]:
        from arcmagickian.sigil.store import SymbolStore

        return [f"{row['version']} {row['message']}" for row in SymbolStore(self.workspace).history()]

    def sigil_diff(self, older: str, newer: str) -> str:
        from arcmagickian.sigil.store import SymbolStore

        return SymbolStore(self.workspace).diff(older, newer)

    def sigil_rollback(self, version: str) -> str:
        from arcmagickian.sigil.store import SymbolStore

        return SymbolStore(self.workspace).rollback(version)

    def sigil_run(self, name: str, *, ritual: bool, dry_run: bool) -> str:
        from arcmagickian.sigil.engine import run_ritual, run_will
        from arcmagickian.sigil.store import SymbolStore

        store = SymbolStore(self.workspace)
        if ritual:
            return run_ritual(store, self.workspace, name, agent="gui", dry_run=dry_run).text()
        return run_will(store, self.workspace, name, agent="gui", dry_run=dry_run).text()

    def sigil_decide(self, proposal_id: str, *, approve: bool) -> str:
        from arcmagickian.sigil.store import SymbolStore

        store = SymbolStore(self.workspace)
        if approve:
            return store.approve(proposal_id)
        return store.reject(proposal_id)

    def explain_model(self, *, path: str = "", repo: str = "", deep: bool = False) -> str:
        from arcmagickian.sigil.explain_model import explain_model, format_report

        report = explain_model(
            self.workspace,
            path=path or None,
            repo=repo or None,
            deep=deep,
        )
        return format_report(report)

    def crawl_run(
        self,
        url: str,
        *,
        policy: str = "",
        query: str = "",
        max_pages: int = 20,
        max_depth: int = 2,
        approve_policy: str = "deny",
        resume: bool = False,
        interval: float = 1.0,
        client=None,
        transport=None,
        approver=None,
    ) -> str:
        from arcmagickian.approve.gate import ApprovalGate, policy_gate
        from arcmagickian.crawl.crawler import run_crawl
        from arcmagickian.crawl.models import CrawlConfig
        from arcmagickian.crawl.state import format_status

        config = CrawlConfig(
            start_urls=[url],
            policy_path=policy,
            query=query,
            max_pages=max_pages,
            max_depth=max_depth,
            interval=interval,
            resume=resume,
            approve_policy=approve_policy if approve_policy in {"deny", "approve", "prompt"} else "deny",
        )
        if approver is not None:
            gate = ApprovalGate(self.workspace, mode="gui", approver=approver, decided_by="gui")
        elif approve_policy == "prompt":
            gate = ApprovalGate(self.workspace, mode="prompt", decided_by="cli")
        else:
            gate = policy_gate(self.workspace, "approve" if approve_policy == "approve" else "deny")
        state = run_crawl(self.workspace, config, client=client, transport=transport, gate=gate)
        return format_status(state)

    def crawl_status(self, crawl_id: str = "default") -> str:
        from arcmagickian.crawl.state import format_status, load_state

        state = load_state(self.workspace, crawl_id)
        if state is None:
            return "no crawl state"
        return format_status(state)

    def crawl_search(self, query: str, *, crawl_id: str = "default") -> str:
        from arcmagickian.crawl.crawler import crawl_search

        hits = crawl_search(self.workspace, query, crawl_id=crawl_id, limit=5)
        if not hits:
            return "hits: 0"
        lines = [f"hits: {len(hits)}"]
        for hit in hits:
            lines.append(f"{hit['path']}\t{hit['score']:.4f}")
            if hit.get("snippet"):
                lines.append(f"  {hit['snippet']}")
        return "\n".join(lines)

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

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True)
    agents = ttk.Frame(notebook)
    sigil_tab = ttk.Frame(notebook)
    explainer_tab = ttk.Frame(notebook)
    crawl_tab = ttk.Frame(notebook)
    notebook.add(agents, text="Agents")
    notebook.add(sigil_tab, text="Sigil")
    notebook.add(explainer_tab, text="Explainer")
    notebook.add(crawl_tab, text="Crawl")
    _build_sigil(sigil_tab, desk)
    _build_explainer(explainer_tab, desk)
    _build_crawl(crawl_tab, desk)

    bar = ttk.Frame(agents, padding=8)
    bar.pack(fill="x")
    ttk.Button(bar, text="Start hub", command=lambda: desk.start("hub", desk.hub_command())).pack(side="left")
    ttk.Button(bar, text="Stop hub", command=lambda: desk.stop("hub")).pack(side="left")
    ttk.Button(
        bar,
        text="Start research",
        command=lambda: desk.start("research1", desk.agent_command("research1", "research")),
    ).pack(side="left")
    ttk.Button(bar, text="Stop research", command=lambda: desk.stop("research1")).pack(side="left")

    transcript = tk.Text(agents, height=16, width=80, wrap="word")
    transcript.pack(fill="both", expand=True, padx=8)

    kind = tk.StringVar(value="research")
    row = ttk.Frame(agents, padding=8)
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

    pipe = ttk.Frame(agents, padding=8)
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


def _build_sigil(parent, desk: Desk) -> None:
    import tkinter as tk
    from tkinter import ttk

    layer = tk.StringVar(value="core")
    status = tk.StringVar(value="ok")
    top = ttk.Frame(parent, padding=8)
    top.pack(fill="x")
    ttk.Combobox(top, textvariable=layer, values=["core", "proposals", "agents/gui"], width=16).pack(side="left")

    editor = tk.Text(parent, height=12, width=80, wrap="none")
    editor.pack(fill="both", expand=True, padx=8)
    trace = tk.Text(parent, height=8, width=80, wrap="word")
    trace.pack(fill="both", expand=True, padx=8, pady=4)
    ttk.Label(parent, textvariable=status).pack(anchor="w", padx=8)

    def refresh_check(_event=None) -> None:
        status.set(desk.sigil_check(editor.get("1.0", "end")))

    def load() -> None:
        editor.delete("1.0", "end")
        editor.insert("1.0", desk.sigil_load(layer.get()))
        refresh_check()

    def save() -> None:
        try:
            version = desk.sigil_save(layer.get(), editor.get("1.0", "end"))
        except Exception as exc:
            status.set(str(exc))
            return
        status.set(f"saved {version}")

    def show_history() -> None:
        trace.delete("1.0", "end")
        trace.insert("1.0", "\n".join(desk.sigil_history()) or "no snapshots")

    def rollback() -> None:
        rows = desk.sigil_history()
        if not rows:
            status.set("no snapshots")
            return
        version = rows[-1].split(" ", 1)[0]
        if len(rows) > 1:
            version = rows[-2].split(" ", 1)[0]
        try:
            stamp = desk.sigil_rollback(version)
        except Exception as exc:
            status.set(str(exc))
            return
        load()
        status.set(f"rolled back {stamp}")

    def show_diff() -> None:
        rows = desk.sigil_history()
        trace.delete("1.0", "end")
        if len(rows) < 2:
            trace.insert("1.0", "need two snapshots")
            return
        older = rows[-2].split(" ", 1)[0]
        newer = rows[-1].split(" ", 1)[0]
        trace.insert("1.0", desk.sigil_diff(older, newer) or "no diff")

    name = ttk.Entry(top, width=16)
    name.pack(side="left", padx=6)

    def run(ritual: bool) -> None:
        trace.delete("1.0", "end")
        try:
            text = desk.sigil_run(name.get().strip(), ritual=ritual, dry_run=False)
        except Exception as exc:
            text = str(exc)
        trace.insert("1.0", text)

    proposal = ttk.Entry(top, width=16)
    proposal.pack(side="left", padx=6)

    def decide(approve: bool) -> None:
        try:
            stamp = desk.sigil_decide(proposal.get().strip(), approve=approve)
        except Exception as exc:
            status.set(str(exc))
            return
        status.set(stamp)
        load()

    ttk.Button(top, text="Load", command=load).pack(side="left")
    ttk.Button(top, text="Save", command=save).pack(side="left")
    ttk.Button(top, text="History", command=show_history).pack(side="left")
    ttk.Button(top, text="Diff", command=show_diff).pack(side="left")
    ttk.Button(top, text="Rollback", command=rollback).pack(side="left")
    ttk.Button(top, text="Run will", command=lambda: run(False)).pack(side="left")
    ttk.Button(top, text="Run ritual", command=lambda: run(True)).pack(side="left")
    ttk.Button(top, text="Approve", command=lambda: decide(True)).pack(side="left")
    ttk.Button(top, text="Reject", command=lambda: decide(False)).pack(side="left")
    editor.bind("<KeyRelease>", refresh_check)
    load()


def _build_explainer(parent, desk: Desk) -> None:
    import tkinter as tk
    from tkinter import ttk

    bar = ttk.Frame(parent, padding=8)
    bar.pack(fill="x")
    ttk.Label(bar, text="path").pack(side="left")
    path = ttk.Entry(bar)
    path.pack(side="left", fill="x", expand=True, padx=4)
    ttk.Label(bar, text="repo").pack(side="left")
    repo = ttk.Entry(bar)
    repo.pack(side="left", fill="x", expand=True, padx=4)
    deep = tk.BooleanVar(value=False)
    ttk.Checkbutton(bar, text="Deep", variable=deep).pack(side="left")
    conclusions = tk.Text(parent, height=12, width=80, wrap="word")
    conclusions.pack(fill="both", expand=True, padx=8)
    trace = tk.Text(parent, height=12, width=80, wrap="word")
    trace.pack(fill="both", expand=True, padx=8, pady=4)
    status = tk.StringVar(value="path is a workspace folder; repo is a Hugging Face id")
    ttk.Label(parent, textvariable=status).pack(anchor="w", padx=8)

    def run() -> None:
        conclusions.delete("1.0", "end")
        trace.delete("1.0", "end")
        try:
            text = desk.explain_model(path=path.get().strip(), repo=repo.get().strip(), deep=bool(deep.get()))
        except Exception as exc:
            status.set(str(exc))
            return
        status.set("ok")
        if "TRACE" in text:
            head, tail = text.split("TRACE", 1)
            conclusions.insert("1.0", head)
            trace.insert("1.0", "TRACE" + tail)
        else:
            conclusions.insert("1.0", text)

    ttk.Button(bar, text="Explain", command=run).pack(side="left", padx=6)


def _build_crawl(parent, desk: Desk) -> None:
    import tkinter as tk
    from tkinter import ttk

    from arcmagickian.approve.store import format_request

    bar = ttk.Frame(parent, padding=8)
    bar.pack(fill="x")
    ttk.Label(bar, text="url").pack(side="left")
    url = ttk.Entry(bar)
    url.pack(side="left", fill="x", expand=True, padx=4)
    ttk.Label(bar, text="policy").pack(side="left")
    policy = ttk.Entry(bar, width=24)
    policy.pack(side="left", padx=4)
    ttk.Label(bar, text="query").pack(side="left")
    query = ttk.Entry(bar, width=16)
    query.pack(side="left", padx=4)

    output = tk.Text(parent, height=18, width=80, wrap="word")
    output.pack(fill="both", expand=True, padx=8, pady=4)
    status = tk.StringVar(value="Crawl policy is a Sigil file. Off-site or over-limit crawls ask for approval.")
    ttk.Label(parent, textvariable=status).pack(anchor="w", padx=8)

    def ask(request) -> str:
        dialog = tk.Toplevel(parent)
        dialog.title("Approve crawl action")
        dialog.transient(parent.winfo_toplevel())
        text = tk.Text(dialog, height=18, width=72, wrap="word")
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert("1.0", format_request(request))
        text.configure(state="disabled")
        choice = {"value": "deny"}

        def decide(value: str) -> None:
            choice["value"] = value
            dialog.destroy()

        buttons = ttk.Frame(dialog, padding=8)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Approve", command=lambda: decide("approve")).pack(side="left")
        ttk.Button(buttons, text="Deny", command=lambda: decide("deny")).pack(side="left", padx=6)
        dialog.grab_set()
        parent.wait_window(dialog)
        return choice["value"]

    def show(text: str) -> None:
        output.delete("1.0", "end")
        output.insert("1.0", text)

    def run(resume: bool) -> None:
        try:
            text = desk.crawl_run(
                url.get().strip(),
                policy=policy.get().strip(),
                query=query.get().strip(),
                resume=resume,
                approve_policy="deny",
                approver=ask,
            )
        except Exception as exc:
            status.set(str(exc))
            return
        status.set("ok")
        show(text)

    def show_status() -> None:
        show(desk.crawl_status())
        status.set("ok")

    def do_search() -> None:
        needle = query.get().strip()
        if not needle:
            status.set("type a query")
            return
        show(desk.crawl_search(needle))
        status.set("ok")

    ttk.Button(bar, text="Run", command=lambda: run(False)).pack(side="left")
    ttk.Button(bar, text="Resume", command=lambda: run(True)).pack(side="left", padx=4)
    ttk.Button(bar, text="Status", command=show_status).pack(side="left")
    ttk.Button(bar, text="Search", command=do_search).pack(side="left", padx=4)

