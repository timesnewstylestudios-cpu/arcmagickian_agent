"""Persisted jobs. ``jobs run`` is one light tick, not a background thread.

A two-core machine should not keep a poller spinning. The specs live in the
workspace, so a restart still has them. Windows Task Scheduler, or the GUI
button, calls ``jobs run`` when it is time.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.agents.tasks import run_task
from arcmagickian.errors import SandboxError, ToolError, ValidationFailure
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.workspace import Workspace

JobKind = Literal["watch_url", "rescrape", "watch_folder"]


class JobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    kind: JobKind
    url: str = ""
    path: str = "."
    interval_seconds: int = Field(default=3600, ge=0, le=86400)
    enabled: bool = True
    task_kind: Literal["sort", "extract", "research"] = "sort"
    last_hash: str = ""
    seen: list[str] = Field(default_factory=list)


class JobFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: list[JobSpec] = Field(default_factory=list)


def load_jobs(workspace: Workspace) -> list[JobSpec]:
    path = _path(workspace)
    if not path.is_file():
        return []
    try:
        return JobFile.model_validate_json(path.read_bytes().replace(b"\r\n", b"\n")).jobs
    except ValueError as exc:
        raise ValidationFailure(f"could not read jobs: {exc}") from exc


def save_jobs(workspace: Workspace, jobs: list[JobSpec]) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (JobFile(jobs=jobs).model_dump_json(indent=2) + "\n").encode("utf-8")
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(payload)
    partial.replace(path)


def upsert_job(workspace: Workspace, spec: JobSpec) -> None:
    if spec.kind in {"watch_url", "rescrape"} and not spec.url.startswith(("http://", "https://")):
        raise ValidationFailure("watch_url and rescrape need an http(s) url")
    if spec.path.startswith("/") or ".." in spec.path.split("/"):
        raise ValidationFailure("job path must stay inside the workspace")
    jobs = [item for item in load_jobs(workspace) if item.id != spec.id]
    jobs.append(spec)
    save_jobs(workspace, jobs)


def remove_job(workspace: Workspace, job_id: str) -> None:
    save_jobs(workspace, [item for item in load_jobs(workspace) if item.id != job_id])


def run_due(workspace: Workspace) -> list[str]:
    """Run every enabled job once. Returns the ids that did work."""

    done = []
    updated: list[JobSpec] = []
    for spec in load_jobs(workspace):
        if not spec.enabled:
            updated.append(spec)
            continue
        changed = _run_one(workspace, spec)
        updated.append(spec)
        if changed:
            done.append(spec.id)
    save_jobs(workspace, updated)
    return done


def _run_one(workspace: Workspace, spec: JobSpec) -> bool:
    if spec.kind == "watch_folder":
        return _watch_folder(workspace, spec)
    if spec.kind in {"watch_url", "rescrape"}:
        return _watch_url(workspace, spec, refresh=spec.kind == "rescrape")
    return False


def _watch_folder(workspace: Workspace, spec: JobSpec) -> bool:
    try:
        current = workspace.list_files(spec.path)
    except (SandboxError, OSError):
        return False
    known = set(spec.seen)
    fresh = [path for path in current if path not in known]
    spec.seen = current
    if not fresh:
        return False
    kind = TaskKind(spec.task_kind)
    if kind is TaskKind.sort:
        run_task(workspace, TaskSpec(id=f"job-{spec.id}", kind=kind, apply=False), agent="jobs")
    else:
        for path in fresh[:8]:
            run_task(
                workspace,
                TaskSpec(id=f"job-{spec.id}", kind=kind, path=path),
                agent="jobs",
            )
    return True


def _watch_url(workspace: Workspace, spec: JobSpec, *, refresh: bool) -> bool:
    from arcmagickian.models import ScrapeRequest
    from arcmagickian.tools.scrape import scrape

    try:
        document = scrape(workspace, ScrapeRequest(url=spec.url, refresh=refresh))
    except (ToolError, SandboxError, OSError, ValueError):
        return False
    digest = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
    if digest == spec.last_hash and not refresh:
        return False
    spec.last_hash = digest
    if spec.task_kind == "research":
        run_task(
            workspace,
            TaskSpec(id=f"job-{spec.id}", kind=TaskKind.research, text=document.text[:2000]),
            agent="jobs",
        )
    return True


def _path(workspace: Workspace):
    return workspace.private_path("jobs.json")


def register_jobs(sub) -> None:
    import argparse

    command = sub.add_parser(
        "jobs",
        help="Store and run workspace jobs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian jobs run --workspace ./ws"
    commands = command.add_subparsers(dest="jobs_command", required=True, parser_class=argparse.ArgumentParser)
    add = commands.add_parser("add", help="Save a job spec.")
    add.add_argument("--workspace", required=True)
    add.add_argument("--id", required=True)
    add.add_argument("--kind", required=True, choices=["watch_url", "rescrape", "watch_folder"])
    add.add_argument("--url", default="")
    add.add_argument("--path", default=".")
    add.add_argument("--interval", type=int, default=3600)
    add.add_argument("--task-kind", default="sort", choices=["sort", "extract", "research"])
    add.set_defaults(func=cmd_add)
    run = commands.add_parser("run", help="Run every enabled job once.")
    run.add_argument("--workspace", required=True)
    run.set_defaults(func=cmd_run)
    listing = commands.add_parser("list", help="Print saved jobs.")
    listing.add_argument("--workspace", required=True)
    listing.set_defaults(func=cmd_list)
    command.epilog = (
        "Examples:\n"
        "  arcmagickian jobs add --workspace ./ws --id inbox --kind watch_folder --path notes\n"
        "  arcmagickian jobs run --workspace ./ws\n"
        "  arcmagickian jobs list --workspace ./ws"
    )


def cmd_add(args) -> int:
    spec = JobSpec(
        id=args.id,
        kind=args.kind,
        url=args.url,
        path=args.path,
        interval_seconds=args.interval,
        task_kind=args.task_kind,
    )
    upsert_job(Workspace(args.workspace), spec)
    print(f"saved: {spec.id}")
    print("path: .arcmagickian/jobs.json")
    return 0


def cmd_run(args) -> int:
    done = run_due(Workspace(args.workspace))
    print(f"ran: {len(done)}")
    for job_id in done:
        print(f"job: {job_id}")
    return 0


def cmd_list(args) -> int:
    jobs = load_jobs(Workspace(args.workspace))
    print(f"jobs: {len(jobs)}")
    for spec in jobs:
        print(f"{spec.id}\t{spec.kind}\tenabled={str(spec.enabled).lower()}")
    return 0
