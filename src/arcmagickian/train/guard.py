"""Accept an update only when a held-out score does not fall past a threshold."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from arcmagickian.workspace import Workspace

_FILES = ("checkpoints/research.json", "checkpoints/minilm.json")
_KEEP = 8
DEFAULT_THRESHOLD = 0.05


def commit_update(workspace: Workspace, apply, score, *, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Run ``apply``. Restore the previous checkpoints when ``score`` drops."""

    before = float(score())
    stamp = snapshot(workspace)
    apply()
    after = float(score())
    if after + 1e-9 < before - threshold:
        restore(workspace, stamp)
        _write_status(workspace, "rolled-back", stamp, before, after)
        return "rolled-back"
    _write_status(workspace, "accepted", stamp, before, after)
    return "accepted"


def snapshot(workspace: Workspace) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = workspace.private_path("checkpoints", "history", stamp)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = []
    for relative in _FILES:
        source = _private(workspace, relative)
        if not source.is_file():
            continue
        target = directory / source.name
        target.write_bytes(source.read_bytes())
        manifest.append(source.name)
    (directory / "manifest.json").write_bytes((json.dumps(manifest) + "\n").encode("utf-8"))
    _trim(workspace)
    return stamp


def restore(workspace: Workspace, stamp: str) -> None:
    directory = workspace.private_path("checkpoints", "history", stamp)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"no checkpoint snapshot {stamp}")
    names = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved = set(names)
    for relative in _FILES:
        source_name = relative.rsplit("/", 1)[-1]
        target = _private(workspace, relative)
        if source_name not in saved:
            if target.is_file():
                target.unlink()
            continue
        payload = (directory / source_name).read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(payload)
        partial.replace(target)


def history(workspace: Workspace) -> list[str]:
    root = workspace.private_path("checkpoints", "history")
    if not root.is_dir():
        return []
    stamps = [path.name for path in root.iterdir() if (path / "manifest.json").is_file()]
    stamps.sort()
    return stamps


def rollback_previous(workspace: Workspace) -> str:
    stamps = history(workspace)
    if not stamps:
        raise ValueError("no checkpoint history to roll back")
    restore(workspace, stamps[-1])
    return stamps[-1]


def register_rollback(sub) -> None:
    import argparse

    command = sub.add_parser(
        "rollback",
        help="List checkpoint history or restore a snapshot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian rollback --workspace ./ws --previous"
    command.add_argument("--workspace", required=True)
    command.add_argument("--list", action="store_true", help="Print snapshot ids.")
    command.add_argument("--previous", action="store_true", help="Restore the newest snapshot.")
    command.add_argument("--to", default="", help="Restore this snapshot id.")
    command.set_defaults(func=cmd_rollback)
    command.epilog = (
        "Examples:\n"
        "  arcmagickian rollback --workspace ./ws --list\n"
        "  arcmagickian rollback --workspace ./ws --previous"
    )


def cmd_rollback(args) -> int:
    from arcmagickian.errors import ValidationFailure

    workspace = Workspace(args.workspace)
    try:
        if args.to:
            restore(workspace, args.to)
            print(f"restored: {args.to}")
        elif args.previous:
            print(f"restored: {rollback_previous(workspace)}")
        else:
            stamps = history(workspace)
            print(f"snapshots: {len(stamps)}")
            for stamp in stamps:
                print(f"snapshot: {stamp}")
    except ValueError as exc:
        raise ValidationFailure(str(exc)) from exc
    return 0


def _private(workspace: Workspace, relative: str):
    return workspace.private_path(*relative.split("/"))


def _trim(workspace: Workspace) -> None:
    import shutil

    stamps = history(workspace)
    for stamp in stamps[:-_KEEP]:
        directory = workspace.private_path("checkpoints", "history", stamp)
        shutil.rmtree(directory, ignore_errors=True)


def _write_status(workspace: Workspace, status: str, stamp: str, before: float, after: float) -> None:
    path = workspace.private_path("feedback", "guard.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"status: {status}\nsnapshot: {stamp}\nbefore: {before:.4f}\nafter: {after:.4f}\n"
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(line.encode("utf-8"))
    partial.replace(path)
