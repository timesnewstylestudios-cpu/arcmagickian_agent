"""Resumable crawl state under ``.arcmagickian/crawl/<id>/``."""

from __future__ import annotations

from arcmagickian.crawl.models import CrawlState
from arcmagickian.workspace import Workspace


def state_path(workspace: Workspace, crawl_id: str):
    return workspace.private_path("crawl", crawl_id, "state.json")


def load_state(workspace: Workspace, crawl_id: str) -> CrawlState | None:
    path = state_path(workspace, crawl_id)
    if not path.is_file():
        return None
    try:
        return CrawlState.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(workspace: Workspace, state: CrawlState) -> None:
    path = state_path(workspace, state.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    policy = workspace.private_path("crawl", state.id, "policy.sigil")
    if state.policy_source:
        policy.write_text(state.policy_source, encoding="utf-8")
    partial = path.with_name(path.name + ".partial")
    partial.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def format_status(state: CrawlState) -> str:
    lines = [
        f"id: {state.id}",
        f"pages: {state.pages}",
        f"bytes: {state.bytes}",
        f"queue: {len(state.queue)}",
        f"visited: {len(state.visited)}",
        f"stopped: {str(state.stopped).lower()}",
        f"stop_reason: {state.stop_reason}",
        f"indexed: {len(state.indexed_paths)}",
    ]
    for record in state.records[-8:]:
        lines.append(f"  {record.status}\t{record.url}\t{record.reason}")
    return "\n".join(lines) + "\n"
