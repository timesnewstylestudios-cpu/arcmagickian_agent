"""Long-term notes for one agent, stored in its workspace."""

from __future__ import annotations

import json

from arcmagickian.textutil import tokenize
from arcmagickian.workspace import Workspace

_MAX_NOTES = 200


def remember(workspace: Workspace, agent: str, text: str, summary: str) -> None:
    if not summary.strip():
        return
    record = {"agent": agent, "text": text[:500], "summary": summary[:500]}
    path = _file(workspace, agent)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    lines = [line for line in previous.splitlines() if line.strip()]
    lines.append(json.dumps(record, ensure_ascii=False))
    lines = lines[-_MAX_NOTES:]
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    partial.replace(path)


def recall(workspace: Workspace, agent: str, query: str, *, limit: int = 3) -> list[str]:
    path = _file(workspace, agent)
    if not path.is_file():
        return []
    needles = set(tokenize(query))
    if not needles:
        return []
    scored: list[tuple[int, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        summary = str(item.get("summary", ""))
        overlap = len(needles & set(tokenize(summary + " " + str(item.get("text", "")))))
        if overlap:
            scored.append((overlap, summary))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [summary for _score, summary in scored[:limit] if summary]


def _file(workspace: Workspace, agent: str):
    safe = "".join(ch for ch in agent if ch.isalnum() or ch in "-_") or "agent"
    return workspace.private_path("memory", f"{safe}.jsonl")
