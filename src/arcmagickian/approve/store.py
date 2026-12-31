"""Audit log for approval decisions. Lives under the workspace private dir."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from arcmagickian.approve.models import ApprovalDecision, ApprovalRequest
from arcmagickian.workspace import Workspace

_MAX_AUDIT = 500


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def audit_path(workspace: Workspace):
    return workspace.private_path("approve", "audit.jsonl")


def load_audit(workspace: Workspace) -> list[ApprovalDecision]:
    path = audit_path(workspace)
    if not path.is_file():
        return []
    found: list[ApprovalDecision] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            found.append(ApprovalDecision.model_validate_json(line))
        except ValueError:
            continue
    return found[-_MAX_AUDIT:]


def append_audit(
    workspace: Workspace,
    request: ApprovalRequest,
    decision: ApprovalDecision,
) -> ApprovalDecision:
    path = audit_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_audit(workspace)
    recorded = decision.model_copy(
        update={
            "action": decision.action or request.action,
            "why": decision.why or request.why,
        }
    )
    rows.append(recorded)
    rows = rows[-_MAX_AUDIT:]
    payload = "".join(item.model_dump_json() + "\n" for item in rows)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(payload, encoding="utf-8")
    partial.replace(path)
    pending = workspace.private_path("approve", "last-request.json")
    pending.write_text(request.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return recorded


def format_request(request: ApprovalRequest) -> str:
    lines = [
        f"id: {request.id}",
        f"kind: {request.kind}",
        f"action: {request.action}",
        f"why: {request.why}",
    ]
    if request.risk_notes:
        lines.append("risk:")
        for note in request.risk_notes:
            lines.append(f"  - {note}")
    if request.explanation.strip():
        lines.append("explanation:")
        lines.append(request.explanation.rstrip())
    if request.details:
        lines.append("details: " + json.dumps(request.details, sort_keys=True))
    return "\n".join(lines) + "\n"
