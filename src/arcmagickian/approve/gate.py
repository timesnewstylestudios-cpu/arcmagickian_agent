"""Ask for approval through a CLI prompt, a GUI callback, or a test policy."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TextIO

from arcmagickian.approve.models import ApprovalDecision, ApprovalRequest, DecisionName, GateMode
from arcmagickian.approve.store import append_audit, format_request, utc_now
from arcmagickian.errors import ToolError
from arcmagickian.workspace import Workspace

Approver = Callable[[ApprovalRequest], DecisionName]


class ApprovalGate:
    """Decide one request and write the audit row."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        mode: GateMode = "policy",
        policy: DecisionName = "deny",
        approver: Approver | None = None,
        decided_by: str = "policy",
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        self.workspace = workspace
        self.mode = mode
        self.policy = policy
        self.approver = approver
        self.decided_by = decided_by
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        if self.approver is not None:
            choice = self.approver(request)
            decided_by = self.decided_by if self.decided_by != "policy" else "callback"
        elif self.mode == "prompt":
            choice = cli_prompt(request, stdin=self.stdin, stdout=self.stdout)
            decided_by = "cli"
        elif self.mode == "gui":
            raise ToolError("GUI approval needs a dialog callback")
        else:
            choice = self.policy
            decided_by = self.decided_by
        if choice not in {"approve", "deny"}:
            choice = "deny"
        decision = ApprovalDecision(
            request_id=request.id,
            kind=request.kind,
            decision=choice,
            decided_by=decided_by,
            at=utc_now(),
            action=request.action,
            why=request.why,
        )
        return append_audit(self.workspace, request, decision)

    def allow(self, request: ApprovalRequest) -> bool:
        return self.decide(request).decision == "approve"


def policy_gate(workspace: Workspace, policy: DecisionName = "deny") -> ApprovalGate:
    """Non-interactive gate for tests and ``--approve-policy``."""

    return ApprovalGate(workspace, mode="policy", policy=policy, decided_by="policy")


def cli_prompt(
    request: ApprovalRequest,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> DecisionName:
    """Print the explanation and read approve or deny. Default is deny."""

    out = stdout or sys.stdout
    inp = stdin or sys.stdin
    out.write(format_request(request))
    if not getattr(inp, "isatty", lambda: False)():
        out.write("stdin is not a terminal; denying. Pass --approve-policy approve to allow.\n")
        return "deny"
    out.write("Approve this action? [y/N] ")
    out.flush()
    raw = inp.readline()
    answer = raw.strip().lower()
    if answer in {"y", "yes", "approve"}:
        return "approve"
    return "deny"
