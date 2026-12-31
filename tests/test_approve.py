"""Approval requests, policy mode, and the workspace audit log."""

from arcmagickian.approve.gate import ApprovalGate, cli_prompt, policy_gate
from arcmagickian.approve.models import ApprovalRequest
from arcmagickian.approve.store import load_audit
from arcmagickian.cli import main
from arcmagickian.workspace import Workspace


def _request() -> ApprovalRequest:
    return ApprovalRequest(
        id="r1",
        kind="crawl-limit",
        action="Continue past 20 pages.",
        why="The configured page cap was reached.",
        explanation="rule page-cap set stop = true",
        risk_notes=["More pages use more RAM."],
    )


def test_policy_deny_writes_audit(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    decision = policy_gate(workspace, "deny").decide(_request())
    assert decision.decision == "deny"
    rows = load_audit(workspace)
    assert rows[0].request_id == "r1"
    assert rows[0].kind == "crawl-limit"
    assert "page cap" in rows[0].why


def test_callback_and_cli_prompt(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    gate = ApprovalGate(workspace, mode="gui", approver=lambda _req: "approve", decided_by="gui")
    assert gate.allow(_request()) is True

    class Tty:
        def isatty(self):
            return True

        def readline(self):
            return "yes\n"

    class Out:
        def __init__(self):
            self.buf = ""

        def write(self, text):
            self.buf += text

        def flush(self):
            return None

    out = Out()
    assert cli_prompt(_request(), stdin=Tty(), stdout=out) == "approve"
    assert "Continue past 20 pages" in out.buf
    assert "rule page-cap" in out.buf


def test_approve_list_cli(tmp_path, capsys):
    workspace = Workspace(tmp_path / "ws")
    policy_gate(workspace, "approve").decide(_request())
    assert main(["approve", "list", "--workspace", str(workspace.root)]) == 0
    out = capsys.readouterr().out
    assert "approve" in out
    assert "crawl-limit" in out
