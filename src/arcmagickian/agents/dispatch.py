"""Turn a wire message into a task result, and let the coordinator pick a specialist."""

from __future__ import annotations

import hashlib

from arcmagickian.agents.tasks import run_task
from arcmagickian.models import ROLE_FOR_KIND, AgentRole, TaskResult, WireMessage


def message_handler(node):
    """Handler for ``MeshNode.serve``.

    A coordinator that already knows a specialist for the task kind forwards
    the message. Otherwise the node runs the task itself. Code review still
    only returns suggestions.
    """

    def handle(message: WireMessage) -> WireMessage | None:
        if message.kind == "ping":
            return WireMessage(
                msg_id=_reply_id(message.msg_id),
                sender=node.name,
                recipient=message.sender,
                kind="pong",
            )
        if message.kind == "pipeline" and message.pipeline is not None:
            from arcmagickian.agents.pipeline import run_pipeline

            outcome = run_pipeline(node.workspace, message.pipeline, agent=node.name)
            return WireMessage(
                msg_id=_reply_id(message.msg_id),
                sender=node.name,
                recipient=message.sender,
                kind="pipeline_result",
                pipeline_result=outcome,
            )
        if message.kind == "sigil" and message.sigil:
            from arcmagickian.sigil.errors import SigilError
            from arcmagickian.sigil.writer import SigilWriter

            try:
                SigilWriter(node.workspace, message.sender).accept_mesh(message.sigil)
            except (SigilError, ValueError) as exc:
                return WireMessage(
                    msg_id=_reply_id(message.msg_id),
                    sender=node.name,
                    recipient=message.sender,
                    kind="error",
                    error=str(exc),
                )
            return WireMessage(
                msg_id=_reply_id(message.msg_id),
                sender=node.name,
                recipient=message.sender,
                kind="pong",
            )
        if message.kind != "task" or message.task is None:
            return None
        if node.role is AgentRole.coordinator:
            target = _specialist_name(node, message.task.kind)
            if target and target != node.name and message.recipient != target:
                forwarded = message.model_copy(update={"recipient": target})
                node.queue_forward(forwarded)
                return None
        result = run_task(node.workspace, message.task, agent=node.name)
        attached = None
        if isinstance(result.data, dict):
            raw = result.data.get("sigil")
            if isinstance(raw, str) and raw.strip():
                attached = raw[:8000]
        return WireMessage(
            msg_id=_reply_id(message.msg_id),
            sender=node.name,
            recipient=message.sender,
            kind="result",
            result=result,
            sigil=attached,
        )

    return handle


def _specialist_name(node, kind) -> str | None:
    role = ROLE_FOR_KIND.get(kind)
    if role is None:
        return None
    for peer in node.peers():
        if peer.role is role:
            return peer.name
    return None


def _reply_id(source: str) -> str:
    return "r" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def idle_result(task_id: str, agent: str, error: str) -> TaskResult:
    return TaskResult(id=task_id, ok=False, agent=agent, error=error)
