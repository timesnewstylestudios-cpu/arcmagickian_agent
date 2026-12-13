"""``arcmagickian run`` commands. Reticulum is imported only when a command runs."""

from __future__ import annotations

import argparse
import sys
import time

from arcmagickian.errors import MeshError
from arcmagickian.mesh.config import parse_endpoint, require_loopback
from arcmagickian.models import AgentRole, TaskKind, TaskSpec, WireMessage
from arcmagickian.workspace import Workspace


def register_mesh(sub: argparse._SubParsersAction) -> None:
    from arcmagickian.cli import ArcParser

    run = sub.add_parser(
        "run",
        help="Run a Reticulum hub, an agent, or send one message.",
        description="Local mesh over TCP loopback. No radio configuration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.example = "arcmagickian run node --workspace ./ws --listen 127.0.0.1:4242"
    commands = run.add_subparsers(dest="run_command", required=True, parser_class=ArcParser)

    node = commands.add_parser(
        "node",
        help="Run the loopback hub and coordinator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    node.example = "arcmagickian run node --workspace ./ws --listen 127.0.0.1:4242"
    _workspace(node)
    node.add_argument("--name", default="hub", help="Coordinator name (default: hub).")
    node.add_argument("--listen", default="127.0.0.1:4242", help="TCP listen address.")
    node.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow a listen address that is not 127.0.0.1 or localhost.",
    )
    node.add_argument("--announce-interval", type=float, default=8.0, help="Seconds between announces.")
    node.set_defaults(func=cmd_node)
    node.epilog = "Examples:\n  arcmagickian run node --workspace ./ws --listen 127.0.0.1:4242"

    agent = commands.add_parser(
        "agent",
        help="Run a specialist and answer messages from the hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    agent.example = (
        "arcmagickian run agent --workspace ./ws --name research1 --role research --hub 127.0.0.1:4242"
    )
    _workspace(agent)
    agent.add_argument("--name", required=True, help="Unique agent name.")
    agent.add_argument("--role", required=True, choices=[role.value for role in AgentRole if role is not AgentRole.coordinator])
    agent.add_argument("--hub", required=True, help="Hub host:port.")
    agent.add_argument("--hub-hash", default="", help="Hub destination hash when you already know it.")
    agent.add_argument("--allow-remote", action="store_true", help="Allow a hub that is not on loopback.")
    agent.add_argument("--announce-interval", type=float, default=8.0)
    agent.set_defaults(func=cmd_agent)
    agent.epilog = "Examples:\n  " + agent.example

    send = commands.add_parser(
        "send",
        help="Send a ping or a task and print the reply.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    send.example = (
        "arcmagickian run send --workspace ./ws --name client --hub 127.0.0.1:4242 --to research1 --ping"
    )
    _workspace(send)
    send.add_argument("--name", default="client", help="Sender name (default: client).")
    send.add_argument("--hub", required=True, help="Hub host:port.")
    send.add_argument("--hub-hash", default="", help="Hub destination hash when you already know it.")
    send.add_argument("--to", required=True, help="Recipient agent name.")
    send.add_argument("--allow-remote", action="store_true")
    send.add_argument("--timeout", type=float, default=25.0, help="Seconds to wait for a reply.")
    send.add_argument("--announce-interval", type=float, default=2.0)
    mode = send.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ping", action="store_true", help="Send a ping and wait for a pong.")
    mode.add_argument("--task-kind", choices=[kind.value for kind in TaskKind], help="Task kind to send.")
    mode.add_argument("--pipeline", help="PipelineSpec JSON file to send to --to.")
    send.add_argument("--text", default="", help="Task text. Used with --task-kind.")
    send.add_argument("--task-id", default="", help="Task id. A random id is used when omitted.")
    send.set_defaults(func=cmd_send)
    send.epilog = (
        "Examples:\n"
        "  arcmagickian run send --workspace ./ws --name client --hub 127.0.0.1:4242 --to research1 --ping\n"
        "  arcmagickian run send --workspace ./ws --name client --hub 127.0.0.1:4242 "
        "--to research1 --task-kind research --text \"summarise this\""
    )


def _workspace(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", required=True, help="Directory for this node's identity and Reticulum config.")


def _endpoint_from_args(args: argparse.Namespace, *, listen: bool):
    from arcmagickian.mesh.node import Endpoint

    if listen:
        host, port = parse_endpoint(args.listen)
        require_loopback(host, allow_remote=args.allow_remote)
        return Endpoint(listen=(host, port))
    host, port = parse_endpoint(args.hub)
    require_loopback(host, allow_remote=args.allow_remote)
    return Endpoint(hub=(host, port))


def _open(path: str) -> Workspace:
    return Workspace(path)


def cmd_node(args: argparse.Namespace) -> int:
    from arcmagickian.agents.dispatch import message_handler
    from arcmagickian.mesh.node import MeshNode

    if args.announce_interval <= 0:
        raise MeshError("--announce-interval must be > 0. Example: --announce-interval 8")
    node = MeshNode(
        _open(args.workspace),
        name=args.name,
        role=AgentRole.coordinator,
        endpoint=_endpoint_from_args(args, listen=True),
        announce_interval=args.announce_interval,
    )
    node.start()
    where = f"{args.listen}"
    print(
        f"ready: node name={node.name} listen={where} destination={node.destination_hex} interfaces={node._interface_count}",
        flush=True,
    )
    try:
        return node.serve(message_handler(node))
    except KeyboardInterrupt:
        return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from arcmagickian.agents.dispatch import message_handler
    from arcmagickian.mesh.node import MeshNode

    if args.announce_interval <= 0:
        raise MeshError("--announce-interval must be > 0")
    role = AgentRole(args.role)
    node = MeshNode(
        _open(args.workspace),
        name=args.name,
        role=role,
        endpoint=_endpoint_from_args(args, listen=False),
        announce_interval=args.announce_interval,
        hub_hash=args.hub_hash,
    )
    node.start()
    print(
        f"ready: agent name={node.name} role={node.role.value} hub={args.hub} destination={node.destination_hex} interfaces={node._interface_count}",
        flush=True,
    )
    try:
        return node.serve(message_handler(node))
    except KeyboardInterrupt:
        return 0


def cmd_send(args: argparse.Namespace) -> int:
    from arcmagickian.mesh.node import MeshNode

    if args.timeout <= 0:
        raise MeshError("--timeout must be > 0. Example: --timeout 25")
    # The sender keeps a link to the hub, so the reply does not depend on the hub
    # having learned this process from an announce.
    node = MeshNode(
        _open(args.workspace),
        name=args.name,
        role=AgentRole.extractor,
        endpoint=_endpoint_from_args(args, listen=False),
        announce_interval=args.announce_interval,
        prefer_link=True,
        hub_hash=args.hub_hash,
    )
    node.start()
    message = _outgoing(args, node.name)
    print(f"ready: send to={args.to} kind={message.kind}", flush=True)
    deadline = time.monotonic() + args.timeout
    next_send = 0.0
    try:
        while time.monotonic() < deadline:
            node.announce_if_due()
            node.flush_forwards()
            if time.monotonic() >= next_send:
                if node.deliver(message):
                    print("sent: true", flush=True)
                next_send = time.monotonic() + 1.5
            incoming = node.poll(0.3)
            if incoming is None:
                continue
            if args.ping and incoming.kind == "pong":
                print(f"kind: pong", flush=True)
                print(f"sender: {incoming.sender}", flush=True)
                return 0
            if incoming.kind == "pipeline_result" and incoming.pipeline_result is not None:
                print("kind: pipeline_result", flush=True)
                print(f"sender: {incoming.sender}", flush=True)
                print(f"ok: {str(incoming.pipeline_result.ok).lower()}", flush=True)
                print(f"report: {incoming.pipeline_result.report_path}", flush=True)
                print(f"steps: {len(incoming.pipeline_result.steps)}", flush=True)
                return 0 if incoming.pipeline_result.ok else 1
            if incoming.kind == "result" and incoming.result is not None:
                print("kind: result", flush=True)
                print(f"sender: {incoming.sender}", flush=True)
                print(f"ok: {str(incoming.result.ok).lower()}", flush=True)
                print(f"summary: {incoming.result.summary}", flush=True)
                print(f"bytes: {incoming.result.data.get('bytes', 0)}", flush=True)
                print(f"task_id: {incoming.result.id}", flush=True)
                return 0
    except KeyboardInterrupt:
        return 130
    print("Error: timed out waiting for a reply.", file=sys.stderr)
    print(
        "  arcmagickian run send --workspace ./ws --name client --hub 127.0.0.1:4242 --to research1 --ping",
        file=sys.stderr,
    )
    return 1


def _outgoing(args: argparse.Namespace, sender: str) -> WireMessage:
    import secrets

    if args.ping:
        return WireMessage(
            msg_id=secrets.token_hex(8),
            sender=sender,
            recipient=args.to,
            kind="ping",
        )
    if args.pipeline:
        from pathlib import Path

        from arcmagickian.errors import ValidationFailure
        from arcmagickian.models.pipeline import PipelineSpec

        try:
            spec = PipelineSpec.model_validate_json(Path(args.pipeline).read_bytes())
        except (OSError, ValueError) as exc:
            raise ValidationFailure(f"invalid pipeline spec: {exc}") from exc
        return WireMessage(
            msg_id=secrets.token_hex(8),
            sender=sender,
            recipient=args.to,
            kind="pipeline",
            pipeline=spec,
        )
    task_id = args.task_id or secrets.token_hex(8)
    return WireMessage(
        msg_id=secrets.token_hex(8),
        sender=sender,
        recipient=args.to,
        kind="task",
        task=TaskSpec(id=task_id, kind=TaskKind(args.task_kind), text=args.text),
    )
