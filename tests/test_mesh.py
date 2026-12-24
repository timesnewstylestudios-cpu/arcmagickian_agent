import os
import re
import socket
import subprocess
import sys
import threading
import time

from arcmagickian.cli import main
from arcmagickian.mesh.codec import encode_frames
from arcmagickian.mesh.node import Endpoint, MeshNode
from arcmagickian.models import AgentRole, AnnounceBody, WireMessage, dump_wire
from arcmagickian.workspace import Workspace


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _spawn(args: list[str], env: dict[str, str]) -> tuple[subprocess.Popen, list[str]]:
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    lines: list[str] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)

    threading.Thread(target=reader, daemon=True).start()
    return proc, lines


def _wait_ready(proc: subprocess.Popen, lines: list[str], needle: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = "".join(lines)
        if needle in text:
            return text
        if proc.poll() is not None:
            raise AssertionError(text + f"\nexit={proc.returncode}")
        time.sleep(0.05)
    raise AssertionError("".join(lines) or "process produced no output")


def test_node_refuses_non_loopback(tmp_path):
    code = main(["run", "node", "--workspace", str(tmp_path / "ws"), "--listen", "0.0.0.0:4242"])
    assert code == 2


def test_run_help_has_an_example(capsys):
    try:
        main(["run", "node", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("help should exit")
    assert "127.0.0.1:4242" in capsys.readouterr().out


def test_link_hello_registers_the_specialist(tmp_path):
    node = MeshNode(
        Workspace(tmp_path / "ws"),
        name="hub",
        role=AgentRole.coordinator,
        endpoint=Endpoint(listen=("127.0.0.1", 4242)),
    )
    message = WireMessage(
        msg_id="hello1",
        sender="research1",
        recipient="hub",
        kind="announce",
        announce=AnnounceBody(name="research1", role=AgentRole.research),
    )

    class Ident:
        hash = bytes.fromhex("ab" * 32)

    class Link:
        def get_remote_identity(self):
            return Ident()

    frame = encode_frames(dump_wire(message))[0]
    node._on_packet(frame, None, source=Link())
    peers = {peer.name: peer.role for peer in node.peers()}
    assert peers["research1"] is AgentRole.research


def test_send_survives_a_link_without_a_destination_hash(tmp_path):
    node = MeshNode(
        Workspace(tmp_path / "ws"),
        name="research1",
        role=AgentRole.research,
        endpoint=Endpoint(listen=("127.0.0.1", 4242)),
    )
    message = WireMessage(msg_id="ping1", sender="research1", recipient="hub", kind="ping")

    class DeadLink:
        hash = None

    assert node._send_frames(DeadLink(), message) is False


def test_hub_forwards_a_chunked_task(tmp_path):
    errors: list[str] = []
    for attempt in range(5):
        try:
            _exchange_chunked_task(tmp_path / f"try{attempt}")
            return
        except AssertionError as exc:
            errors.append(str(exc))
    raise AssertionError("\n---\n".join(errors))


def _exchange_chunked_task(tmp_path):
    port = _free_port()
    hub = f"127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["ARCMAGICKIAN_FORCE_BACKEND"] = "python"
    base = [sys.executable, "-m", "arcmagickian"]
    node, node_lines = _spawn(
        base + ["run", "node", "--workspace", str(tmp_path / "hub"), "--listen", hub, "--announce-interval", "1.5"],
        env,
    )
    agent = None
    agent_lines: list[str] = []
    try:
        ready = _wait_ready(node, node_lines, "ready: node", 20)
        found = re.search(r"destination=([0-9a-f]{32})", ready)
        assert found, ready
        hub_hash = found.group(1)
        agent, agent_lines = _spawn(
            base
            + [
                "run",
                "agent",
                "--workspace",
                str(tmp_path / "agent"),
                "--name",
                "research1",
                "--role",
                "research",
                "--hub",
                hub,
                "--hub-hash",
                hub_hash,
                "--announce-interval",
                "1.5",
            ],
            env,
        )
        _wait_ready(agent, agent_lines, "ready: agent", 45)
        try:
            _wait_ready(node, node_lines, "heard: research1", 40)
        except AssertionError as exc:
            raise AssertionError(str(exc) + "\nAGENT:\n" + "".join(agent_lines)) from exc
        text = "A" * 2500
        try:
            completed = subprocess.run(
                base
                + [
                    "run",
                    "send",
                    "--workspace",
                    str(tmp_path / "client"),
                    "--name",
                    "client",
                    "--hub",
                    hub,
                    "--hub-hash",
                    hub_hash,
                    "--to",
                    "research1",
                    "--task-kind",
                    "research",
                    "--text",
                    text,
                    "--timeout",
                    "30",
                    "--announce-interval",
                    "1.5",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=90,
            )
        except subprocess.TimeoutExpired as exc:
            raise AssertionError(
                "send exceeded 90s\nHUB:\n" + "".join(node_lines) + "\nAGENT:\n" + "".join(agent_lines)
            ) from exc
        output = completed.stdout + "\n" + completed.stderr
        assert completed.returncode == 0, output + "\nHUB:\n" + "".join(node_lines) + "\nAGENT:\n" + "".join(agent_lines)
        assert "sender: research1" in completed.stdout
        assert "ok: true" in completed.stdout
        assert "summary: " in completed.stdout
    finally:
        if agent is not None:
            _stop(agent)
        _stop(node)
