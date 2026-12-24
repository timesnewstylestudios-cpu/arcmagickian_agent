"""One Reticulum node: announce, deliver validated messages, forward on the hub.

A process can construct a single ``MeshNode``. Reticulum keeps process-wide
state, so tests start nodes in subprocesses. On one PC the hub listens on
``127.0.0.1`` and every other agent dials that port. No radio and no
multicast are required.

The hub is the coordinator. A client that does not yet have a path to the
final recipient hands the message to the hub, which forwards it. Replies
take the same path in reverse.
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from dataclasses import dataclass

import RNS

from arcmagickian.errors import MeshError, ValidationFailure
from arcmagickian.mesh.codec import Reassembler, addressed_locally, encode_frames
from arcmagickian.mesh.config import render_config, write_config
from arcmagickian.mesh.trust import TrustList, load_trust
from arcmagickian.models import (
    AgentRole,
    AnnounceBody,
    WireMessage,
    dump_wire,
    load_wire,
)
from arcmagickian.workspace import Workspace

APP_NAME = "arcmagickian"
ASPECT = "agent"


@dataclass
class Peer:
    name: str
    role: AgentRole
    destination_hash: bytes
    seen_at: float


@dataclass(frozen=True)
class Endpoint:
    """Where this process attaches to the loopback mesh."""

    listen: tuple[str, int] | None = None
    hub: tuple[str, int] | None = None

    @property
    def is_hub(self) -> bool:
        return self.listen is not None


class _AnnounceHandler:
    aspect_filter = None
    receive_path_responses = True

    def __init__(self, node: "MeshNode") -> None:
        self._node = node

    def received_announce(self, destination_hash, announced_identity, app_data) -> None:
        self._node._remember_announce(destination_hash, app_data)


class MeshNode:
    """A named agent endpoint on the local Reticulum hub."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        name: str,
        role: AgentRole,
        endpoint: Endpoint,
        announce_interval: float = 8.0,
        prefer_link: bool = False,
        hub_hash: str | None = None,
        rnode_port: str | None = None,
        rnode_enabled: bool = False,
        rnode_frequency: int = 915000000,
    ) -> None:
        if not name:
            raise MeshError("node name is required")
        AnnounceBody(name=name, role=role)
        self.workspace = workspace
        self.name = name
        self.role = role
        self.endpoint = endpoint
        self.announce_interval = announce_interval
        self.prefer_link = prefer_link
        self.hub_hash = (hub_hash or "").strip().lower()
        self.rnode_port = rnode_port
        self.rnode_enabled = rnode_enabled
        self.rnode_frequency = rnode_frequency
        self._inbox: queue.Queue[WireMessage] = queue.Queue()
        self._forward: list[WireMessage] = []
        self._peers: dict[str, Peer] = {}
        self._lock = threading.Lock()
        self._reassembler = Reassembler()
        self._link_reassemblers: dict[int, Reassembler] = {}
        self._links_by_sender: dict[str, object] = {}
        self._hub_link = None
        self._started = False
        self._next_announce = 0.0
        self._next_hello = 0.0
        self._interface_count = 0
        self.destination_hex = ""
        self._destination = None

    def start(self) -> None:
        if self._started:
            raise MeshError("this process already started Reticulum")
        config_dir = self.workspace.root / ".arcmagickian" / "rns" / self.name
        instance = "arc" + hashlib.sha256(str(config_dir).encode("utf-8")).hexdigest()[:12]
        body = render_config(
            instance_name=instance,
            transport=self.endpoint.is_hub,
            listen=self.endpoint.listen,
            hub=self.endpoint.hub,
            rnode_port=self.rnode_port,
            rnode_enabled=self.rnode_enabled,
            rnode_frequency=self.rnode_frequency,
        )
        write_config(config_dir, body)
        RNS.Reticulum(configdir=str(config_dir), loglevel=RNS.LOG_ERROR)
        identity = self._load_identity()
        destination = RNS.Destination(
            identity,
            RNS.Destination.IN,
            RNS.Destination.SINGLE,
            APP_NAME,
            ASPECT,
            self.role.value,
        )
        destination.set_proof_strategy(RNS.Destination.PROVE_ALL)
        destination.set_packet_callback(self._on_packet)
        destination.set_link_established_callback(self._on_link)
        RNS.Transport.register_announce_handler(_AnnounceHandler(self))
        self._destination = destination
        self.destination_hex = destination.hash.hex()
        self._started = True
        if not self.endpoint.is_hub:
            self._wait_until_online(20)
            self._wait_for_hub_link(20)
        self.announce()
        threading.Thread(target=self._warmup_announces, daemon=True).start()
        self._interface_count = len(RNS.Transport.interfaces)

    def _wait_until_online(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for interface in RNS.Transport.interfaces:
                if getattr(interface, "online", False) and getattr(interface, "initiator", False):
                    return
            time.sleep(0.05)
        raise MeshError(
            "could not connect to the hub. Start it first. "
            "Example: arcmagickian run node --workspace ./hub --listen 127.0.0.1:4242"
        )

    def _wait_for_hub_link(self, timeout: float) -> None:
        """Open a link and repeat the hello. The hub installs its callback slightly later."""

        deadline = time.monotonic() + timeout
        sent = 0
        while time.monotonic() < deadline:
            self._remember_hub_hash()
            self._open_hub_link()
            link = self._hub_link
            if link is not None and link.status == RNS.Link.ACTIVE and self._introduce():
                sent += 1
                if sent >= 4:
                    return
            time.sleep(0.4)

    def _introduce(self) -> bool:
        if self._hub_link is None:
            return False
        hello = WireMessage(
            msg_id=hashlib.sha256(f"hello-{self.name}".encode("utf-8")).hexdigest()[:16],
            sender=self.name,
            recipient="hub",
            kind="announce",
            announce=AnnounceBody(name=self.name, role=self.role),
        )
        return self._send_on(self._hub_link, hello)

    def _warmup_announces(self) -> None:
        """Repeat the first announces. The TCP session may still be coming up."""

        for _ in range(4):
            time.sleep(1.1)
            if not self._started:
                return
            try:
                self.announce()
            except Exception:
                return

    def announce(self) -> None:
        if self._destination is None:
            raise MeshError("node is not started")
        body = AnnounceBody(name=self.name, role=self.role).pack()
        self._destination.announce(app_data=body)
        self._next_announce = time.monotonic() + self.announce_interval
        if not self.endpoint.is_hub:
            self._introduce()

    def announce_if_due(self) -> None:
        if time.monotonic() >= self._next_announce:
            self.announce()

    def _hello_if_due(self) -> None:
        if self.endpoint.is_hub or time.monotonic() < self._next_hello:
            return
        if self._introduce():
            self._next_hello = time.monotonic() + 1.0
        elif self._hub_link is not None and getattr(self._hub_link, "hash", True) is None:
            self._hub_link = None

    def peers(self) -> list[Peer]:
        with self._lock:
            return list(self._peers.values())

    def poll(self, timeout: float) -> WireMessage | None:
        """Return the next message addressed to this node."""

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                message = self._inbox.get(timeout=min(0.2, remaining))
            except queue.Empty:
                self.announce_if_due()
                self.flush_forwards()
                continue
            if addressed_locally(message.recipient, self.name):
                return message
            self.queue_forward(message)

    def queue_forward(self, message: WireMessage) -> None:
        self._forward.append(message)
        if len(self._forward) > 50:
            del self._forward[: len(self._forward) - 50]

    def flush_forwards(self) -> None:
        pending: list[WireMessage] = []
        for message in self._forward:
            if not self.deliver(message):
                pending.append(message)
        self._forward = pending

    def deliver(self, message: WireMessage) -> bool:
        """Send ``message`` toward its recipient.

        The coordinator talks to peers directly. Everyone else hands the
        message to the coordinator, which forwards it. That path is the
        loopback hub, so two agents on one PC do not need a route to each
        other.
        """

        recipient = message.recipient
        if not recipient:
            return False
        if not self.endpoint.is_hub:
            self._open_hub_link()
            link = self._hub_link
            if link is not None and link.status == RNS.Link.ACTIVE:
                return self._send_on(link, message)
            return self._send_to_name(recipient, message)
        link = self._links_by_sender.get(recipient)
        if link is not None and getattr(link, "status", None) == RNS.Link.ACTIVE:
            return self._send_on(link, message)
        return self._send_to_name(recipient, message)

    def serve(self, handler, *, seconds: float | None = None) -> int:
        """Run until ``seconds`` elapse. ``handler`` returns a reply or None."""

        if not self._started:
            self.start()
        deadline = None if seconds is None else time.monotonic() + seconds
        while deadline is None or time.monotonic() < deadline:
            self.announce_if_due()
            self._hello_if_due()
            self.flush_forwards()
            timeout = 0.25
            if deadline is not None:
                timeout = min(timeout, max(0.0, deadline - time.monotonic()))
            message = self._next_local(timeout)
            if message is None:
                continue
            reply = handler(message)
            if reply is not None:
                if not self.deliver(reply):
                    self.queue_forward(reply)
        return 0

    def close(self) -> None:
        """Best-effort stop. Reticulum cannot be restarted in this process."""

        if not self._started:
            return
        try:
            RNS.exit()
        except Exception:
            return

    def _next_local(self, timeout: float) -> WireMessage | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                message = self._inbox.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if addressed_locally(message.recipient, self.name):
                return message
            self.queue_forward(message)
        return None

    def _send_to_name(self, name: str, message: WireMessage) -> bool:
        with self._lock:
            peer = self._peers.get(name)
        if peer is None or not self._started:
            return False
        if not RNS.Transport.has_path(peer.destination_hash):
            try:
                RNS.Transport.request_path(peer.destination_hash)
            except Exception:
                return False
            return False
        identity = RNS.Identity.recall(peer.destination_hash)
        if identity is None:
            return False
        destination = RNS.Destination(
            identity,
            RNS.Destination.OUT,
            RNS.Destination.SINGLE,
            APP_NAME,
            ASPECT,
            peer.role.value,
        )
        return self._send_frames(destination, message)

    def _send_on(self, link, message: WireMessage) -> bool:
        return self._send_frames(link, message)

    def _send_frames(self, destination, message: WireMessage) -> bool:
        try:
            frame_id = hashlib.sha256(message.msg_id.encode("utf-8")).digest()[:8]
            frames = encode_frames(dump_wire(message), frame_id=frame_id)
        except ValidationFailure:
            return False
        for frame in frames:
            # A link can stay ACTIVE after Reticulum drops its destination hash.
            # Packet.pack then raises TypeError and would kill the agent process.
            if getattr(destination, "hash", True) is None:
                return False
            try:
                result = RNS.Packet(destination, frame).send()
            except Exception:
                return False
            if result is False:
                return False
        return True

    def _remember_hub_hash(self) -> None:
        """Request a path when the hub hash is already known, without waiting for its announce."""

        if len(self.hub_hash) != 32:
            return
        try:
            raw = bytes.fromhex(self.hub_hash)
        except ValueError:
            return
        try:
            if not RNS.Transport.has_path(raw):
                RNS.Transport.request_path(raw)
        except Exception:
            return
        if not RNS.Transport.has_path(raw) or RNS.Identity.recall(raw) is None:
            return
        with self._lock:
            if any(peer.role is AgentRole.coordinator for peer in self._peers.values()):
                return
            self._peers["hub"] = Peer(
                name="hub",
                role=AgentRole.coordinator,
                destination_hash=raw,
                seen_at=time.time(),
            )

    def _open_hub_link(self) -> None:
        if self._hub_link is not None and self._hub_link.status != RNS.Link.CLOSED:
            return
        self._remember_hub_hash()
        coordinator = next((peer for peer in self.peers() if peer.role is AgentRole.coordinator), None)
        if coordinator is None:
            return
        if not RNS.Transport.has_path(coordinator.destination_hash):
            try:
                RNS.Transport.request_path(coordinator.destination_hash)
            except Exception:
                return
            return
        identity = RNS.Identity.recall(coordinator.destination_hash)
        if identity is None:
            return
        destination = RNS.Destination(
            identity,
            RNS.Destination.OUT,
            RNS.Destination.SINGLE,
            APP_NAME,
            ASPECT,
            coordinator.role.value,
        )
        link = RNS.Link(destination)
        link.set_packet_callback(lambda data, packet, current=link: self._on_packet(data, packet, source=current))
        link.set_link_established_callback(lambda established: print("link: up", flush=True))
        self._hub_link = link

    def _on_link(self, link) -> None:
        if not self._remote_allowed(link, missing_ok=True):
            teardown = getattr(link, "teardown", None)
            if teardown is not None:
                teardown()
            print("link: rejected", flush=True)
            return
        link.set_packet_callback(lambda data, packet, current=link: self._on_packet(data, packet, source=current))
        print("link: accepted", flush=True)

    def _on_packet(self, data, packet, source=None) -> None:
        if source is not None and not self._remote_allowed(source, missing_ok=False):
            return
        if source is None and self._trust().enabled:
            return
        if not isinstance(data, (bytes, bytearray)):
            return
        if source is None:
            reassembler = self._reassembler
            key = None
        else:
            key = id(source)
            with self._lock:
                reassembler = self._link_reassemblers.setdefault(key, Reassembler())
        with self._lock:
            payload = reassembler.push(bytes(data))
        if payload is None:
            return
        try:
            message = load_wire(payload)
        except ValidationFailure:
            return
        if source is not None and message.sender:
            with self._lock:
                self._links_by_sender[message.sender] = source
        if message.announce is not None and message.announce.name == message.sender:
            identity = source.get_remote_identity() if source is not None and hasattr(source, "get_remote_identity") else None
            raw = getattr(identity, "hash", None) if identity is not None else None
            digest = bytes(raw) if isinstance(raw, (bytes, bytearray)) and len(raw) == 32 else bytes(32)
            self._remember_announce(digest, message.announce.pack())
        self._inbox.put(message)

    def _remember_announce(self, destination_hash, app_data) -> None:
        if self._destination is not None and destination_hash == self._destination.hash:
            return
        raw = app_data if isinstance(app_data, (bytes, bytearray)) else None
        try:
            body = AnnounceBody.unpack(raw)
        except ValidationFailure:
            return
        if not isinstance(destination_hash, (bytes, bytearray)):
            return
        trust = self._trust()
        if trust.enabled and bytes(destination_hash).hex() not in trust.identities:
            return
        peer = Peer(
            name=body.name,
            role=body.role,
            destination_hash=bytes(destination_hash),
            seen_at=time.time(),
        )
        with self._lock:
            previous = self._peers.get(peer.name)
            self._peers[peer.name] = peer
        if (
            previous is None
            or previous.role != peer.role
            or previous.destination_hash != peer.destination_hash
        ):
            print(f"heard: {peer.name} role={peer.role.value}", flush=True)

    def _trust(self) -> TrustList:
        try:
            return load_trust(self.workspace)
        except ValidationFailure:
            return TrustList(enabled=True, identities=[])

    def _remote_allowed(self, link, *, missing_ok: bool) -> bool:
        trust = self._trust()
        if not trust.enabled:
            return True
        identity = link.get_remote_identity() if hasattr(link, "get_remote_identity") else None
        if identity is None:
            return missing_ok
        raw = getattr(identity, "hash", None)
        if not isinstance(raw, (bytes, bytearray)):
            return False
        return raw.hex() in trust.identities

    def _load_identity(self):
        path = self.workspace.private_path("identity", f"{self.name}.identity")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            identity = RNS.Identity.from_file(str(path))
            if identity is None:
                raise MeshError(f"could not read identity {path}")
            return identity
        identity = RNS.Identity()
        identity.to_file(str(path))
        return identity

