"""LAN stays opt-in, the RNode block stays disabled, and the allowlist drops strangers."""

from arcmagickian.cli import main
from arcmagickian.errors import MeshError
from arcmagickian.mesh.config import render_config, require_loopback
from arcmagickian.mesh.node import Endpoint, MeshNode
from arcmagickian.mesh.trust import load_trust
from arcmagickian.models import AgentRole, AnnounceBody
from arcmagickian.workspace import Workspace

_HASH = "ab" * 32


def test_loopback_is_required_until_allow_remote():
    require_loopback("127.0.0.1", allow_remote=False)
    try:
        require_loopback("192.168.1.20", allow_remote=False)
    except MeshError as exc:
        assert "allow-remote" in str(exc)
    else:
        raise AssertionError("expected a loopback refusal")
    require_loopback("0.0.0.0", allow_remote=True)


def test_rnode_block_is_disabled_unless_requested():
    plain = render_config(instance_name="arc", transport=True, listen=("127.0.0.1", 4242))
    assert "RNode" not in plain
    parked = render_config(
        instance_name="arc",
        transport=True,
        listen=("127.0.0.1", 4242),
        rnode_port="COM3",
        rnode_enabled=False,
    )
    assert "type = RNodeInterface" in parked
    assert "enabled = No" in parked
    assert "port = COM3" in parked
    live = render_config(
        instance_name="arc",
        transport=True,
        listen=("127.0.0.1", 4242),
        rnode_port="COM3",
        rnode_enabled=True,
        rnode_frequency=915000000,
    )
    assert "[[RNode LoRa]]" in live
    assert "enabled = Yes" in live.split("[[RNode LoRa]]", 1)[1]


def test_allowlist_drops_unknown_announces_and_links(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    node = MeshNode(
        workspace,
        name="hub",
        role=AgentRole.coordinator,
        endpoint=Endpoint(listen=("127.0.0.1", 4242)),
    )
    body = AnnounceBody(name="research1", role=AgentRole.research).pack()
    node._remember_announce(bytes.fromhex(_HASH), body)
    assert "research1" in node._peers

    assert main(["trust", "--workspace", str(workspace.root), "--enable"]) == 0
    node._peers.clear()
    node._remember_announce(bytes.fromhex(_HASH), body)
    assert node._peers == {}
    assert main(["trust", "--workspace", str(workspace.root), "--add", _HASH]) == 0
    node._remember_announce(bytes.fromhex(_HASH), body)
    assert "research1" in node._peers

    class Ident:
        hash = bytes.fromhex("cd" * 32)

    class Link:
        def __init__(self):
            self.torn = False
            self.callback = None

        def get_remote_identity(self):
            return Ident()

        def teardown(self):
            self.torn = True

        def set_packet_callback(self, callback):
            self.callback = callback

    stranger = Link()
    node._on_link(stranger)
    assert stranger.torn is True
    node._on_packet(b"noise", None, source=stranger)
    assert node._inbox.empty()
    assert load_trust(workspace).enabled is True


def test_disabled_allowlist_accepts_a_link(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    node = MeshNode(
        workspace,
        name="hub",
        role=AgentRole.coordinator,
        endpoint=Endpoint(listen=("127.0.0.1", 4242)),
    )

    class Ident:
        hash = bytes.fromhex(_HASH)

    class Link:
        def __init__(self):
            self.callback = None

        def get_remote_identity(self):
            return Ident()

        def teardown(self):
            raise AssertionError("disabled allowlist must not tear down a link")

        def set_packet_callback(self, callback):
            self.callback = callback

    link = Link()
    node._on_link(link)
    assert link.callback is not None
