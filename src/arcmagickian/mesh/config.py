"""Write a Reticulum config. Loopback TCP is the default. Radio is opt-in."""

from __future__ import annotations

from pathlib import Path

from arcmagickian.errors import MeshError

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def parse_endpoint(value: str) -> tuple[str, int]:
    """Parse ``host:port``. IPv4 only; the host and port are separated by the last colon."""

    if not isinstance(value, str) or value.count(":") != 1:
        raise MeshError(
            "address must be host:port. "
            "Example: arcmagickian run node --workspace ./ws --listen 127.0.0.1:4242"
        )
    host, port_text = value.split(":")
    host = host.strip()
    if not host:
        raise MeshError("address is missing a host. Example: 127.0.0.1:4242")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise MeshError(f"port must be an integer in {value!r}") from exc
    if port < 1 or port > 65535:
        raise MeshError(f"port {port} is outside 1-65535")
    return host, port


def require_loopback(host: str, *, allow_remote: bool) -> None:
    if host in LOOPBACK_HOSTS or allow_remote:
        return
    raise MeshError(
        f"refusing non-loopback address {host!r}. "
        "Pass --allow-remote to use another interface. "
        "Example: arcmagickian run node --workspace ./ws --listen 127.0.0.1:4242"
    )


def render_config(
    *,
    instance_name: str,
    transport: bool,
    listen: tuple[str, int] | None = None,
    hub: tuple[str, int] | None = None,
    rnode_port: str | None = None,
    rnode_enabled: bool = False,
    rnode_frequency: int = 915000000,
    rnode_bandwidth: int = 125000,
    rnode_txpower: int = 7,
    rnode_spreading: int = 8,
    rnode_codingrate: int = 5,
) -> str:
    """Return a Reticulum config file body.

    An RNode block is included only when ``rnode_port`` is set. It stays
    ``enabled = No`` unless ``rnode_enabled`` is true, so a missing radio
    does not get opened.
    """

    if (listen is None) == (hub is None):
        raise MeshError("a node is either a loopback hub or a client of a hub")
    lines = [
        "[reticulum]",
        f"enable_transport = {'Yes' if transport else 'No'}",
        "share_instance = No",
        f"instance_name = {instance_name}",
        "",
        "[logging]",
        "loglevel = 0",
        "",
        "[interfaces]",
        "  [[Loopback]]",
    ]
    if listen is not None:
        host, port = listen
        lines.extend(
            [
                "    type = TCPServerInterface",
                "    enabled = Yes",
                f"    listen_ip = {host}",
                f"    listen_port = {port}",
                "",
            ]
        )
    else:
        host, port = hub or ("127.0.0.1", 0)
        lines.extend(
            [
                "    type = TCPClientInterface",
                "    enabled = Yes",
                f"    target_host = {host}",
                f"    target_port = {port}",
                "",
            ]
        )
    if rnode_port:
        if rnode_frequency < 1 or rnode_txpower < 0 or rnode_txpower > 17:
            raise MeshError("RNode frequency and txpower are out of range")
        if rnode_spreading < 5 or rnode_spreading > 12 or rnode_codingrate not in {5, 6, 7, 8}:
            raise MeshError("RNode spreading factor must be 5-12 and coding rate 5-8")
        lines.extend(
            [
                "  [[RNode LoRa]]",
                "    type = RNodeInterface",
                f"    enabled = {'Yes' if rnode_enabled else 'No'}",
                f"    port = {rnode_port}",
                f"    frequency = {rnode_frequency}",
                f"    bandwidth = {rnode_bandwidth}",
                f"    txpower = {rnode_txpower}",
                f"    spreadingfactor = {rnode_spreading}",
                f"    codingrate = {rnode_codingrate}",
                "",
            ]
        )
    return "\n".join(lines)


def write_config(directory: Path, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config"
    path.write_text(body, encoding="utf-8")
    return path
