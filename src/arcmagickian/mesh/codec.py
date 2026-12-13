"""Frame a wire payload so it fits in one Reticulum packet.

Encrypted single-packet payloads are at most 383 bytes (``RNS.Packet.ENCRYPTED_MDU``
in Reticulum 1.6). Frames stay at or under 320 bytes so a header plus the
chunk still fits. The codec does not import Reticulum.
"""

from __future__ import annotations

import secrets
import time

from arcmagickian.errors import ValidationFailure

MAGIC = b"AR1"
KIND_SINGLE = 1
KIND_CHUNK = 2
# Payload bytes per frame. Multi frames add a 16-byte header (3+1+8+2+2).
PAYLOAD_MAX = 300
HEADER_LEN = 16


def encode_frames(payload: bytes, *, frame_id: bytes | None = None) -> list[bytes]:
    """Split ``payload`` into one or more frames.

    ``frame_id`` makes a retry fill the same reassembly group instead of
    starting a second copy that can never complete.
    """

    if not isinstance(payload, (bytes, bytearray)):
        raise ValidationFailure("payload must be bytes")
    data = bytes(payload)
    if len(data) <= PAYLOAD_MAX:
        return [MAGIC + bytes([KIND_SINGLE]) + data]
    count = (len(data) + PAYLOAD_MAX - 1) // PAYLOAD_MAX
    if count > 65535:
        raise ValidationFailure("payload needs too many frames")
    if frame_id is None:
        message_id = secrets.token_bytes(8)
    else:
        message_id = bytes(frame_id[:8])
        if len(message_id) != 8:
            raise ValidationFailure("frame_id must be at least 8 bytes")
    frames: list[bytes] = []
    for index in range(count):
        part = data[index * PAYLOAD_MAX : (index + 1) * PAYLOAD_MAX]
        frames.append(
            MAGIC
            + bytes([KIND_CHUNK])
            + message_id
            + index.to_bytes(2, "big")
            + count.to_bytes(2, "big")
            + part
        )
        if len(frames[-1]) > 320:
            raise ValidationFailure("frame exceeds the Reticulum packet budget")
    return frames


class Reassembler:
    """Collect chunk frames. Incomplete groups expire."""

    def __init__(self, *, ttl: float = 30.0, max_bytes: int = 262_144) -> None:
        self.ttl = ttl
        self.max_bytes = max_bytes
        self._groups: dict[bytes, dict] = {}

    def push(self, frame: bytes, *, now: float | None = None) -> bytes | None:
        """Return a full payload when ``frame`` completes one, else None."""

        moment = time.monotonic() if now is None else now
        self.expire(now=moment)
        if not isinstance(frame, (bytes, bytearray)) or len(frame) < 4 or frame[:3] != MAGIC:
            return None
        kind = frame[3]
        if kind == KIND_SINGLE:
            payload = bytes(frame[4:])
            if len(payload) > self.max_bytes:
                return None
            return payload
        if kind != KIND_CHUNK or len(frame) < HEADER_LEN:
            return None
        message_id = bytes(frame[4:12])
        index = int.from_bytes(frame[12:14], "big")
        count = int.from_bytes(frame[14:16], "big")
        part = bytes(frame[16:])
        if count <= 1 or index >= count or len(part) > PAYLOAD_MAX:
            return None
        group = self._groups.get(message_id)
        if group is None:
            group = {"count": count, "parts": {}, "seen": moment}
            self._groups[message_id] = group
        if group["count"] != count:
            self._groups.pop(message_id, None)
            return None
        group["parts"][index] = part
        group["seen"] = moment
        if len(group["parts"]) < count:
            return None
        payload = b"".join(group["parts"][i] for i in range(count))
        self._groups.pop(message_id, None)
        if len(payload) > self.max_bytes:
            return None
        return payload

    def expire(self, *, now: float | None = None) -> None:
        moment = time.monotonic() if now is None else now
        stale = [key for key, group in self._groups.items() if moment - group["seen"] > self.ttl]
        for key in stale:
            self._groups.pop(key, None)


def addressed_locally(recipient: str | None, name: str) -> bool:
    """True when this node should handle the message instead of forwarding it."""

    return recipient is None or recipient == "" or recipient == name
