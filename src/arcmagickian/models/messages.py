"""Messages that cross the Reticulum link. Every byte is validated."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from arcmagickian.errors import ValidationFailure
from arcmagickian.models.pipeline import PipelineResult, PipelineSpec
from arcmagickian.models.roles import AgentRole
from arcmagickian.models.tasks import TaskResult, TaskSpec

MessageKind = Literal[
    "announce",
    "task",
    "result",
    "pipeline",
    "pipeline_result",
    "sigil",
    "ping",
    "pong",
    "error",
]

# Sigil attachments stay small enough for a 4 GB machine and the wire cap.
MAX_SIGIL_CHARS = 8000

# Keep announces small. Reticulum carries them inside a single packet.
MAX_ANNOUNCE_APP_DATA = 160
# Cap any reassembled payload so a peer cannot exhaust a 4 GB machine.
MAX_WIRE_BYTES = 262_144


class AnnounceBody(BaseModel):
    """Short identity carried in a Reticulum announce ``app_data`` field."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
    role: AgentRole

    def pack(self) -> bytes:
        raw = self.model_dump_json().encode("utf-8")
        if len(raw) > MAX_ANNOUNCE_APP_DATA:
            raise ValidationFailure(
                f"announce app_data is {len(raw)} bytes; the limit is {MAX_ANNOUNCE_APP_DATA}"
            )
        return raw

    @classmethod
    def unpack(cls, raw: bytes | None) -> "AnnounceBody":
        if raw is None:
            raise ValidationFailure("announce is missing app_data")
        if len(raw) > MAX_ANNOUNCE_APP_DATA:
            raise ValidationFailure("announce app_data exceeds the size limit")
        return cls.model_validate_json(raw)


class WireMessage(BaseModel):
    """One validated message between agents."""

    model_config = ConfigDict(extra="forbid")

    v: Literal[1] = 1
    msg_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    sender: str = Field(min_length=1, max_length=64)
    recipient: str | None = None
    kind: MessageKind
    task: TaskSpec | None = None
    result: TaskResult | None = None
    pipeline: PipelineSpec | None = None
    pipeline_result: PipelineResult | None = None
    announce: AnnounceBody | None = None
    error: str | None = None
    sigil: str | None = Field(default=None, max_length=MAX_SIGIL_CHARS)

    @model_validator(mode="after")
    def body_matches_kind(self) -> "WireMessage":
        if self.kind == "task" and self.task is None:
            raise ValueError("task message requires task")
        if self.kind == "result" and self.result is None:
            raise ValueError("result message requires result")
        if self.kind == "pipeline" and self.pipeline is None:
            raise ValueError("pipeline message requires pipeline")
        if self.kind == "pipeline_result" and self.pipeline_result is None:
            raise ValueError("pipeline_result message requires pipeline_result")
        if self.kind == "announce" and self.announce is None:
            raise ValueError("announce message requires announce")
        if self.kind == "sigil" and not self.sigil:
            raise ValueError("sigil message requires sigil")
        if self.kind == "error" and not self.error:
            raise ValueError("error message requires error")
        if self.sigil:
            from arcmagickian.sigil import validate_source

            validate_source(self.sigil)
        return self


def dump_wire(message: WireMessage, *, max_bytes: int = MAX_WIRE_BYTES) -> bytes:
    raw = message.model_dump_json().encode("utf-8")
    if len(raw) > max_bytes:
        raise ValidationFailure(f"wire message is {len(raw)} bytes; the limit is {max_bytes}")
    return raw


def load_wire(raw: bytes, *, max_bytes: int = MAX_WIRE_BYTES) -> WireMessage:
    if not isinstance(raw, (bytes, bytearray)):
        raise ValidationFailure("wire payload must be bytes")
    if len(raw) > max_bytes:
        raise ValidationFailure(f"wire payload is {len(raw)} bytes; the limit is {max_bytes}")
    try:
        return WireMessage.model_validate_json(raw)
    except Exception as exc:
        raise ValidationFailure(f"invalid wire message: {exc}") from exc
