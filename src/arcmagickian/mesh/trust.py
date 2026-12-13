"""Allowlist of Reticulum identity hashes. Off unless the owner enables it."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

from arcmagickian.errors import ValidationFailure
from arcmagickian.workspace import Workspace

_HEX = re.compile(r"^[0-9a-f]{64}$")


class TrustList(BaseModel):
    """When ``enabled`` is true, announces and links from unknown hashes are dropped."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    identities: list[str] = Field(default_factory=list)

    @field_validator("identities")
    @classmethod
    def _hashes(cls, values: list[str]) -> list[str]:
        cleaned = []
        for value in values:
            text = value.strip().lower()
            if not _HEX.fullmatch(text):
                raise ValueError(f"identity hash must be 64 hex characters, got {value!r}")
            if text not in cleaned:
                cleaned.append(text)
        return cleaned


def load_trust(workspace: Workspace) -> TrustList:
    path = _path(workspace)
    if not path.is_file():
        return TrustList()
    try:
        return TrustList.model_validate_json(path.read_bytes().replace(b"\r\n", b"\n"))
    except (OSError, ValueError) as exc:
        raise ValidationFailure(f"could not read trust list: {exc}") from exc


def save_trust(workspace: Workspace, trust: TrustList) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes((trust.model_dump_json(indent=2) + "\n").encode("utf-8"))
    partial.replace(path)


def allow_identity(workspace: Workspace, identity_hash: str, *, enabled: bool | None = None) -> TrustList:
    trust = load_trust(workspace)
    data = trust.model_dump()
    data["identities"] = list(data["identities"]) + [identity_hash]
    if enabled is not None:
        data["enabled"] = enabled
    updated = TrustList.model_validate(data)
    save_trust(workspace, updated)
    return updated


def set_enabled(workspace: Workspace, enabled: bool) -> TrustList:
    trust = load_trust(workspace)
    updated = trust.model_copy(update={"enabled": enabled})
    save_trust(workspace, updated)
    return updated


def _path(workspace: Workspace):
    return workspace.private_path("trust.json")


def dumps_preview(trust: TrustList) -> str:
    return json.dumps(trust.model_dump(), indent=2)
