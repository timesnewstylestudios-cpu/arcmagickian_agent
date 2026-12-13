"""Load and store niche checkpoints. User files live in the workspace."""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.errors import ValidationFailure
from arcmagickian.workspace import Workspace

NICHES = ("research", "code_review", "sorter", "extractor")
MAX_CHECKPOINT_BYTES = 2_000_000


class Checkpoint(BaseModel):
    """Portable weights. ``state`` is niche-specific and checked by that trainer."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1, le=1)
    niche: str
    epoch: int = Field(ge=0)
    step: int = Field(ge=0)
    state: dict[str, Any]


def parse_checkpoint(raw: bytes) -> Checkpoint:
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValidationFailure(f"checkpoint is {len(raw)} bytes; the limit is {MAX_CHECKPOINT_BYTES}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValidationFailure(f"checkpoint is not JSON: {exc}") from exc
    try:
        model = Checkpoint.model_validate(data)
    except Exception as exc:
        raise ValidationFailure(f"invalid checkpoint: {exc}") from exc
    if model.niche not in NICHES:
        raise ValidationFailure(f"unknown niche {model.niche!r}. Expected one of: {', '.join(NICHES)}")
    return model


def dumps(model: Checkpoint) -> str:
    return model.model_dump_json(indent=2)


def user_path(workspace: Workspace, niche: str):
    if niche not in NICHES:
        raise ValidationFailure(f"unknown niche {niche!r}")
    return workspace.private_path("checkpoints", f"{niche}.json")


def save(workspace: Workspace, model: Checkpoint) -> str:
    path = user_path(workspace, model.niche)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes((dumps(model) + "\n").encode("utf-8"))
    partial.replace(path)
    return workspace.relative(path)


def load_user(workspace: Workspace, niche: str) -> Checkpoint | None:
    path = user_path(workspace, niche)
    if not path.is_file():
        return None
    return parse_checkpoint(path.read_bytes())


def load_seed(niche: str) -> Checkpoint | None:
    try:
        raw = resources.files("arcmagickian.data.seeds").joinpath(f"{niche}.json").read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, TypeError, OSError):
        return None
    if not raw:
        return None
    return parse_checkpoint(raw)


def load_effective(workspace: Workspace, niche: str) -> Checkpoint | None:
    """User fine-tune if present, otherwise the bundled seed."""

    found = load_user(workspace, niche)
    if found is not None:
        return found
    return load_seed(niche)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
