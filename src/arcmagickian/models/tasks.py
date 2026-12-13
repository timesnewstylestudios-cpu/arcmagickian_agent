"""Task specifications and results exchanged by agents."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.models.roles import TaskKind


class TaskSpec(BaseModel):
    """One unit of work for a specialist.

    The coordinator picks the specialist from ``kind``. Specialists ignore
    fields that do not apply to them. ``apply`` is only honoured by the
    sorter, and only when the caller also passes an explicit confirmation
    flag on the CLI. The code-review specialist never writes user code.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    kind: TaskKind
    text: str | None = None
    url: str | None = None
    path: str | None = None
    paths: list[str] = Field(default_factory=list)
    fields: list[str] = Field(default_factory=list)
    instructions: str | None = None
    apply: bool = False


class TaskResult(BaseModel):
    """Specialist reply. ``suggestions`` are advisory text, never patches to apply."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    ok: bool
    agent: str = Field(min_length=1, max_length=64)
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)
    error: str | None = None
