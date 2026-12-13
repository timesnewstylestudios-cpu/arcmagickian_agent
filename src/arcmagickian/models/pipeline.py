"""Multi-step work the coordinator can run and send across the mesh."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.models.roles import TaskKind
from arcmagickian.models.tasks import TaskResult


class PipelineStep(BaseModel):
    """One specialist call. Empty input fields reuse the previous step's summary."""

    model_config = ConfigDict(extra="forbid")

    kind: TaskKind
    text: str | None = None
    url: str | None = None
    path: str | None = None
    fields: list[str] = Field(default_factory=list)
    apply: bool = False


class PipelineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    steps: list[PipelineStep] = Field(min_length=1, max_length=8)
    report_path: str = ""


class PipelineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    ok: bool
    steps: list[TaskResult] = Field(default_factory=list)
    report_path: str = ""
    error: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
