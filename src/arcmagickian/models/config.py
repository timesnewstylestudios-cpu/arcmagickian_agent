"""Agent configuration and startup CPU report."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.models.roles import AgentRole

BackendName = Literal["auto", "numpy", "python"]


class AgentConfig(BaseModel):
    """Configuration for one specialist or the coordinator.

    ``workspace`` is a directory path. Every file the agent reads or writes
    is jailed to that directory. ``hub`` is ``host:port`` of a local
    Reticulum TCP hub. Leave it empty when this process is the hub.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
    role: AgentRole
    workspace: str = Field(min_length=1)
    hub: str | None = None
    listen: str | None = None
    backend: BackendName = "auto"
    user_agent: str = Field(
        default="arcmagickian/0.3 (local research agent)",
        min_length=1,
        max_length=200,
    )
    scrape_interval_seconds: float = Field(default=1.0, ge=0, le=120)
    scrape_max_bytes: int = Field(default=1_000_000, ge=1024, le=8_000_000)


class CpuFeatures(BaseModel):
    """What the process detected, and which numeric backend it will use."""

    model_config = ConfigDict(extra="forbid")

    avx: bool | None = None
    avx2: bool | None = None
    sse2: bool | None = None
    source: str
    backend: Literal["numpy", "python"]
    native_ml: bool = False
