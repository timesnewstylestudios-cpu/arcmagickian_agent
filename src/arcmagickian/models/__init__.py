"""Pydantic models for configuration, wire messages, tasks, and tools."""

from arcmagickian.models.config import AgentConfig, BackendName, CpuFeatures
from arcmagickian.models.pipeline import PipelineResult, PipelineSpec, PipelineStep
from arcmagickian.models.messages import (
    MAX_WIRE_BYTES,
    AnnounceBody,
    WireMessage,
    dump_wire,
    load_wire,
)
from arcmagickian.models.roles import ROLE_FOR_KIND, AgentRole, TaskKind
from arcmagickian.models.tasks import TaskResult, TaskSpec
from arcmagickian.models.tools import (
    FileReadRequest,
    FileSaveRequest,
    ScrapeDocument,
    ScrapeRequest,
    ToolCall,
    ToolResultModel,
)

__all__ = [
    "MAX_WIRE_BYTES",
    "AgentConfig",
    "AgentRole",
    "AnnounceBody",
    "BackendName",
    "CpuFeatures",
    "FileReadRequest",
    "PipelineResult",
    "PipelineSpec",
    "PipelineStep",
    "FileSaveRequest",
    "ROLE_FOR_KIND",
    "ScrapeDocument",
    "ScrapeRequest",
    "TaskKind",
    "TaskResult",
    "TaskSpec",
    "ToolCall",
    "ToolResultModel",
    "WireMessage",
    "dump_wire",
    "load_wire",
]
