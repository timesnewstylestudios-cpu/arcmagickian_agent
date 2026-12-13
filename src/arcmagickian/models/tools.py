"""Tool call and tool result models."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ToolName = Literal["web.scrape", "file.read", "file.save", "workspace.search"]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1, max_length=64)
    ok: bool
    content: str | None = None
    saved_path: str | None = None
    error: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class FileReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)


class FileSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    content: str
    overwrite: bool = False
    dry_run: bool = False


class ScrapeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1)
    refresh: bool = False


class ScrapeDocument(BaseModel):
    """Parsed page plus the workspace-relative paths where it was saved."""

    model_config = ConfigDict(extra="forbid")

    url: str
    final_url: str
    status_code: int
    content_type: str = ""
    title: str = ""
    text: str = ""
    article: str = ""
    headings: list[str] = Field(default_factory=list)
    saved_html: str | None = None
    saved_text: str | None = None
    saved_meta: str | None = None
    from_cache: bool = False
    binary: bool = False
