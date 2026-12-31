"""Pydantic crawl config, queue items, and resumable state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Caps sized for a 4 GB machine. A page is already capped at 1 MB by the scraper.
DEFAULT_MAX_PAGES = 20
DEFAULT_MAX_DEPTH = 2
DEFAULT_MAX_BYTES = 8_000_000
HARD_MAX_PAGES = 80
HARD_MAX_DEPTH = 4
HARD_MAX_BYTES = 16_000_000
DEFAULT_SITEMAP_CAP = 40


class CrawlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    start_urls: list[str] = Field(min_length=1)
    policy_path: str = ""
    query: str = ""
    max_pages: int = Field(default=DEFAULT_MAX_PAGES, ge=1, le=HARD_MAX_PAGES)
    max_depth: int = Field(default=DEFAULT_MAX_DEPTH, ge=0, le=HARD_MAX_DEPTH)
    max_bytes: int = Field(default=DEFAULT_MAX_BYTES, ge=1, le=HARD_MAX_BYTES)
    interval: float = Field(default=1.0, ge=0.0)
    sitemap: bool = True
    resume: bool = False
    refresh: bool = False
    approve_policy: Literal["deny", "approve", "prompt"] = "deny"


class QueueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    depth: int = 0
    parent: str = ""
    anchor: str = ""
    from_sitemap: bool = False
    relevance: float = 0.0


class PageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    final_url: str = ""
    depth: int = 0
    title: str = ""
    saved_text: str = ""
    saved_html: str = ""
    bytes: int = 0
    relevance: float = 0.0
    status: str = "crawled"
    reason: str = ""


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    action: str
    reason: str
    trace: str = ""


class CrawlState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    start_urls: list[str]
    start_hosts: list[str]
    query: str = ""
    policy_source: str = ""
    max_pages: int = DEFAULT_MAX_PAGES
    max_depth: int = DEFAULT_MAX_DEPTH
    max_bytes: int = DEFAULT_MAX_BYTES
    pages: int = 0
    bytes: int = 0
    queue: list[QueueItem] = Field(default_factory=list)
    visited: list[str] = Field(default_factory=list)
    records: list[PageRecord] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)
    indexed_paths: list[str] = Field(default_factory=list)
    approved_offsite: bool = False
    approved_limits: bool = False
    stopped: bool = False
    stop_reason: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)
