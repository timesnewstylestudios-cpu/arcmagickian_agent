"""Pydantic models for an approval request and the recorded decision."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ApprovalKind = Literal[
    "crawl-limit",
    "crawl-offsite",
    "onion-fetch",
    "mesh-transmit",
]
DecisionName = Literal["approve", "deny"]
GateMode = Literal["prompt", "policy", "gui"]


class ApprovalRequest(BaseModel):
    """What will happen, why, and the risk, before a person or a policy decides."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    kind: ApprovalKind
    action: str = Field(min_length=1, max_length=2000)
    why: str = Field(min_length=1, max_length=4000)
    explanation: str = Field(default="", max_length=16000)
    risk_notes: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(BaseModel):
    """One approve or deny, written to the workspace audit log."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=64)
    kind: ApprovalKind
    decision: DecisionName
    decided_by: str = Field(min_length=1, max_length=64)
    note: str = ""
    at: str
    action: str = ""
    why: str = ""
