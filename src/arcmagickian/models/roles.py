"""Shared role and task-kind enums."""

from enum import Enum


class AgentRole(str, Enum):
    coordinator = "coordinator"
    research = "research"
    code_review = "code_review"
    sorter = "sorter"
    extractor = "extractor"


class TaskKind(str, Enum):
    research = "research"
    code_review = "code_review"
    sort = "sort"
    extract = "extract"


# Coordinator routing table. Specialists register against a role.
ROLE_FOR_KIND: dict[TaskKind, AgentRole] = {
    TaskKind.research: AgentRole.research,
    TaskKind.code_review: AgentRole.code_review,
    TaskKind.sort: AgentRole.sorter,
    TaskKind.extract: AgentRole.extractor,
}
