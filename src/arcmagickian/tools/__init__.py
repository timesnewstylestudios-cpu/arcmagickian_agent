"""Tools an agent may call. Every path stays inside the workspace."""

from arcmagickian.models.tools import ToolCall, ToolResultModel
from arcmagickian.tools.files import execute_file_tool
from arcmagickian.tools.scrape import execute_scrape_tool
from arcmagickian.workspace import Workspace


def execute_tool(workspace: Workspace, call: ToolCall, **scrape_kwargs: object) -> ToolResultModel:
    """Dispatch a validated tool call."""

    if call.name in {"file.read", "file.save"}:
        return execute_file_tool(workspace, call)
    if call.name == "web.scrape":
        return execute_scrape_tool(workspace, call.id, call.arguments, **scrape_kwargs)
    return ToolResultModel(call_id=call.id, ok=False, error=f"unknown tool {call.name}")


__all__ = ["execute_tool"]
