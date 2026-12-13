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
    if call.name == "workspace.search":
        from arcmagickian.search.index import search

        query = str(call.arguments.get("query", ""))
        limit = int(call.arguments.get("limit", 5))
        try:
            hits = search(workspace, query, limit=limit, rebuild=bool(call.arguments.get("rebuild", False)))
        except (ToolError, ValueError) as exc:
            return ToolResultModel(call_id=call.id, ok=False, error=str(exc))
        lines = [f"{hit['path']} {hit['score']:.4f}" for hit in hits]
        return ToolResultModel(call_id=call.id, ok=True, content="\n".join(lines), data={"hits": hits})
    return ToolResultModel(call_id=call.id, ok=False, error=f"unknown tool {call.name}")


__all__ = ["execute_tool"]
