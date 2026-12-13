"""Sandboxed file read and save."""

from arcmagickian.errors import SandboxError
from arcmagickian.models.tools import FileReadRequest, FileSaveRequest, ToolCall, ToolResultModel
from arcmagickian.workspace import Workspace


def read_file(workspace: Workspace, request: FileReadRequest) -> str:
    return workspace.read_text(request.path)


def save_file(workspace: Workspace, request: FileSaveRequest) -> str:
    return workspace.write_text(
        request.path,
        request.content,
        overwrite=request.overwrite,
        dry_run=request.dry_run,
    )


def execute_file_tool(workspace: Workspace, call: ToolCall) -> ToolResultModel:
    """Run a file tool call. Validation errors become a failed ToolResultModel."""

    try:
        if call.name == "file.read":
            request = FileReadRequest.model_validate(call.arguments)
            content = read_file(workspace, request)
            return ToolResultModel(
                call_id=call.id,
                ok=True,
                content=content,
                saved_path=request.path,
                data={"bytes": len(content.encode("utf-8"))},
            )
        if call.name == "file.save":
            request = FileSaveRequest.model_validate(call.arguments)
            saved = save_file(workspace, request)
            return ToolResultModel(
                call_id=call.id,
                ok=True,
                saved_path=saved,
                content=None if request.dry_run else request.content,
                data={"dry_run": request.dry_run, "bytes": len(request.content.encode("utf-8"))},
            )
    except (SandboxError, ValueError) as exc:
        return ToolResultModel(call_id=call.id, ok=False, error=str(exc))
    return ToolResultModel(call_id=call.id, ok=False, error=f"unsupported file tool {call.name}")
