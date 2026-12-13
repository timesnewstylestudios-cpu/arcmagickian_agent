"""AST suggestions for Python. This module never writes the file it reads."""

from __future__ import annotations

import ast

from arcmagickian.errors import SandboxError
from arcmagickian.models import TaskResult, TaskSpec
from arcmagickian.workspace import Workspace


def review_source(source: str, *, filename: str = "<task>") -> list[str]:
    """Return human-readable suggestions. The input string is not modified."""

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"does not parse: {exc.msg} (line {exc.lineno})"]
    suggestions: list[str] = []

    def add(text: str) -> None:
        if text not in suggestions:
            suggestions.append(text)

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                if alias.name == "*":
                    continue
                imported.append(alias.asname or alias.name)

    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    for name in imported:
        if name not in used:
            add(f"unused import: {name}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", None)
            if end is not None and end - node.lineno + 1 >= 40:
                add(f"{node.name}: function is {end - node.lineno + 1} lines; split it into smaller functions")
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                add("bare except: catch a specific exception")
            elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    add("except Exception: pass swallows failures; log or re-raise")
        if isinstance(node, (ast.For, ast.While)):
            if _has_nested_loop(node):
                add("nested loop: check whether a dict or set lookup can replace the inner scan")
            if isinstance(node, ast.For) and _is_range_len(node):
                add("range(len(...)): iterate with enumerate")
            if _aug_add_in_loop(node):
                add("building a value with += inside a loop: for strings, collect parts and str.join them")

    return suggestions


def review_task(workspace: Workspace, task: TaskSpec, *, agent: str) -> TaskResult:
    if task.text is not None:
        source = task.text
        label = "<task>"
    elif task.path:
        try:
            source = workspace.read_text(task.path)
        except SandboxError as exc:
            return TaskResult(id=task.id, ok=False, agent=agent, error=str(exc))
        label = task.path
    else:
        return TaskResult(
            id=task.id,
            ok=False,
            agent=agent,
            error="code review needs --text or --path. Example: --task-kind code_review --text \"def f():\\n    pass\"",
        )
    suggestions = review_source(source, filename=label)
    _append_trained(workspace, source, suggestions)
    failed = any(item.startswith("does not parse:") for item in suggestions)
    summary = (
        f"{len(suggestions)} suggestion(s) for {label}"
        if suggestions
        else f"no suggestions for {label}"
    )
    return TaskResult(
        id=task.id,
        ok=not failed,
        agent=agent,
        summary=summary,
        suggestions=suggestions,
        data={"path": task.path, "count": len(suggestions)},
    )


_TRAINED = {
    "nested_loop": "nested loop",
    "loop_concat": "+=",
    "range_len": "range(len",
    "bare_except": "bare except",
    "swallow": "swallows",
    "unused_import": "unused import",
    "long_function": "lines",
}


def _append_trained(workspace: Workspace, source: str, suggestions: list[str]) -> None:
    from arcmagickian.textutil import tokenize
    from arcmagickian.train.checkpoint import load_effective
    from arcmagickian.train.models import BagModel

    checkpoint = load_effective(workspace, "code_review")
    if checkpoint is None:
        return
    model = BagModel.from_checkpoint(checkpoint)
    label = model.predict(tokenize(source))
    phrase = _TRAINED.get(label or "")
    if phrase and not any(phrase in item for item in suggestions):
        suggestions.append(f"trained model also suggests {phrase}")


def _has_nested_loop(loop: ast.AST) -> bool:
    for child in ast.iter_child_nodes(loop):
        for node in ast.walk(child):
            if isinstance(node, (ast.For, ast.While)):
                return True
    return False


def _is_range_len(loop: ast.For) -> bool:
    call = loop.iter
    if not isinstance(call, ast.Call) or not call.args:
        return False
    func = call.func
    if not isinstance(func, ast.Name) or func.id != "range":
        return False
    inner = call.args[0]
    return (
        isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Name)
        and inner.func.id == "len"
    )


def _aug_add_in_loop(loop: ast.AST) -> bool:
    for node in ast.walk(loop):
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            return True
    return False
