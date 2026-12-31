"""Run one task inside a workspace. These functions do not open Reticulum."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

from arcmagickian.agents.review import review_task
from arcmagickian.errors import SandboxError, ToolError
from arcmagickian.models import ROLE_FOR_KIND, TaskResult, TaskSpec
from arcmagickian.nlp.classify import classify_name
from arcmagickian.nlp.summarize import summarize
from arcmagickian.textutil import tokenize
from arcmagickian.train.checkpoint import load_effective
from arcmagickian.train.models import BagModel, CueModel, SummaryModel, merge_extraction
from arcmagickian.workspace import Workspace

_POOL_AT = 8


def run_task(workspace: Workspace, task: TaskSpec, *, agent: str) -> TaskResult:
    """Dispatch on ``task.kind``. Code review never writes. Sort writes only when ``task.apply`` is set."""

    try:
        if task.kind.value == "research":
            result = _research(workspace, task, agent)
        elif task.kind.value == "code_review":
            result = review_task(workspace, task, agent=agent)
        elif task.kind.value == "sort":
            result = _sort(workspace, task, agent)
        elif task.kind.value == "extract":
            result = _extract(workspace, task, agent)
        elif task.kind.value == "explain_model":
            result = _explain_model(workspace, task, agent)
        else:
            result = TaskResult(id=task.id, ok=False, agent=agent, error=f"unsupported task kind {task.kind.value}")
    except (SandboxError, ToolError, OSError, ValueError) as exc:
        return TaskResult(id=task.id, ok=False, agent=agent, error=str(exc))
    if result.ok and result.summary:
        from arcmagickian.memory import remember

        remember(workspace, agent, task.text or task.path or "", result.summary)
    if result.ok:
        from arcmagickian.sigil.errors import SigilError
        from arcmagickian.sigil.writer import record_task

        try:
            written = record_task(workspace, task, result)
        except (SigilError, OSError, ValueError):
            written = ""
        if written:
            result.data = dict(result.data)
            result.data["sigil"] = written
    return result


def _research(workspace: Workspace, task: TaskSpec, agent: str) -> TaskResult:
    source = ""
    if task.url:
        from arcmagickian.models import ScrapeRequest
        from arcmagickian.tools.scrape import scrape

        document = scrape(workspace, ScrapeRequest(url=task.url))
        text = document.text
        source = document.final_url
    elif task.path:
        text = workspace.read_text(task.path)
        source = task.path
    elif task.text:
        text = task.text
        source = "task"
    else:
        return TaskResult(
            id=task.id,
            ok=False,
            agent=agent,
            error='research needs --text, --path, or a url. Example: --task-kind research --text "Sentence one. Sentence two."',
        )
    from arcmagickian.memory import recall
    from arcmagickian.nn.runtime import neural_summary

    notes = recall(workspace, agent, text)
    remembered = text
    if notes:
        text = "Earlier notes: " + " ".join(notes) + "\n" + text
    from arcmagickian.nlp.abstractive import generate

    abstract = generate(workspace, remembered)
    if abstract:
        summary = abstract
        summary_backend = "abstractive"
        saved = workspace.write_text(f"notes/{task.id}.txt", summary + "\n", overwrite=True)
        return TaskResult(
            id=task.id,
            ok=True,
            agent=agent,
            summary=summary,
            data={
                "source": source,
                "saved": saved,
                "role": ROLE_FOR_KIND[task.kind].value,
                "summary_backend": summary_backend,
                "memory": notes,
            },
        )
    found = neural_summary(workspace, text)
    if found is not None:
        summary, summary_backend = found
    else:
        summary = None
        summary_backend = ""
    if summary is None:
        learned = load_effective(workspace, "research")
        if learned is not None:
            summary = SummaryModel.from_checkpoint(learned).summarize(text)
            summary_backend = "linear"
        else:
            summary = summarize(text)
            summary_backend = "frequency"
    saved = workspace.write_text(f"notes/{task.id}.txt", summary + "\n", overwrite=True)
    return TaskResult(
        id=task.id,
        ok=True,
        agent=agent,
        summary=summary,
        data={
            "source": source,
            "saved": saved,
            "role": ROLE_FOR_KIND[task.kind].value,
            "summary_backend": summary_backend,
            "memory": notes,
        },
    )


def _explain_model(workspace: Workspace, task: TaskSpec, agent: str) -> TaskResult:
    from arcmagickian.sigil.explain_model import explain_model, format_report

    deep = bool(task.instructions and "deep" in task.instructions)
    path = task.path
    repo = None
    installed = None
    text = (task.text or "").strip()
    if not path and text:
        if text.startswith("installed:"):
            installed = text.split(":", 1)[1]
        elif "/" in text and " " not in text:
            repo = text
        else:
            path = text
    if not path and not repo and not installed:
        return TaskResult(
            id=task.id,
            ok=False,
            agent=agent,
            error="explain_model needs a workspace path, a Hugging Face repo id, or installed:minilm-l6-v2",
        )
    report = explain_model(workspace, path=path, repo=repo, installed=installed, deep=deep)
    summary = format_report(report)
    if len(summary) > 4000:
        summary = summary[:4000]
    saved = workspace.write_text(f"notes/{task.id}-explain.json", json.dumps(report, indent=2, default=str) + "\n", overwrite=True)
    return TaskResult(
        id=task.id,
        ok=True,
        agent=agent,
        summary=summary,
        data={"report": report, "saved": saved, "role": ROLE_FOR_KIND[task.kind].value},
    )


def _extract(workspace: Workspace, task: TaskSpec, agent: str) -> TaskResult:
    if task.path:
        text = workspace.read_text(task.path)
    elif task.text:
        text = task.text
    else:
        return TaskResult(
            id=task.id,
            ok=False,
            agent=agent,
            error="extract needs --text or --path",
        )
    learned = load_effective(workspace, "extractor")
    cue_model = CueModel.from_checkpoint(learned) if learned is not None else None
    found = merge_extraction(text, cue_model, task.fields or None)
    bits = [f"{name}={len(values)}" for name, values in found.items()]
    return TaskResult(
        id=task.id,
        ok=True,
        agent=agent,
        summary="extracted " + ", ".join(bits),
        data={"fields": found},
    )


def _sort(workspace: Workspace, task: TaskSpec, agent: str) -> TaskResult:
    rows = []
    for relative in workspace.list_files("."):
        if relative.startswith("sorted/") or relative == "sort_report.json":
            continue
        try:
            sample = workspace.read_prefix(relative, 4096).decode("utf-8", errors="replace")
        except SandboxError:
            continue
        rows.append({"path": relative, "sample": sample})
    categories = _categories(rows, workspace)
    moved = 0
    report = []
    for row, category in zip(rows, categories):
        entry = {"path": row["path"], "category": category, "moved": False}
        if task.apply:
            destination = f"sorted/{category}/{row['path'].rsplit('/', 1)[-1]}"
            if destination != row["path"]:
                workspace.write_bytes(destination, _read_all(workspace, row["path"]), overwrite=True)
                workspace.remove(row["path"])
                moved += 1
                entry["moved"] = True
                entry["path"] = destination
        report.append(entry)
    workspace.write_text("sort_report.json", json.dumps(report, indent=2) + "\n", overwrite=True)
    summary = f"classified {len(report)} file(s)"
    if task.apply:
        summary += f"; moved {moved}"
    else:
        summary += "; dry-run (pass apply to move files)"
    return TaskResult(
        id=task.id,
        ok=True,
        agent=agent,
        summary=summary,
        data={"files": report, "apply": task.apply},
    )


def _read_all(workspace: Workspace, relative: str) -> bytes:
    path = workspace.resolve(relative)
    data = path.read_bytes()
    if len(data) > 8_000_000:
        raise SandboxError(f"file is {len(data)} bytes; the limit is 8000000")
    return data


def _categories(rows: list[dict[str, str]], workspace: Workspace | None = None) -> list[str]:
    learned = load_effective(workspace, "sorter") if workspace is not None else None
    model = BagModel.from_checkpoint(learned) if learned is not None and learned.niche == "sorter" else None

    def one(row: dict[str, str]) -> str:
        by_name = classify_name(row["path"], "")
        if by_name in {"image", "archive"}:
            return by_name
        if model is not None and model.labels:
            predicted = model.predict(tokenize(row["sample"]))
            if predicted:
                return predicted
        return classify_name(row["path"], row["sample"])

    if len(rows) < _POOL_AT or model is not None:
        return [one(row) for row in rows]
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            return list(pool.map(_classify_row, rows))
    except Exception:
        return [classify_name(row["path"], row["sample"]) for row in rows]


def _classify_row(row: dict[str, str]) -> str:
    return classify_name(row["path"], row["sample"])
