"""Run a pipeline inside one workspace. Each step goes through ``run_task``."""

from __future__ import annotations

import argparse
import json

from arcmagickian.agents.tasks import run_task
from arcmagickian.errors import SandboxError, ToolError
from arcmagickian.models.pipeline import PipelineResult, PipelineSpec
from arcmagickian.models.tasks import TaskSpec
from arcmagickian.workspace import Workspace


def register_pipeline(sub) -> None:
    command = sub.add_parser(
        "pipeline",
        help="Run a pipeline spec and save its report in the workspace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian pipeline --workspace ./ws --spec pipeline.json"
    command.add_argument("--workspace", required=True)
    command.add_argument("--spec", required=True, help="PipelineSpec JSON file.")
    command.set_defaults(func=cmd_pipeline)
    command.epilog = "Examples:\n  arcmagickian pipeline --workspace ./ws --spec pipeline.json"


def cmd_pipeline(args: argparse.Namespace) -> int:
    from pathlib import Path

    from arcmagickian.errors import ValidationFailure

    raw = Path(args.spec).read_bytes()
    try:
        spec = PipelineSpec.model_validate_json(raw)
    except ValueError as exc:
        raise ValidationFailure(f"invalid pipeline spec: {exc}") from exc
    result = run_pipeline(Workspace(args.workspace), spec, agent="pipeline")
    print(f"id: {result.id}")
    print(f"ok: {str(result.ok).lower()}")
    print(f"steps: {len(result.steps)}")
    if result.report_path:
        print(f"report: {result.report_path}")
    if result.error:
        print(f"error: {result.error}")
        return 1
    return 0


def run_pipeline(workspace: Workspace, spec: PipelineSpec, *, agent: str) -> PipelineResult:
    previous = ""
    done = []
    for index, step in enumerate(spec.steps, start=1):
        text = step.text
        if text is None and not step.path and not step.url:
            text = previous or None
        try:
            result = run_task(
                workspace,
                TaskSpec(
                    id=f"{spec.id}-{index}",
                    kind=step.kind,
                    text=text,
                    url=step.url,
                    path=step.path,
                    fields=list(step.fields),
                    apply=step.apply,
                ),
                agent=agent,
            )
        except (SandboxError, ToolError, ValueError) as exc:
            return PipelineResult(id=spec.id, ok=False, steps=done, error=str(exc))
        done.append(result)
        if not result.ok:
            return PipelineResult(id=spec.id, ok=False, steps=done, error=result.error or "step failed")
        previous = result.summary
    report_path = spec.report_path or f"reports/{spec.id}.json"
    body = {
        "id": spec.id,
        "steps": [
            {"id": item.id, "ok": item.ok, "summary": item.summary, "data": item.data, "suggestions": item.suggestions}
            for item in done
        ],
    }
    try:
        workspace.write_text(report_path, json.dumps(body, indent=2) + "\n", overwrite=True)
    except (SandboxError, OSError, ValueError) as exc:
        return PipelineResult(id=spec.id, ok=False, steps=done, error=str(exc))
    from arcmagickian.sigil.errors import SigilError
    from arcmagickian.sigil.writer import record_pipeline

    try:
        record_pipeline(workspace, spec.id, agent=agent, ok=True)
    except (SigilError, OSError, ValueError):
        pass
    return PipelineResult(id=spec.id, ok=True, steps=done, report_path=report_path)
