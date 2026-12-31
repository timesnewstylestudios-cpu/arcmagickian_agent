"""Explain a model from config and weight headers, with a readable trace."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

from arcmagickian.errors import SandboxError, ToolError
from arcmagickian.sigil.ast import ListNode
from arcmagickian.sigil.deep import inspect_weights
from arcmagickian.sigil.engine import Trace, infer_facts
from arcmagickian.sigil.expr import value_node
from arcmagickian.sigil.hf_fetch import HeaderFetcher
from arcmagickian.sigil.hypothesis import run_hypothesis_loop
from arcmagickian.sigil.inspect import (
    facts_from_config,
    facts_from_header,
    merge_facts,
    read_safetensors_header,
)
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.validate import keyword_map, validate
from arcmagickian.workspace import Workspace

RAM_TOTAL = 4 * 1024 * 1024 * 1024
RAM_BUDGET = int(2.5 * 1024 * 1024 * 1024)


def explain_model(
    workspace: Workspace,
    *,
    path: str | None = None,
    repo: str | None = None,
    installed: str | None = None,
    deep: bool = False,
    fetcher: HeaderFetcher | None = None,
) -> dict[str, Any]:
    trace = Trace()
    config: dict[str, Any] = {}
    header: dict[str, Any] = {}
    weights_path: Path | None = None
    source = ""
    if path:
        directory = workspace.resolve(path)
        if not directory.is_dir():
            raise SandboxError(f"not a directory: {path}")
        config, header, weights_path = _load_local(directory)
        source = path
        trace.add(f"loaded local model metadata from {path}")
    elif installed:
        config, header, weights_path = _load_installed(workspace, installed)
        source = f"installed:{installed}"
        trace.add(f"loaded installed bundle {installed}")
    elif repo:
        own = fetcher is None
        client = fetcher or HeaderFetcher(workspace)
        try:
            payload = client.fetch_repo(repo)
        finally:
            if own:
                client.close()
        config = payload["config"]
        header = payload["header"]
        source = repo
        trace.add(f"fetched config and safetensors header for {repo} ({payload['shards']} shard(s))")
    else:
        raise ToolError(
            "explain-model needs --path, --repo, or --installed. "
            "Example: arcmagickian sigil explain-model --workspace ./ws --path models/tiny"
        )

    gathered = merge_facts(facts_from_config(config) if config else {}, facts_from_header(header) if header else {})
    gathered["ram-budget-bytes"] = RAM_BUDGET
    gathered["ram-total-bytes"] = RAM_TOTAL
    gathered["deep-mode"] = bool(deep)
    trace.add("facts from config and header: " + ", ".join(sorted(gathered)))

    deep_report = None
    if deep:
        if weights_path is None or not weights_path.is_file():
            trace.add("deep mode skipped: local safetensors weights are not available")
        else:
            deep_report = inspect_weights(
                weights_path,
                hidden_size=_as_int(gathered.get("hidden-size")),
                num_heads=_as_int(gathered.get("num-heads")),
            )
            gathered["inspected-tensors"] = deep_report["inspected-tensors"]
            gathered["outlier-layers"] = deep_report["outlier-layers"]
            gathered["deep-mode"] = True
            trace.add(
                f"deep mode inspected {deep_report['inspected-tensors']} tensor(s); "
                f"{deep_report['outlier-layers']} quantization-risk flag(s)"
            )

    rules = _load_rules()
    fact_forms = _forms_from_mapping(gathered)
    derived, infer_trace = infer_facts(fact_forms, rules)
    for line in infer_trace.lines:
        trace.add(line)
    conclusions = dict(gathered)
    conclusions.update(_mapping_from_facts(derived))
    if "fits-fp16" in conclusions:
        conclusions["fits-n4020"] = bool(conclusions.get("fits-fp16"))
    elif "fits-int8" in conclusions:
        conclusions["fits-n4020"] = bool(conclusions.get("fits-int8"))
    if conclusions.get("family") in (None, "", "unknown") and conclusions.get("arch-hint") not in (None, "", "unknown"):
        # Keep family as a rule conclusion; hint stays evidence.
        pass

    hypotheses, hypo_trace, verdict = run_hypothesis_loop(conclusions, gathered)
    for line in hypo_trace:
        trace.add(line)

    report = {
        "source": source,
        "facts": _public_facts(gathered),
        "conclusions": _public_facts(conclusions),
        "hypotheses": hypotheses,
        "useful": verdict,
        "deep": deep_report,
        "trace": trace.lines,
        "limits": [
            "The model is not executed.",
            "Remote inspection reads config.json and safetensors headers only.",
            "Hypotheses are guesses with confidence and evidence, never facts.",
            "Deep mode streams a limited number of local tensors.",
            f"N4020 budget used here is {RAM_BUDGET} bytes of a {RAM_TOTAL} byte machine.",
        ],
    }
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [f"source: {report['source']}", "FACTS"]
    for key, value in report["facts"].items():
        lines.append(f"  {key}: {value}")
    lines.append("CONCLUSIONS")
    for key, value in report["conclusions"].items():
        if key in report["facts"] and report["facts"][key] == value:
            continue
        lines.append(f"  {key}: {value}")
    lines.append("HYPOTHESES (guesses, not facts)")
    if not report["hypotheses"]:
        lines.append("  none")
    for item in report["hypotheses"]:
        lines.append(
            f"  GUESS {item['field']}={item['value']} confidence={item['confidence']} "
            f"status={item['status']}"
        )
        if item.get("for"):
            lines.append("    for: " + "; ".join(item["for"]))
        if item.get("against"):
            lines.append("    against: " + "; ".join(item["against"]))
    useful = report["useful"]
    lines.append(f"useful: {str(useful['useful']).lower()}")
    lines.append(f"criterion: {useful['criterion']}")
    lines.append("TRACE")
    lines.extend(f"  {line}" for line in report["trace"])
    lines.append("LIMITS")
    lines.extend(f"  {line}" for line in report["limits"])
    return "\n".join(lines) + "\n"


def _load_local(directory: Path) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    config: dict[str, Any] = {}
    config_path = directory / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ToolError("config.json is not an object")
    header: dict[str, Any] = {}
    weights = None
    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if single.is_file():
        header = read_safetensors_header(single)
        weights = single
    elif index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict):
            raise ToolError("model.safetensors.index.json has no weight_map")
        shards = sorted({str(name) for name in weight_map.values()})
        for shard in shards[:16]:
            shard_path = directory / shard
            if not shard_path.is_file():
                raise ToolError(f"missing shard {shard}")
            header.update(read_safetensors_header(shard_path))
            weights = shard_path
    elif not config:
        raise ToolError("directory needs config.json or a safetensors header")
    return config, header, weights


def _load_installed(workspace: Workspace, name: str) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    if name not in {"minilm-l6-v2", "minilm"}:
        raise ToolError("installed model must be minilm-l6-v2")
    from arcmagickian.nn.catalog import MINILM_L6

    cache = workspace.private_path("cache", "hf", str(MINILM_L6["revision"]))
    if (cache / "config.json").is_file() and (cache / "model.safetensors").is_file():
        return _load_local(cache)
    weights = workspace.private_path("weights", "minilm")
    meta = weights / "meta.json"
    if meta.is_file():
        config = json.loads(meta.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            config = {}
        # Converted int8 bundle has no safetensors header. Config/meta still explain the encoder.
        return config, {}, None
    raise ToolError(
        "MiniLM is not installed. Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
    )


def _load_rules() -> list[ListNode]:
    text = files("arcmagickian.data.sigil").joinpath("explain_model.sigil").read_text(encoding="utf-8")
    document = parse(text)
    validate(document)
    return [form for form in document.forms if isinstance(form, ListNode)]


def _forms_from_mapping(values: dict[str, Any]) -> list[ListNode]:
    from arcmagickian.sigil.ast import KeywordNode, NumberNode, StringNode, SymbolNode

    forms: list[ListNode] = []
    for key, value in values.items():
        if value is None:
            continue
        node = StringNode(value=value[:8000]) if isinstance(value, str) else value_node(value)
        forms.append(
            ListNode(
                items=[
                    SymbolNode(name="fact"),
                    ListNode(items=[SymbolNode(name=_safe_key(key)), node]),
                    KeywordNode(name="confidence"),
                    NumberNode(value=1),
                    KeywordNode(name="source"),
                    StringNode(value="explain-model"),
                    KeywordNode(name="agent"),
                    SymbolNode(name="explainer"),
                ]
            )
        )
    return forms


def _mapping_from_facts(forms: list[ListNode]) -> dict[str, Any]:
    from arcmagickian.sigil.expr import memory_from_facts

    return memory_from_facts(forms)


def _public_facts(values: dict[str, Any]) -> dict[str, Any]:
    public = {}
    for key, value in values.items():
        if isinstance(value, float):
            public[key] = round(value, 4)
        else:
            public[key] = value
    return public


def _safe_key(key: str) -> str:
    return key.replace("_", "-")


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
