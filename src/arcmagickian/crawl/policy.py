"""Evaluate a Sigil crawl policy against one URL and return an explain trace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arcmagickian.crawl.links import host_of, path_of
from arcmagickian.sigil.ast import ListNode
from arcmagickian.sigil.engine import Trace, infer_facts
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.expand import expand_document
from arcmagickian.sigil.expr import memory_from_facts, value_node
from arcmagickian.sigil.validate import validate_source
from arcmagickian.textutil import tokenize
from arcmagickian.workspace import Workspace

_DEFAULTS = {
    "skip": False,
    "follow": False,
    "stop": False,
    "need-approval": False,
    "in-scope": False,
    "relevance": 0,
    "title-hit": 0,
    "anchor-hit": 0,
    "path-hit": 0,
    "overlap": 0,
}


class PolicyDecision:
    def __init__(self, memory: dict[str, Any], trace: Trace) -> None:
        self.memory = memory
        self.trace = trace
        self.skip = bool(memory.get("skip"))
        self.follow = bool(memory.get("follow"))
        self.stop = bool(memory.get("stop"))
        self.need_approval = bool(memory.get("need-approval"))
        self.in_scope = bool(memory.get("in-scope"))
        try:
            self.relevance = float(memory.get("relevance") or 0)
        except (TypeError, ValueError):
            self.relevance = 0.0

    def reason(self) -> str:
        if self.stop:
            return "Sigil policy set stop"
        if self.skip and self.need_approval:
            return "Sigil policy skipped this URL and asked for approval"
        if self.skip:
            return "Sigil policy set skip"
        if self.follow:
            return f"Sigil policy set follow (relevance {self.relevance:g})"
        if not self.in_scope:
            return "Sigil policy did not mark the URL in scope"
        return "Sigil policy did not set follow"


def load_policy_source(workspace: Workspace, policy_path: str = "") -> str:
    if policy_path:
        path = Path(policy_path)
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return workspace.read_text(policy_path)
    packaged = Path(__file__).resolve().parents[1] / "data" / "sigil" / "crawl_default.sigil"
    return packaged.read_text(encoding="utf-8")


def overlap_score(query: str, *parts: str) -> int:
    needles = set(tokenize(query))
    if not needles:
        return 0
    hay = set()
    for part in parts:
        hay.update(tokenize(part))
    return len(needles & hay)


def evaluate_policy(
    source: str,
    *,
    url: str,
    start_host: str,
    depth: int,
    pages: int,
    nbytes: int,
    max_depth: int,
    max_pages: int,
    max_bytes: int,
    query: str = "",
    title: str = "",
    anchor: str = "",
    text: str = "",
    from_sitemap: bool = False,
) -> PolicyDecision:
    document = validate_source(source)
    expanded = expand_document(document)
    rules = [
        form
        for form in expanded.forms
        if isinstance(form, ListNode) and form.items and getattr(form.items[0], "name", "") == "rule"
    ]
    memory = dict(_DEFAULTS)
    memory.update(
        {
            "url": url,
            "url-host": host_of(url),
            "url-path": path_of(url),
            "start-host": start_host,
            "depth": int(depth),
            "pages": int(pages),
            "bytes": int(nbytes),
            "max-depth": int(max_depth),
            "max-pages": int(max_pages),
            "max-bytes": int(max_bytes),
            "query": query,
            "title": title,
            "anchor": anchor,
            "from-sitemap": bool(from_sitemap),
            "overlap": overlap_score(query, title, anchor, path_of(url), text[:2000]),
        }
    )
    facts = [_fact(name, value) for name, value in memory.items()]
    for form in expanded.forms:
        if isinstance(form, ListNode) and form.items and getattr(form.items[0], "name", "") == "fact":
            facts.append(form)
    derived, trace = infer_facts(facts, rules)
    memory.update(memory_from_facts(facts + derived))
    trace.add(
        "decision: "
        f"follow={str(bool(memory.get('follow'))).lower()} "
        f"skip={str(bool(memory.get('skip'))).lower()} "
        f"stop={str(bool(memory.get('stop'))).lower()} "
        f"relevance={memory.get('relevance', 0)}"
    )
    return PolicyDecision(memory, trace)


def _fact(name: str, value: Any) -> ListNode:
    from arcmagickian.sigil.ast import KeywordNode, NumberNode, StringNode, SymbolNode

    return ListNode(
        items=[
            SymbolNode(name="fact"),
            ListNode(items=[SymbolNode(name=name), value_node(value)]),
            KeywordNode(name="confidence"),
            NumberNode(value=1),
            KeywordNode(name="source"),
            StringNode(value="crawl"),
            KeywordNode(name="agent"),
            SymbolNode(name="crawler"),
        ]
    )


def policy_error(source: str) -> str | None:
    try:
        validate_source(source)
        expand_document(validate_source(source))
    except (SigilError, OSError, ValueError) as exc:
        return str(exc)
    return None
