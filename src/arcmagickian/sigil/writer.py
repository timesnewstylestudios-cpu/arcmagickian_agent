"""Author Sigil from agents.

Facts and working notes go to ``agents/<name>.sigil``. Shared symbols, rules,
correspondences, wills, and rituals are written as proposals. This module
never writes Python source and never edits ``core.sigil``.
"""

from __future__ import annotations

import hashlib
import re

from arcmagickian.models import TaskResult, TaskSpec
from arcmagickian.sigil.ast import ListNode, SigilDocument, SigilNode
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_document, format_node
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.validate import validate_form, validate_source
from arcmagickian.workspace import Workspace

_AGENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
_MAX_FACTS = 200
_SHARED = {"sigil", "correspond", "rule", "will", "ritual", "module", "use", "goal", "agent"}


class SigilWriter:
    """Validate, format, and store Sigil written by one agent."""

    def __init__(self, workspace: Workspace, agent: str) -> None:
        if not _AGENT.match(agent):
            raise SigilError("agent name is not a short name")
        self.workspace = workspace
        self.agent = agent
        self.store = SymbolStore(workspace)

    def fact(self, head: str, *, confidence: float, source: str) -> str:
        form = _one(
            f'(fact {head} :confidence {confidence} :source {_quote(source)} :agent {self.agent})'
        )
        self._append_fact(form)
        return format_node(form)

    def correspond(self, term: str, symbol: str, *, lang: str) -> str:
        return self._shared(f'(correspond {_quote(term)} {symbol} :lang {lang})', "correspondence")

    def rule(self, name: str, *, when: str, then: str) -> str:
        return self._shared(f"(rule {name} :when {when} :then {then})", "rule")

    def will(self, name: str, *, seek: str, done_when: str) -> str:
        return self._shared(f"(will {name} :seek {seek} :done-when {done_when})", "will")

    def ritual(self, name: str, steps: list[str]) -> str:
        if not steps:
            raise SigilError("ritual needs at least one step")
        body = " -> ".join(steps)
        return self._shared(f"(ritual {name} {body})", "ritual")

    def propose(self, form_source: str, *, evidence: str, reason: str) -> str:
        form = _one(form_source)
        validate_form(form, allow_propose=False)
        head = _head(form)
        if head not in _SHARED and head != "fact":
            raise SigilError(f"cannot propose a {head} form")
        ident = "p" + hashlib.sha256(f"{self.agent}:{form_source}:{reason}".encode("utf-8")).hexdigest()[:12]
        proposal = _one(
            "(propose "
            + format_node(form)
            + f" :evidence {evidence} :by {self.agent} :reason {_quote(reason)} :id {ident})"
        )
        validate_form(proposal)
        existing = self.store.read_layer("proposals")
        if any(_proposal_id(item) == ident for item in existing.forms if isinstance(item, ListNode)):
            return ident
        existing.forms.append(proposal)
        self.store.write_layer("proposals", existing, author=self.agent, message=f"propose {ident}")
        return ident

    def draft(self, relative_path: str, source: str) -> str:
        if not relative_path.endswith(".sigil"):
            raise SigilError("draft path must end with .sigil")
        document = validate_source(source)
        return self.workspace.write_text(relative_path, format_document(document), overwrite=True)

    def accept_mesh(self, source: str) -> int:
        """Store facts from a peer. Shared forms become proposals, never core."""

        document = validate_source(source)
        stored = 0
        for form in document.forms:
            head = _head(form)
            if head == "fact":
                self._append_fact(form)
                stored += 1
            elif head == "propose":
                self.store.append("proposals", form, author=self.agent, message="mesh proposal")
                stored += 1
            elif head in _SHARED:
                self.propose(format_node(form), evidence="(mesh)", reason="received over the mesh")
                stored += 1
            else:
                raise SigilError(f"mesh Sigil cannot carry a {head} form")
        return stored

    def _shared(self, source: str, label: str) -> str:
        return self.propose(source, evidence="(agent)", reason=f"agent proposed a {label}")

    def _append_fact(self, form: SigilNode) -> None:
        validate_form(form)
        if _head(form) != "fact":
            raise SigilError("agent notes must be facts")
        layer = f"agents/{self.agent}"
        document = self.store.read_layer(layer)
        document.forms.append(form)
        if len(document.forms) > _MAX_FACTS:
            document.forms = document.forms[-_MAX_FACTS:]
        self.store.write_layer(layer, document, author=self.agent, message="fact")


def record_task(workspace: Workspace, task: TaskSpec, result: TaskResult) -> str:
    """Write grounded facts for one specialist result. Returns the Sigil text."""

    if not result.ok or not _AGENT.match(result.agent):
        return ""
    writer = SigilWriter(workspace, result.agent)
    source = task.path or task.url or "task"
    written: list[str] = []
    kind = task.kind.value
    if kind == "research":
        written.append(
            writer.fact(
                f"(summary {_quote(_clip(result.summary))})",
                confidence=0.6 if result.summary else 0.3,
                source=source,
            )
        )
    elif kind == "code_review":
        if result.suggestions:
            for suggestion in result.suggestions[:8]:
                written.append(
                    writer.fact(
                        f"(suggestion {_quote(_clip(suggestion))})",
                        confidence=0.75,
                        source=source,
                    )
                )
        else:
            written.append(writer.fact("(review clean)", confidence=0.9, source=source))
    elif kind == "extract":
        fields = result.data.get("fields") if isinstance(result.data, dict) else None
        if isinstance(fields, dict):
            for name, values in fields.items():
                if not isinstance(values, list):
                    continue
                for value in values[:4]:
                    written.append(
                        writer.fact(
                            f"(extracted {name} {_quote(_clip(str(value)))})",
                            confidence=0.8,
                            source=source,
                        )
                    )
        if not written:
            written.append(writer.fact("(extracted none)", confidence=0.4, source=source))
    elif kind == "sort":
        rows = result.data.get("files") if isinstance(result.data, dict) else None
        if isinstance(rows, list):
            for row in rows[:12]:
                if not isinstance(row, dict):
                    continue
                path = _clip(str(row.get("path", "")))
                category = str(row.get("category", "other"))
                if not re.match(r"^[A-Za-z0-9_./+-]+$", category):
                    category = "other"
                written.append(
                    writer.fact(
                        f"(category {_quote(path)} {category})",
                        confidence=0.7,
                        source="sort",
                    )
                )
        if not written:
            written.append(writer.fact("(sorted none)", confidence=0.4, source="sort"))
    text = "\n".join(written)
    if len(text) > 8000:
        text = text[:8000]
    return text


def record_pipeline(workspace: Workspace, pipeline_id: str, *, agent: str, ok: bool) -> str:
    if not _AGENT.match(agent):
        return ""
    writer = SigilWriter(workspace, agent)
    return writer.fact(
        f"(pipeline {pipeline_id} {'ok' if ok else 'failed'})",
        confidence=0.7 if ok else 0.4,
        source="pipeline",
    )


def _one(source: str) -> SigilNode:
    document = parse(source)
    if len(document.forms) != 1:
        raise SigilError("expected one Sigil form")
    validate_form(document.forms[0])
    return document.forms[0]


def _head(form: SigilNode) -> str:
    if not isinstance(form, ListNode) or not form.items:
        raise SigilError("form must be a list")
    name = getattr(form.items[0], "name", "")
    if not name:
        raise SigilError("form must start with a name")
    return str(name)


def _proposal_id(form: ListNode) -> str | None:
    from arcmagickian.sigil.validate import keyword_map

    try:
        _pos, keys = keyword_map(form)
    except SigilError:
        return None
    node = keys.get(":id")
    return getattr(node, "name", None) or getattr(node, "value", None)


def _quote(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return '"' + escaped + '"'


def _clip(text: str) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:240]
