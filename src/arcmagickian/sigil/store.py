"""Versioned plain-text Sigil store inside the workspace jail.

``core.sigil`` holds user-approved knowledge. Agents write facts only to
``agents/<name>.sigil``. Shared changes wait in ``proposals.sigil`` until a
person approves them. Every write snapshots the store under ``history/``.
"""

from __future__ import annotations

import difflib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from arcmagickian.sigil.ast import ListNode, SigilDocument, SigilNode, StringNode, SymbolNode
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_document, format_node
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.validate import keyword_map, validate, validate_form
from arcmagickian.workspace import Workspace

_AGENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
_VERSION = re.compile(r"^[0-9]{8}T[0-9]{6}Z(?:-[0-9]+)?$")
_MAX_HISTORY = 40


class SymbolStore:
    """Read and write the Sigil layers for one workspace."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def ensure(self) -> None:
        root = self._root()
        root.mkdir(parents=True, exist_ok=True)
        (root / "agents").mkdir(parents=True, exist_ok=True)
        (root / "history").mkdir(parents=True, exist_ok=True)
        for name in ("core.sigil", "proposals.sigil"):
            path = root / name
            if not path.is_file():
                _atomic_write(path, "")

    def read_layer(self, layer: str) -> SigilDocument:
        self.ensure()
        text = _read(self._layer_path(layer))
        document = parse(text) if text.strip() else SigilDocument()
        validate(document)
        return document

    def write_layer(self, layer: str, document: SigilDocument, *, author: str, message: str) -> str:
        validate(document)
        self._check_layer_forms(layer, document)
        self.ensure()
        _atomic_write(self._layer_path(layer), format_document(document))
        return self.snapshot(author=author, message=message)

    def append(self, layer: str, form: SigilNode, *, author: str, message: str) -> str:
        document = self.read_layer(layer)
        document.forms.append(form)
        return self.write_layer(layer, document, author=author, message=message)

    def snapshot(self, *, author: str, message: str) -> str:
        self.ensure()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        version = stamp
        history = self._root() / "history"
        suffix = 2
        while (history / version).exists():
            version = f"{stamp}-{suffix}"
            suffix += 1
        target = history / version
        target.mkdir(parents=True)
        _atomic_write(target / "core.sigil", _read(self._root() / "core.sigil"))
        _atomic_write(target / "proposals.sigil", _read(self._root() / "proposals.sigil"))
        agents = target / "agents"
        agents.mkdir()
        for path in sorted((self._root() / "agents").glob("*.sigil")):
            _atomic_write(agents / path.name, _read(path))
        manifest = {
            "version": version,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "author": author,
            "message": message,
        }
        _atomic_write(target / "manifest.json", json.dumps(manifest, indent=2) + "\n")
        self._trim_history()
        return version

    def history(self) -> list[dict[str, str]]:
        self.ensure()
        rows: list[dict[str, str]] = []
        for path in sorted((self._root() / "history").iterdir()):
            manifest = path / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                item = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            rows.append(
                {
                    "version": str(item.get("version", path.name)),
                    "timestamp": str(item.get("timestamp", "")),
                    "author": str(item.get("author", "")),
                    "message": str(item.get("message", "")),
                }
            )
        return rows

    def diff(self, older: str, newer: str) -> str:
        left = self._snapshot_text(older)
        right = self._snapshot_text(newer)
        lines = difflib.unified_diff(
            left.splitlines(),
            right.splitlines(),
            fromfile=older,
            tofile=newer,
            lineterm="",
        )
        return "\n".join(lines) + ("\n" if left != right else "")

    def rollback(self, version: str, *, author: str = "user") -> str:
        source = self._snapshot_dir(version)
        self.ensure()
        _atomic_write(self._root() / "core.sigil", _read(source / "core.sigil"))
        _atomic_write(self._root() / "proposals.sigil", _read(source / "proposals.sigil"))
        agents = self._root() / "agents"
        for path in list(agents.glob("*.sigil")):
            path.unlink()
        snap_agents = source / "agents"
        if snap_agents.is_dir():
            for path in sorted(snap_agents.glob("*.sigil")):
                _atomic_write(agents / path.name, _read(path))
        return self.snapshot(author=author, message=f"rollback to {version}")

    def proposals(self) -> list[ListNode]:
        found: list[ListNode] = []
        for form in self.read_layer("proposals").forms:
            if isinstance(form, ListNode):
                found.append(form)
        return found

    def approve(self, proposal_id: str, *, author: str = "user") -> str:
        proposal, remaining = self._take_proposal(proposal_id)
        inner = proposal.items[1]
        validate_form(inner, allow_propose=False)
        core = self.read_layer("core")
        core.forms.append(inner)
        self._check_layer_forms("core", core)
        _atomic_write(self._layer_path("core"), format_document(core))
        _atomic_write(self._layer_path("proposals"), format_document(SigilDocument(forms=remaining)))
        return self.snapshot(author=author, message=f"approve {proposal_id}")

    def reject(self, proposal_id: str, *, author: str = "user") -> str:
        _proposal, remaining = self._take_proposal(proposal_id)
        _atomic_write(self._layer_path("proposals"), format_document(SigilDocument(forms=remaining)))
        return self.snapshot(author=author, message=f"reject {proposal_id}")

    def symbols(self) -> list[ListNode]:
        return self._forms("core", "sigil")

    def correspondences(self, *, lang: str | None = None) -> list[ListNode]:
        rows = self._forms("core", "correspond")
        if lang is None:
            return rows
        kept = []
        for form in rows:
            _pos, keys = keyword_map(form)
            value = keys.get(":lang")
            text = value.name if isinstance(value, SymbolNode) else getattr(value, "value", None)
            if text == lang:
                kept.append(form)
        return kept

    def facts(
        self,
        *,
        min_confidence: float | None = None,
        source: str | None = None,
        agent: str | None = None,
    ) -> list[ListNode]:
        rows = self._forms("core", "fact")
        for name in self.agent_names():
            rows.extend(self._forms(f"agents/{name}", "fact"))
        kept: list[ListNode] = []
        for form in rows:
            _pos, keys = keyword_map(form)
            if min_confidence is not None:
                node = keys.get(":confidence")
                value = float(node.value) if node is not None and hasattr(node, "value") else 1.0
                if value < min_confidence:
                    continue
            if source is not None and _text(keys.get(":source")) != source:
                continue
            if agent is not None and _text(keys.get(":agent")) != agent:
                continue
            kept.append(form)
        return kept

    def rules(self) -> list[ListNode]:
        return self._forms("core", "rule")

    def wills(self) -> list[ListNode]:
        return self._forms("core", "will")

    def rituals(self) -> list[ListNode]:
        return self._forms("core", "ritual")

    def agent_names(self) -> list[str]:
        self.ensure()
        names = []
        for path in sorted((self._root() / "agents").glob("*.sigil")):
            names.append(path.stem)
        return names

    def _forms(self, layer: str, head: str) -> list[ListNode]:
        found: list[ListNode] = []
        for form in self.read_layer(layer).forms:
            if isinstance(form, ListNode) and form.items and isinstance(form.items[0], SymbolNode):
                if form.items[0].name == head:
                    found.append(form)
        return found

    def _take_proposal(self, proposal_id: str) -> tuple[ListNode, list[SigilNode]]:
        if not _AGENT.match(proposal_id):
            raise SigilError("proposal id is not a short name")
        remaining: list[SigilNode] = []
        found: ListNode | None = None
        for form in self.read_layer("proposals").forms:
            if found is None and isinstance(form, ListNode) and _proposal_id(form) == proposal_id:
                found = form
                continue
            remaining.append(form)
        if found is None:
            raise SigilError(f"no proposal {proposal_id}")
        return found, remaining

    def _check_layer_forms(self, layer: str, document: SigilDocument) -> None:
        if layer == "core":
            allowed = {
                "sigil",
                "correspond",
                "fact",
                "rule",
                "will",
                "ritual",
                "module",
                "use",
                "goal",
                "agent",
                "hypothesis",
            }
        elif layer == "proposals":
            allowed = {"propose"}
        elif layer.startswith("agents/"):
            allowed = {"fact"}
        else:
            raise SigilError(f"unknown layer {layer}")
        for form in document.forms:
            if not isinstance(form, ListNode) or not form.items or not isinstance(form.items[0], SymbolNode):
                raise SigilError("layer forms must be lists")
            if form.items[0].name not in allowed:
                raise SigilError(f"{layer} cannot store a {form.items[0].name} form")

    def _layer_path(self, layer: str) -> Path:
        if layer == "core":
            return self._root() / "core.sigil"
        if layer == "proposals":
            return self._root() / "proposals.sigil"
        if layer.startswith("agents/"):
            name = layer.split("/", 1)[1]
            if not _AGENT.match(name):
                raise SigilError("agent name is not a short name")
            return self._root() / "agents" / f"{name}.sigil"
        raise SigilError(f"unknown layer {layer}")

    def _root(self) -> Path:
        return self.workspace.private_path("sigil")

    def _snapshot_dir(self, version: str) -> Path:
        if not _VERSION.match(version):
            raise SigilError("version id is not a snapshot name")
        path = self._root() / "history" / version
        if not path.is_dir():
            raise SigilError(f"no snapshot {version}")
        return path

    def _snapshot_text(self, version: str) -> str:
        root = self._snapshot_dir(version)
        parts = [
            ";; core.sigil\n" + _read(root / "core.sigil"),
            ";; proposals.sigil\n" + _read(root / "proposals.sigil"),
        ]
        agents = root / "agents"
        if agents.is_dir():
            for path in sorted(agents.glob("*.sigil")):
                parts.append(f";; agents/{path.name}\n" + _read(path))
        return "\n".join(parts)

    def _trim_history(self) -> None:
        history = self._root() / "history"
        versions = sorted(path for path in history.iterdir() if path.is_dir())
        extra = versions[:-_MAX_HISTORY]
        for path in extra:
            for child in sorted(path.rglob("*"), reverse=True):
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
            path.rmdir()


def _proposal_id(form: ListNode) -> str | None:
    try:
        _pos, keys = keyword_map(form)
    except SigilError:
        return None
    return _text(keys.get(":id"))


def _text(node: SigilNode | None) -> str | None:
    if isinstance(node, SymbolNode):
        return node.name
    if isinstance(node, StringNode):
        return node.value
    return None


def _read(path: Path) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > 8_000_000:
        raise SigilError(f"{path.name} is larger than the workspace file limit")
    return data.decode("utf-8")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = text.encode("utf-8")
    if len(encoded) > 8_000_000:
        raise SigilError("Sigil file is larger than the workspace file limit")
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(encoded)
    partial.replace(path)
