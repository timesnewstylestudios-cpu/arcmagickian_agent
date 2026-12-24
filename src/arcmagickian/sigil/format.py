"""Canonical Sigil pretty-printer. ``parse(format(ast))`` equals ``ast``."""

from __future__ import annotations

from arcmagickian.sigil.ast import (
    ArrowNode,
    KeywordNode,
    ListNode,
    Node,
    NumberNode,
    SigilDocument,
    SigilNode,
    StringNode,
    SymbolNode,
    VariableNode,
)


def format_document(document: SigilDocument) -> str:
    if not document.forms:
        return ""
    blocks = [format_node(form) for form in document.forms]
    return "\n\n".join(blocks) + "\n"


def format_node(node: SigilNode) -> str:
    return _format(node, 0)


def _format(node: Node, indent: int) -> str:
    if isinstance(node, SymbolNode):
        return node.name
    if isinstance(node, KeywordNode):
        return ":" + node.name
    if isinstance(node, VariableNode):
        return "?" + node.name
    if isinstance(node, NumberNode):
        return _format_number(node.value)
    if isinstance(node, StringNode):
        return _format_string(node.value)
    if isinstance(node, ArrowNode):
        return "->"
    if isinstance(node, ListNode):
        return _format_list(node, indent)
    raise TypeError(f"cannot format {type(node).__name__}")


def _format_number(value: int | float) -> str:
    if isinstance(value, bool):
        raise TypeError("boolean is not a Sigil number")
    if isinstance(value, int):
        return str(value)
    text = repr(float(value))
    if text.endswith(".0"):
        return text
    return text


def _format_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )
    return '"' + escaped + '"'


def _flat(node: Node) -> str | None:
    if isinstance(node, ListNode):
        parts: list[str] = []
        for item in node.items:
            piece = _flat(item)
            if piece is None:
                return None
            parts.append(piece)
        text = "(" + " ".join(parts) + ")"
        if len(text) > 72 or any(isinstance(item, ListNode) for item in node.items):
            return None
        return text
    if isinstance(node, ArrowNode):
        return "->"
    return _format(node, 0)


def _format_list(node: ListNode, indent: int) -> str:
    flat = _flat(node)
    if flat is not None and indent == 0:
        return flat
    if flat is not None and len(flat) + indent <= 72 and not _is_ritual(node):
        return flat
    pad = " " * indent
    inner = " " * (indent + 2)
    lines = ["(" + (_format(node.items[0], indent + 2) if node.items else "")]
    if not node.items:
        return "()"
    # First item stays on the opening line when it is an atom.
    head = node.items[0]
    rest = node.items[1:]
    if isinstance(head, ListNode):
        lines = ["("]
        lines.append(inner + _format(head, indent + 2))
    else:
        lines = ["(" + _format(head, indent + 2)]
    for item in rest:
        if isinstance(item, ArrowNode):
            lines.append(inner + "->")
        else:
            lines.append(inner + _format(item, indent + 2))
    lines.append(pad + ")")
    return "\n".join(lines)


def _is_ritual(node: ListNode) -> bool:
    return bool(node.items) and isinstance(node.items[0], SymbolNode) and node.items[0].name == "ritual"
