"""Pattern matching and unification for Sigil.

Variables are ``?name``. A variable binds to one atom or one whole list.
The optional Cython path unifies the same flattened keys as this module.
"""

from __future__ import annotations

import json
import os

from arcmagickian.sigil.ast import (
    ArrowNode,
    KeywordNode,
    ListNode,
    Node,
    NumberNode,
    SigilNode,
    StringNode,
    SymbolNode,
    VariableNode,
)

_native = None
_native_state: str | None = None


def flatten(node: SigilNode) -> list[str]:
    keys: list[str] = []
    _flatten(node, keys)
    return keys


def unify(pattern: SigilNode, value: SigilNode) -> dict[str, SigilNode] | None:
    """Return bindings if ``pattern`` matches ``value``, else None."""

    native = _load_native()
    if native is not None:
        raw = native.unify_keys(flatten(pattern), flatten(value))
        if raw is None:
            return None
        return {name: _decode_group(text) for name, text in raw.items()}
    return _unify_python(flatten(pattern), flatten(value))


def substitute(node: SigilNode, bindings: dict[str, SigilNode]) -> SigilNode:
    if isinstance(node, VariableNode):
        bound = bindings.get(node.name)
        return bound if bound is not None else node
    if isinstance(node, ListNode):
        return ListNode(items=[substitute(item, bindings) for item in node.items])
    return node


def _unify_python(pattern: list[str], value: list[str]) -> dict[str, SigilNode] | None:
    bindings: dict[str, str] = {}
    if not _match(pattern, 0, len(pattern), value, 0, len(value), bindings):
        return None
    return {name: _decode_group(text) for name, text in bindings.items()}


def _match(
    pattern: list[str],
    pi: int,
    pend: int,
    value: list[str],
    vi: int,
    vend: int,
    bindings: dict[str, str],
) -> bool:
    while pi < pend and vi < vend:
        token = pattern[pi]
        if token.startswith("v:"):
            name = token[2:]
            width = _width(value, vi, vend)
            if width <= 0:
                return False
            bound = "\x1f".join(value[vi : vi + width])
            previous = bindings.get(name)
            if previous is not None and previous != bound:
                return False
            bindings[name] = bound
            pi += 1
            vi += width
            continue
        if token == "(":
            if value[vi] != "(":
                return False
            p_width = _width(pattern, pi, pend)
            v_width = _width(value, vi, vend)
            if p_width <= 0 or v_width <= 0:
                return False
            if not _match(pattern, pi + 1, pi + p_width - 1, value, vi + 1, vi + v_width - 1, bindings):
                return False
            pi += p_width
            vi += v_width
            continue
        if token != value[vi]:
            return False
        pi += 1
        vi += 1
    return pi == pend and vi == vend


def _width(keys: list[str], index: int, end: int) -> int:
    if index >= end:
        return 0
    if keys[index] != "(":
        return 1
    depth = 0
    cursor = index
    while cursor < end:
        if keys[cursor] == "(":
            depth += 1
        elif keys[cursor] == ")":
            depth -= 1
            if depth == 0:
                return cursor - index + 1
        cursor += 1
    return 0


def _flatten(node: Node, keys: list[str]) -> None:
    if isinstance(node, ListNode):
        keys.append("(")
        for item in node.items:
            _flatten(item, keys)
        keys.append(")")
        return
    if isinstance(node, SymbolNode):
        keys.append("s:" + node.name)
    elif isinstance(node, KeywordNode):
        keys.append("k:" + node.name)
    elif isinstance(node, VariableNode):
        keys.append("v:" + node.name)
    elif isinstance(node, NumberNode):
        keys.append("n:" + repr(node.value))
    elif isinstance(node, StringNode):
        keys.append("q:" + json.dumps(node.value, ensure_ascii=False))
    elif isinstance(node, ArrowNode):
        keys.append("a")
    else:
        raise TypeError(type(node).__name__)


def _decode_group(text: str) -> SigilNode:
    keys = text.split("\x1f")
    node, index = _decode(keys, 0)
    if index != len(keys):
        raise ValueError("trailing keys in binding")
    return node


def _decode(keys: list[str], index: int) -> tuple[SigilNode, int]:
    token = keys[index]
    if token == "(":
        items: list[SigilNode] = []
        cursor = index + 1
        while cursor < len(keys) and keys[cursor] != ")":
            item, cursor = _decode(keys, cursor)
            items.append(item)
        return ListNode(items=items), cursor + 1
    if token.startswith("s:"):
        return SymbolNode(name=token[2:]), index + 1
    if token.startswith("k:"):
        return KeywordNode(name=token[2:]), index + 1
    if token.startswith("v:"):
        return VariableNode(name=token[2:]), index + 1
    if token.startswith("n:"):
        raw = token[2:]
        value: int | float = float(raw) if "." in raw else int(raw)
        return NumberNode(value=value), index + 1
    if token.startswith("q:"):
        return StringNode(value=json.loads(token[2:])), index + 1
    if token == "a":
        return ArrowNode(), index + 1
    raise ValueError(f"bad key {token}")


def _load_native():
    global _native, _native_state
    flag = os.environ.get("ARCMAGICKIAN_DISABLE_CYTHON", "")
    if flag == "1":
        return None
    if _native_state == flag:
        return _native
    _native_state = flag
    try:
        from arcmagickian import _native_sigil as native
    except ImportError:
        _native = None
    else:
        _native = native
    return _native
