"""Numeric and boolean expressions for Sigil rules.

Expressions are S-expressions, so existing documents stay valid. Built-ins
match the C++ Sigil tutorial: abs, floor, sqrt, min, max, gcd, plus ceil.
A missing fact raises ``ExprError`` and the rule does not fire.
"""

from __future__ import annotations

import math
from typing import Any

from arcmagickian.sigil.ast import (
    ListNode,
    NumberNode,
    SigilNode,
    StringNode,
    SymbolNode,
    VariableNode,
)
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_node

_COMPARE = {
    "=": lambda a, b: a == b,
    "==": lambda a, b: a == b,
    "eq": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "ne": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "lt": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "le": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "gt": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "ge": lambda a, b: a >= b,
}
_ARITH = {
    "+": lambda a, b: a + b,
    "add": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "sub": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "mul": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "div": lambda a, b: a / b,
    "%": lambda a, b: a % b,
    "mod": lambda a, b: a % b,
}
_BUILTINS = {
    "abs",
    "floor",
    "ceil",
    "sqrt",
    "min",
    "max",
    "gcd",
    "round",
    "contains",
    "starts-with",
    "ends-with",
}
EXPR_HEADS = (
    set(_COMPARE)
    | set(_ARITH)
    | _BUILTINS
    | {"and", "or", "not", "set", "true", "false"}
)


class ExprError(SigilError):
    """An expression could not be evaluated."""


def is_expression(node: SigilNode) -> bool:
    """True when ``node`` is an evaluable expression rather than a fact pattern."""

    if isinstance(node, (NumberNode, StringNode)):
        return True
    if isinstance(node, SymbolNode):
        return node.name in {"true", "false"} or True
    if isinstance(node, VariableNode):
        return False
    if isinstance(node, ListNode) and node.items:
        head = node.items[0]
        if isinstance(head, SymbolNode) and head.name in EXPR_HEADS:
            return True
        if any(isinstance(item, VariableNode) for item in _walk(node)):
            return False
        return any(is_expression(item) and isinstance(item, ListNode) for item in node.items)
    return False


def looks_like_condition(node: SigilNode) -> bool:
    """Expression rules use operators. Pattern rules keep ``?variables``."""

    if any(isinstance(item, VariableNode) for item in _walk(node)):
        return False
    if isinstance(node, ListNode) and node.items and isinstance(node.items[0], SymbolNode):
        return node.items[0].name in EXPR_HEADS or node.items[0].name in _COMPARE
    if isinstance(node, SymbolNode) and node.name in {"true", "false"}:
        return True
    return False


def eval_expr(node: SigilNode, memory: dict[str, Any]) -> Any:
    if isinstance(node, NumberNode):
        return node.value
    if isinstance(node, StringNode):
        return node.value
    if isinstance(node, SymbolNode):
        if node.name == "true":
            return True
        if node.name == "false":
            return False
        if node.name not in memory:
            raise ExprError(f"missing fact {node.name}")
        return memory[node.name]
    if isinstance(node, VariableNode):
        raise ExprError(f"unbound variable ?{node.name}")
    if not isinstance(node, ListNode) or not node.items:
        raise ExprError("empty expression")
    head = node.items[0]
    if not isinstance(head, SymbolNode):
        raise ExprError("expression must start with an operator or built-in")
    name = head.name
    args = node.items[1:]
    if name == "and":
        return all(as_bool(eval_expr(item, memory)) for item in args)
    if name == "or":
        return any(as_bool(eval_expr(item, memory)) for item in args)
    if name == "not":
        if len(args) != 1:
            raise ExprError("not needs one argument")
        return not as_bool(eval_expr(args[0], memory))
    if name in _COMPARE:
        if len(args) != 2:
            raise ExprError(f"{name} needs two arguments")
        left = eval_expr(args[0], memory)
        right = eval_expr(args[1], memory)
        return bool(_COMPARE[name](left, right))
    if name in _ARITH:
        if len(args) < 2:
            raise ExprError(f"{name} needs at least two arguments")
        value = as_number(eval_expr(args[0], memory))
        for item in args[1:]:
            rhs = as_number(eval_expr(item, memory))
            if name in {"/", "div"} and rhs == 0:
                raise ExprError("division by zero")
            if name in {"%", "mod"} and rhs == 0:
                raise ExprError("modulo by zero")
            value = _ARITH[name](value, rhs)
        return _clean_number(value)
    if name in _BUILTINS:
        return _builtin(name, [eval_expr(item, memory) for item in args])
    raise ExprError(f"unknown operator {name}")


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        return value not in {"", "false", "0"}
    return bool(value)


def as_number(value: Any) -> float | int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    raise ExprError(f"expected a number, got {value!r}")


def collect_names(node: SigilNode) -> set[str]:
    names: set[str] = set()
    _collect(node, names)
    return names


def memory_from_facts(facts: list[ListNode]) -> dict[str, Any]:
    """Bind ``(name value)`` facts into working memory."""

    from arcmagickian.sigil.validate import keyword_map

    memory: dict[str, Any] = {}
    for fact in facts:
        positional, _keys = keyword_map(fact)
        binding = _binding(positional)
        if binding is None:
            continue
        memory[binding[0]] = binding[1]
    return memory


def value_node(value: Any) -> SigilNode:
    if isinstance(value, bool):
        return SymbolNode(name="true" if value else "false")
    if isinstance(value, int) and not isinstance(value, bool):
        return NumberNode(value=value)
    if isinstance(value, float):
        cleaned = _clean_number(value)
        return NumberNode(value=cleaned)
    if isinstance(value, str):
        return StringNode(value=value[:8000])
    return StringNode(value=str(value)[:8000])


def format_value(value: Any) -> str:
    return format_node(value_node(value))


def _binding(positional: list[SigilNode]) -> tuple[str, Any] | None:
    head: SigilNode | None = None
    if len(positional) == 1:
        head = positional[0]
    elif len(positional) >= 1:
        head = ListNode(items=positional)
    if isinstance(head, ListNode) and len(head.items) == 2 and isinstance(head.items[0], SymbolNode):
        value = _literal(head.items[1])
        if value is not None:
            return head.items[0].name, value
    if (
        len(positional) == 2
        and isinstance(positional[0], SymbolNode)
        and _literal(positional[1]) is not None
    ):
        return positional[0].name, _literal(positional[1])
    return None


def _literal(node: SigilNode) -> Any | None:
    if isinstance(node, NumberNode):
        return node.value
    if isinstance(node, StringNode):
        return node.value
    if isinstance(node, SymbolNode):
        if node.name == "true":
            return True
        if node.name == "false":
            return False
        return node.name
    return None


def _builtin(name: str, args: list[Any]) -> Any:
    if name == "abs":
        _arity(name, args, 1)
        return abs(as_number(args[0]))
    if name == "floor":
        _arity(name, args, 1)
        return math.floor(as_number(args[0]))
    if name == "ceil":
        _arity(name, args, 1)
        return math.ceil(as_number(args[0]))
    if name == "round":
        _arity(name, args, 1)
        return int(round(as_number(args[0])))
    if name == "sqrt":
        _arity(name, args, 1)
        value = as_number(args[0])
        if value < 0:
            raise ExprError("sqrt of a negative number")
        return _clean_number(math.sqrt(value))
    if name == "min":
        if len(args) < 2:
            raise ExprError("min needs at least two arguments")
        return min(as_number(item) for item in args)
    if name == "max":
        if len(args) < 2:
            raise ExprError("max needs at least two arguments")
        return max(as_number(item) for item in args)
    if name == "gcd":
        _arity(name, args, 2)
        return math.gcd(int(as_number(args[0])), int(as_number(args[1])))
    if name == "contains":
        _arity(name, args, 2)
        hay = str(args[0]).lower()
        needle = str(args[1]).lower()
        return bool(needle) and needle in hay
    if name == "starts-with":
        _arity(name, args, 2)
        needle = str(args[1]).lower()
        return bool(needle) and str(args[0]).lower().startswith(needle)
    if name == "ends-with":
        _arity(name, args, 2)
        needle = str(args[1]).lower()
        return bool(needle) and str(args[0]).lower().endswith(needle)
    raise ExprError(f"unknown built-in {name}")


def _arity(name: str, args: list[Any], count: int) -> None:
    if len(args) != count:
        raise ExprError(f"{name} needs {count} argument(s)")


def _clean_number(value: float | int) -> float | int:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _walk(node: SigilNode):
    yield node
    if isinstance(node, ListNode):
        for item in node.items:
            yield from _walk(item)


def _collect(node: SigilNode, names: set[str]) -> None:
    if isinstance(node, SymbolNode) and node.name not in EXPR_HEADS and node.name not in {"true", "false"}:
        names.add(node.name)
        return
    if isinstance(node, ListNode):
        for item in node.items[1:] if node.items and isinstance(node.items[0], SymbolNode) and node.items[0].name in EXPR_HEADS else node.items:
            _collect(item, names)
