"""Expand OpenSCAD-style Sigil modules into a flat rule list.

``(use name args :kw val :as alias)`` binds positional and keyword
arguments, fills defaults, and prefixes local outputs with the alias so
two instances never share a fact name.
"""

from __future__ import annotations

from arcmagickian.sigil.ast import (
    KeywordNode,
    ListNode,
    NumberNode,
    SigilDocument,
    SigilNode,
    StringNode,
    SymbolNode,
    VariableNode,
)
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.expr import EXPR_HEADS
from arcmagickian.sigil.validate import keyword_map

_MAX_DEPTH = 32
_RESERVED_USE = {":as"}
_RESERVED_MODULE = {":defaults"}


def expand_document(document: SigilDocument) -> SigilDocument:
    """Return a document whose ``use`` forms have been replaced by rules."""

    modules: dict[str, ListNode] = {}
    uses: list[ListNode] = []
    kept: list[SigilNode] = []
    for form in document.forms:
        if not isinstance(form, ListNode) or not form.items or not isinstance(form.items[0], SymbolNode):
            kept.append(form)
            continue
        head = form.items[0].name
        if head == "module":
            modules[_form_name(form)] = form
            continue
        if head == "use":
            uses.append(form)
            continue
        kept.append(form)
    produced: list[SigilNode] = []
    for use in uses:
        produced.extend(_expand_use(use, modules, {}, set(), "", 0))
    return SigilDocument(forms=[*kept, *produced])


def module_params(form: ListNode) -> list[tuple[str, SigilNode | None]]:
    name, params_node, defaults_node, _body_forms = _module_parts(form)
    del name
    defaults = _defaults(defaults_node)
    params: list[tuple[str, SigilNode | None]] = []
    for item in params_node.items:
        if isinstance(item, SymbolNode):
            params.append((item.name, defaults.get(item.name)))
            continue
        if (
            isinstance(item, ListNode)
            and len(item.items) == 2
            and isinstance(item.items[0], SymbolNode)
        ):
            params.append((item.items[0].name, item.items[1]))
            continue
        raise SigilError("module parameters must be names or (name default) pairs")
    return params


def _module_parts(form: ListNode) -> tuple[str, ListNode, SigilNode | None, list[ListNode]]:
    items = form.items[1:]
    if len(items) < 2 or not isinstance(items[0], SymbolNode) or not isinstance(items[1], ListNode):
        raise SigilError("module needs a name and a parameter list")
    defaults: SigilNode | None = None
    body: list[ListNode] = []
    index = 2
    while index < len(items):
        item = items[index]
        if isinstance(item, KeywordNode) and item.name == "defaults":
            if index + 1 >= len(items):
                raise SigilError("keyword :defaults needs a value")
            defaults = items[index + 1]
            index += 2
            continue
        if isinstance(item, ListNode):
            body.append(item)
        index += 1
    return items[0].name, items[1], defaults, body


def _expand_use(
    use: ListNode,
    modules: dict[str, ListNode],
    caller_params: dict[str, SigilNode],
    caller_locals: set[str],
    caller_prefix: str,
    depth: int,
) -> list[ListNode]:
    if depth > _MAX_DEPTH:
        raise SigilError("module expansion is nested too deeply")
    positional, keywords = keyword_map(use)
    if not positional or not isinstance(positional[0], SymbolNode):
        raise SigilError("use needs a module name")
    name = positional[0].name
    module = modules.get(name)
    if module is None:
        raise SigilError(f"unknown module {name}")
    params = module_params(module)
    bound = _bind_args(name, params, positional[1:], keywords, caller_params, caller_locals, caller_prefix)
    alias_node = keywords.get(":as")
    alias = alias_node.name if isinstance(alias_node, SymbolNode) else ""
    full_prefix = _join(caller_prefix, alias)
    local_facts = _local_targets(module)
    emitted: list[ListNode] = []
    for child in _body(module):
        if _head(child) == "use":
            child_rules = _expand_use(child, modules, bound, local_facts, full_prefix, depth + 1)
            emitted.extend(child_rules)
            for rule in child_rules:
                target = _rule_target(rule)
                if target:
                    local_facts.add(_relative(full_prefix, target) if full_prefix else target)
    for child in _body(module):
        if _head(child) != "rule":
            continue
        emitted.append(_rewrite_rule(child, bound, local_facts, full_prefix, name))
    return emitted


def _bind_args(
    module_name: str,
    params: list[tuple[str, SigilNode | None]],
    positional: list[SigilNode],
    keywords: dict[str, SigilNode],
    caller_params: dict[str, SigilNode],
    caller_locals: set[str],
    caller_prefix: str,
) -> dict[str, SigilNode]:
    names = [item[0] for item in params]
    bound: dict[str, SigilNode] = {}
    args = list(positional)
    if len(args) == 1 and isinstance(args[0], ListNode):
        args = list(args[0].items)
    if len(args) > len(params):
        raise SigilError(f"too many positional arguments to module {module_name}")
    for index, arg in enumerate(args):
        bound[names[index]] = _rewrite(arg, caller_params, caller_locals, caller_prefix)
    for key, value in keywords.items():
        if key in _RESERVED_USE:
            continue
        pname = key[1:]
        if pname not in names:
            raise SigilError(f"module {module_name} has no parameter {pname}")
        if pname in bound:
            raise SigilError(f"parameter {pname} was given twice")
        bound[pname] = _rewrite(value, caller_params, caller_locals, caller_prefix)
    for pname, default in params:
        if pname in bound:
            continue
        if default is None:
            raise SigilError(f"missing required parameter {pname} in call to module {module_name}")
        bound[pname] = default
    return bound


def _rewrite_rule(
    rule: ListNode,
    params: dict[str, SigilNode],
    locals_: set[str],
    prefix: str,
    module_name: str,
) -> ListNode:
    positional, keywords = keyword_map(rule)
    rule_name = positional[0].name if positional and isinstance(positional[0], SymbolNode) else "rule"
    scoped = _join(prefix, rule_name) if prefix else f"{module_name}.{rule_name}"
    when = _rewrite(keywords[":when"], params, locals_, prefix)
    then = _rewrite_then(keywords[":then"], params, locals_, prefix)
    items: list[SigilNode] = [
        SymbolNode(name="rule"),
        SymbolNode(name=_safe_name(scoped)),
        KeywordNode(name="when"),
        when,
        KeywordNode(name="then"),
        then,
    ]
    for key in (":confidence", ":source", ":agent", ":reason"):
        if key in keywords:
            items.append(KeywordNode(name=key[1:]))
            items.append(keywords[key])
    return ListNode(items=items, span=rule.span)


def _rewrite_then(
    node: SigilNode,
    params: dict[str, SigilNode],
    locals_: set[str],
    prefix: str,
) -> SigilNode:
    if isinstance(node, ListNode) and node.items and isinstance(node.items[0], SymbolNode) and node.items[0].name == "set":
        if len(node.items) != 3 or not isinstance(node.items[1], SymbolNode):
            raise SigilError("set needs a name and a value")
        target = node.items[1].name
        if target in locals_ or prefix:
            target = _join(prefix, target) if prefix else target
        return ListNode(
            items=[
                SymbolNode(name="set"),
                SymbolNode(name=target),
                _rewrite(node.items[2], params, locals_, prefix),
            ]
        )
    rewritten = _rewrite(node, params, locals_, prefix)
    if prefix and isinstance(rewritten, ListNode) and rewritten.items and isinstance(rewritten.items[0], SymbolNode):
        head = rewritten.items[0]
        if head.name not in EXPR_HEADS:
            rewritten = ListNode(
                items=[SymbolNode(name=_join(prefix, head.name)), *rewritten.items[1:]],
                span=rewritten.span,
            )
    return rewritten


def _rewrite(
    node: SigilNode,
    params: dict[str, SigilNode],
    locals_: set[str],
    prefix: str,
) -> SigilNode:
    if isinstance(node, SymbolNode):
        if node.name in params:
            return params[node.name]
        if node.name in locals_:
            return SymbolNode(name=_join(prefix, node.name) if prefix else node.name)
        return node
    if isinstance(node, ListNode):
        return ListNode(items=[_rewrite(item, params, locals_, prefix) for item in node.items], span=node.span)
    return node


def _local_targets(module: ListNode) -> set[str]:
    names: set[str] = set()
    for child in _body(module):
        if _head(child) != "rule":
            continue
        target = _rule_target(child)
        if target:
            names.add(target)
    return names


def _rule_target(rule: ListNode) -> str | None:
    try:
        _pos, keys = keyword_map(rule)
    except SigilError:
        return None
    then = keys.get(":then")
    if isinstance(then, ListNode) and then.items and isinstance(then.items[0], SymbolNode):
        if then.items[0].name == "set" and len(then.items) >= 2 and isinstance(then.items[1], SymbolNode):
            return then.items[1].name
        return then.items[0].name
    if isinstance(then, SymbolNode):
        return then.name
    return None


def _body(module: ListNode) -> list[ListNode]:
    _name, _params, _defaults_node, body = _module_parts(module)
    return body


def _defaults(node: SigilNode | None) -> dict[str, SigilNode]:
    found: dict[str, SigilNode] = {}
    if node is None:
        return found
    if not isinstance(node, ListNode):
        raise SigilError(":defaults must be a list of (name value) pairs")
    for item in node.items:
        if not isinstance(item, ListNode) or len(item.items) != 2 or not isinstance(item.items[0], SymbolNode):
            raise SigilError(":defaults entries must be (name value)")
        found[item.items[0].name] = item.items[1]
    return found


def _form_name(form: ListNode) -> str:
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise SigilError("form is missing a name")
    return form.items[1].name


def _head(form: ListNode) -> str:
    if form.items and isinstance(form.items[0], SymbolNode):
        return form.items[0].name
    return ""


def _join(prefix: str, name: str) -> str:
    if not prefix:
        return name
    if not name:
        return prefix
    return f"{prefix}.{name}"


def _relative(prefix: str, name: str) -> str:
    if prefix and name.startswith(prefix + "."):
        return name[len(prefix) + 1 :]
    return name


def _safe_name(name: str) -> str:
    cleaned = name.replace(" ", "")
    if len(cleaned) > 128:
        cleaned = cleaned[:128]
    return cleaned or "rule"
