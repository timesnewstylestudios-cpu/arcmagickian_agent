"""Forward chaining, will checks, and ritual execution with an explanation trace."""

from __future__ import annotations

from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.sigil.ast import (
    KeywordNode,
    ListNode,
    NumberNode,
    SigilNode,
    StringNode,
    SymbolNode,
)
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_node
from arcmagickian.sigil.match import substitute, unify
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.validate import keyword_map
from arcmagickian.workspace import Workspace

_MAX_ROUNDS = 8
_MAX_DERIVED = 200
_STEP_KINDS = {item.value for item in TaskKind}


class Trace:
    """Human-readable steps from one inference, plan, or ritual."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str) -> None:
        if len(self.lines) < 400:
            self.lines.append(text)

    def text(self) -> str:
        return "\n".join(self.lines) + ("\n" if self.lines else "")


def infer(store: SymbolStore) -> tuple[list[ListNode], Trace]:
    """Derive facts by matching rules against known facts."""

    trace = Trace()
    facts = list(store.facts())
    known = {_fact_key(form) for form in facts}
    derived: list[ListNode] = []
    rules = store.rules()
    trace.add(f"loaded {len(facts)} fact(s) and {len(rules)} rule(s)")
    for round_no in range(1, _MAX_ROUNDS + 1):
        added = 0
        for rule in rules:
            name = _head_name(rule)
            _pos, keys = keyword_map(rule)
            pattern = keys[":when"]
            conclusion = keys[":then"]
            for fact in list(facts):
                bindings = _match_fact(pattern, fact)
                if bindings is None:
                    continue
                built = substitute(conclusion, bindings)
                fact_form = _as_fact(built, rule_name=name)
                key = _fact_key(fact_form)
                if key in known:
                    continue
                if len(derived) >= _MAX_DERIVED:
                    trace.add("stopped: derived fact limit reached")
                    return derived, trace
                known.add(key)
                facts.append(fact_form)
                derived.append(fact_form)
                added += 1
                trace.add(
                    f"round {round_no}: rule {name} matched {format_node(fact)} "
                    f"and concluded {format_node(fact_form)}"
                )
        if added == 0:
            trace.add(f"stopped after round {round_no}: no new facts")
            break
    return derived, trace


def check_done(store: SymbolStore, workspace: Workspace, expr: SigilNode, trace: Trace | None = None) -> bool:
    """Evaluate a ``:done-when`` expression against the store and workspace."""

    note = trace if trace is not None else Trace()
    if isinstance(expr, ListNode) and expr.items and isinstance(expr.items[0], SymbolNode):
        head = expr.items[0].name
        if head == "and":
            ok = all(check_done(store, workspace, item, note) for item in expr.items[1:])
            note.add(f"and -> {str(ok).lower()}")
            return ok
        if head == "or":
            ok = any(check_done(store, workspace, item, note) for item in expr.items[1:])
            note.add(f"or -> {str(ok).lower()}")
            return ok
        if head == "not" and len(expr.items) == 2:
            ok = not check_done(store, workspace, expr.items[1], note)
            note.add(f"not -> {str(ok).lower()}")
            return ok
        if head == "file-exists" and len(expr.items) == 2 and isinstance(expr.items[1], StringNode):
            path = expr.items[1].value
            try:
                ok = workspace.resolve(path).is_file()
            except Exception:
                ok = False
            note.add(f"file-exists {path} -> {str(ok).lower()}")
            return ok
        if head == "symbol-exists" and len(expr.items) == 2 and isinstance(expr.items[1], SymbolNode):
            name = expr.items[1].name
            ok = any(_symbol_name(form) == name for form in store.symbols())
            note.add(f"symbol-exists {name} -> {str(ok).lower()}")
            return ok
        if head == "fact-exists" and len(expr.items) == 2:
            ok = _any_fact(store, expr.items[1])
            note.add(f"fact-exists {format_node(expr.items[1])} -> {str(ok).lower()}")
            return ok
    ok = _any_fact(store, expr)
    note.add(f"fact {format_node(expr)} -> {str(ok).lower()}")
    return ok


def plan_will(store: SymbolStore, name: str) -> tuple[ListNode | None, Trace]:
    will = _find(store.wills(), name)
    if will is None:
        raise SigilError(f"no will {name}")
    trace = Trace()
    _pos, keys = keyword_map(will)
    trace.add(f"will {name} seeks {format_node(keys[':seek'])}")
    ritual = _choose_ritual(store, keys[":seek"])
    if ritual is None:
        trace.add("no ritual matches this will")
        return None, trace
    trace.add(f"plan uses ritual {_head_name(ritual)}")
    for step in _steps(ritual):
        trace.add(f"step {format_node(step)}")
    return ritual, trace


def run_ritual(
    store: SymbolStore,
    workspace: Workspace,
    name: str,
    *,
    agent: str = "sigil",
    dry_run: bool = False,
) -> Trace:
    ritual = _find(store.rituals(), name)
    if ritual is None:
        raise SigilError(f"no ritual {name}")
    trace = Trace()
    trace.add(f"ritual {name}" + (" (dry-run)" if dry_run else ""))
    previous = ""
    for index, step in enumerate(_steps(ritual), start=1):
        spec = _step_spec(step, index, previous)
        trace.add(f"step {index}: {spec.kind.value}")
        if dry_run:
            trace.add("dry-run: specialist was not called")
            previous = spec.text or previous
            continue
        from arcmagickian.agents.tasks import run_task

        result = run_task(workspace, spec, agent=agent)
        if not result.ok:
            trace.add(f"step {index} failed: {result.error}")
            return trace
        trace.add(f"step {index} ok: {result.summary}")
        previous = result.summary
    return trace


def run_will(
    store: SymbolStore,
    workspace: Workspace,
    name: str,
    *,
    agent: str = "sigil",
    dry_run: bool = False,
) -> Trace:
    will = _find(store.wills(), name)
    if will is None:
        raise SigilError(f"no will {name}")
    _derived, trace = infer(store)
    for line in trace.lines:
        pass
    combined = Trace()
    for line in trace.lines:
        combined.add(line)
    _pos, keys = keyword_map(will)
    if check_done(store, workspace, keys[":done-when"], combined):
        combined.add(f"will {name} is already done")
        return combined
    ritual, plan = plan_will(store, name)
    for line in plan.lines:
        combined.add(line)
    if ritual is None:
        return combined
    ran = run_ritual(store, workspace, _head_name(ritual), agent=agent, dry_run=dry_run)
    for line in ran.lines:
        combined.add(line)
    if dry_run:
        combined.add("dry-run: completion was not rechecked")
        return combined
    done = check_done(store, workspace, keys[":done-when"], combined)
    combined.add(f"will {name} done -> {str(done).lower()}")
    return combined


def explain(store: SymbolStore, workspace: Workspace, name: str) -> Trace:
    """Explain a will or a ritual without running specialists."""

    if _find(store.wills(), name) is not None:
        return run_will(store, workspace, name, dry_run=True)
    if _find(store.rituals(), name) is not None:
        return run_ritual(store, workspace, name, dry_run=True)
    _derived, trace = infer(store)
    trace.add(f"no will or ritual named {name}")
    return trace


def _match_fact(pattern: SigilNode, fact: ListNode) -> dict[str, SigilNode] | None:
    positional, _keys = keyword_map(fact)
    if len(positional) == 1:
        head = positional[0]
    else:
        head = ListNode(items=positional)
    direct = unify(pattern, head)
    if direct is not None:
        return direct
    return unify(pattern, fact)


def _as_fact(node: SigilNode, *, rule_name: str) -> ListNode:
    if isinstance(node, ListNode) and node.items and isinstance(node.items[0], SymbolNode) and node.items[0].name == "fact":
        return node
    head = node
    return ListNode(
        items=[
            SymbolNode(name="fact"),
            head,
            KeywordNode(name="confidence"),
            NumberNode(value=0.5),
            KeywordNode(name="source"),
            StringNode(value=f"rule:{rule_name}"),
            KeywordNode(name="agent"),
            SymbolNode(name="interpreter"),
        ]
    )


def _fact_key(form: ListNode) -> str:
    positional, _keys = keyword_map(form)
    return " ".join(format_node(item) for item in positional)


def _any_fact(store: SymbolStore, pattern: SigilNode) -> bool:
    for fact in store.facts():
        if _match_fact(pattern, fact) is not None:
            return True
    return False


def _choose_ritual(store: SymbolStore, seek: SigilNode) -> ListNode | None:
    rituals = store.rituals()
    if not rituals:
        return None
    needle = format_node(seek)
    for ritual in rituals:
        text = format_node(ritual)
        if any(part and part in text for part in needle.replace("(", " ").replace(")", " ").split()):
            return ritual
    return rituals[0]


def _steps(ritual: ListNode) -> list[ListNode]:
    steps: list[ListNode] = []
    for item in ritual.items[2:]:
        if isinstance(item, ListNode):
            steps.append(item)
    return steps


def _step_spec(step: ListNode, index: int, previous: str) -> TaskSpec:
    if not step.items or not isinstance(step.items[0], SymbolNode):
        raise SigilError("ritual step must start with an action")
    kind_name = step.items[0].name
    if kind_name not in _STEP_KINDS:
        raise SigilError(f"ritual step {kind_name} is not a specialist action")
    fields: dict[str, SigilNode] = {}
    items = step.items[1:]
    cursor = 0
    while cursor < len(items):
        item = items[cursor]
        if not isinstance(item, KeywordNode) or cursor + 1 >= len(items):
            raise SigilError("ritual step keywords need values")
        fields[item.name] = items[cursor + 1]
        cursor += 2
    text = _optional_text(fields.get("text")) or (previous or None)
    path = _optional_text(fields.get("path"))
    url = _optional_text(fields.get("url"))
    apply = False
    if "apply" in fields and isinstance(fields["apply"], SymbolNode):
        apply = fields["apply"].name == "true"
    wanted: list[str] = []
    raw_fields = fields.get("fields")
    if isinstance(raw_fields, ListNode):
        for item in raw_fields.items:
            if isinstance(item, (SymbolNode, StringNode)):
                wanted.append(item.name if isinstance(item, SymbolNode) else item.value)
    return TaskSpec(
        id=f"sigil-{index}",
        kind=TaskKind(kind_name),
        text=text,
        path=path,
        url=url,
        fields=wanted,
        apply=apply,
    )


def _optional_text(node: SigilNode | None) -> str | None:
    if isinstance(node, StringNode):
        return node.value
    if isinstance(node, SymbolNode):
        return node.name
    return None


def _find(forms: list[ListNode], name: str) -> ListNode | None:
    for form in forms:
        if _head_name(form) == name:
            return form
    return None


def _head_name(form: ListNode) -> str:
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise SigilError("form is missing a name")
    return form.items[1].name


def _symbol_name(form: ListNode) -> str:
    return _head_name(form)
