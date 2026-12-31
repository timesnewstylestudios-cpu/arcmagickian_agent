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
from arcmagickian.sigil.expand import expand_document
from arcmagickian.sigil.expr import (
    ExprError,
    as_bool,
    collect_names,
    eval_expr,
    format_value,
    looks_like_condition,
    memory_from_facts,
    value_node,
)
from arcmagickian.sigil.format import format_node
from arcmagickian.sigil.match import substitute, unify
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.validate import keyword_map
from arcmagickian.workspace import Workspace

_MAX_ROUNDS = 16
_MAX_DERIVED = 400
_MAX_PROOF_DEPTH = 24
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

    rules = _expanded_rules(store)
    return infer_facts(store.facts(), rules)


def infer_facts(facts: list[ListNode], rules: list[ListNode]) -> tuple[list[ListNode], Trace]:
    """Forward-chain pattern rules and numeric expression rules."""

    trace = Trace()
    working = list(facts)
    known = {_fact_key(form) for form in working}
    derived: list[ListNode] = []
    trace.add(f"loaded {len(working)} fact(s) and {len(rules)} rule(s)")
    for round_no in range(1, _MAX_ROUNDS + 1):
        added = 0
        memory = memory_from_facts(working)
        for rule in rules:
            name = _head_name(rule)
            _pos, keys = keyword_map(rule)
            pattern = keys[":when"]
            conclusion = keys[":then"]
            if looks_like_condition(pattern) or _is_set(conclusion):
                produced = _fire_expression(name, pattern, conclusion, memory, round_no, Trace())
                if produced is None:
                    continue
                key = _fact_key(produced)
                if key in known:
                    continue
                if len(derived) >= _MAX_DERIVED:
                    trace.add("stopped: derived fact limit reached")
                    return derived, trace
                known.add(key)
                working.append(produced)
                derived.append(produced)
                added += 1
                memory = memory_from_facts(working)
                if _is_set(conclusion) and isinstance(conclusion.items[1], SymbolNode):
                    trace.add(
                        f"round {round_no}: rule {name} set {conclusion.items[1].name} = "
                        f"{format_node(produced.items[1].items[1])}"
                    )
                else:
                    trace.add(f"round {round_no}: rule {name} concluded {format_node(produced)}")
                continue
            for fact in list(working):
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
                working.append(fact_form)
                derived.append(fact_form)
                added += 1
                trace.add(
                    f"round {round_no}: rule {name} matched {format_node(fact)} "
                    f"and concluded {format_node(fact_form)}"
                )
        if added == 0:
            trace.add(f"stopped after round {round_no}: no new facts")
            break
    else:
        trace.add(f"stopped: round limit {_MAX_ROUNDS} reached")
    return derived, trace


def prove(store: SymbolStore, goal: str) -> tuple[bool, Trace]:
    """Light backward chaining with a cycle guard and an indented proof trace."""

    rules = _expanded_rules(store)
    working = list(store.facts())
    memory = memory_from_facts(working)
    trace = Trace()
    visiting: set[str] = set()
    ok = _prove_name(goal, rules, working, memory, visiting, 0, trace)
    trace.add(f"goal {goal} -> {'proved' if ok else 'not proved'}")
    return ok, trace


def run_agent(
    store: SymbolStore,
    workspace: Workspace,
    name: str,
    *,
    max_steps: int | None = None,
) -> Trace:
    """Sense, think, and act until the stop condition or the step cap."""

    document = expand_document(store.read_layer("core"))
    agent = _find([form for form in document.forms if isinstance(form, ListNode) and _safe_head(form) == "agent"], name)
    if agent is None:
        raise SigilError(f"no agent {name}")
    _pos, keys = keyword_map(agent)
    sense_names = _symbol_list(keys[":sense"])
    act_names = _symbol_list(keys[":act"])
    cap = int(keys[":max-steps"].value) if ":max-steps" in keys else 16
    if max_steps is not None:
        cap = min(cap, max_steps)
    rules = [form for form in document.forms if isinstance(form, ListNode) and _safe_head(form) == "rule"]
    facts = list(store.facts())
    memory = memory_from_facts(facts)
    trace = Trace()
    trace.add(f"agent {name} sense-act loop, max {cap} step(s)")
    env = _ToyEnv(memory)
    for step in range(cap):
        env.sense(step, memory, sense_names)
        step_facts = _facts_from_memory(memory, agent="reactive")
        derived, think = infer_facts(step_facts, rules)
        for line in think.lines:
            trace.add(f"step {step}: {line}")
        memory.update(memory_from_facts(derived))
        actions = {item: memory.get(item) for item in act_names}
        trace.add(
            f"step {step}: sense "
            + ", ".join(f"{item}={format_value(memory[item])}" for item in sense_names if item in memory)
            + " act "
            + ", ".join(f"{item}={format_value(actions[item])}" for item in act_names if actions[item] is not None)
        )
        stop = False
        if ":stop-when" in keys:
            try:
                stop = as_bool(eval_expr(keys[":stop-when"], memory))
            except ExprError:
                stop = False
        if env.act(memory, actions) or stop:
            trace.add(f"agent {name} stopped at step {step}")
            return trace
    trace.add(f"agent {name} reached the step cap")
    return trace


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
    if any(_goal_name(form) == name for form in _goals(store)):
        _ok, trace = prove(store, name)
        return trace
    _derived, trace = infer(store)
    trace.add(f"no will, ritual, or goal named {name}")
    return trace


def _expanded_rules(store: SymbolStore) -> list[ListNode]:
    document = expand_document(store.read_layer("core"))
    found: list[ListNode] = []
    for form in document.forms:
        if isinstance(form, ListNode) and _safe_head(form) == "rule":
            found.append(form)
    return found


def _goals(store: SymbolStore) -> list[ListNode]:
    found: list[ListNode] = []
    for form in store.read_layer("core").forms:
        if isinstance(form, ListNode) and _safe_head(form) == "goal":
            found.append(form)
    return found


def _goal_name(form: ListNode) -> str:
    positional, _keys = keyword_map(form)
    node = positional[0]
    if isinstance(node, SymbolNode):
        return node.name
    return format_node(node)


def _safe_head(form: ListNode) -> str:
    if form.items and isinstance(form.items[0], SymbolNode):
        return form.items[0].name
    return ""


def _is_set(node: SigilNode) -> bool:
    return isinstance(node, ListNode) and bool(node.items) and isinstance(node.items[0], SymbolNode) and node.items[0].name == "set"


def _fire_expression(
    name: str,
    pattern: SigilNode,
    conclusion: SigilNode,
    memory: dict,
    round_no: int,
    trace: Trace,
) -> ListNode | None:
    try:
        if looks_like_condition(pattern):
            if not as_bool(eval_expr(pattern, memory)):
                return None
        elif isinstance(pattern, SymbolNode):
            if pattern.name not in memory or not as_bool(memory[pattern.name]):
                return None
        else:
            return None
        if _is_set(conclusion):
            target = conclusion.items[1]
            if not isinstance(target, SymbolNode) or len(conclusion.items) != 3:
                raise SigilError("set needs a name and a value")
            value = eval_expr(conclusion.items[2], memory)
            fact_form = _as_fact(
                ListNode(items=[target, value_node(value)]),
                rule_name=name,
            )
            trace.add(
                f"round {round_no}: rule {name} set {target.name} = {format_value(value)}"
            )
            return fact_form
        fact_form = _as_fact(conclusion, rule_name=name)
        trace.add(f"round {round_no}: rule {name} concluded {format_node(fact_form)}")
        return fact_form
    except ExprError:
        return None


def _prove_name(
    goal: str,
    rules: list[ListNode],
    facts: list[ListNode],
    memory: dict,
    visiting: set[str],
    depth: int,
    trace: Trace,
) -> bool:
    indent = "  " * depth
    if goal in memory:
        value = memory[goal]
        trace.add(f"{indent}known: {goal} = {format_value(value)}")
        return as_bool(value) if isinstance(value, bool) else True
    if _any_named_fact(facts, goal):
        trace.add(f"{indent}known fact: {goal}")
        return True
    if depth > _MAX_PROOF_DEPTH:
        trace.add(f"{indent}stopped: proof depth limit")
        return False
    if goal in visiting:
        trace.add(f"{indent}cycle at {goal}")
        return False
    visiting.add(goal)
    for rule in rules:
        target = _rule_goal(rule)
        if target != goal:
            continue
        _pos, keys = keyword_map(rule)
        deps = collect_names(keys[":when"]) | collect_names(keys[":then"])
        deps.discard(goal)
        for dep in sorted(deps):
            if dep not in memory:
                _prove_name(dep, rules, facts, memory, visiting, depth + 1, trace)
        produced = _fire_expression(
            _head_name(rule),
            keys[":when"],
            keys[":then"],
            memory,
            depth,
            Trace(),
        )
        if produced is None and not looks_like_condition(keys[":when"]):
            if _match_goal_pattern(keys[":when"], facts):
                produced = _as_fact(keys[":then"], rule_name=_head_name(rule))
        if produced is None:
            continue
        facts.append(produced)
        memory.update(memory_from_facts([produced]))
        trace.add(f"{indent}proved {goal} via rule [{_head_name(rule)}]")
        visiting.discard(goal)
        return True
    visiting.discard(goal)
    trace.add(f"{indent}failed to prove {goal}")
    return False


def _rule_goal(rule: ListNode) -> str | None:
    _pos, keys = keyword_map(rule)
    then = keys[":then"]
    if _is_set(then) and isinstance(then.items[1], SymbolNode):
        return then.items[1].name
    if isinstance(then, ListNode) and then.items and isinstance(then.items[0], SymbolNode):
        return then.items[0].name
    if isinstance(then, SymbolNode):
        return then.name
    return None


def _any_named_fact(facts: list[ListNode], name: str) -> bool:
    for fact in facts:
        positional, _keys = keyword_map(fact)
        if positional and isinstance(positional[0], ListNode) and positional[0].items:
            head = positional[0].items[0]
            if isinstance(head, SymbolNode) and head.name == name:
                return True
        if positional and isinstance(positional[0], SymbolNode) and positional[0].name == name:
            return True
    return False


def _match_goal_pattern(pattern: SigilNode, facts: list[ListNode]) -> bool:
    for fact in facts:
        if _match_fact(pattern, fact) is not None:
            return True
    return False


def _symbol_list(node: SigilNode) -> list[str]:
    if not isinstance(node, ListNode):
        return []
    names = []
    for item in node.items:
        if isinstance(item, SymbolNode):
            names.append(item.name)
    return names


def _facts_from_memory(memory: dict, *, agent: str) -> list[ListNode]:
    facts: list[ListNode] = []
    for name, value in memory.items():
        facts.append(
            _as_fact(ListNode(items=[SymbolNode(name=name), value_node(value)]), rule_name=agent)
        )
    return facts


class _ToyEnv:
    """Tiny sense-act world used when zero-deg and pole-deg are present."""

    def __init__(self, memory: dict) -> None:
        self.active = "zero-deg" in memory and "pole-deg" in memory

    def sense(self, step: int, memory: dict, names: list[str]) -> None:
        memory["step"] = step
        if "step" not in names:
            names.append("step")

    def act(self, memory: dict, actions: dict) -> bool:
        if not self.active:
            return bool(memory.get("act-accept"))
        delta = actions.get("act-delta-zero", 0) or 0
        try:
            memory["zero-deg"] = memory.get("zero-deg", 0) + delta
        except TypeError:
            pass
        return bool(actions.get("act-accept"))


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
