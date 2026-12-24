"""Unification, inference traces, wills, and rituals."""

from arcmagickian.sigil.engine import check_done, infer, run_ritual, run_will
from arcmagickian.sigil.match import unify
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.workspace import Workspace


def _ready(tmp_path) -> tuple[SymbolStore, Workspace]:
    workspace = Workspace(tmp_path / "ws")
    store = SymbolStore(workspace)
    core = parse(
        """
        (sigil cat :is-a animal)
        (fact (likes cat) :confidence 0.9 :source "notes" :agent user)
        (rule warm :when (likes ?x) :then (seeks-sun ?x))
        (will rest-cat :seek (seeks-sun cat) :done-when (file-exists "notes/done.txt"))
        (ritual mark-done (research :text "Cats sleep in the sun."))
        """
    )
    store.write_layer("core", core, author="user", message="seed")
    return store, workspace


def test_unify_binds_variables():
    pattern = parse("(likes ?x)").forms[0]
    value = parse("(likes cat)").forms[0]
    bindings = unify(pattern, value)
    assert bindings is not None
    assert bindings["x"].name == "cat"
    assert unify(pattern, parse("(hates cat)").forms[0]) is None


def test_infer_explains_the_derived_fact(tmp_path):
    store, _workspace = _ready(tmp_path)
    derived, trace = infer(store)
    assert derived
    text = trace.text()
    assert "rule warm" in text
    assert "seeks-sun" in text


def test_ritual_dry_run_and_will_trace(tmp_path):
    store, workspace = _ready(tmp_path)
    dry = run_ritual(store, workspace, "mark-done", dry_run=True)
    assert "dry-run" in dry.text()
    assert not (workspace.root / "notes").exists()
    trace = run_will(store, workspace, "rest-cat", dry_run=True)
    assert "will rest-cat" in trace.text()
    assert check_done(store, workspace, parse('(file-exists "notes/done.txt")').forms[0]) is False


def test_native_unify_matches_python_when_built(monkeypatch):
    pattern = parse("(likes ?x ?x)").forms[0]
    value = parse("(likes cat cat)").forms[0]
    monkeypatch.setenv("ARCMAGICKIAN_DISABLE_CYTHON", "1")
    # Force the loader to notice the flag on the next call.
    import arcmagickian.sigil.match as match

    match._native_state = None
    python_bindings = unify(pattern, value)
    monkeypatch.delenv("ARCMAGICKIAN_DISABLE_CYTHON", raising=False)
    match._native_state = None
    again = unify(pattern, value)
    assert python_bindings is not None and again is not None
    assert python_bindings["x"] == again["x"]
