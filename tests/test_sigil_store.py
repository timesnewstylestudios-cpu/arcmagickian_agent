"""Versioned Sigil store, diffs, rollback, and proposal approval."""

import pytest

from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.workspace import Workspace


def _store(tmp_path) -> SymbolStore:
    return SymbolStore(Workspace(tmp_path / "ws"))


def test_layers_history_diff_and_rollback(tmp_path):
    store = _store(tmp_path)
    store.ensure()
    core = parse("(sigil cat :is-a animal)\n")
    first = store.write_layer("core", core, author="user", message="add cat")
    fact = parse('(fact (likes cat) :confidence 0.8 :source "notes" :agent research1)\n').forms[0]
    second = store.append("agents/research1", fact, author="research1", message="note")
    assert store.symbols()
    assert store.facts(agent="research1", min_confidence=0.5)
    assert store.facts(source="missing") == []
    history = store.history()
    assert [row["version"] for row in history][-2:] == [first, second]
    assert history[-1]["author"] == "research1"
    diff = store.diff(first, second)
    assert "likes" in diff
    store.rollback(first)
    assert store.facts(agent="research1") == []
    assert store.symbols()
    # The approved symbol file stays inside the private jail.
    private = store.workspace.private_path("sigil", "core.sigil")
    assert private.is_file()
    with pytest.raises(Exception):
        store.workspace.read_text(".arcmagickian/sigil/core.sigil")


def test_approve_promotes_and_reject_drops(tmp_path):
    store = _store(tmp_path)
    proposal = parse(
        '(propose (sigil kitten :is-a cat) :evidence (0.9) :by research1 :reason "seen" :id p1)\n'
    ).forms[0]
    store.append("proposals", proposal, author="research1", message="propose kitten")
    assert len(store.proposals()) == 1
    store.approve("p1")
    assert store.proposals() == []
    names = []
    for form in store.symbols():
        names.append(form.items[1].name)
    assert "kitten" in names
    other = parse(
        '(propose (correspond "chaton" kitten :lang fr) :by research1 :reason "french" :id p2)\n'
    ).forms[0]
    store.append("proposals", other, author="research1", message="propose correspond")
    store.reject("p2")
    assert store.proposals() == []
    assert store.correspondences(lang="fr") == []


def test_agent_layer_rejects_shared_forms(tmp_path):
    store = _store(tmp_path)
    document = parse("(sigil cat :is-a animal)\n")
    with pytest.raises(SigilError, match="cannot store"):
        store.write_layer("agents/research1", document, author="research1", message="no")
    with pytest.raises(SigilError, match="agent name"):
        store.read_layer("agents/../core")
