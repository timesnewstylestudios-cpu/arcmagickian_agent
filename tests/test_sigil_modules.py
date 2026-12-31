"""OpenSCAD-style modules, expressions, proofs, and the sense-act loop."""

from pathlib import Path

from arcmagickian.sigil.engine import infer, prove, run_agent
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.expand import expand_document
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.validate import validate_source
from arcmagickian.workspace import Workspace

EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "arcmagickian" / "data" / "sigil"


def test_existing_sample_still_validates():
    validate_source("(sigil cat :is-a animal)\n(rule warm :when (likes ?x) :then (seeks-sun ?x))\n")


def test_module_alias_keeps_instances_apart():
    document = validate_source((EXAMPLES / "number_profile.sigil").read_text(encoding="utf-8"))
    expanded = expand_document(document)
    names = [form.items[1].name for form in expanded.forms if form.items[0].name == "rule"]
    assert "div2.divides" in names
    assert "div7.divides" in names
    assert "range.in-range" in names


def test_forward_and_backward_number_profile(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    store = SymbolStore(workspace)
    document = validate_source((EXAMPLES / "number_profile.sigil").read_text(encoding="utf-8"))
    store.write_layer("core", document, author="user", message="seed")
    derived, trace = infer(store)
    text = trace.text()
    assert "special-even-triangular" in text
    assert any("special-even-triangular" in str(item) for item in derived)
    ok, proof = prove(store, "special-even-triangular")
    assert ok
    assert "proved special-even-triangular" in proof.text()
    assert "via rule" in proof.text()


def test_reactive_balance_stops_when_equal(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    store = SymbolStore(workspace)
    document = validate_source((EXAMPLES / "reactive_balance.sigil").read_text(encoding="utf-8"))
    store.write_layer("core", document, author="user", message="seed")
    trace = run_agent(store, workspace, "balancer")
    text = trace.text()
    assert "stopped at step 3" in text
    assert "act-accept=true" in text


def test_module_errors_name_the_problem():
    try:
        validate_source("(module broken (x) (fact x))")
    except SigilError as exc:
        assert "rule and use" in str(exc)
    else:
        raise AssertionError("expected a module body error")
