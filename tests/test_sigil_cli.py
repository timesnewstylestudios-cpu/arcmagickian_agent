"""CLI and desk actions for Sigil."""

from arcmagickian.cli import main
from arcmagickian.gui.app import Desk
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.workspace import Workspace


def test_cli_parse_write_show_and_proposal(tmp_path, capsys):
    workspace = tmp_path / "ws"
    assert main(["sigil", "parse", "--text", "(sigil cat :is-a animal)"]) == 0
    assert "sigil cat" in capsys.readouterr().out
    assert (
        main(
            [
                "sigil",
                "write",
                "--workspace",
                str(workspace),
                "--agent",
                "research1",
                "--text",
                '(fact (likes cat) :confidence 0.8 :source "notes" :agent research1)',
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["sigil", "show", "--workspace", str(workspace), "--layer", "agents/research1"]) == 0
    assert "likes" in capsys.readouterr().out
    assert (
        main(
            [
                "sigil",
                "write",
                "--workspace",
                str(workspace),
                "--agent",
                "research1",
                "--text",
                "(sigil cat :is-a animal)",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("proposal:")
    proposal_id = out.split(":", 1)[1].strip()
    assert main(["sigil", "proposals", "--workspace", str(workspace)]) == 0
    assert proposal_id in capsys.readouterr().out
    assert main(["sigil", "approve", "--workspace", str(workspace), "--id", proposal_id]) == 0
    assert SymbolStore(Workspace(workspace)).symbols()
    assert main(["sigil", "history", "--workspace", str(workspace)]) == 0
    assert "approve" in capsys.readouterr().out


def test_cli_validate_reports_a_syntax_error(capsys):
    assert main(["sigil", "validate", "--text", "(sigil"]) == 1
    assert "line" in capsys.readouterr().err


def test_desk_sigil_edit_check_and_rollback(tmp_path):
    desk = Desk(Workspace(tmp_path / "ws"))
    assert desk.sigil_check("(sigil cat :is-a animal)") == "ok"
    assert "line" in desk.sigil_check("(sigil")
    first = desk.sigil_save("core", "(sigil cat :is-a animal)\n")
    desk.sigil_save("core", "(sigil cat :is-a animal)\n(sigil dog :is-a animal)\n")
    assert "dog" in desk.sigil_load("core")
    desk.sigil_rollback(first)
    assert "dog" not in desk.sigil_load("core")
    assert desk.sigil_history()
