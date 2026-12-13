import json

import pytest

from arcmagickian.cli import main
from arcmagickian.workspace import Workspace


def test_help_lists_examples(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["scrape", "--help"])
    assert exc.value.code == 0
    assert "Examples:" in capsys.readouterr().out


def test_missing_flag_includes_example(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["scrape", "--url", "https://example.com"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Example:" in err
    assert "--workspace" in err


def test_cpu_json(capsys, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "python")
    from arcmagickian.numeric import reset

    reset()
    assert main(["cpu", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "python"
    assert payload["native_ml"] is False


def test_config_check_stdin_and_reject(capsys, tmp_path, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO('{"name":"research1","role":"research","workspace":"./ws"}\n'))
    assert main(["config", "check", "--stdin"]) == 0
    out = capsys.readouterr().out
    assert "research1" in out
    assert "ok: research1" in out

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO('{"name":"bad name","role":"research","workspace":"./ws"}'),
    )
    assert main(["config", "check", "--stdin"]) == 2
    assert "invalid agent config" in capsys.readouterr().err

    missing = tmp_path / "nope.json"
    assert main(["config", "check", "--file", str(missing)]) == 2


def test_file_save_read_and_traversal(capsys, tmp_path):
    ws = tmp_path / "ws"
    assert (
        main(
            [
                "file",
                "save",
                "--workspace",
                str(ws),
                "--path",
                "notes/a.txt",
                "--text",
                "hello",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["file", "read", "--workspace", str(ws), "--path", "notes/a.txt"]) == 0
    assert capsys.readouterr().out == "hello"
    # Same bytes again are a no-op success.
    assert (
        main(
            [
                "file",
                "save",
                "--workspace",
                str(ws),
                "--path",
                "notes/a.txt",
                "--text",
                "hello",
            ]
        )
        == 0
    )
    assert main(["file", "read", "--workspace", str(ws), "--path", "../secret"]) == 2
    assert "path traversal" in capsys.readouterr().err
    assert (
        main(
            [
                "file",
                "save",
                "--workspace",
                str(ws),
                "--path",
                "notes/b.txt",
                "--text",
                "x",
                "--dry-run",
            ]
        )
        == 0
    )
    assert not (Workspace(ws).root / "notes" / "b.txt").exists()
