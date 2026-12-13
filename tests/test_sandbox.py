import os

import pytest

from arcmagickian.errors import SandboxError
from arcmagickian.models import ToolCall
from arcmagickian.tools import execute_tool
from arcmagickian.workspace import Workspace


def _link(src, dst):
    try:
        os.symlink(src, dst)
    except OSError:
        pytest.skip("symlinks are not available")


def test_read_write_round_trip_and_idempotent_save(tmp_path):
    ws = Workspace(tmp_path / "ws")
    saved = ws.write_text("notes/a.txt", "hello")
    assert saved == "notes/a.txt"
    assert ws.read_text("notes/a.txt") == "hello"
    again = ws.write_text("notes/a.txt", "hello")
    assert again == "notes/a.txt"
    with pytest.raises(SandboxError, match="overwrite"):
        ws.write_text("notes/a.txt", "changed")
    assert ws.write_text("notes/a.txt", "changed", overwrite=True) == "notes/a.txt"
    assert ws.read_text("notes/a.txt") == "changed"


def test_dry_run_does_not_create(tmp_path):
    ws = Workspace(tmp_path / "ws")
    rel = ws.write_text("notes/new.txt", "x", dry_run=True)
    assert rel == "notes/new.txt"
    assert not (ws.root / "notes" / "new.txt").exists()


def test_rejects_traversal_absolute_null_and_private(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden")
    ws = Workspace(tmp_path / "ws")
    for path in ("../secret.txt", "notes/../../secret.txt", "/etc/passwd", str(secret), "a\x00b", ".arcmagickian/cache/x"):
        with pytest.raises(SandboxError):
            ws.read_text(path)
        with pytest.raises(SandboxError):
            ws.write_text(path, "nope")


def test_symlink_escape_is_rejected_and_internal_symlink_is_readable(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden")
    ws = Workspace(tmp_path / "ws")
    ws.write_text("inside.txt", "safe")
    _link(secret, ws.root / "leak.txt")
    with pytest.raises(SandboxError, match="symlink"):
        ws.read_text("leak.txt")
    _link(tmp_path, ws.root / "outdir")
    with pytest.raises(SandboxError, match="symlink"):
        ws.read_text("outdir/secret.txt")
    _link(ws.root / "inside.txt", ws.root / "alias.txt")
    assert ws.read_text("alias.txt") == "safe"


def test_list_files_skips_private_dir_and_escaping_links(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden")
    ws = Workspace(tmp_path / "ws")
    ws.write_text("notes/a.txt", "a")
    private = ws.private_path("cache", "x.json")
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_text("{}", encoding="utf-8")
    _link(secret, ws.root / "leak.txt")
    listed = ws.list_files(".")
    assert "notes/a.txt" in listed
    assert all(not item.startswith(".arcmagickian") for item in listed)
    assert "leak.txt" not in listed


def test_tool_call_cannot_escape(tmp_path):
    ws = Workspace(tmp_path / "ws")
    result = execute_tool(
        ws,
        ToolCall(id="c1", name="file.read", arguments={"path": "../secret.txt"}),
    )
    assert result.ok is False
    assert result.error
    saved = execute_tool(
        ws,
        ToolCall(id="c2", name="file.save", arguments={"path": "ok.txt", "content": "hi"}),
    )
    assert saved.ok is True
    assert (ws.root / "ok.txt").read_text(encoding="utf-8") == "hi"
    blocked = execute_tool(
        ws,
        ToolCall(id="c3", name="file.save", arguments={"path": "/tmp/evil.txt", "content": "x"}),
    )
    assert blocked.ok is False
