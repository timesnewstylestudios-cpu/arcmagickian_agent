"""Saved jobs survive a restart and notice a new file once."""

import pytest

from arcmagickian.cli import main
from arcmagickian.errors import ValidationFailure
from arcmagickian.jobs import JobSpec, load_jobs, run_due, upsert_job
from arcmagickian.workspace import Workspace


def test_jobs_persist_and_watch_a_folder_once(tmp_path, capsys):
    root = tmp_path / "ws"
    workspace = Workspace(root)
    workspace.write_text("notes/a.txt", "hello")
    assert (
        main(
            [
                "jobs",
                "add",
                "--workspace",
                str(root),
                "--id",
                "inbox",
                "--kind",
                "watch_folder",
                "--path",
                "notes",
            ]
        )
        == 0
    )
    assert load_jobs(Workspace(root))[0].id == "inbox"
    assert run_due(workspace) == ["inbox"]
    assert run_due(workspace) == []
    workspace.write_text("notes/b.txt", "more")
    assert run_due(workspace) == ["inbox"]
    try:
        upsert_job(workspace, JobSpec(id="bad", kind="watch_folder", path="../secret"))
    except ValidationFailure:
        pass
    else:
        raise AssertionError("path escaped")
    capsys.readouterr()


def test_url_job_requires_http(tmp_path):
    with pytest.raises(ValidationFailure):
        upsert_job(Workspace(tmp_path / "ws"), JobSpec(id="u", kind="watch_url", url="ftp://x"))
