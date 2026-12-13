import pytest
from pydantic import ValidationError

from arcmagickian.errors import ValidationFailure
from arcmagickian.models import (
    ROLE_FOR_KIND,
    AgentConfig,
    AgentRole,
    AnnounceBody,
    FileReadRequest,
    FileSaveRequest,
    ScrapeDocument,
    TaskKind,
    TaskResult,
    TaskSpec,
    ToolCall,
    ToolResultModel,
    WireMessage,
    dump_wire,
    load_wire,
)


def test_agent_config_round_trip():
    config = AgentConfig(name="research1", role=AgentRole.research, workspace="./ws")
    again = AgentConfig.model_validate_json(config.model_dump_json())
    assert again.role is AgentRole.research
    assert again.backend == "auto"
    assert again.scrape_interval_seconds == 1.0


def test_agent_config_rejects_unknown_fields_and_bad_names():
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(
            {"name": "research1", "role": "research", "workspace": "./ws", "extra": 1}
        )
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({"name": "../x", "role": "research", "workspace": "./ws"})
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({"name": "ok", "role": "wizard", "workspace": "./ws"})


def test_task_and_result_models():
    task = TaskSpec(id="job1", kind=TaskKind.research, url="https://example.com")
    result = TaskResult(id="job1", ok=True, agent="research1", summary="done", suggestions=["keep"])
    assert ROLE_FOR_KIND[task.kind] is AgentRole.research
    assert result.suggestions == ["keep"]


def test_wire_round_trip_and_kind_check():
    message = WireMessage(
        msg_id="m1",
        sender="coord",
        recipient="research1",
        kind="task",
        task=TaskSpec(id="job1", kind="code_review", path="src/app.py"),
    )
    raw = dump_wire(message)
    loaded = load_wire(raw)
    assert loaded.task is not None
    assert loaded.task.kind is TaskKind.code_review
    with pytest.raises(ValidationError):
        WireMessage(msg_id="m2", sender="coord", kind="task")
    with pytest.raises(ValidationError):
        WireMessage.model_validate(
            {
                "msg_id": "m3",
                "sender": "coord",
                "kind": "ping",
                "nope": True,
            }
        )


def test_wire_size_cap_and_garbage():
    with pytest.raises(ValidationFailure):
        load_wire(b"{" + b"x" * 300_000)
    with pytest.raises(ValidationFailure):
        load_wire(b"not-json")
    with pytest.raises(ValidationFailure):
        load_wire("string")  # type: ignore[arg-type]


def test_announce_pack_limit():
    body = AnnounceBody(name="sorter1", role=AgentRole.sorter)
    raw = body.pack()
    assert AnnounceBody.unpack(raw).role is AgentRole.sorter
    with pytest.raises(ValidationFailure):
        AnnounceBody.unpack(b"x" * 500)
    with pytest.raises(ValidationFailure):
        AnnounceBody.unpack(None)


def test_tool_models():
    call = ToolCall(id="c1", name="file.read", arguments={"path": "notes/a.txt"})
    assert FileReadRequest.model_validate(call.arguments).path == "notes/a.txt"
    save = FileSaveRequest(path="notes/a.txt", content="hi")
    assert save.overwrite is False
    result = ToolResultModel(call_id="c1", ok=True, saved_path="notes/a.txt")
    assert result.ok
    doc = ScrapeDocument(url="https://example.com", final_url="https://example.com", status_code=200)
    assert doc.from_cache is False
    with pytest.raises(ValidationError):
        ToolCall(id="c2", name="shell.exec", arguments={})
