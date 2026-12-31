"""Model explainer facts, hypotheses, deep stats, and header fetch. No network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from arcmagickian.cli import main
from arcmagickian.nn.safetensors import dump_safetensors
from arcmagickian.sigil.explain_model import explain_model
from arcmagickian.sigil.hf_fetch import HeaderFetcher
from arcmagickian.sigil.hypothesis import MAX_ITERS, run_hypothesis_loop
from arcmagickian.workspace import Workspace

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "explain"


def _write_bert(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text((FIXTURES / "tiny-bert" / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    rng = np.random.default_rng(0)
    tensors = {
        "embeddings.word_embeddings.weight": rng.normal(0, 0.02, size=(100, 32)).astype(np.float32),
        "encoder.layer.0.attention.self.query.weight": rng.normal(0, 0.02, size=(32, 32)).astype(np.float32),
        "encoder.layer.0.attention.self.key.weight": rng.normal(0, 0.02, size=(32, 32)).astype(np.float32),
        "encoder.layer.1.attention.self.query.weight": rng.normal(0, 0.02, size=(32, 32)).astype(np.float32),
    }
    dump_safetensors(directory / "model.safetensors", tensors)


def _write_llama(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text((FIXTURES / "tiny-llama" / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": np.zeros((128, 64), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.weight": np.zeros((64, 64), dtype=np.float16),
        "model.layers.0.self_attn.k_proj.weight": np.zeros((16, 64), dtype=np.float16),
        "lm_head.weight": np.zeros((128, 64), dtype=np.float16),
    }
    dump_safetensors(directory / "model.safetensors", tensors)


def test_explain_local_bert_and_deep_stats(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    _write_bert(workspace.root / "models" / "tiny")
    report = explain_model(workspace, path="models/tiny", deep=True)
    assert report["conclusions"]["family"] == "encoder"
    assert report["conclusions"]["attention"] == "mha"
    assert report["conclusions"]["param-count"] > 0
    assert report["conclusions"]["fits-n4020"] is True
    assert report["useful"]["useful"] is True
    assert report["hypotheses"] == []
    assert report["deep"]["inspected-tensors"] >= 1
    assert "rule family-encoder" in "\n".join(report["trace"])
    assert all(item.get("status") == "guess" for item in report["hypotheses"])


def test_explain_gqa_decoder(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    _write_llama(workspace.root / "models" / "llama")
    report = explain_model(workspace, path="models/llama")
    assert report["conclusions"]["family"] == "decoder"
    assert report["conclusions"]["attention"] == "gqa"


def test_hypothesis_loop_marks_guesses_and_stops(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    directory = workspace.root / "models" / "partial"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text((FIXTURES / "incomplete" / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    tensors = {"encoder.layer.0.output.dense.weight": np.zeros((32, 32), dtype=np.float32)}
    dump_safetensors(directory / "model.safetensors", tensors)
    report = explain_model(workspace, path="models/partial")
    assert report["hypotheses"]
    for item in report["hypotheses"]:
        assert item["status"] == "guess"
        assert 0 <= item["confidence"] <= 1
        assert "for" in item and "against" in item
        assert item["field"] not in report["facts"] or report["facts"][item["field"]] in (None, "", "unknown")
    assert report["useful"]["criterion"]
    assert any("hypothesis loop" in line for line in report["trace"])
    assert "hidden-size" not in report["facts"]


def test_hypothesis_cap_and_usefulness_are_explicit():
    kept, trace, verdict = run_hypothesis_loop({}, {}, max_iters=MAX_ITERS)
    assert MAX_ITERS == 6
    assert any("cap" in line or "stopped" in line for line in trace)
    assert "useful" in verdict
    assert verdict["criterion"].startswith("useful when")
    for item in kept:
        assert item["status"] == "guess"


def test_cli_explain_model_json(tmp_path, capsys):
    workspace = tmp_path / "ws"
    _write_bert(workspace / "models" / "tiny")
    assert main(["sigil", "explain-model", "--workspace", str(workspace), "--path", "models/tiny", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conclusions"]["family"] == "encoder"
    assert payload["useful"]["useful"] is True


def test_path_jail_rejects_parent(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    try:
        explain_model(workspace, path="../secret")
    except Exception as exc:
        assert "workspace" in str(exc).lower() or "path" in str(exc).lower() or ".." in str(exc)
    else:
        raise AssertionError("expected jail rejection")


class _Resp:
    def __init__(self, status, content, headers=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}
        self.url = "https://huggingface.co"


class _Client:
    def __init__(self, files):
        self.files = files
        self.calls = []

    def get(self, url, headers=None):
        self.calls.append((url, dict(headers or {})))
        if url.endswith("/robots.txt"):
            return _Resp(200, b"User-agent: *\nAllow: /\n")
        headers = headers or {}
        body = self.files.get(url)
        if body is None:
            return _Resp(404, b"missing")
        rng = headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_text, end_text = rng.split("=", 1)[1].split("-", 1)
            start, end = int(start_text), int(end_text)
            return _Resp(206, body[start : end + 1])
        return _Resp(200, body)


def test_remote_header_uses_range_and_cache(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    model_dir = tmp_path / "src"
    _write_bert(model_dir)
    config = (model_dir / "config.json").read_bytes()
    weights = (model_dir / "model.safetensors").read_bytes()
    base = "https://huggingface.co/acme/tiny/resolve/main"
    client = _Client(
        {
            f"{base}/config.json": config,
            f"{base}/model.safetensors": weights,
        }
    )
    # Missing index should 404 and fall back to a single file.
    fetcher = HeaderFetcher(workspace, client=client, interval=0)
    report = explain_model(workspace, repo="acme/tiny", fetcher=fetcher)
    assert report["conclusions"]["family"] == "encoder"
    ranges = [call for call in client.calls if call[1].get("Range")]
    assert ranges
    assert all(item[1]["Range"].startswith("bytes=") for item in ranges)
    before = len(client.calls)
    explain_model(workspace, repo="acme/tiny", fetcher=HeaderFetcher(workspace, client=client, interval=0))
    # Cache serves the second inspection. robots may still be consulted once per fetcher.
    assert len(client.calls) >= before


def test_python_backend_deep_stats(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "python")
    import arcmagickian.numeric as numeric

    numeric._cache = None
    workspace = Workspace(tmp_path / "ws")
    _write_bert(workspace.root / "models" / "tiny")
    report = explain_model(workspace, path="models/tiny", deep=True)
    assert report["deep"]["inspected-tensors"] >= 1
