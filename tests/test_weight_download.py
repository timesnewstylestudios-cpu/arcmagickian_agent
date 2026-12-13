"""Pinned MiniLM install. These tests never contact Hugging Face."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import numpy as np

from arcmagickian.cli import main
from arcmagickian.errors import ValidationFailure
from arcmagickian.nn.download import file_sha256, install_minilm
from arcmagickian.nn.minilm import tiny_minilm
from arcmagickian.nn.safetensors import dump_safetensors
from arcmagickian.workspace import Workspace


def _tiny_source(directory):
    model, _tokenizer = tiny_minilm()
    weights = model.weights
    tensors = {
        "embeddings.word_embeddings.weight": weights["embeddings.word"],
        "embeddings.position_embeddings.weight": weights["embeddings.position"],
        "embeddings.token_type_embeddings.weight": weights["embeddings.type"],
        "embeddings.LayerNorm.weight": weights["embeddings.norm.weight"],
        "embeddings.LayerNorm.bias": weights["embeddings.norm.bias"],
        "encoder.layer.0.attention.self.query.weight": weights["layer.0.query.weight"],
        "encoder.layer.0.attention.self.query.bias": weights["layer.0.query.bias"],
        "encoder.layer.0.attention.self.key.weight": weights["layer.0.key.weight"],
        "encoder.layer.0.attention.self.key.bias": weights["layer.0.key.bias"],
        "encoder.layer.0.attention.self.value.weight": weights["layer.0.value.weight"],
        "encoder.layer.0.attention.self.value.bias": weights["layer.0.value.bias"],
        "encoder.layer.0.attention.output.dense.weight": weights["layer.0.attention.out.weight"],
        "encoder.layer.0.attention.output.dense.bias": weights["layer.0.attention.out.bias"],
        "encoder.layer.0.attention.output.LayerNorm.weight": weights["layer.0.attention.norm.weight"],
        "encoder.layer.0.attention.output.LayerNorm.bias": weights["layer.0.attention.norm.bias"],
        "encoder.layer.0.intermediate.dense.weight": weights["layer.0.ffn.up.weight"],
        "encoder.layer.0.intermediate.dense.bias": weights["layer.0.ffn.up.bias"],
        "encoder.layer.0.output.dense.weight": weights["layer.0.ffn.down.weight"],
        "encoder.layer.0.output.dense.bias": weights["layer.0.ffn.down.bias"],
        "encoder.layer.0.output.LayerNorm.weight": weights["layer.0.ffn.norm.weight"],
        "encoder.layer.0.output.LayerNorm.bias": weights["layer.0.ffn.norm.bias"],
        "pooler.dense.weight": np.zeros((16, 16), dtype=np.float32),
    }
    directory.mkdir(parents=True)
    dump_safetensors(directory / "model.safetensors", tensors)
    (directory / "vocab.txt").write_bytes(("\n".join(model.tokenizer.vocab) + "\n").encode("utf-8"))
    config = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "max_position_embeddings": 16,
        "layer_norm_eps": 1e-12,
        "pad_token_id": 0,
    }
    (directory / "config.json").write_bytes((json.dumps(config) + "\n").encode("utf-8"))
    catalog = {
        "id": "minilm-l6-v2",
        "repo": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "abc123",
        "license": "apache-2.0",
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 32,
        "vocab_size": 32,
        "max_position_embeddings": 16,
        "files": {},
    }
    for name in ("model.safetensors", "vocab.txt", "config.json"):
        path = directory / name
        catalog["files"][name] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    return model, catalog


def test_from_file_converts_and_second_call_is_present(tmp_path):
    source = tmp_path / "src"
    model, catalog = _tiny_source(source)
    workspace = Workspace(tmp_path / "ws")
    assert install_minilm(workspace, from_file=source, catalog=catalog) == "installed"
    bundle = workspace.private_path("weights", "minilm")
    assert (bundle / "model.int8.npz").is_file()
    assert (bundle / "source.json").is_file()
    assert install_minilm(workspace, from_file=source, catalog=catalog) == "present"
    from arcmagickian.nn.runtime import load_minilm
    from arcmagickian import numeric

    numeric.reset()
    loaded = load_minilm(workspace)
    assert loaded is not None
    ids, mask = model.tokenizer.encode("w5", max_length=8)
    _, left = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    _, right = loaded.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    cosine = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
    assert cosine > 0.99


def test_bad_checksum_does_not_install(tmp_path):
    source = tmp_path / "src"
    _model, catalog = _tiny_source(source)
    flipped = bytearray((source / "vocab.txt").read_bytes())
    flipped[-2] = (flipped[-2] + 1) % 256
    (source / "vocab.txt").write_bytes(bytes(flipped))
    workspace = Workspace(tmp_path / "ws")
    try:
        install_minilm(workspace, from_file=source, catalog=catalog)
    except ValidationFailure as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("expected a checksum failure")
    assert not workspace.private_path("weights", "minilm", "meta.json").exists()


def test_dry_run_from_file_writes_nothing(tmp_path):
    source = tmp_path / "src"
    _model, catalog = _tiny_source(source)
    workspace = Workspace(tmp_path / "ws")
    assert install_minilm(workspace, from_file=source, catalog=catalog, dry_run=True) == "dry-run"
    assert not workspace.private_path("weights", "minilm").exists()


def test_network_download_uses_the_pinned_url(tmp_path):
    source = tmp_path / "src"
    _model, catalog = _tiny_source(source)
    files = {name: (source / name).read_bytes() for name in catalog["files"]}
    hits = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits["count"] += 1
            name = self.path.rsplit("/", 1)[-1]
            if name not in files or catalog["revision"] not in self.path:
                self.send_response(404)
                self.end_headers()
                return
            body = files[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        workspace = Workspace(tmp_path / "ws")
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert install_minilm(workspace, catalog=catalog, base_url=base) == "installed"
        assert hits["count"] == 3
        assert install_minilm(workspace, catalog=catalog, base_url=base) == "present"
        assert hits["count"] == 3
    finally:
        server.shutdown()
        server.server_close()


def test_cli_dry_run_does_not_download(tmp_path, capsys):
    workspace = tmp_path / "ws"
    assert main(["download-weights", "--workspace", str(workspace), "--model", "minilm-l6-v2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1110a243fdf4706b3f48f1d95db1a4f5529b4d41" in out
    assert "status: dry-run" in out
    assert "apache-2.0" in out
    assert not (workspace / ".arcmagickian" / "weights").exists()


def test_cli_rejects_a_directory_that_fails_the_pin(tmp_path, capsys):
    source = tmp_path / "src"
    source.mkdir()
    for name in ("model.safetensors", "vocab.txt", "config.json"):
        (source / name).write_bytes(b"nope")
    code = main(
        [
            "download-weights",
            "--workspace",
            str(tmp_path / "ws"),
            "--model",
            "minilm-l6-v2",
            "--from-file",
            str(source),
        ]
    )
    assert code == 1
    assert "SHA-256" in capsys.readouterr().err
