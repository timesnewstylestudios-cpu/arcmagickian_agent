import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from arcmagickian.cli import main
from arcmagickian.train.checkpoint import load_user
from arcmagickian.workspace import Workspace


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_bundled_seeds_load():
    from arcmagickian.train.checkpoint import load_seed

    seed = load_seed("sorter")
    assert seed is not None
    assert seed.niche == "sorter"
    assert seed.epoch >= 1


def test_train_resume_is_idempotent_and_eval_scores(tmp_path):
    data = tmp_path / "sorter.jsonl"
    _write_jsonl(
        data,
        [
            {"text": "def alpha return class", "label": "code"},
            {"text": "def beta import return", "label": "code"},
            {"text": "invoice dear minutes chapter", "label": "document"},
            {"text": "invoice summary abstract dear", "label": "document"},
        ],
    )
    workspace = tmp_path / "ws"
    assert (
        main(
            [
                "train",
                "--niche",
                "sorter",
                "--data",
                str(data),
                "--workspace",
                str(workspace),
                "--epochs",
                "1",
                "--from-scratch",
            ]
        )
        == 0
    )
    first = load_user(Workspace(workspace), "sorter")
    assert first is not None and first.epoch == 1
    assert (
        main(
            [
                "train",
                "--niche",
                "sorter",
                "--data",
                str(data),
                "--workspace",
                str(workspace),
                "--epochs",
                "2",
                "--resume",
            ]
        )
        == 0
    )
    second = load_user(Workspace(workspace), "sorter")
    assert second is not None and second.epoch == 2
    assert second.step > first.step
    assert (
        main(
            [
                "train",
                "--niche",
                "sorter",
                "--data",
                str(data),
                "--workspace",
                str(workspace),
                "--epochs",
                "2",
                "--resume",
            ]
        )
        == 0
    )
    third = load_user(Workspace(workspace), "sorter")
    assert third is not None and third.step == second.step
    assert main(["eval", "--niche", "sorter", "--data", str(data), "--workspace", str(workspace)]) == 0


def test_download_weights_from_file_and_url(tmp_path, capsys):
    checkpoint = {
        "version": 1,
        "niche": "sorter",
        "epoch": 1,
        "step": 2,
        "state": {"labels": ["code"], "vocab": {"def": 0}, "counts": {}, "token_total": {}, "docs": {}},
    }
    source = tmp_path / "weights.json"
    source.write_text(json.dumps(checkpoint), encoding="utf-8")
    workspace = tmp_path / "ws"
    assert (
        main(
            [
                "download-weights",
                "--workspace",
                str(workspace),
                "--niche",
                "sorter",
                "--from-file",
                str(source),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "dry-run" in capsys.readouterr().out
    assert not (Workspace(workspace).root / ".arcmagickian").exists() or not (
        Workspace(workspace).private_path("checkpoints", "sorter.json")
    ).is_file()
    assert (
        main(
            [
                "download-weights",
                "--workspace",
                str(workspace),
                "--niche",
                "sorter",
                "--from-file",
                str(source),
            ]
        )
        == 0
    )
    assert load_user(Workspace(workspace), "sorter") is not None
    assert (
        main(
            [
                "download-weights",
                "--workspace",
                str(workspace),
                "--niche",
                "sorter",
                "--from-file",
                str(source),
            ]
        )
        == 0
    )
    assert "present" in capsys.readouterr().out

    body = json.dumps(
        {"version": 1, "niche": "research", "epoch": 0, "step": 0, "state": {"weights": [0, 0, 0, 0], "lr": 0.05}}
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        assert (
            main(
                [
                    "download-weights",
                    "--workspace",
                    str(workspace),
                    "--niche",
                    "research",
                    "--url",
                    f"http://127.0.0.1:{port}/research.json",
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()
    assert load_user(Workspace(workspace), "research") is not None


def test_research_and_extractor_train(tmp_path):
    research = tmp_path / "research.jsonl"
    _write_jsonl(
        research,
        [
            {
                "text": "Cats sleep. Cats hunt. A note.",
                "summary": "Cats sleep. Cats hunt.",
            }
        ],
    )
    workspace = str(tmp_path / "ws")
    assert main(["train", "--niche", "research", "--data", str(research), "--workspace", workspace, "--epochs", "1", "--from-scratch"]) == 0
    extract = tmp_path / "extract.jsonl"
    _write_jsonl(extract, [{"text": "Contact ada@example.com today.", "fields": {"email": ["ada@example.com"]}}])
    assert main(["train", "--niche", "extractor", "--data", str(extract), "--workspace", workspace, "--epochs", "1", "--from-scratch"]) == 0
    review = tmp_path / "review.jsonl"
    _write_jsonl(review, [{"code": "for i in range(len(xs)):\n    pass\n", "labels": ["range_len"]}])
    assert main(["train", "--niche", "code_review", "--data", str(review), "--workspace", workspace, "--epochs", "1", "--from-scratch"]) == 0
