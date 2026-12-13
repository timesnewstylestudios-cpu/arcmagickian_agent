"""``train``, ``eval``, and ``download-weights``."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from arcmagickian.errors import ToolError, ValidationFailure
from arcmagickian.nn.catalog import MINILM_L6
from arcmagickian.nn.download import hf_url, install_minilm
from arcmagickian.train.checkpoint import (
    NICHES,
    dumps,
    parse_checkpoint,
    save,
    sha256,
    user_path,
)
from arcmagickian.train.loop import evaluate, read_jsonl, train
from arcmagickian.workspace import Workspace


def register_train(sub: argparse._SubParsersAction) -> None:
    from arcmagickian.cli import ArcParser

    train_cmd = sub.add_parser(
        "train",
        help="Fine-tune one niche on a JSONL file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    train_cmd.example = "arcmagickian train --niche sorter --data train.jsonl --workspace ./ws --epochs 3"
    _common(train_cmd)
    train_cmd.add_argument("--epochs", type=int, default=3, help="Target epoch count (default: 3).")
    train_cmd.add_argument("--resume", action="store_true", help="Continue the workspace checkpoint until --epochs.")
    train_cmd.add_argument("--from-scratch", action="store_true", help="Ignore bundled and saved weights.")
    train_cmd.add_argument(
        "--neural",
        action="store_true",
        help="Fine-tune a MiniLM sentence head on the research JSONL. Requires installed weights.",
    )
    train_cmd.add_argument(
        "--lora",
        action="store_true",
        help="With --neural, also train rank-4 LoRA on the last layer query and value.",
    )
    train_cmd.set_defaults(func=cmd_train)
    train_cmd.epilog = (
        "Examples:\n"
        "  arcmagickian train --niche sorter --data train.jsonl --workspace ./ws --epochs 3\n"
        "  arcmagickian train --niche research --data sum.jsonl --workspace ./ws --epochs 5 --resume\n"
        "  arcmagickian train --niche sorter --data train.jsonl --workspace ./ws --epochs 3 --from-scratch\n"
        "  arcmagickian train --niche research --data sum.jsonl --workspace ./ws --epochs 2 --neural\n"
        "  arcmagickian train --niche research --data sum.jsonl --workspace ./ws --epochs 2 --neural --lora --resume"
    )

    eval_cmd = sub.add_parser(
        "eval",
        help="Score a checkpoint on a JSONL file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    eval_cmd.example = "arcmagickian eval --niche sorter --data dev.jsonl --workspace ./ws"
    _common(eval_cmd)
    eval_cmd.set_defaults(func=cmd_eval)
    eval_cmd.epilog = "Examples:\n  arcmagickian eval --niche sorter --data dev.jsonl --workspace ./ws"

    download = sub.add_parser(
        "download-weights",
        help="Install a checkpoint or the pinned MiniLM weights. Nothing is downloaded unless you run this.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    download.example = "arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
    download.add_argument("--workspace", required=True)
    download.add_argument("--niche", choices=NICHES, help="JSON checkpoint niche.")
    download.add_argument(
        "--model",
        choices=("minilm-l6-v2",),
        help="Pinned open MiniLM. Omit --from-file to download it from Hugging Face.",
    )
    source = download.add_mutually_exclusive_group()
    source.add_argument("--url", help="http(s) URL of a checkpoint JSON file. Not used with --model.")
    source.add_argument("--from-file", help="Local checkpoint JSON, or a directory of MiniLM files.")
    download.add_argument("--dry-run", action="store_true", help="Validate and print the destination. Do not write.")
    download.set_defaults(func=cmd_download)
    download.epilog = (
        "Examples:\n"
        "  arcmagickian download-weights --workspace ./ws --model minilm-l6-v2\n"
        "  arcmagickian download-weights --workspace ./ws --model minilm-l6-v2 --from-file ./minilm\n"
        "  arcmagickian download-weights --workspace ./ws --niche sorter --from-file weights.json\n"
        "  arcmagickian download-weights --workspace ./ws --niche research --url https://example.com/research.json\n"
        "  arcmagickian download-weights --workspace ./ws --model minilm-l6-v2 --dry-run"
    )


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--niche", required=True, choices=NICHES)
    parser.add_argument("--data", required=True, help="JSONL dataset. See the README for the fields.")
    parser.add_argument("--workspace", required=True)


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume and args.from_scratch:
        raise ValidationFailure("pass only one of --resume and --from-scratch")
    workspace = Workspace(args.workspace)
    rows = read_jsonl(Path(args.data))
    if args.neural or args.lora:
        if args.niche != "research":
            raise ValidationFailure(
                "--neural trains the research sentence head. "
                "Example: arcmagickian train --niche research --data sum.jsonl --workspace ./ws --epochs 2 --neural"
            )
        from arcmagickian.nn.finetune import train_minilm

        tune = train_minilm(
            workspace,
            rows,
            epochs=args.epochs,
            resume=args.resume,
            from_scratch=args.from_scratch,
            lora=args.lora,
        )
        print("niche: research")
        print(f"epoch: {tune.epoch}")
        print(f"step: {tune.step}")
        print(f"lora: {tune.rank}")
        print("path: .arcmagickian/checkpoints/minilm.json")
        return 0
    checkpoint = train(
        args.niche,
        rows,
        workspace,
        epochs=args.epochs,
        resume=args.resume,
        from_scratch=args.from_scratch,
    )
    print(f"niche: {checkpoint.niche}")
    print(f"epoch: {checkpoint.epoch}")
    print(f"step: {checkpoint.step}")
    print(f"path: .arcmagickian/checkpoints/{checkpoint.niche}.json")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    workspace = Workspace(args.workspace)
    rows = read_jsonl(Path(args.data))
    scores = evaluate(args.niche, rows, workspace)
    print(f"niche: {args.niche}")
    for name, value in scores.items():
        if name == "rows":
            print(f"rows: {int(value)}")
        else:
            print(f"{name}: {value:.4f}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    if bool(args.niche) == bool(args.model):
        raise ValidationFailure(
            "pass exactly one of --niche and --model. "
            "Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
        )
    if args.model:
        return _download_minilm(args)
    if not args.url and not args.from_file:
        raise ValidationFailure(
            "pass --url or --from-file. "
            "Example: arcmagickian download-weights --workspace ./ws --niche sorter --from-file weights.json"
        )
    if args.url:
        raw = _fetch(args.url)
    else:
        file_path = Path(args.from_file)
        if not file_path.is_file():
            raise ValidationFailure(
                f"file not found: {file_path}. "
                "Example: arcmagickian download-weights --workspace ./ws --niche sorter --from-file weights.json"
            )
        raw = file_path.read_bytes()
    checkpoint = parse_checkpoint(raw)
    if checkpoint.niche != args.niche:
        raise ValidationFailure(
            f"file niche is {checkpoint.niche}, command asked for {args.niche}"
        )
    workspace = Workspace(args.workspace)
    destination = user_path(workspace, args.niche)
    canonical = (dumps(checkpoint) + "\n").encode("utf-8")
    digest = sha256(canonical)
    existing_model = None
    if destination.is_file():
        try:
            existing_model = parse_checkpoint(destination.read_bytes().replace(b"\r\n", b"\n"))
        except ValidationFailure:
            existing_model = None
    if existing_model is not None and existing_model.model_dump() == checkpoint.model_dump():
        print(f"path: .arcmagickian/checkpoints/{args.niche}.json")
        print("status: present")
        print(f"sha256: {sha256(destination.read_bytes())}")
        return 0
    if args.dry_run:
        print(f"path: .arcmagickian/checkpoints/{args.niche}.json")
        print("status: dry-run")
        print(f"sha256: {digest}")
        return 0
    save(workspace, checkpoint)
    written = destination.read_bytes()
    print(f"path: .arcmagickian/checkpoints/{args.niche}.json")
    print("status: installed")
    print(f"sha256: {sha256(written)}")
    return 0


def _download_minilm(args: argparse.Namespace) -> int:
    if args.url:
        raise ValidationFailure(
            "MiniLM weights are pinned to Hugging Face. Omit --url, or pass --from-file with a directory "
            "whose files match the pinned SHA-256 values. "
            "Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
        )
    workspace = Workspace(args.workspace)
    status = install_minilm(
        workspace,
        from_file=Path(args.from_file) if args.from_file else None,
        dry_run=args.dry_run,
    )
    print(f"model: {MINILM_L6['id']}")
    print(f"repo: {MINILM_L6['repo']}")
    print(f"revision: {MINILM_L6['revision']}")
    print(f"license: {MINILM_L6['license']}")
    for name in MINILM_L6["files"]:
        print(f"url: {hf_url(MINILM_L6, name)}")
    print("path: .arcmagickian/weights/minilm")
    print(f"status: {status}")
    return 0


def _fetch(url: str) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ToolError(
            "download-weights only fetches http(s) URLs. "
            "Example: arcmagickian download-weights --workspace ./ws --niche research --url https://example.com/research.json"
        )
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise ToolError(f"download failed with HTTP {response.status_code}")
                buf = bytearray()
                for chunk in response.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > 2_000_000:
                        raise ToolError("download exceeded 2000000 bytes")
    except httpx.HTTPError as exc:
        raise ToolError(f"download failed: {exc}") from exc
    return bytes(buf)
