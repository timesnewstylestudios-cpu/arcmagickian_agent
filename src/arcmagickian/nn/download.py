"""Install the pinned MiniLM bundle. Network access happens only when this runs.

The Hugging Face revision and SHA-256 values live in ``catalog.py``. A local
directory passed with ``--from-file`` has to match those checksums too.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import httpx

from arcmagickian.errors import ToolError, ValidationFailure
from arcmagickian.nn.catalog import MINILM_L6
from arcmagickian.nn.minilm import MiniLM, MiniLMConfig, convert_hf_state, save_int8
from arcmagickian.nn.safetensors import load_safetensors
from arcmagickian.nn.wordpiece import WordPiece
from arcmagickian.workspace import Workspace

_BUNDLE = ("meta.json", "model.int8.npz", "vocab.txt", "source.json")


def install_minilm(
    workspace: Workspace,
    *,
    from_file: Path | None = None,
    dry_run: bool = False,
    catalog: dict | None = None,
    base_url: str = "https://huggingface.co",
) -> str:
    """Return ``installed``, ``present``, or ``dry-run``."""

    spec = catalog or MINILM_L6
    if _bundle_matches(workspace, spec):
        return "present"
    if from_file is not None:
        source = Path(from_file)
        if not source.is_dir():
            raise ValidationFailure(
                f"not a directory: {source}. "
                "Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2 --from-file ./minilm"
            )
        _require_checksums(source, spec)
        if dry_run:
            return "dry-run"
        _convert(workspace, source, spec)
        return "installed"
    if dry_run:
        return "dry-run"
    cache = _cache_dir(workspace, spec)
    cache.mkdir(parents=True, exist_ok=True)
    for name, meta in spec["files"].items():
        destination = cache / name
        if not _file_matches(destination, meta):
            _download(hf_url(spec, name, base_url), destination, meta)
        _require_one(destination, name, meta)
    _convert(workspace, cache, spec)
    return "installed"


def hf_url(catalog: dict, filename: str, base_url: str = "https://huggingface.co") -> str:
    repo = catalog["repo"]
    revision = catalog["revision"]
    return f"{base_url.rstrip('/')}/{repo}/resolve/{revision}/{filename}"


def _bundle_matches(workspace: Workspace, catalog: dict) -> bool:
    directory = workspace.private_path("weights", "minilm")
    if not all((directory / name).is_file() for name in _BUNDLE):
        return False
    try:
        data = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if data.get("revision") != catalog["revision"] or data.get("id") != catalog["id"]:
        return False
    files = data.get("files")
    if not isinstance(files, dict):
        return False
    return all(files.get(name) == meta["sha256"] for name, meta in catalog["files"].items())


def _require_checksums(directory: Path, catalog: dict) -> None:
    for name, meta in catalog["files"].items():
        _require_one(directory / name, name, meta)


def _require_one(path: Path, name: str, meta: dict) -> None:
    if not path.is_file():
        raise ValidationFailure(f"missing {name}")
    if not _file_matches(path, meta):
        raise ValidationFailure(
            f"{name} does not match the pinned SHA-256 {meta['sha256']}. "
            "The file was not installed."
        )


def _file_matches(path: Path, meta: dict) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != int(meta["size"]):
        return False
    return file_sha256(path) == meta["sha256"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, meta: dict) -> None:
    expected = int(meta["size"])
    partial = destination.with_name(destination.name + ".partial")
    try:
        headers = {"Accept-Encoding": "identity", "User-Agent": "arcmagickian-weights"}
        with httpx.Client(timeout=120.0, follow_redirects=True, headers=headers) as client:
            with client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise ToolError(f"download failed with HTTP {response.status_code} for {destination.name}")
                length = response.headers.get("content-length")
                if length is not None and int(length) != expected:
                    raise ToolError(
                        f"{destination.name} is {length} bytes; the pinned size is {expected}"
                    )
                got = 0
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        got += len(chunk)
                        if got > expected:
                            raise ToolError(
                                f"{destination.name} exceeded the pinned size of {expected} bytes"
                            )
                        handle.write(chunk)
    except httpx.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise ToolError(f"download failed: {exc}") from exc
    except ToolError:
        partial.unlink(missing_ok=True)
        raise
    if got != expected or file_sha256(partial) != meta["sha256"]:
        partial.unlink(missing_ok=True)
        raise ToolError(f"{destination.name} failed the pinned SHA-256 check and was deleted")
    partial.replace(destination)


def _cache_dir(workspace: Workspace, catalog: dict) -> Path:
    return workspace.private_path("cache", "hf", str(catalog["revision"]))


def _convert(workspace: Workspace, source: Path, catalog: dict) -> None:
    config_data = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config = _config_from_hf(config_data, catalog)
    try:
        tensors = load_safetensors(source / "model.safetensors")
        weights = convert_hf_state(tensors, config)
    except (KeyError, ValueError, OSError) as exc:
        raise ValidationFailure(f"could not convert MiniLM weights: {exc}") from exc
    tokenizer = WordPiece.from_vocab_file(source / "vocab.txt")
    if len(tokenizer.vocab) != config.vocab_size:
        raise ValidationFailure(
            f"vocab has {len(tokenizer.vocab)} tokens; config says {config.vocab_size}"
        )
    model = MiniLM(config, weights, tokenizer)
    final = workspace.private_path("weights", "minilm")
    staging = workspace.private_path("weights", "minilm.staging")
    backup = workspace.private_path("weights", "minilm.bak")
    if staging.exists():
        shutil.rmtree(staging)
    save_int8(staging, model)
    stamp = {
        "id": catalog["id"],
        "repo": catalog["repo"],
        "revision": catalog["revision"],
        "license": catalog["license"],
        "files": {name: meta["sha256"] for name, meta in catalog["files"].items()},
    }
    (staging / "source.json").write_bytes((json.dumps(stamp, indent=2) + "\n").encode("utf-8"))
    if backup.exists():
        shutil.rmtree(backup)
    if final.exists():
        final.rename(backup)
    try:
        staging.rename(final)
    except OSError:
        if not final.exists() and backup.exists():
            backup.rename(final)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _config_from_hf(data: dict, catalog: dict) -> MiniLMConfig:
    config = MiniLMConfig(
        vocab_size=int(data["vocab_size"]),
        hidden_size=int(data["hidden_size"]),
        num_layers=int(data["num_hidden_layers"]),
        num_heads=int(data["num_attention_heads"]),
        intermediate_size=int(data["intermediate_size"]),
        max_position_embeddings=int(data["max_position_embeddings"]),
        max_seq=64,
        layer_norm_eps=float(data.get("layer_norm_eps", 1e-12)),
        pad_token_id=int(data.get("pad_token_id", 0)),
    )
    expected = {
        "vocab_size": catalog["vocab_size"],
        "hidden_size": catalog["hidden_size"],
        "num_layers": catalog["num_layers"],
        "num_heads": catalog["num_heads"],
        "intermediate_size": catalog["intermediate_size"],
        "max_position_embeddings": catalog["max_position_embeddings"],
    }
    actual = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "intermediate_size": config.intermediate_size,
        "max_position_embeddings": config.max_position_embeddings,
    }
    if actual != expected:
        raise ValidationFailure(f"config does not match the pinned MiniLM shape: {actual}")
    return config
