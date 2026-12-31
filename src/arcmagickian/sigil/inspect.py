"""Turn config.json and a safetensors header into Sigil facts.

The model is not executed. A header is the 8-byte length plus JSON with
tensor names, shapes, dtypes, and offsets.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from arcmagickian.errors import ToolError

_LAYER = re.compile(
    r"(?:encoder\.layer|decoder\.layer|model\.layers|layers|h|block|transformer\.h)\.(\d+)",
    re.IGNORECASE,
)
_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


def read_safetensors_header(path: Path, *, max_header: int = 2_000_000) -> dict[str, Any]:
    """Read only the safetensors header. Tensor bytes stay on disk."""

    with Path(path).open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise ToolError("safetensors file is too small")
        header_len = int.from_bytes(prefix, "little")
        if header_len <= 0 or header_len > max_header:
            raise ToolError(f"safetensors header length {header_len} is outside the cap")
        raw = handle.read(header_len)
    return parse_header_json(raw)


def parse_header_json(raw: bytes) -> dict[str, Any]:
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ToolError(f"safetensors header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ToolError("safetensors header is not an object")
    return header


def header_from_bytes(blob: bytes, *, max_header: int = 2_000_000) -> dict[str, Any]:
    if len(blob) < 8:
        raise ToolError("safetensors prefix is too small")
    header_len = int.from_bytes(blob[:8], "little")
    if header_len <= 0 or header_len > max_header:
        raise ToolError("safetensors header length is invalid")
    if len(blob) < 8 + header_len:
        raise ToolError("safetensors header is truncated")
    return parse_header_json(blob[8 : 8 + header_len])


def tensor_table(header: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        shape = [int(item) for item in meta.get("shape") or []]
        count = 1
        for dim in shape:
            count *= dim
        dtype = str(meta.get("dtype") or "")
        rows.append(
            {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "params": count,
                "bytes": count * _DTYPE_BYTES.get(dtype, 0),
                "offsets": meta.get("data_offsets"),
            }
        )
    return rows


def facts_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Pick architecture fields from a Hugging Face config.json object."""

    def first(*keys: str) -> Any:
        for key in keys:
            if key in config and config[key] is not None:
                return config[key]
        return None

    hidden = first("hidden_size", "d_model", "n_embd", "dim")
    layers = first("num_hidden_layers", "n_layers", "num_layers", "n_layer")
    heads = first("num_attention_heads", "n_heads", "num_heads", "n_head")
    kv = first("num_key_value_heads", "num_kv_heads", "n_kv_heads")
    intermediate = first("intermediate_size", "ffn_dim", "n_inner")
    vocab = first("vocab_size")
    context = first("max_position_embeddings", "n_positions", "max_seq_len", "seq_length")
    experts = first("num_local_experts", "num_experts", "n_routed_experts")
    architectures = config.get("architectures") or []
    model_type = str(config.get("model_type") or "")
    tied = config.get("tie_word_embeddings")
    dtype = config.get("torch_dtype") or config.get("dtype")
    facts: dict[str, Any] = {
        "model-type": model_type or "unknown",
        "arch-hint": architecture_hint(model_type, architectures, config),
    }
    mapping = {
        "hidden-size": hidden,
        "num-layers": layers,
        "num-heads": heads,
        "num-kv-heads": kv if kv is not None else heads,
        "intermediate-size": intermediate,
        "vocab-size": vocab,
        "context-length": context,
        "num-experts": experts if experts is not None else 0,
    }
    for key, value in mapping.items():
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            facts[key] = int(value) if float(value).is_integer() else value
    if isinstance(tied, bool):
        facts["tied-embeddings"] = tied
    if dtype:
        facts["weight-dtype"] = str(dtype)
    if architectures:
        facts["architecture-name"] = str(architectures[0])
    return facts


def facts_from_header(header: dict[str, Any]) -> dict[str, Any]:
    rows = tensor_table(header)
    params = sum(int(row["params"]) for row in rows)
    dtypes = sorted({row["dtype"] for row in rows if row["dtype"]})
    layers = set()
    names = [row["name"] for row in rows]
    for name in names:
        match = _LAYER.search(name)
        if match:
            layers.add(int(match.group(1)))
    facts: dict[str, Any] = {
        "tensor-count": len(rows),
        "tensor-params": params,
        "tensor-naming": naming_pattern(names),
        "arch-hint": hint_from_names(names),
    }
    if dtypes:
        facts["tensor-dtype"] = dtypes[0] if len(dtypes) == 1 else "mixed"
    if layers:
        facts["layer-index-max"] = max(layers)
        facts["layers-from-names"] = max(layers) + 1
    embed = _find_embed(rows)
    if embed is not None:
        facts["embed-shape"] = "x".join(str(item) for item in embed["shape"])
        if len(embed["shape"]) == 2:
            facts.setdefault("vocab-size", embed["shape"][0])
            facts.setdefault("hidden-size", embed["shape"][1])
    q = _find_named(rows, ("q_proj", "query.weight", "wq.weight"))
    k = _find_named(rows, ("k_proj", "key.weight", "wk.weight"))
    if q and q["shape"]:
        facts["q-out"] = q["shape"][0]
    if k and k["shape"]:
        facts["k-out"] = k["shape"][0]
    tied = _tied_embeddings(names)
    if tied is not None:
        facts["tied-embeddings"] = tied
    return facts


def architecture_hint(model_type: str, architectures: Any, config: dict[str, Any]) -> str:
    blob = " ".join(
        [model_type.lower(), " ".join(str(item).lower() for item in architectures or []), str(config.get("is_encoder_decoder", "")).lower()]
    )
    if config.get("is_encoder_decoder") is True or any(token in blob for token in ("t5", "bart", "marian", "encoder-decoder", "encdec")):
        return "encoder-decoder"
    if any(token in blob for token in ("bert", "roberta", "minilm", "electra", "xlm-roberta", "mpnet")):
        return "encoder"
    if any(token in blob for token in ("llama", "gpt", "mistral", "qwen", "phi", "falcon", "mpt", "gemma", "decoder")):
        return "decoder"
    if config.get("is_decoder") is True:
        return "decoder"
    return "unknown"


def hint_from_names(names: list[str]) -> str:
    joined = " ".join(names).lower()
    has_encoder = "encoder.layer" in joined or "encoder.block" in joined
    has_decoder = "decoder.layer" in joined or "decoder.block" in joined or "model.layers" in joined
    if has_encoder and has_decoder:
        return "encoder-decoder"
    if has_decoder or "lm_head" in joined:
        return "decoder"
    if has_encoder or "embeddings.word_embeddings" in joined:
        return "encoder"
    return "unknown"


def naming_pattern(names: list[str]) -> str:
    joined = " ".join(names)
    if "encoder.layer" in joined:
        return "bert-encoder.layer"
    if "model.layers" in joined:
        return "llama-model.layers"
    if "transformer.h" in joined:
        return "gpt-transformer.h"
    if "encoder.block" in joined or "decoder.block" in joined:
        return "t5-block"
    return "unknown"


def merge_facts(*groups: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for group in groups:
        for key, value in group.items():
            if key not in merged or merged[key] in (None, "", "unknown", 0):
                merged[key] = value
            elif key == "arch-hint" and merged[key] == "unknown":
                merged[key] = value
    if "num-layers" not in merged and "layers-from-names" in merged:
        merged["num-layers"] = merged["layers-from-names"]
    if "num-kv-heads" not in merged and "num-heads" in merged:
        merged["num-kv-heads"] = merged["num-heads"]
    return merged


def _find_embed(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in rows:
        name = row["name"].lower()
        if "word_embeddings" in name or name.endswith("embed_tokens.weight") or name.endswith("wte.weight"):
            return row
    return None


def _find_named(rows: list[dict[str, Any]], needles: tuple[str, ...]) -> dict[str, Any] | None:
    for row in rows:
        lowered = row["name"].lower()
        if any(needle in lowered for needle in needles) and len(row["shape"]) == 2:
            return row
    return None


def _tied_embeddings(names: list[str]) -> bool | None:
    lowered = [name.lower() for name in names]
    has_embed = any("word_embeddings" in name or name.endswith("embed_tokens.weight") for name in lowered)
    has_head = any(name.endswith("lm_head.weight") or name.endswith("cls.predictions.decoder.weight") for name in lowered)
    if has_embed and not has_head:
        return True
    if has_embed and has_head:
        return False
    return None
