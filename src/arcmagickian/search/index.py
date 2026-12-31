"""BM25 over the workspace. Tokenising uses the Cython path when it is built."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from arcmagickian.errors import SandboxError, ToolError
from arcmagickian.read.documents import read_workspace_file
from arcmagickian.textutil import _load_native, tokenize
from arcmagickian.workspace import Workspace

_K1 = 1.5
_B = 0.75
_TEXT = {".txt", ".md", ".py", ".json", ".jsonl", ".html", ".pdf", ".docx"}


def register_search(sub) -> None:
    command = sub.add_parser(
        "search",
        help="Build or query a BM25 index of the workspace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = 'arcmagickian search --workspace ./ws --query "cats hunt"'
    command.add_argument("--workspace", required=True)
    command.add_argument("--query", default="", help="Words to search for. Omit with --rebuild to only build.")
    command.add_argument("--limit", type=int, default=5)
    command.add_argument("--rebuild", action="store_true", help="Rebuild the index before searching.")
    command.add_argument("--snippets", action="store_true", help="Print a short snippet for each hit.")
    command.set_defaults(func=cmd_search)
    command.epilog = (
        "Examples:\n"
        "  arcmagickian search --workspace ./ws --rebuild\n"
        '  arcmagickian search --workspace ./ws --query "cats hunt" --snippets'
    )


def cmd_search(args: argparse.Namespace) -> int:
    workspace = Workspace(args.workspace)
    if args.rebuild and not args.query:
        index = build_index(workspace)
        print(f"documents: {index['count']}")
        print("path: .arcmagickian/search/index.json")
        return 0
    if not args.query:
        raise ToolError(
            'pass --query or --rebuild. Example: arcmagickian search --workspace ./ws --query "cats"'
        )
    hits = search(workspace, args.query, limit=args.limit, rebuild=args.rebuild, snippets=args.snippets)
    print(f"hits: {len(hits)}")
    for hit in hits:
        print(f"{hit['path']}\t{hit['score']:.4f}")
        if args.snippets and hit.get("snippet"):
            print(f"  {hit['snippet']}")
    return 0


def bm25_term(tf: float, idf: float, doc_len: float, avg_len: float, k1: float = _K1, b: float = _B) -> float:
    native = _load_native()
    if native is not None and hasattr(native, "bm25_term"):
        return float(native.bm25_term(tf, idf, doc_len, avg_len, k1, b))
    average = avg_len if avg_len > 0 else 1.0
    denom = tf + k1 * (1.0 - b + b * doc_len / average)
    if denom == 0:
        return 0.0
    return idf * (tf * (k1 + 1.0)) / denom


def build_index(workspace: Workspace) -> dict:
    documents = []
    df: dict[str, int] = {}
    for relative in workspace.list_files("."):
        suffix = "." + relative.rsplit(".", 1)[-1].lower() if "." in relative else ""
        if suffix not in _TEXT:
            continue
        try:
            text = read_workspace_file(workspace, relative)
        except (SandboxError, ToolError, OSError, UnicodeError):
            continue
        counts: dict[str, int] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
        if not counts:
            continue
        documents.append({"path": relative, "length": sum(counts.values()), "tf": counts})
        for token in counts:
            df[token] = df.get(token, 0) + 1
    total_length = sum(item["length"] for item in documents)
    index = {
        "version": 1,
        "documents": documents,
        "df": df,
        "avg": (total_length / len(documents)) if documents else 0.0,
        "count": len(documents),
    }
    _write(workspace, index)
    return index


def load_index(workspace: Workspace) -> dict:
    path = workspace.private_path("search", "index.json")
    if not path.is_file():
        return build_index(workspace)
    return json.loads(path.read_text(encoding="utf-8"))


def empty_index() -> dict:
    return {"version": 1, "documents": [], "df": {}, "avg": 0.0, "count": 0}


def index_document(workspace: Workspace, relative: str) -> dict:
    """Add or replace one workspace file in the BM25 index."""

    path = workspace.private_path("search", "index.json")
    index = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else empty_index()
    suffix = "." + relative.rsplit(".", 1)[-1].lower() if "." in relative else ""
    documents = [item for item in index.get("documents", []) if item.get("path") != relative]
    if suffix in _TEXT:
        try:
            text = read_workspace_file(workspace, relative)
        except (SandboxError, ToolError, OSError, UnicodeError):
            text = ""
        counts: dict[str, int] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
        if counts:
            documents.append({"path": relative, "length": sum(counts.values()), "tf": counts})
    df: dict[str, int] = {}
    for item in documents:
        for token in item.get("tf", {}):
            df[token] = df.get(token, 0) + 1
    total_length = sum(int(item.get("length", 0)) for item in documents)
    updated = {
        "version": 1,
        "documents": documents,
        "df": df,
        "avg": (total_length / len(documents)) if documents else 0.0,
        "count": len(documents),
    }
    _write(workspace, updated)
    return updated


def snippet_for(text: str, query: str, *, width: int = 160) -> str:
    hay = " ".join(text.split())
    if not hay:
        return ""
    lower = hay.lower()
    at = -1
    for token in tokenize(query):
        found = lower.find(token)
        if found >= 0 and (at < 0 or found < at):
            at = found
    if at < 0:
        return hay[:width]
    start = max(0, at - width // 4)
    end = min(len(hay), start + width)
    piece = hay[start:end].strip()
    if start > 0:
        piece = "..." + piece
    if end < len(hay):
        piece = piece + "..."
    return piece


def search(
    workspace: Workspace,
    query: str,
    *,
    limit: int = 5,
    rebuild: bool = False,
    snippets: bool = False,
) -> list[dict]:
    if limit < 1:
        raise ToolError("limit must be >= 1")
    index = build_index(workspace) if rebuild else load_index(workspace)
    tokens = tokenize(query)
    if not tokens or not index["documents"]:
        return []
    count = max(int(index["count"]), 1)
    ranked = []
    for document in index["documents"]:
        score = 0.0
        for token in tokens:
            tf = document["tf"].get(token, 0)
            if not tf:
                continue
            doc_freq = int(index["df"].get(token, 0))
            idf = math.log(1.0 + (count - doc_freq + 0.5) / (doc_freq + 0.5))
            score += bm25_term(tf, idf, document["length"], float(index["avg"]))
        if score > 0:
            ranked.append({"path": document["path"], "score": score})
    ranked.sort(key=lambda item: item["score"], reverse=True)
    lexical = ranked[: max(limit * 4, limit)]
    dense = _embedding_hits(workspace, index, query, limit=max(limit * 4, limit))
    hits = lexical[:limit] if not dense else _fuse(lexical, dense, limit)
    if snippets:
        for hit in hits:
            try:
                text = read_workspace_file(workspace, hit["path"])
            except (OSError, ToolError, SandboxError):
                text = ""
            hit["snippet"] = snippet_for(text, query)
    return hits


def _embedding_hits(workspace: Workspace, index: dict, query: str, *, limit: int) -> list[dict]:
    from arcmagickian.nn.runtime import load_active_encoder
    from arcmagickian.nn.embed_cache import cached_embed
    from arcmagickian.read.documents import read_workspace_file

    found = load_active_encoder(workspace)
    if found is None:
        return []
    model, _name = found
    query_vector = cached_embed(workspace, model, query)
    scored = []
    for document in index["documents"]:
        try:
            text = read_workspace_file(workspace, document["path"])[:500]
        except (OSError, ToolError, SandboxError):
            continue
        if not text.strip():
            continue
        vector = cached_embed(workspace, model, text)
        denom = float(np.linalg.norm(query_vector) * np.linalg.norm(vector))
        score = float(np.dot(query_vector, vector) / denom) if denom else 0.0
        if score > 0:
            scored.append({"path": document["path"], "score": score})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:limit]


def _fuse(lexical: list[dict], dense: list[dict], limit: int, *, k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    for rank, hit in enumerate(lexical):
        scores[hit["path"]] = scores.get(hit["path"], 0.0) + 1.0 / (k + rank + 1)
    for rank, hit in enumerate(dense):
        scores[hit["path"]] = scores.get(hit["path"], 0.0) + 1.0 / (k + rank + 1)
    fused = [{"path": path, "score": score, "fused": True} for path, score in scores.items()]
    fused.sort(key=lambda item: item["score"], reverse=True)
    return fused[:limit]


def _write(workspace: Workspace, index: dict) -> None:
    path = workspace.private_path("search", "index.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes((json.dumps(index) + "\n").encode("utf-8"))
    partial.replace(path)
