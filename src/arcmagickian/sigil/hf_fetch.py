"""Fetch Hugging Face config and safetensors headers without the weights.

Range requests read 8 bytes, then the JSON header. robots.txt, a per-host
interval, a size cap, and a workspace cache follow the scrape tool.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from arcmagickian.errors import ToolError
from arcmagickian.sigil.inspect import parse_header_json
from arcmagickian.tools.scrape import DEFAULT_USER_AGENT, RateLimiter
from arcmagickian.workspace import Workspace

_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"}
_MAX_CONFIG = 1_000_000
_MAX_HEADER = 2_000_000
_MAX_INDEX = 1_000_000


class HttpClient(Protocol):
    def get(self, url: str, headers: dict[str, str] | None = None) -> Any: ...


class HeaderFetcher:
    """Polite, cached, size-capped reader for remote model metadata."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        client: HttpClient | None = None,
        interval: float = 1.0,
        user_agent: str = DEFAULT_USER_AGENT,
        allow_hosts: set[str] | None = None,
    ) -> None:
        self.workspace = workspace
        self.user_agent = user_agent
        self.limiter = RateLimiter(interval)
        self.allow_hosts = allow_hosts or set(_HF_HOSTS)
        self._robots: dict[str, RobotFileParser] = {}
        self._owns = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(20.0),
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )

    def close(self) -> None:
        if self._owns:
            closer = getattr(self._client, "close", None)
            if callable(closer):
                closer()

    def __enter__(self) -> "HeaderFetcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch_repo(self, repo: str, *, revision: str = "main") -> dict[str, Any]:
        if not _safe_repo(repo):
            raise ToolError("repo id must look like org/name")
        base = f"https://huggingface.co/{repo}/resolve/{revision}"
        config = json.loads(self._get_bytes(f"{base}/config.json", _MAX_CONFIG).decode("utf-8"))
        if not isinstance(config, dict):
            raise ToolError("config.json is not an object")
        headers: list[dict[str, Any]] = []
        index_url = f"{base}/model.safetensors.index.json"
        try:
            index = json.loads(self._get_bytes(index_url, _MAX_INDEX).decode("utf-8"))
        except ToolError:
            index = None
        if isinstance(index, dict) and isinstance(index.get("weight_map"), dict):
            shards = sorted({str(name) for name in index["weight_map"].values()})
            for shard in shards[:16]:
                headers.append(self._safetensors_header(f"{base}/{shard}"))
        else:
            headers.append(self._safetensors_header(f"{base}/model.safetensors"))
        merged: dict[str, Any] = {}
        for header in headers:
            merged.update(header)
        return {"config": config, "header": merged, "shards": len(headers)}

    def _safetensors_header(self, url: str) -> dict[str, Any]:
        prefix = self._get_range(url, 0, 7, 8)
        if len(prefix) < 8:
            raise ToolError("remote safetensors prefix is too small")
        header_len = int.from_bytes(prefix, "little")
        if header_len <= 0 or header_len > _MAX_HEADER:
            raise ToolError("remote safetensors header is larger than the cap")
        raw = self._get_range(url, 8, 7 + header_len, header_len)
        return parse_header_json(raw)

    def _get_bytes(self, url: str, cap: int) -> bytes:
        cached = self._read_cache(url)
        if cached is not None:
            return cached
        self._ensure_allowed(url)
        body = self._request(url, cap=cap)
        self._write_cache(url, body)
        return body

    def _get_range(self, url: str, start: int, end: int, cap: int) -> bytes:
        key = f"{url}#range={start}-{end}"
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        self._ensure_allowed(url)
        body = self._request(url, cap=cap, range_header=f"bytes={start}-{end}")
        if len(body) > cap:
            body = body[:cap]
        # A server that ignores Range may return the whole file. Keep only the slice.
        if len(body) > cap and start == 0:
            body = body[:cap]
        self._write_cache(key, body[:cap] if start == 0 else body)
        return body[:cap] if len(body) > cap else body

    def _request(self, url: str, *, cap: int, range_header: str | None = None) -> bytes:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc not in self.allow_hosts:
            raise ToolError(f"explainer fetches only https Hugging Face hosts, got {url}")
        self.limiter.wait(parsed.netloc)
        headers = {"User-Agent": self.user_agent, "Accept": "application/json,application/octet-stream,*/*;q=0.1"}
        if range_header:
            headers["Range"] = range_header
        try:
            response = self._client.get(url, headers=headers)
        except Exception as exc:
            raise ToolError(f"fetch failed for {url}: {exc}") from exc
        status = int(getattr(response, "status_code", 0))
        if status >= 400:
            raise ToolError(f"fetch failed with HTTP {status} for {url}")
        content = bytes(getattr(response, "content", b""))
        if range_header and status == 200 and len(content) > cap:
            # Whole-file reply: slice the requested window when the server ignored Range.
            start_text, end_text = range_header.split("=", 1)[1].split("-", 1)
            start, end = int(start_text), int(end_text)
            content = content[start : end + 1]
        if len(content) > cap:
            raise ToolError(f"{url} exceeded the {cap} byte cap")
        return content

    def _ensure_allowed(self, url: str) -> None:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        parser = self._robots.get(origin)
        if parser is None:
            robots_url = f"{origin}/robots.txt"
            parser = RobotFileParser()
            try:
                self.limiter.wait(parsed.netloc)
                response = self._client.get(robots_url, headers={"User-Agent": self.user_agent})
                status = int(getattr(response, "status_code", 599))
                body = bytes(getattr(response, "content", b""))
                if status >= 400:
                    parser.parse([])
                else:
                    parser.parse(body.decode("utf-8", errors="replace").splitlines())
            except Exception:
                parser.parse([])
            self._robots[origin] = parser
        if not parser.can_fetch(self.user_agent, url):
            raise ToolError(f"robots.txt disallows {url}")

    def _cache_file(self, key: str):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.workspace.private_path("cache", "hf-headers", f"{digest}.bin")

    def _read_cache(self, key: str) -> bytes | None:
        path = self._cache_file(key)
        if not path.is_file():
            return None
        data = path.read_bytes()
        if len(data) > _MAX_HEADER:
            return None
        return data

    def _write_cache(self, key: str, body: bytes) -> None:
        path = self._cache_file(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def _safe_repo(repo: str) -> bool:
    if repo.count("/") != 1:
        return False
    left, right = repo.split("/", 1)
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    return bool(left) and bool(right) and set(left) <= allowed and set(right) <= allowed
