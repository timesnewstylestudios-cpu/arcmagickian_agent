"""Web scrape tool: robots.txt, per-host rate limit, cache, workspace saves.

Only http and https URLs are fetched. Pages and downloads are written
under the agent workspace. Nothing is fetched until the rate limiter and
robots.txt allow it.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from selectolax.lexbor import LexborHTMLParser

from arcmagickian.errors import SandboxError, ToolError
from arcmagickian.models.tools import ScrapeDocument, ScrapeRequest
from arcmagickian.textutil import normalize_space
from arcmagickian.workspace import Workspace

DEFAULT_USER_AGENT = "arcmagickian/0.5 (local research agent)"
_SLUG = re.compile(r"[^A-Za-z0-9._-]+")


class HttpClient(Protocol):
    def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response: ...


class RateLimiter:
    """One request per ``interval`` seconds for each host."""

    def __init__(
        self,
        interval: float,
        *,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.interval = max(0.0, interval)
        self.clock = clock or time.monotonic
        self.sleeper = sleeper or time.sleep
        self._next: dict[str, float] = {}

    def wait(self, host: str) -> float:
        """Block until ``host`` may be contacted. Returns the delay actually slept."""

        if self.interval <= 0:
            return 0.0
        now = float(self.clock())
        earliest = self._next.get(host, now)
        delay = earliest - now
        slept = 0.0
        if delay > 0:
            self.sleeper(delay)
            slept = delay
            now = float(self.clock())
        self._next[host] = now + self.interval
        return slept


def html_to_text(html: str) -> tuple[str, str, list[str]]:
    """Return ``(title, text, headings)`` from an HTML document."""

    tree = LexborHTMLParser(html)
    title_node = tree.css_first("title")
    title = title_node.text(strip=True) if title_node is not None else ""
    for node in tree.css("script, style, noscript, template"):
        node.decompose()
    headings = []
    for node in tree.css("h1, h2, h3"):
        heading = node.text(separator=" ", strip=True)
        if heading:
            headings.append(heading)
    blocks: list[str] = []
    for node in tree.css("h1, h2, h3, h4, p, li, pre, td, th, blockquote"):
        block = node.text(separator=" ", strip=True)
        if block:
            blocks.append(block)
    if not blocks and tree.body is not None:
        body = tree.body.text(separator=" ", strip=True)
        if body:
            blocks.append(body)
    elif not blocks:
        fallback = tree.text(separator=" ", strip=True)
        if fallback:
            blocks.append(fallback)
    text = "\n".join(normalize_space(block) for block in blocks)
    return title, text, headings


def _slug(url: str) -> str:
    parsed = urlparse(url)
    base = _SLUG.sub("_", (parsed.path or "index").strip("/"))[:40] or "index"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{base}-{digest}"


def _textual(content_type: str, data: bytes) -> bool:
    kind = content_type.lower().split(";", 1)[0].strip()
    if kind.startswith("text/") or kind in {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
    }:
        return True
    if kind in {"", "application/octet-stream"} and data.lstrip()[:1] == b"<":
        return True
    return False


def _decode(data: bytes, content_type: str) -> str:
    charset = "utf-8"
    for piece in content_type.lower().split(";")[1:]:
        piece = piece.strip()
        if piece.startswith("charset="):
            charset = piece.split("=", 1)[1].strip() or "utf-8"
    try:
        return data.decode(charset, errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


class Scraper:
    """Fetch one URL into the workspace."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval: float = 1.0,
        max_bytes: int = 1_000_000,
        client: HttpClient | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.workspace = workspace
        self.user_agent = user_agent
        self.max_bytes = max_bytes
        self.limiter = RateLimiter(min_interval, clock=clock, sleeper=sleeper)
        self._robots: dict[str, RobotFileParser] = {}
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(20.0),
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )

    def close(self) -> None:
        if self._owns_client:
            closer = getattr(self._client, "close", None)
            if callable(closer):
                closer()

    def __enter__(self) -> "Scraper":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch(self, request: ScrapeRequest) -> ScrapeDocument:
        url = _require_http(request.url)
        if not request.refresh:
            cached = self._read_cache(url)
            if cached is not None:
                cached.from_cache = True
                return cached
        self._ensure_allowed(url)
        status, final_url, body, content_type = self._request(url)
        final_url = _require_http(final_url)
        if final_url != url:
            self._ensure_allowed(final_url)
        if status >= 400:
            raise ToolError(f"fetch failed with HTTP {status} for {url}")
        document = self._store(url, final_url, status, body, content_type, from_cache=False)
        self._write_cache(url, document)
        return document

    def _ensure_allowed(self, url: str) -> None:
        if not self._robots_allow(url):
            raise ToolError(f"robots.txt disallows {url}")

    def _robots_allow(self, url: str) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        parser = self._robots.get(origin)
        if parser is None:
            robots_url = f"{origin}/robots.txt"
            try:
                status, _, body, _ = self._request(robots_url)
            except ToolError:
                status, body = 599, b""
            parser = RobotFileParser()
            if status >= 400:
                parser.parse([])
            else:
                parser.parse(_decode(body, "text/plain").splitlines())
            self._robots[origin] = parser
        return bool(parser.can_fetch(self.user_agent, url))

    def _request(self, url: str) -> tuple[int, str, bytes, str]:
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,text/plain,*/*;q=0.1",
        }
        parsed = urlparse(url)
        self.limiter.wait(parsed.netloc)
        try:
            stream = getattr(self._client, "stream", None)
            if callable(stream):
                with stream("GET", url, headers=headers) as response:
                    buf = bytearray()
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        room = self.max_bytes - len(buf)
                        if room <= 0:
                            break
                        buf.extend(chunk[:room])
                    return (
                        int(response.status_code),
                        str(response.url),
                        bytes(buf),
                        str(response.headers.get("content-type", "")),
                    )
            response = self._client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise ToolError(f"fetch failed for {url}: {exc}") from exc
        except Exception as exc:
            raise ToolError(f"fetch failed for {url}: {exc}") from exc
        content = bytes(response.content[: self.max_bytes])
        return (
            int(response.status_code),
            str(response.url),
            content,
            str(response.headers.get("content-type", "")),
        )

    def _store(
        self,
        url: str,
        final_url: str,
        status: int,
        body: bytes,
        content_type: str,
        *,
        from_cache: bool,
    ) -> ScrapeDocument:
        slug = _slug(url)
        binary = not _textual(content_type, body)
        if binary:
            saved_html = self.workspace.write_bytes(
                f"downloads/{slug}.bin",
                body,
                overwrite=True,
            )
            document = ScrapeDocument(
                url=url,
                final_url=final_url,
                status_code=status,
                content_type=content_type,
                title="",
                text="",
                headings=[],
                saved_html=saved_html,
                saved_text=None,
                binary=True,
                from_cache=from_cache,
            )
        else:
            decoded = _decode(body, content_type)
            kind = content_type.lower()
            article = ""
            if "html" in kind or decoded.lstrip()[:1] == "<":
                title, text, headings = html_to_text(decoded)
                from arcmagickian.read.article import article_text

                article = article_text(decoded)
                saved_html = self.workspace.write_text(
                    f"scrapes/{slug}.html",
                    decoded,
                    overwrite=True,
                )
            else:
                title, headings = "", []
                text = normalize_space(decoded)
                saved_html = self.workspace.write_text(
                    f"scrapes/{slug}.txt",
                    decoded,
                    overwrite=True,
                )
            saved_text = self.workspace.write_text(
                f"scrapes/{slug}.body.txt",
                text,
                overwrite=True,
            )
            document = ScrapeDocument(
                url=url,
                final_url=final_url,
                status_code=status,
                content_type=content_type,
                title=title,
                text=text,
                article=article,
                headings=headings,
                saved_html=saved_html,
                saved_text=saved_text,
                binary=False,
                from_cache=from_cache,
            )
        meta_path = self.workspace.write_text(
            f"scrapes/{slug}.json",
            document.model_dump_json(indent=2),
            overwrite=True,
        )
        document.saved_meta = meta_path
        # Rewrite meta so it includes saved_meta. Same path, overwrite.
        self.workspace.write_text(
            f"scrapes/{slug}.json",
            document.model_dump_json(indent=2),
            overwrite=True,
        )
        return document

    def _cache_file(self, url: str):
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.workspace.private_path("cache", "scrape", f"{digest}.json")

    def _read_cache(self, url: str) -> ScrapeDocument | None:
        path = self._cache_file(url)
        if not path.is_file():
            return None
        try:
            return ScrapeDocument.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_cache(self, url: str, document: ScrapeDocument) -> None:
        path = self._cache_file(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document.model_dump_json(), encoding="utf-8")


def _require_http(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ToolError(
            f"only http and https URLs can be scraped, got {url!r}. "
            "Example: arcmagickian scrape --workspace ./ws --url https://example.com"
        )
    return url


def scrape(workspace: Workspace, request: ScrapeRequest, **kwargs: object) -> ScrapeDocument:
    with Scraper(workspace, **kwargs) as scraper:  # type: ignore[arg-type]
        return scraper.fetch(request)


def execute_scrape_tool(workspace: Workspace, call_id: str, arguments: dict, **kwargs: object):
    from arcmagickian.models.tools import ToolResultModel

    try:
        request = ScrapeRequest.model_validate(arguments)
        document = scrape(workspace, request, **kwargs)
    except (ToolError, SandboxError, ValueError) as exc:
        return ToolResultModel(call_id=call_id, ok=False, error=str(exc))
    return ToolResultModel(
        call_id=call_id,
        ok=True,
        content=document.text,
        saved_path=document.saved_text or document.saved_html,
        data=document.model_dump(),
    )
