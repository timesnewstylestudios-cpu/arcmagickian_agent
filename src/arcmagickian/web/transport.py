"""Replaceable HTTP transport.

The scraper and crawler call ``HttpTransport.get``. Tests inject a fake.
A later change can add a SOCKS transport that talks to a local Tor daemon
without rewriting robots, rate limits, or the workspace jail.
"""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from arcmagickian.errors import ToolError

DEFAULT_TIMEOUT = 20.0


class TransportResponse:
    """One GET result, already truncated to the byte cap."""

    def __init__(
        self,
        *,
        status_code: int,
        url: str,
        body: bytes,
        content_type: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.url = str(url)
        self.body = bytes(body)
        self.content_type = str(content_type or "")
        self.headers = dict(headers or {})


class HttpTransport(Protocol):
    """GET one URL. Implementations must not follow a scheme the caller rejected."""

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int = 1_000_000,
    ) -> TransportResponse: ...

    def close(self) -> None: ...


class HttpxTransport:
    """Direct HTTP(S) fetch. ``proxy`` is unused in PR 1 and reserved for Tor."""

    def __init__(
        self,
        *,
        user_agent: str,
        timeout: float = DEFAULT_TIMEOUT,
        proxy: str | None = None,
    ) -> None:
        self.user_agent = user_agent
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(timeout),
            "follow_redirects": True,
            "headers": {"User-Agent": user_agent},
        }
        if proxy:
            kwargs["proxy"] = proxy
        self._client = httpx.Client(**kwargs)

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int = 1_000_000,
    ) -> TransportResponse:
        try:
            with self._client.stream("GET", url, headers=headers) as response:
                buf = bytearray()
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    room = max_bytes - len(buf)
                    if room <= 0:
                        break
                    buf.extend(chunk[:room])
                header_map = {str(key).lower(): str(value) for key, value in response.headers.items()}
                return TransportResponse(
                    status_code=int(response.status_code),
                    url=str(response.url),
                    body=bytes(buf),
                    content_type=str(response.headers.get("content-type", "")),
                    headers=header_map,
                )
        except httpx.HTTPError as exc:
            raise ToolError(f"fetch failed for {url}: {exc}") from exc

    def close(self) -> None:
        self._client.close()


class ClientTransport:
    """Wrap a test double or any object with ``get(url, headers=...)``."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int = 1_000_000,
    ) -> TransportResponse:
        stream = getattr(self.client, "stream", None)
        if callable(stream):
            try:
                with stream("GET", url, headers=headers) as response:
                    buf = bytearray()
                    iterator = getattr(response, "iter_bytes", None)
                    if callable(iterator):
                        for chunk in iterator():
                            if not chunk:
                                continue
                            room = max_bytes - len(buf)
                            if room <= 0:
                                break
                            buf.extend(chunk[:room])
                    else:
                        buf.extend(bytes(getattr(response, "content", b""))[:max_bytes])
                    header_map = {
                        str(key).lower(): str(value)
                        for key, value in getattr(response, "headers", {}).items()
                    }
                    return TransportResponse(
                        status_code=int(response.status_code),
                        url=str(response.url),
                        body=bytes(buf),
                        content_type=str(getattr(response, "headers", {}).get("content-type", "")),
                        headers=header_map,
                    )
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(f"fetch failed for {url}: {exc}") from exc
        try:
            response = self.client.get(url, headers=headers)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"fetch failed for {url}: {exc}") from exc
        body = bytes(getattr(response, "content", b""))[:max_bytes]
        headers_obj = getattr(response, "headers", {}) or {}
        header_map = {str(key).lower(): str(value) for key, value in headers_obj.items()}
        return TransportResponse(
            status_code=int(response.status_code),
            url=str(getattr(response, "url", url)),
            body=body,
            content_type=str(headers_obj.get("content-type", "")),
            headers=header_map,
        )

    def close(self) -> None:
        closer = getattr(self.client, "close", None)
        if callable(closer):
            closer()


class MappingTransport:
    """In-memory pages for tests. Never opens a socket."""

    def __init__(self, pages: dict[str, tuple[int, bytes | str, str]]) -> None:
        self.pages = pages
        self.calls: list[str] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int = 1_000_000,
    ) -> TransportResponse:
        del headers
        self.calls.append(url)
        if url not in self.pages:
            return TransportResponse(
                status_code=404,
                url=url,
                body=b"missing",
                content_type="text/plain",
            )
        status, body, content_type = self.pages[url]
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        return TransportResponse(
            status_code=int(status),
            url=url,
            body=raw[:max_bytes],
            content_type=content_type,
        )

    def close(self) -> None:
        return None


def open_transport(
    *,
    user_agent: str,
    client: Any | None = None,
    transport: HttpTransport | None = None,
    proxy: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[HttpTransport, bool]:
    """Return ``(transport, owns)``. ``proxy`` is reserved for a later Tor transport."""

    if transport is not None:
        return transport, False
    if client is not None:
        return ClientTransport(client), False
    return HttpxTransport(user_agent=user_agent, timeout=timeout, proxy=proxy), True
