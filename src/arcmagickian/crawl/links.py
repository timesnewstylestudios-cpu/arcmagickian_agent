"""Normalise URLs and pull links out of HTML."""

from __future__ import annotations

from urllib.parse import urldefrag, urljoin, urlparse

from selectolax.lexbor import LexborHTMLParser


def normalize_url(url: str) -> str:
    cleaned, _frag = urldefrag(url.strip())
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    host = parsed.hostname.lower() if parsed.hostname else parsed.netloc.lower()
    port = parsed.port
    if port and not ((parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    else:
        netloc = host
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme}://{netloc}{path}{query}"


def host_of(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname:
        return parsed.hostname.lower()
    return parsed.netloc.lower()


def path_of(url: str) -> str:
    parsed = urlparse(url)
    return parsed.path or "/"


def extract_links(base_url: str, html: str) -> list[tuple[str, str]]:
    """Return ``(absolute_url, anchor_text)`` pairs."""

    tree = LexborHTMLParser(html)
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for node in tree.css("a"):
        href = node.attributes.get("href") if node.attributes else None
        if not href:
            continue
        absolute = normalize_url(urljoin(base_url, href.strip()))
        if not absolute or absolute in seen:
            continue
        seen.add(absolute)
        anchor = node.text(separator=" ", strip=True) or ""
        found.append((absolute, anchor[:200]))
    return found
