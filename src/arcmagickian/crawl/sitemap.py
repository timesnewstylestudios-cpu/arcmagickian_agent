"""Read sitemap.xml and sitemap indexes with a small URL cap."""

from __future__ import annotations

from xml.etree import ElementTree

from arcmagickian.crawl.links import normalize_url
from arcmagickian.crawl.models import DEFAULT_SITEMAP_CAP
from arcmagickian.errors import ToolError
from arcmagickian.tools.scrape import Scraper, _decode

_NS = {
    "sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
}


def discover_sitemaps(scraper: Scraper, start_url: str, *, cap: int = DEFAULT_SITEMAP_CAP) -> list[str]:
    """Return page URLs listed by robots.txt sitemaps and ``/sitemap.xml``."""

    pages: list[str] = []
    seen_maps: set[str] = set()
    queue = list(scraper.sitemap_hints(start_url))
    while queue and len(pages) < cap:
        sitemap_url = queue.pop(0)
        normalised = normalize_url(sitemap_url) or sitemap_url
        if normalised in seen_maps:
            continue
        seen_maps.add(normalised)
        try:
            status, _final, body, content_type = scraper.fetch_bytes(sitemap_url, check_robots=True)
        except ToolError:
            continue
        if status >= 400 or not body:
            continue
        text = _decode(body, content_type or "application/xml")
        locs, nested = parse_sitemap(text)
        for item in nested:
            if item not in seen_maps:
                queue.append(item)
        for item in locs:
            url = normalize_url(item)
            if url and url not in pages:
                pages.append(url)
            if len(pages) >= cap:
                break
    return pages[:cap]


def parse_sitemap(text: str) -> tuple[list[str], list[str]]:
    """Return ``(page_locs, nested_sitemap_locs)``."""

    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return [], []
    tag = _local(root.tag)
    pages: list[str] = []
    nested: list[str] = []
    if tag == "sitemapindex":
        for node in root.findall("sm:sitemap", _NS) + root.findall("sitemap"):
            loc = _loc(node)
            if loc:
                nested.append(loc)
        return [], nested
    for node in root.findall("sm:url", _NS) + root.findall("url"):
        loc = _loc(node)
        if loc:
            pages.append(loc)
    if not pages:
        for node in root.iter():
            if _local(node.tag) == "loc" and node.text:
                pages.append(node.text.strip())
    return pages, nested


def _loc(node: ElementTree.Element) -> str:
    for child in list(node):
        if _local(child.tag) == "loc" and child.text:
            return child.text.strip()
    found = node.find("sm:loc", _NS)
    if found is not None and found.text:
        return found.text.strip()
    return ""


def _local(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag
