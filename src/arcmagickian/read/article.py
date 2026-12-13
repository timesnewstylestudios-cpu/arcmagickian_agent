"""Readability-style extraction with selectolax. No extra native library."""

from __future__ import annotations

from selectolax.lexbor import LexborHTMLParser


def article_text(html: str) -> str:
    """Return the densest block of prose, dropping menus and scripts."""

    if not html or not html.strip():
        return ""
    tree = LexborHTMLParser(html)
    for selector in ("script", "style", "noscript", "svg", "nav", "footer", "form"):
        for node in tree.css(selector):
            node.decompose()
    best_score = -1
    best = ""
    for selector in ("article", "main", "p", "div", "section"):
        for node in tree.css(selector):
            text = " ".join((node.text(separator=" ") or "").split())
            if len(text) < 40:
                continue
            links = " ".join(link.text() or "" for link in node.css("a"))
            score = len(text) - len(links)
            if score > best_score:
                best_score = score
                best = text
    if best:
        return best
    body = tree.body
    if body is None:
        return ""
    return " ".join((body.text(separator=" ") or "").split())
