"""Polite crawl loop. Policy decisions come from Sigil; fetches reuse the scraper."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from arcmagickian.approve.gate import ApprovalGate, policy_gate
from arcmagickian.approve.models import ApprovalRequest
from arcmagickian.crawl.links import extract_links, host_of, normalize_url
from arcmagickian.crawl.models import (
    HARD_MAX_BYTES,
    HARD_MAX_DEPTH,
    HARD_MAX_PAGES,
    CrawlConfig,
    CrawlState,
    PageRecord,
    QueueItem,
    TraceEvent,
)
from arcmagickian.crawl.policy import evaluate_policy, load_policy_source
from arcmagickian.crawl.sitemap import discover_sitemaps
from arcmagickian.crawl.state import load_state, save_state
from arcmagickian.errors import ToolError
from arcmagickian.models.tools import ScrapeRequest
from arcmagickian.search.index import index_document, search
from arcmagickian.tools.scrape import DEFAULT_USER_AGENT, Scraper
from arcmagickian.web.transport import HttpTransport
from arcmagickian.workspace import Workspace

_EVENT_CAP = 200


def run_crawl(
    workspace: Workspace,
    config: CrawlConfig,
    *,
    client: Any | None = None,
    transport: HttpTransport | None = None,
    gate: ApprovalGate | None = None,
    clock: Callable[[], float] | None = None,
    sleeper: Callable[[float], None] | None = None,
) -> CrawlState:
    starts = [_require_start(url) for url in config.start_urls]
    start_hosts = sorted({host_of(url) for url in starts})
    policy_source = load_policy_source(workspace, config.policy_path)
    state = load_state(workspace, config.id) if config.resume else None
    if state is None:
        state = CrawlState(
            id=config.id,
            start_urls=starts,
            start_hosts=start_hosts,
            query=config.query,
            policy_source=policy_source,
            max_pages=config.max_pages,
            max_depth=config.max_depth,
            max_bytes=config.max_bytes,
            queue=[QueueItem(url=url, depth=0) for url in starts],
        )
    else:
        state.policy_source = policy_source or state.policy_source
        state.stopped = False
        state.stop_reason = ""
    if gate is None:
        if config.approve_policy == "prompt":
            gate = ApprovalGate(workspace, mode="prompt", decided_by="cli")
        else:
            gate = policy_gate(workspace, "approve" if config.approve_policy == "approve" else "deny")

    scraper = Scraper(
        workspace,
        user_agent=DEFAULT_USER_AGENT,
        min_interval=config.interval,
        client=client,
        transport=transport,
        clock=clock,
        sleeper=sleeper,
    )
    try:
        if config.sitemap and not config.resume:
            _enqueue_sitemaps(scraper, state)
        _loop(workspace, scraper, state, gate, refresh=config.refresh)
    finally:
        scraper.close()
        save_state(workspace, state)
    return state


def crawl_search(workspace: Workspace, query: str, *, crawl_id: str = "default", limit: int = 5) -> list[dict]:
    state = load_state(workspace, crawl_id)
    hits = search(workspace, query, limit=max(limit * 4, limit), snippets=True)
    if state is None or not state.indexed_paths:
        return hits[:limit]
    allowed = set(state.indexed_paths)
    filtered = [hit for hit in hits if hit["path"] in allowed]
    if filtered:
        return filtered[:limit]
    return hits[:limit]


def _loop(
    workspace: Workspace,
    scraper: Scraper,
    state: CrawlState,
    gate: ApprovalGate,
    *,
    refresh: bool,
) -> None:
    visited = set(state.visited)
    while state.queue:
        state.queue.sort(key=lambda item: (-item.relevance, item.depth, item.url))
        item = state.queue.pop(0)
        url = normalize_url(item.url)
        if not url or url in visited:
            continue
        if not _within_limits(state, gate):
            state.stopped = True
            state.stop_reason = state.stop_reason or "configured crawl limit"
            save_state(workspace, state)
            return
        start_host = state.start_hosts[0] if state.start_hosts else host_of(url)
        decision = evaluate_policy(
            state.policy_source,
            url=url,
            start_host=start_host,
            depth=item.depth,
            pages=state.pages,
            nbytes=state.bytes,
            max_depth=_effective_depth(state),
            max_pages=_effective_pages(state),
            max_bytes=_effective_bytes(state),
            query=state.query,
            anchor=item.anchor,
            from_sitemap=item.from_sitemap,
        )
        if decision.stop:
            _event(state, url, "stop", decision.reason(), decision.trace.text())
            state.stopped = True
            state.stop_reason = decision.reason()
            save_state(workspace, state)
            return
        offsite = host_of(url) not in set(state.start_hosts)
        if offsite or decision.need_approval:
            if not _approve_offsite(state, gate, url, decision.trace.text()):
                visited.add(url)
                state.visited.append(url)
                _event(state, url, "skip", "left the starting domains and approval was denied", decision.trace.text())
                state.records.append(PageRecord(url=url, depth=item.depth, status="skipped", reason="offsite denied"))
                save_state(workspace, state)
                continue
        elif decision.skip or (item.depth > 0 and not decision.follow):
            visited.add(url)
            state.visited.append(url)
            reason = decision.reason()
            _event(state, url, "skip", reason, decision.trace.text())
            state.records.append(PageRecord(url=url, depth=item.depth, status="skipped", reason=reason))
            save_state(workspace, state)
            continue
        try:
            scraper.crawl_delay(url)
            document = scraper.fetch(ScrapeRequest(url=url, refresh=refresh))
        except ToolError as exc:
            visited.add(url)
            state.visited.append(url)
            _event(state, url, "skip", str(exc), decision.trace.text())
            state.records.append(PageRecord(url=url, depth=item.depth, status="error", reason=str(exc)))
            save_state(workspace, state)
            continue
        visited.add(url)
        state.visited.append(url)
        body = document.article or document.text
        nbytes = len(body.encode("utf-8"))
        after = evaluate_policy(
            state.policy_source,
            url=document.final_url or url,
            start_host=start_host,
            depth=item.depth,
            pages=state.pages + 1,
            nbytes=state.bytes + nbytes,
            max_depth=_effective_depth(state),
            max_pages=_effective_pages(state),
            max_bytes=_effective_bytes(state),
            query=state.query,
            title=document.title,
            anchor=item.anchor,
            text=body,
            from_sitemap=item.from_sitemap,
        )
        saved = document.saved_text or document.saved_html or ""
        if saved:
            index_document(workspace, saved)
            if saved not in state.indexed_paths:
                state.indexed_paths.append(saved)
        state.pages += 1
        state.bytes += nbytes
        reason = after.reason() if after.follow or item.depth == 0 else decision.reason()
        _event(state, url, "crawl", reason, after.trace.text())
        state.records.append(
            PageRecord(
                url=url,
                final_url=document.final_url,
                depth=item.depth,
                title=document.title,
                saved_text=document.saved_text or "",
                saved_html=document.saved_html or "",
                bytes=nbytes,
                relevance=after.relevance,
                status="crawled",
                reason=reason,
            )
        )
        if after.stop:
            state.stopped = True
            state.stop_reason = after.reason()
            save_state(workspace, state)
            return
        html = ""
        if document.saved_html and not document.binary:
            try:
                html = workspace.read_text(document.saved_html)
            except Exception:
                html = ""
        if html and item.depth < _effective_depth(state):
            _enqueue_links(state, document.final_url or url, html, item.depth + 1, start_host)
        save_state(workspace, state)
    state.stopped = True
    state.stop_reason = state.stop_reason or "queue empty"
    save_state(workspace, state)


def _enqueue_sitemaps(scraper: Scraper, state: CrawlState) -> None:
    queued = {item.url for item in state.queue}
    for start in state.start_urls:
        try:
            found = discover_sitemaps(scraper, start)
        except ToolError:
            continue
        for url in found:
            if url in queued:
                continue
            queued.add(url)
            state.queue.append(QueueItem(url=url, depth=1, parent=start, from_sitemap=True))
            _event(state, url, "queue", "listed in sitemap.xml", "")


def _enqueue_links(state: CrawlState, base: str, html: str, depth: int, start_host: str) -> None:
    queued = {item.url for item in state.queue}
    visited = set(state.visited)
    for url, anchor in extract_links(base, html):
        if url in queued or url in visited:
            continue
        decision = evaluate_policy(
            state.policy_source,
            url=url,
            start_host=start_host,
            depth=depth,
            pages=state.pages,
            nbytes=state.bytes,
            max_depth=_effective_depth(state),
            max_pages=_effective_pages(state),
            max_bytes=_effective_bytes(state),
            query=state.query,
            anchor=anchor,
        )
        if decision.stop:
            _event(state, url, "skip", decision.reason(), decision.trace.text())
            continue
        offsite = host_of(url) not in set(state.start_hosts)
        if decision.skip and not offsite:
            _event(state, url, "skip", decision.reason(), decision.trace.text())
            continue
        if not decision.follow and not offsite:
            _event(state, url, "skip", decision.reason(), decision.trace.text())
            continue
        queued.add(url)
        state.queue.append(
            QueueItem(url=url, depth=depth, parent=base, anchor=anchor, relevance=decision.relevance)
        )
        action = "queue-offsite" if offsite else "queue"
        _event(state, url, action, decision.reason(), decision.trace.text())


def _within_limits(state: CrawlState, gate: ApprovalGate) -> bool:
    over_pages = state.pages >= state.max_pages
    over_bytes = state.bytes >= state.max_bytes
    if not over_pages and not over_bytes:
        return True
    if state.approved_limits:
        if state.pages >= HARD_MAX_PAGES or state.bytes >= HARD_MAX_BYTES:
            state.stop_reason = "hard crawl cap for 4 GB RAM"
            return False
        return True
    request = ApprovalRequest(
        id=f"{state.id}-limit-{state.pages}",
        kind="crawl-limit",
        action=(
            f"Continue crawl {state.id} past {state.max_pages} pages or {state.max_bytes} bytes "
            f"(now {state.pages} pages, {state.bytes} bytes)."
        ),
        why="The crawl reached the configured page or size cap for this 4 GB machine.",
        explanation=(
            f"pages={state.pages} max_pages={state.max_pages} "
            f"bytes={state.bytes} max_bytes={state.max_bytes} queue={len(state.queue)}"
        ),
        risk_notes=[
            "More pages use more RAM and disk inside the workspace.",
            "The hard cap stays at "
            f"{HARD_MAX_PAGES} pages and {HARD_MAX_BYTES} bytes.",
        ],
        details={"pages": state.pages, "bytes": state.bytes, "queue": len(state.queue)},
    )
    if gate.allow(request):
        state.approved_limits = True
        return state.pages < HARD_MAX_PAGES and state.bytes < HARD_MAX_BYTES
    state.stop_reason = "crawl limit denied"
    return False


def _approve_offsite(state: CrawlState, gate: ApprovalGate, url: str, trace: str) -> bool:
    if state.approved_offsite:
        return True
    request = ApprovalRequest(
        id=f"{state.id}-offsite",
        kind="crawl-offsite",
        action=f"Fetch {url}, which is outside the starting domains {', '.join(state.start_hosts)}.",
        why="The crawl policy queued a URL whose host is not one of the start hosts.",
        explanation=trace,
        risk_notes=[
            "The fetch still obeys robots.txt, the host interval, and the size cap.",
            "Later onion fetches will use this same approval record.",
        ],
        details={"url": url, "start_hosts": state.start_hosts},
    )
    if gate.allow(request):
        state.approved_offsite = True
        return True
    return False


def _effective_pages(state: CrawlState) -> int:
    return HARD_MAX_PAGES if state.approved_limits else state.max_pages


def _effective_depth(state: CrawlState) -> int:
    return HARD_MAX_DEPTH if state.approved_limits else state.max_depth


def _effective_bytes(state: CrawlState) -> int:
    return HARD_MAX_BYTES if state.approved_limits else state.max_bytes


def _event(state: CrawlState, url: str, action: str, reason: str, trace: str) -> None:
    state.events.append(TraceEvent(url=url, action=action, reason=reason, trace=trace[:4000]))
    if len(state.events) > _EVENT_CAP:
        state.events = state.events[-_EVENT_CAP:]


def _require_start(url: str) -> str:
    normalised = normalize_url(url)
    parsed = urlparse(url)
    if not normalised or parsed.scheme not in {"http", "https"}:
        raise ToolError(
            f"only http and https URLs can be crawled, got {url!r}. "
            "Example: arcmagickian crawl run --workspace ./ws --url https://example.com --approve-policy deny"
        )
    return normalised
