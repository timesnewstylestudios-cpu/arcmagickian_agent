"""Sigil crawl policy, politeness, resume, search, and approval. No network."""

from pathlib import Path

from arcmagickian.approve.store import load_audit
from arcmagickian.cli import main
from arcmagickian.crawl.crawler import crawl_search, run_crawl
from arcmagickian.crawl.models import CrawlConfig
from arcmagickian.crawl.policy import evaluate_policy, load_policy_source
from arcmagickian.crawl.sitemap import parse_sitemap
from arcmagickian.crawl.state import load_state
from arcmagickian.sigil.expr import eval_expr
from arcmagickian.web.transport import MappingTransport
from arcmagickian.workspace import Workspace

EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "arcmagickian" / "data" / "sigil"

HOME = """<html><head><title>Cats</title></head>
<body><h1>Cats</h1><p>Cats hunt at dusk.</p>
<a href="/about">About cats</a>
<a href="/login">Login</a>
<a href="http://other.test/x">Offsite</a>
</body></html>"""

ABOUT = """<html><head><title>About</title></head>
<body><p>About this cat site.</p><a href="/">Home</a></body></html>"""

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://docs.test/about</loc></url>
</urlset>
"""


class Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, delay):
        self.slept.append(delay)
        self.now += delay


def _pages():
    host = "http://docs.test"
    return {
        f"{host}/robots.txt": (
            200,
            "User-agent: *\nCrawl-delay: 2\nDisallow: /private\nSitemap: http://docs.test/sitemap.xml\n",
            "text/plain",
        ),
        f"{host}/sitemap.xml": (200, SITEMAP, "application/xml"),
        f"{host}/": (200, HOME, "text/html"),
        f"{host}/about": (200, ABOUT, "text/html"),
        f"{host}/login": (200, "<html><title>Login</title><p>secret</p></html>", "text/html"),
        f"{host}/private": (200, "<html><title>No</title></html>", "text/html"),
        "http://other.test/robots.txt": (200, "User-agent: *\nAllow: /\n", "text/plain"),
        "http://other.test/x": (200, "<html><title>Other</title><p>Offsite page</p></html>", "text/html"),
        "http://other.test/sitemap.xml": (404, b"", "text/plain"),
    }


def test_string_builtins_and_policy_trace():
    assert eval_expr(
        __import__("arcmagickian.sigil.parser", fromlist=["parse"]).parse('(contains "Cats hunt" "hunt")').forms[0],
        {},
    )
    source = (EXAMPLES / "crawl_default.sigil").read_text(encoding="utf-8")
    decision = evaluate_policy(
        source,
        url="http://docs.test/about",
        start_host="docs.test",
        depth=1,
        pages=1,
        nbytes=100,
        max_depth=2,
        max_pages=20,
        max_bytes=8_000_000,
        query="cats",
        title="About",
        anchor="About cats",
    )
    assert decision.follow is True
    assert decision.skip is False
    assert "follow" in decision.trace.text()
    skipped = evaluate_policy(
        source,
        url="http://docs.test/login",
        start_host="docs.test",
        depth=1,
        pages=1,
        nbytes=100,
        max_depth=2,
        max_pages=20,
        max_bytes=8_000_000,
    )
    assert skipped.skip is True
    offsite = evaluate_policy(
        source,
        url="http://other.test/x",
        start_host="docs.test",
        depth=1,
        pages=1,
        nbytes=100,
        max_depth=2,
        max_pages=20,
        max_bytes=8_000_000,
    )
    assert offsite.need_approval is True


def test_parse_sitemap_and_examples_validate():
    pages, nested = parse_sitemap(SITEMAP)
    assert pages == ["http://docs.test/about"]
    assert nested == []
    for name in ("crawl_default.sigil", "crawl_same_site.sigil", "crawl_query.sigil"):
        source = (EXAMPLES / name).read_text(encoding="utf-8")
        evaluate_policy(
            source,
            url="http://docs.test/",
            start_host="docs.test",
            depth=0,
            pages=0,
            nbytes=0,
            max_depth=2,
            max_pages=20,
            max_bytes=8_000_000,
            query="cats",
        )


def test_crawl_follows_policy_robots_sitemap_and_indexes(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    transport = MappingTransport(_pages())
    clock = Clock()
    config = CrawlConfig(
        start_urls=["http://docs.test/"],
        interval=0,
        approve_policy="deny",
        query="cats",
    )
    state = run_crawl(workspace, config, transport=transport, clock=clock, sleeper=clock.sleep)
    crawled = {row.url for row in state.records if row.status == "crawled"}
    assert "http://docs.test/" in crawled
    assert "http://docs.test/about" in crawled
    assert "http://docs.test/login" not in crawled
    assert "http://other.test/x" not in crawled
    assert any(event.action == "skip" and "login" in event.url for event in state.events)
    assert any("sitemap" in event.reason for event in state.events)
    assert all("/private" not in call for call in transport.calls)
    assert clock.slept  # Crawl-delay 2 beats interval 0
    hits = crawl_search(workspace, "cats hunt")
    assert hits
    assert hits[0].get("snippet")
    saved = load_state(workspace, "default")
    assert saved is not None
    assert saved.pages >= 2
    denied = load_audit(workspace)
    assert any(row.kind == "crawl-offsite" and row.decision == "deny" for row in denied)


def test_offsite_approval_and_resume(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    transport = MappingTransport(_pages())
    first = run_crawl(
        workspace,
        CrawlConfig(start_urls=["http://docs.test/"], interval=0, max_pages=1, approve_policy="deny"),
        transport=transport,
    )
    assert first.pages == 1
    assert first.queue
    resumed = run_crawl(
        workspace,
        CrawlConfig(
            start_urls=["http://docs.test/"],
            interval=0,
            max_pages=1,
            approve_policy="approve",
            resume=True,
        ),
        transport=transport,
    )
    assert resumed.pages >= 1
    allowed = run_crawl(
        workspace,
        CrawlConfig(
            id="offsite",
            start_urls=["http://docs.test/"],
            interval=0,
            approve_policy="approve",
        ),
        transport=MappingTransport(_pages()),
    )
    crawled = {row.url for row in allowed.records if row.status == "crawled"}
    assert "http://other.test/x" in crawled
    assert allowed.approved_offsite is True


def test_crawl_cli_status_and_search(tmp_path, capsys, monkeypatch):
    workspace = tmp_path / "ws"
    transport = MappingTransport(_pages())

    def fake_run(ws, config, **kwargs):
        kwargs.pop("transport", None)
        return run_crawl(ws, config, transport=transport, **kwargs)

    monkeypatch.setattr("arcmagickian.crawl.cli.run_crawl", fake_run)
    code = main(
        [
            "crawl",
            "run",
            "--workspace",
            str(workspace),
            "--url",
            "http://docs.test/",
            "--interval",
            "0",
            "--approve-policy",
            "deny",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "pages:" in out
    assert main(["crawl", "status", "--workspace", str(workspace)]) == 0
    assert "visited:" in capsys.readouterr().out
    assert main(["crawl", "search", "--workspace", str(workspace), "--query", "cats"]) == 0
    search_out = capsys.readouterr().out
    assert "hits:" in search_out


def test_limit_approval_denied_stops(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    state = run_crawl(
        workspace,
        CrawlConfig(start_urls=["http://docs.test/"], interval=0, max_pages=1, approve_policy="deny"),
        transport=MappingTransport(_pages()),
    )
    assert state.pages == 1
    assert state.stopped is True
    rows = load_audit(workspace)
    assert any(row.kind == "crawl-limit" and row.decision == "deny" for row in rows)


def test_load_default_policy(tmp_path):
    text = load_policy_source(Workspace(tmp_path / "ws"))
    assert "crawl-budget" in text
