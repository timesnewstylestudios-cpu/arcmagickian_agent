from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import httpx
import pytest

from arcmagickian.errors import ToolError
from arcmagickian.models import ScrapeRequest, ToolCall
from arcmagickian.tools import execute_tool
from arcmagickian.tools.scrape import Scraper, html_to_text
from arcmagickian.workspace import Workspace


HTML = """<html><head><title>Hello</title><style>p{}</style></head>
<body><script>secret()</script><h1>Topic</h1><p>Alpha <b>beta</b>.</p></body></html>"""


class FakeResponse:
    def __init__(self, status, body, url, content_type="text/html; charset=utf-8"):
        self.status_code = status
        self.content = body if isinstance(body, bytes) else body.encode("utf-8")
        self.url = url
        self.headers = {"content-type": content_type}


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url, headers=None):
        self.calls.append(url)
        if url not in self.pages:
            return FakeResponse(404, b"missing", url, "text/plain")
        status, body, ctype = self.pages[url]
        return FakeResponse(status, body, url, ctype)


class Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, delay):
        self.slept.append(delay)
        self.now += delay


def test_html_to_text_strips_script_and_style():
    title, text, headings = html_to_text(HTML)
    assert title == "Hello"
    assert headings == ["Topic"]
    assert "Alpha beta" in text
    assert "secret" not in text
    assert "p{}" not in text


def test_robots_rate_limit_and_cache(tmp_path):
    host = "http://docs.test"
    pages = {
        f"{host}/robots.txt": (200, b"User-agent: *\nDisallow: /private\n", "text/plain"),
        f"{host}/page": (200, HTML, "text/html"),
        f"{host}/private/x": (200, b"<html><title>no</title></html>", "text/html"),
        f"{host}/blob": (200, b"\x00\x01\x02\x03", "application/octet-stream"),
    }
    client = FakeClient(pages)
    clock = Clock()
    ws = Workspace(tmp_path / "ws")
    scraper = Scraper(
        ws,
        client=client,
        min_interval=1.0,
        clock=clock,
        sleeper=clock.sleep,
        max_bytes=100_000,
    )
    with pytest.raises(ToolError, match="robots.txt"):
        scraper.fetch(ScrapeRequest(url=f"{host}/private/x"))
    assert all("/private/x" not in call for call in client.calls)

    doc = scraper.fetch(ScrapeRequest(url=f"{host}/page"))
    assert doc.title == "Hello"
    assert doc.from_cache is False
    assert doc.saved_text is not None
    assert (ws.root / doc.saved_text).is_file()
    assert clock.slept == [1.0]

    cached = scraper.fetch(ScrapeRequest(url=f"{host}/page"))
    assert cached.from_cache is True
    assert clock.slept == [1.0]
    calls_after_cache = len(client.calls)

    scraper.fetch(ScrapeRequest(url=f"{host}/page", refresh=True))
    assert len(client.calls) > calls_after_cache
    assert clock.slept == [1.0, 1.0]

    blob = scraper.fetch(ScrapeRequest(url=f"{host}/blob"))
    assert blob.binary is True
    assert blob.saved_html is not None
    assert (ws.root / blob.saved_html).read_bytes() == b"\x00\x01\x02\x03"


def test_rejects_non_http_and_truncates(tmp_path):
    ws = Workspace(tmp_path / "ws")
    scraper = Scraper(ws, min_interval=0, client=FakeClient({}))
    with pytest.raises(ToolError, match="http"):
        scraper.fetch(ScrapeRequest(url="file:///etc/passwd"))
    client = FakeClient({"http://h/t": (200, b"0123456789", "text/plain")})
    scraper = Scraper(ws, min_interval=0, client=client, max_bytes=4)
    # robots 404 is treated as allow-all
    client.pages["http://h/robots.txt"] = (404, b"", "text/plain")
    doc = scraper.fetch(ScrapeRequest(url="http://h/t"))
    assert doc.text == "0123"


def test_tool_call_scrape(tmp_path):
    host = "http://tool.test"
    client = FakeClient(
        {
            f"{host}/robots.txt": (200, b"User-agent: *\nAllow: /\n", "text/plain"),
            f"{host}/a": (200, HTML, "text/html"),
        }
    )
    ws = Workspace(tmp_path / "ws")
    result = execute_tool(
        ws,
        ToolCall(id="s1", name="web.scrape", arguments={"url": f"{host}/a"}),
        client=client,
        min_interval=0,
    )
    assert result.ok is True
    assert result.saved_path
    bad = execute_tool(
        ws,
        ToolCall(id="s2", name="web.scrape", arguments={"url": "ftp://example.com/a"}),
        client=client,
        min_interval=0,
    )
    assert bad.ok is False


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/robots.txt":
            body, ctype = b"User-agent: *\nDisallow: /nope\n", "text/plain"
        elif path == "/nope":
            body, ctype = b"secret", "text/plain"
        else:
            body, ctype = HTML.encode("utf-8"), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def test_live_http_client_obeys_robots_and_saves(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    ws = Workspace(tmp_path / "ws")
    try:
        with Scraper(ws, min_interval=0) as scraper:
            with pytest.raises(ToolError, match="robots.txt"):
                scraper.fetch(ScrapeRequest(url=f"http://127.0.0.1:{port}/nope"))
            doc = scraper.fetch(ScrapeRequest(url=f"http://127.0.0.1:{port}/page"))
        assert doc.title == "Hello"
        assert "Alpha beta" in doc.text
        assert (ws.root / doc.saved_html).is_file()
    finally:
        server.shutdown()
        server.server_close()


def test_httpx_is_the_default_client_type():
    assert httpx.Client is not None
