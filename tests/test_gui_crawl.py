"""Crawl desk helpers run without opening a window."""

from arcmagickian.gui.app import Desk
from arcmagickian.web.transport import MappingTransport
from arcmagickian.workspace import Workspace

HOME = """<html><head><title>Desk</title></head>
<body><p>Desk crawl page about cats.</p><a href="/next">Next</a></body></html>"""
NEXT = """<html><head><title>Next</title></head><body><p>Next page.</p></body></html>"""


def test_desk_crawl_status_and_search(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    host = "http://desk.test"
    transport = MappingTransport(
        {
            f"{host}/robots.txt": (200, "User-agent: *\nAllow: /\n", "text/plain"),
            f"{host}/sitemap.xml": (404, b"", "text/plain"),
            f"{host}/": (200, HOME, "text/html"),
            f"{host}/next": (200, NEXT, "text/html"),
        }
    )
    desk = Desk(workspace)
    text = desk.crawl_run(f"{host}/", interval=0, transport=transport, approve_policy="deny")
    assert "pages:" in text
    assert "pages:" in desk.crawl_status()
    found = desk.crawl_search("cats")
    assert "hits:" in found
