"""Transport adapters never need a live network."""

from arcmagickian.web.transport import ClientTransport, MappingTransport, open_transport


class FakeResponse:
    def __init__(self, status, body, url, content_type="text/plain"):
        self.status_code = status
        self.content = body if isinstance(body, bytes) else body.encode("utf-8")
        self.url = url
        self.headers = {"content-type": content_type}


class FakeClient:
    def __init__(self, pages):
        self.pages = pages

    def get(self, url, headers=None):
        if url not in self.pages:
            return FakeResponse(404, b"missing", url)
        status, body, ctype = self.pages[url]
        return FakeResponse(status, body, url, ctype)


def test_mapping_transport_caps_bytes_and_records_calls():
    transport = MappingTransport({"http://docs.test/a": (200, b"abcdef", "text/plain")})
    response = transport.get("http://docs.test/a", max_bytes=3)
    assert response.body == b"abc"
    assert transport.calls == ["http://docs.test/a"]
    missing = transport.get("http://docs.test/nope")
    assert missing.status_code == 404


def test_client_transport_wraps_get():
    client = FakeClient({"http://docs.test/a": (200, b"hello", "text/plain")})
    transport = ClientTransport(client)
    response = transport.get("http://docs.test/a", max_bytes=100)
    assert response.body == b"hello"
    opened, owns = open_transport(user_agent="test", client=client)
    assert owns is False
    assert opened.get("http://docs.test/a").status_code == 200
