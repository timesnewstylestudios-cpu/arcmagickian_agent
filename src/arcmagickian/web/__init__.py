"""HTTP fetching with a replaceable transport.

PR 1 ships a direct httpx transport. A later Tor SOCKS transport can
implement the same ``HttpTransport`` protocol without changing the scraper
or the crawler.
"""

from arcmagickian.web.transport import (
    ClientTransport,
    HttpTransport,
    HttpxTransport,
    TransportResponse,
    open_transport,
)

__all__ = [
    "ClientTransport",
    "HttpTransport",
    "HttpxTransport",
    "TransportResponse",
    "open_transport",
]
