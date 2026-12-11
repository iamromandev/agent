from __future__ import annotations

from engine.mcp.config import check_url


def test_check_url_applies_the_address_rule() -> None:
    # Bug caught: a credential in the URL, or plain http to a non-loopback host, is accepted for a remote server.
    cases = {
        "https://example.com/mcp": False,
        "http://127.0.0.1:8000/mcp": False,
        "http://localhost/mcp": False,
        "http://[::1]:8000/mcp": False,
        "http://example.com/mcp": True,
        "http://127.evil.com/mcp": True,
        "https://user:pw@example.com/mcp": True,
        "ftp://example.com/mcp": True,
    }
    wrong = {url: refused for url, refused in cases.items() if (check_url(url) is not None) is not refused}
    assert not wrong, wrong
