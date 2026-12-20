"""The bounded HTTPS text fetch behind the `instructions` URLs (spec R15, R16, AC11), over a fake transport."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from engine.client.fetch import Fetched, fetch_text

URL = "https://x.test/rules.md"
Handler = Callable[[httpx.Request], httpx.Response]


def _text(body: str | bytes = "be kind", status: int = 200, **headers: str) -> httpx.Response:
    return httpx.Response(status, content=body, headers={"content-type": "text/markdown; charset=utf-8", **headers})


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("no route", request=request)


def _hops(count: int) -> Handler:
    """A server that redirects `count` times and then answers."""

    def handler(request: httpx.Request) -> httpx.Response:
        hop = int(request.url.path.removeprefix("/hop") or 0) if request.url.path.startswith("/hop") else 0
        if hop < count:
            return httpx.Response(302, headers={"location": f"/hop{hop + 1}"})
        return _text("arrived")

    return handler


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (lambda r: _text("be kind"), Fetched("be kind", False, None)),
        (lambda r: _text(b"ok \xff end"), Fetched("ok \ufffd end", False, None)),
        (lambda r: httpx.Response(200, content=b"no type"), Fetched("no type", False, None)),
        (lambda r: _text("a" * 40_000), Fetched("a" * 32 * 1024, True, None)),
        (_hops(3), Fetched("arrived", False, None)),
        (lambda r: _text("gone", 500), Fetched(None, False, "HTTP 500")),
        (_timeout, Fetched(None, False, "timed out")),
        (_refused, Fetched(None, False, "unreachable")),
        (_hops(4), Fetched(None, False, "too many redirects")),
        (
            lambda r: httpx.Response(301, headers={"location": "http://x.test/rules.md"}),
            Fetched(None, False, "redirect to a non-https URL"),
        ),
        (
            lambda r: httpx.Response(200, content=b"\x00\x01", headers={"content-type": "application/octet-stream"}),
            Fetched(None, False, "not text (application/octet-stream)"),
        ),
    ],
    ids=[
        "ok", "invalid UTF-8 replaced", "no content type", "capped at 32 KB", "three redirects", "500", "timeout",
        "unreachable", "four redirects", "redirect to http", "binary",
    ],
)
async def test_fetch_text_gives_the_text_or_one_reason_and_never_raises(handler: Handler, expected: Fetched) -> None:
    # Bug caught: an uncaught httpx error ends the turn; a body is read whole; a redirect leaves https.
    assert await fetch_text(URL, transport=httpx.MockTransport(handler)) == expected


async def _drip() -> AsyncIterator[bytes]:
    for _ in range(25):  # 5 s in all, a byte at a time
        await asyncio.sleep(0.2)
        yield b"x"


async def _endless() -> AsyncIterator[bytes]:
    while True:
        yield b"a" * 1024


@pytest.mark.parametrize(
    ("body", "expected"),
    [(_drip, Fetched(None, False, "timed out")), (_endless, Fetched("a" * 32 * 1024, True, None))],
    ids=["a body that drips hits the total deadline", "an endless body is cut at the cap"],
)
async def test_a_slow_or_endless_body_ends_at_the_deadline_or_the_cap(body: Callable[[], AsyncIterator[bytes]], expected: Fetched) -> None:
    # Bug caught: no total deadline (a drip keeps the read timeout alive forever) or a body read without a streaming cap.
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=body(), headers={"content-type": "text/plain"}))
    start = time.monotonic()
    assert await fetch_text(URL, timeout=0.5, transport=transport) == expected
    assert time.monotonic() - start < 2


async def test_fetch_asks_for_an_identity_encoding_and_a_long_content_type_is_cut() -> None:
    # Bug caught: a compressed body read past the cap's meaning (a zip bomb); an unbounded server string in the reason.
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["accept-encoding"])
        return httpx.Response(200, content=b"x", headers={"content-type": "a/" + "b" * 500})

    got = await fetch_text(URL, transport=httpx.MockTransport(handler))
    assert seen == ["identity"] and got.reason is not None and len(got.reason) < 100
