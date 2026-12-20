"""A bounded HTTPS text fetch, for the `instructions` URLs: https only (also across redirects), a deadline, a body
cap, text content types. It never raises: a failure is a `reason` the caller shows."""

from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass

import httpx

REDIRECTS = frozenset({301, 302, 303, 307, 308})


@dataclass(frozen=True)
class Fetched:
    text: str | None  # decoded UTF-8 (invalid bytes replaced); None when the fetch failed
    capped: bool = False  # the body was longer than the limit and was cut
    reason: str | None = None  # why it failed, as a short phrase for a warning


def _failed(reason: str) -> Fetched:
    return Fetched(None, False, reason)


async def _read_capped(response: httpx.Response, limit: int) -> bytes:
    """At most `limit` bytes of the body; the rest is never read."""
    body = b""
    async for part in response.aiter_bytes():
        body += part
        if len(body) >= limit:
            return body[:limit]
    return body


async def _get(client: httpx.AsyncClient, url: str, limit: int, max_redirects: int) -> Fetched:
    target = httpx.URL(url)
    raw = b""
    for hop in range(max_redirects + 1):
        async with client.stream("GET", target, headers={"Accept": "text/plain, text/markdown, text/*;q=0.9", "Accept-Encoding": "identity"}) as response:
            if response.status_code in REDIRECTS and "location" in response.headers:
                if hop == max_redirects:
                    return _failed("too many redirects")
                target = response.url.join(response.headers["location"])
                if target.scheme != "https":
                    return _failed("redirect to a non-https URL")
                continue
            if not 200 <= response.status_code < 300:
                return _failed(f"HTTP {response.status_code}")
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind and not kind.startswith("text/"):
                return _failed(f"not text ({kind[:60]})")
            raw = await _read_capped(response, limit + 1)
            break
    capped = len(raw) > limit
    if capped:
        raw = raw[:limit]
    # Not final when cut: a character split by the limit is dropped, while invalid bytes before it become U+FFFD.
    text = codecs.getincrementaldecoder("utf-8")(errors="replace").decode(raw, final=not capped)
    return Fetched(text, capped)


async def fetch_text(
    url: str,
    *,
    timeout: float = 5.0,
    limit: int = 32 * 1024,
    max_redirects: int = 3,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Fetched:
    """The text at an `https` URL: at most `limit` bytes, within `timeout` seconds in all, after at most `max_redirects`
    redirects (each one to `https` too). `transport` is for tests. Never raises (cancellation excepted)."""
    try:
        async with (
            asyncio.timeout(timeout),
            httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(timeout), transport=transport) as client,
        ):
            return await _get(client, url, limit, max_redirects)
    except (TimeoutError, httpx.TimeoutException):
        return _failed("timed out")
    except Exception:  # an unreachable host, a refused TLS handshake, a bad URL or Location header: all one reason
        return _failed("unreachable")
