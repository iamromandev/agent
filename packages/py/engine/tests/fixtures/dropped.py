"""A response whose status and headers arrive but whose body does not."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import httpx


class _DroppedBody(httpx.AsyncByteStream):
    def __init__(self, kind: type[httpx.HTTPError], closed: list[int], status: int) -> None:
        self._kind = kind
        self._closed = closed
        self._status = status

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error": '
        raise self._kind("boom")

    async def aclose(self) -> None:
        self._closed.append(self._status)


def dropped_body(
    status: int,
    closed: list[int],
    headers: dict[str, str] | None = None,
    kind: type[httpx.HTTPError] = httpx.ReadError,
) -> Callable[[httpx.Request], httpx.Response]:
    """A `MockTransport` handler. `closed` gets the status when the response is closed."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, stream=_DroppedBody(kind, closed, status))

    return handler
