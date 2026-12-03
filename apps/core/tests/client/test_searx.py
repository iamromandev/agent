from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from core.client import SearxClient

BASE = "http://searx.test:8888"


def _client(handler: Callable[[httpx.Request], httpx.Response], base: str = BASE, timeout: float = 15.0) -> SearxClient:
    return SearxClient(base, timeout, transport=httpx.MockTransport(handler))


def _json(results: Any) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, json={"results": results})




















