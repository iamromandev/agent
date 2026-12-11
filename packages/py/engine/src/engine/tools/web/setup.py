"""The web tools of one run: the settings read once, the two HTTP clients (made on first use) and their tools."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from sdk.text import escape
from sdk.tools.base import Tool

from engine.tools.web.clients.fetch import WebClient
from engine.tools.web.clients.searx import SearxClient
from engine.tools.web.config import settings as config
from engine.tools.web.tools.fetch import WebFetch
from engine.tools.web.tools.search import WebSearch

WARNING_LIMIT = 200


class WebTools:
    """`web_fetch` always and `web_search` when `AGENT_SEARCH_URL` is valid. Invalid settings are launch warnings
    (`web: ...`) that keep the defaults; the clients open nothing until a tool is used."""

    def __init__(self, root: Path, environ: Mapping[str, str] | None = None) -> None:
        said: list[str] = []
        settings = config.load(root, said.append, environ)
        self.warnings = tuple(escape(f"web: {text}"[:WARNING_LIMIT]) for text in said)
        self.fetch: WebClient | None = WebClient(settings.fetch_timeout, settings.fetch_max_bytes)
        self.search: SearxClient | None = SearxClient(settings.search_url, settings.fetch_timeout) if settings.search_url else None
        self.tools: tuple[Tool, ...] = (WebFetch(self.fetch), *((WebSearch(self.search),) if self.search else ()))

    async def close(self) -> None:
        """Close both clients; the second is closed even when the first raises."""
        try:
            if self.fetch is not None:
                await self.fetch.aclose()
        finally:
            if self.search is not None:
                await self.search.aclose()

    def kill(self) -> None:
        # The clients open no process and the loop may be gone; drop them so nothing is closed late.
        self.fetch = None
        self.search = None
