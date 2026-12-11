"""The `web` plugin: `web_fetch` and, with `AGENT_SEARCH_URL` set, `web_search`."""

from __future__ import annotations

from collections.abc import Sequence

from sdk.plugins import PluginContext
from sdk.tools.base import Tool

from web.clients.fetch import WebClient
from web.clients.searx import SearxClient
from web.config import settings as config
from web.tools.fetch import WebFetch
from web.tools.search import WebSearch


class WebPlugin:
    name = "web"

    def __init__(self) -> None:
        self.fetch: WebClient | None = None
        self.search: SearxClient | None = None

    def tool_types(self) -> Sequence[type[Tool]]:
        return (WebFetch, WebSearch)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        settings = config.load(ctx.root, ctx.warn)
        # A second call reuses the clients: replacing one that was already used would leak its connections.
        if self.fetch is None:
            self.fetch = WebClient(settings.fetch_timeout, settings.fetch_max_bytes)
        tools: list[Tool] = [WebFetch(self.fetch)]
        if settings.search_url:
            if self.search is None:
                self.search = SearxClient(settings.search_url, settings.fetch_timeout)
            tools.append(WebSearch(self.search))
        return tools

    async def close(self) -> None:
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


plugin = WebPlugin()
