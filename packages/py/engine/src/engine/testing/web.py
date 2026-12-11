"""Test doubles for the web tools."""

from __future__ import annotations

from engine.tools.web.clients.contract import FetchResponse
from engine.tools.web.clients.search_contract import SearchHit


class FakeFetcher:
    """A Fetcher that records the URLs it is asked for and returns a canned response or raises."""

    def __init__(self, response: object = None) -> None:
        self.response = response  # a FetchResponse, or an Exception to raise
        self.calls: list[str] = []

    async def fetch(self, url: str) -> FetchResponse:
        self.calls.append(url)
        if isinstance(self.response, Exception):
            raise self.response
        assert isinstance(self.response, FetchResponse), "FakeFetcher needs a canned response"
        return self.response


class FakeSearcher:
    """A Searcher that records (query, limit) calls and returns canned hits or raises."""

    def __init__(self, hits: object = None) -> None:
        self.hits = hits if hits is not None else []  # a list of SearchHit, or an Exception to raise
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        self.calls.append((query, limit))
        if isinstance(self.hits, Exception):
            raise self.hits
        assert isinstance(self.hits, list)
        return list(self.hits)  # not cut to limit: the tool must not rely on the client for that
