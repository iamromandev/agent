from __future__ import annotations

from pathlib import Path

import pytest
from src.search_web import SearchHit
from src.testing.fakes import FakeSearcher
from src.tools.base import Prepared, ToolContext, ToolResult
from src.tools.web_search import WebSearch


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path, bash_timeout=5.0)


def hit(n: int, title: str = "", snippet: str = "snip") -> SearchHit:
    return SearchHit(title or f"Title {n}", f"https://example.com/{n}", snippet)


async def run(searcher: FakeSearcher, ctx: ToolContext, **args: object) -> ToolResult:
    args.setdefault("query", "textual")
    prepared = await WebSearch(searcher).prepare(args, ctx)
    assert isinstance(prepared, Prepared)
    return await prepared.execute()


async def test_501_char_query_is_refused_and_500_is_accepted(ctx: ToolContext) -> None:
    searcher = FakeSearcher([hit(1)])
    result = await WebSearch(searcher).prepare({"query": "q" * 501}, ctx)
    assert isinstance(result, ToolResult) and result.is_error and "longer than 500" in result.output
    assert searcher.calls == []
    assert isinstance(await WebSearch(searcher).prepare({"query": "q" * 500}, ctx), Prepared)
