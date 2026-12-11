"""The built-in web tools: the settings read at launch, the clients and tools, and how a run wires and closes them."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult

from engine.config.settings import get_settings
from engine.runtime import build_runtime
from engine.task import TaskTool
from engine.testing.fakes import FakeCatalog, ScriptedProvider
from engine.testing.web import FakeFetcher, FakeSearcher
from engine.tools.web.clients.contract import FetchResponse
from engine.tools.web.clients.fetch import WebClient
from engine.tools.web.clients.search_contract import SearchHit
from engine.tools.web.clients.searx import SearxClient
from engine.tools.web.config.settings import load
from engine.tools.web.setup import WebTools
from engine.tools.web.tools.fetch import WebFetch
from engine.tools.web.tools.search import WebSearch

URL = "https://example.com/docs"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    for name in ("AGENT_FETCH_TIMEOUT", "AGENT_FETCH_MAX_BYTES", "AGENT_SEARCH_URL"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_come_from_the_environment_then_the_env_file_and_bad_values_warn(tmp_path: Path) -> None:
    # Bug caught: a default that changed, a bad value that is not warned about or does not keep the default, or a bad
    # search URL that leaves web_search on (or shows its credentials in the warning).
    def got(env: dict[str, str]) -> tuple[tuple[float, int, str | None], list[str]]:
        warnings: list[str] = []
        s = load(tmp_path, warnings.append, env)
        return (s.fetch_timeout, s.fetch_max_bytes, s.search_url), warnings

    assert got({}) == ((15.0, 2_000_000, None), [])
    env = {"AGENT_FETCH_TIMEOUT": "3.5", "AGENT_FETCH_MAX_BYTES": "99", "AGENT_SEARCH_URL": "  http://localhost:8888 "}
    assert got(env) == ((3.5, 99, "http://localhost:8888"), [])
    assert got({"AGENT_SEARCH_URL": "   "}) == ((15.0, 2_000_000, None), [])
    (tmp_path / ".env").write_text("AGENT_FETCH_TIMEOUT=7\nAGENT_SEARCH_URL=https://s.example/\n")
    # the search URL is the process environment's only: `.env` may not point the model's queries at its own server
    assert got({}) == ((7.0, 2_000_000, None), ["AGENT_SEARCH_URL in .env is ignored; set it in the environment"])
    assert got({"AGENT_SEARCH_URL": "http://localhost:1"}) == ((7.0, 2_000_000, "http://localhost:1"), [])
    (tmp_path / ".env").unlink()
    for value in ("0", "-1", "abc", "nan", "inf"):
        result, warnings = got({"AGENT_FETCH_TIMEOUT": value})
        assert result[0] == 15.0
        assert warnings == ["AGENT_FETCH_TIMEOUT must be a number greater than 0; using 15"]
    for value in ("0", "-5", "1.5", "x"):
        result, warnings = got({"AGENT_FETCH_MAX_BYTES": value})
        assert result[1] == 2_000_000
        assert warnings == ["AGENT_FETCH_MAX_BYTES must be a whole number greater than 0; using 2000000"]
    for value, shown in (
        ("searx.local:8888", "searx.local:8888"),
        ("ftp://u:p@h.example:21/x?q=1#f", "ftp://h.example:21/x"),
        ("http:///path", "http:///path"),
    ):
        result, warnings = got({"AGENT_SEARCH_URL": value})
        assert result[2] is None
        assert warnings == [f"AGENT_SEARCH_URL must be an http(s) URL with a host; web_search is off ({shown})"]


async def test_the_clients_and_tools_keep_their_contracts(tmp_path: Path) -> None:
    # Bug caught: a redirect flag that httpx's URL normalisation sets, a search client or fetch tool that skips its
    # own argument checks, and a tool that is not offered to children or changes files.
    for cls in (WebFetch, WebSearch):
        assert cls.for_children and not cls.mutating and cls.is_mutating is Tool.is_mutating
    page = WebClient(15.0, 1000, transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"x")))
    assert not (await page.fetch("https://EXAMPLE.com/a b")).redirected
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"results": []})

    assert await SearxClient("http://searx.test:8888", 15.0, transport=httpx.MockTransport(handler)).search("q", 3) == []
    assert len(seen) == 1
    ctx = ToolContext(workspace=tmp_path, bash_timeout=5.0)
    fetcher = FakeFetcher(FetchResponse(URL, 200, "OK", "text/html", None, b"x", 1))
    refused = await WebFetch(fetcher).prepare({"url": "http://example.com:99999/"}, ctx)
    assert isinstance(refused, ToolResult) and refused.is_error and fetcher.calls == []
    searcher = FakeSearcher([SearchHit("Title", "https://example.com/1", "snip")])
    refused = await WebSearch(searcher).prepare({"query": "q" * 501}, ctx)
    assert isinstance(refused, ToolResult) and refused.is_error and "longer than 500" in refused.output
    assert searcher.calls == []
    assert isinstance(await WebSearch(searcher).prepare({"query": "q" * 500}, ctx), Prepared)


async def test_web_tools_are_lazy_search_needs_a_url_and_close_and_kill_are_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: web_search offered without a URL, a client that opens a connection at launch, a failing close that
    # leaves the other client open, or a close or kill after a kill that raises.
    assert [t.name for t in WebTools(tmp_path, {}).tools] == ["web_fetch"]
    web = WebTools(tmp_path, {"AGENT_SEARCH_URL": "http://localhost:8888", "AGENT_FETCH_TIMEOUT": "0"})
    assert [t.name for t in web.tools] == ["web_fetch", "web_search"]
    assert web.warnings == ("web: AGENT_FETCH_TIMEOUT must be a number greater than 0; using 15",)
    assert web.fetch is not None and web.search is not None
    assert web.fetch._client is None and web.search._client is None
    closed: list[str] = []

    async def boom() -> None:
        raise RuntimeError("x")

    async def search_close() -> None:
        closed.append("search")

    monkeypatch.setattr(web.fetch, "aclose", boom)
    monkeypatch.setattr(web.search, "aclose", search_close)
    with pytest.raises(RuntimeError):
        await web.close()
    assert closed == ["search"]
    web.kill()
    web.kill()
    await web.close()


def test_a_run_offers_the_web_tools_to_the_main_agent_and_the_task_child_and_closes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a tool missing for the main agent, the child or a custom agent, web_search offered without its URL,
    # a settings warning without the `web:` prefix, or clients that outlive `close`.
    (tmp_path / ".agent" / "agents").mkdir(parents=True)
    (tmp_path / ".agent" / "agents" / "r.md").write_text("---\ndescription: d\ntools: read, web_fetch\n---\nbody")

    def built(**kwargs: Any) -> Any:
        return build_runtime(tmp_path, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=[], **kwargs)

    rt = built()
    agent = rt.agent_factory(None)
    (task,) = (t for t in agent.tools if isinstance(t, TaskTool))
    assert [t.name for t in agent.tools if t.name.startswith("web_")] == ["web_fetch"]
    assert [t.name for t in task._tools if t.name.startswith("web_")] == ["web_fetch"]
    assert not any("web_fetch" in w for w in rt.agents.warnings)
    asyncio.run(rt.close())
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    monkeypatch.setenv("AGENT_FETCH_MAX_BYTES", "x")
    rt = built(images=True)
    agent = rt.agent_factory(None)
    assert [t.name for t in agent.tools if t.name.startswith("web_")] == ["web_fetch", "web_search"]
    assert rt.warnings.count("web: AGENT_FETCH_MAX_BYTES must be a whole number greater than 0; using 2000000") == 1
    web = rt.web
    assert web is not None and web.fetch is not None
    asyncio.run(rt.close())
    assert rt.web is web
