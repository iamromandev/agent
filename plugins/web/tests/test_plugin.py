"""The plugin object: tools with and without a search URL, close, kill, and the cost of loading it."""

from __future__ import annotations

import resource
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from sdk.plugins import Plugin, PluginContext
from sdk.testing.tools import make_guard
from sdk.tools.base import Tool

from web.fetch_tool import WebFetch
from web.plugin import WebPlugin
from web.search_tool import WebSearch


def _ctx(workspace: Path, warnings: list[str] | None = None) -> PluginContext:
    return PluginContext(None, make_guard(workspace), workspace, (warnings if warnings is not None else []).append)


def test_the_plugin_satisfies_the_contract() -> None:
    plugin = WebPlugin()
    assert isinstance(plugin, Plugin)
    assert plugin.name == "web"
    assert plugin.tool_types() == (WebFetch, WebSearch)


@pytest.mark.parametrize("cls", [WebFetch, WebSearch])
def test_both_tools_opt_in_to_children(cls: type[Tool]) -> None:
    # The engine's `child_capable` rule: opted in, and never mutating.
    assert cls.for_children and not cls.mutating and cls.is_mutating is Tool.is_mutating


def test_tools_without_a_search_url_is_fetch_only(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_SEARCH_URL", raising=False)
    assert [t.name for t in WebPlugin().tools(_ctx(workspace))] == ["web_fetch"]


def test_tools_with_a_search_url_adds_search(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    assert [t.name for t in WebPlugin().tools(_ctx(workspace))] == ["web_fetch", "web_search"]


async def test_close_closes_both_clients_and_is_safe_unbuilt(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await WebPlugin().close()
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    closed: list[str] = []
    assert plugin.fetch is not None and plugin.search is not None

    async def fetch_close() -> None:
        closed.append("fetch")

    async def search_close() -> None:
        closed.append("search")

    monkeypatch.setattr(plugin.fetch, "aclose", fetch_close)
    monkeypatch.setattr(plugin.search, "aclose", search_close)
    await plugin.close()
    assert closed == ["fetch", "search"]


async def test_a_failing_close_still_closes_the_other(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    closed: list[str] = []
    assert plugin.fetch is not None and plugin.search is not None

    async def boom() -> None:
        raise RuntimeError("x")

    async def search_close() -> None:
        closed.append("search")

    monkeypatch.setattr(plugin.fetch, "aclose", boom)
    monkeypatch.setattr(plugin.search, "aclose", search_close)
    with pytest.raises(RuntimeError):
        await plugin.close()
    assert closed == ["search"]


def test_kill_twice_is_fine(workspace: Path) -> None:
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    plugin.kill()
    plugin.kill()


def test_clients_are_lazy_so_kill_leaks_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    assert plugin.fetch is not None and plugin.search is not None
    assert plugin.fetch._client is None and plugin.search._client is None
    plugin.kill()


async def test_close_after_kill_is_a_noop(workspace: Path) -> None:
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    plugin.kill()
    await plugin.close()


async def test_a_second_tools_call_reuses_a_used_client(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://localhost:8888")
    plugin = WebPlugin()
    plugin.tools(_ctx(workspace))
    fetch, search = plugin.fetch, plugin.search
    plugin.tools(_ctx(workspace))
    assert plugin.fetch is fetch and plugin.search is search
    await plugin.close()


_SCRIPT = textwrap.dedent(
    """
    import socket, sys
    def no(*a, **k):
        raise AssertionError("socket connect")
    socket.socket.connect = no
    from pathlib import Path
    from sdk.plugins import PluginContext
    from sdk.testing.tools import make_guard
    from web.plugin import plugin
    root = Path(sys.argv[1])
    tools = plugin.tools(PluginContext(None, make_guard(root), root))
    assert [x.name for x in tools] == ["web_fetch", "web_search"]
    """
)


def _run_child(*args: str) -> tuple[float, float]:
    """One interpreter's wall time and its CPU time (user and system), in seconds."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    subprocess.run([sys.executable, "-I", *args], check=True, capture_output=True)
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    return wall, cpu


def test_loading_opens_no_socket_and_is_cheap(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The cost of the imports is measured as CPU time: other test suites running at the same time (`make test`) made
    # the wall time cross the limit on a loaded machine, and barely change the CPU time. Wall time keeps a generous
    # bound, so a plugin that blocks while it loads (a sleep, a subprocess) is still caught.
    monkeypatch.setenv("AGENT_SEARCH_URL", "http://127.0.0.1:9")

    bare = [_run_child("-c", "pass") for _ in range(3)]
    loaded = [_run_child("-c", _SCRIPT, str(workspace)) for _ in range(3)]
    assert min(cpu for _, cpu in loaded) - min(cpu for _, cpu in bare) < 0.2
    assert min(wall for wall, _ in loaded) - min(wall for wall, _ in bare) < 5.0
