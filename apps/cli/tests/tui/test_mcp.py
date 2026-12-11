"""MCP servers inside the app: they start in the background, say what happened, and stop with the app."""

from __future__ import annotations

from pathlib import Path

from engine.mcp.config import ServerConfig
from engine.mcp.contract import ToolInfo
from engine.mcp.hub import McpHub
from engine.testing.fakes import FakeConnection, FakeConnector

from cli.tui.app import AgentApp
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, until

ECHO = ToolInfo("echo", "Echo it", {"type": "object", "properties": {"text": {"type": "string"}}})


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _hub(
    tmp_path: Path, connector: FakeConnector, *names: str, warnings: list[str] | None = None
) -> McpHub:
    return McpHub(connector, tmp_path.resolve(), [ServerConfig(n, "cmd") for n in names], 5.0, warnings or [])


async def test_a_server_that_exits_is_a_warning_that_names_it(make_app: AppFactory, tmp_path: Path) -> None:
    connection = FakeConnection([ECHO])
    hub = _hub(tmp_path, FakeConnector({"a": connection}), "a")
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("mcp a ready" in n for n in _notices(app)))
        connection.trigger_exit("the server exited")
        await until(pilot, lambda: any("mcp a exited: the server exited" in n for n in _notices(app)))


# --- /mcp login and /mcp logout ---


from tests.tui.conftest import type_and_send  # noqa: E402


async def test_mcp_with_an_unknown_subcommand_shows_usage(make_app: AppFactory, tmp_path: Path) -> None:
    app = make_app(mcp=_hub(tmp_path, FakeConnector(), "a"))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/mcp frobnicate")
        await until(pilot, lambda: any("usage: /mcp" in n for n in _notices(app)))
