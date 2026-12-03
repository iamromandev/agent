"""Project MCP servers: nothing starts until the user trusts the project file; `/mcp` lists every server."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import ToolInfo
from core.engine.mcp.hub import McpHub
from core.engine.mcp.setup import McpSetup, prepare
from core.engine.mcp.trust import TrustStore, trust_store_path
from core.testing.fakes import FakeConnection, FakeConnector
from src.tui.app import AgentApp
from src.tui.screens.mcp_trust import McpTrustScreen, describe
from src.tui.widgets.transcript import NoticeEntry
from textual.widgets import OptionList

from tests.tui.conftest import AppFactory, type_and_send, until

ECHO = ToolInfo("echo", "Echo it", {"type": "object"})
QUERY = ToolInfo("query", "Run it", {"type": "object"})


class Launch:
    """What `src.tui.run` wires for a folder: both config files, the trust store, the hub and the app."""

    def __init__(self, make_app: AppFactory, tmp_path: Path, connector: FakeConnector) -> None:
        self.make_app = make_app
        self.workspace = tmp_path.resolve()
        self.store = TrustStore(trust_store_path())  # under the test's XDG_DATA_HOME, outside the workspace
        self.connector = connector
        self.global_path = tmp_path / "config" / "mcp.json"
        self.hub: McpHub

    def write_project(self, servers: dict[str, object]) -> Path:
        path = self.workspace / ".agent" / "mcp.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"servers": servers}))
        return path

    def write_global(self, servers: dict[str, object]) -> None:
        self.global_path.parent.mkdir(parents=True, exist_ok=True)
        self.global_path.write_text(json.dumps({"servers": servers}))

    def app(self, store: TrustStore | None = None, remember: bool = True) -> AgentApp:
        setup: McpSetup = prepare(self.workspace, self.global_path, store or self.store)
        self.hub = McpHub(self.connector, self.workspace, setup.servers, 5.0, setup.warnings, untrusted=setup.untrusted)
        return self.make_app(mcp=self.hub, mcp_trust=setup.remember if remember else None)


@pytest.fixture
def launch(make_app: AppFactory, tmp_path: Path) -> Launch:
    connector = FakeConnector(
        {"notes": FakeConnection([ECHO]), "db": FakeConnection([QUERY]), "web": FakeConnection()}
    )
    return Launch(make_app, tmp_path, connector)


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _is_prompt(app: AgentApp) -> bool:
    """The trust prompt is fully mounted: its options have focus and "Don't trust" is highlighted."""
    screen = app.screen
    if not isinstance(screen, McpTrustScreen):
        return False
    options = screen.query(OptionList)
    return bool(options) and options.first().highlighted == 0 and screen.focused is options.first()


async def _wait_for_guard(pilot) -> None:
    """The prompt ignores keys for a moment after it opens; wait that out before answering like a user."""
    await until(pilot, lambda: time.monotonic() >= pilot.app._keys_ignored_until)


async def _answer(pilot, option_id: str) -> None:
    await _wait_for_guard(pilot)
    options = pilot.app.screen.query_one(OptionList)
    options.highlighted = options.get_option_index(option_id)
    await pilot.press("enter")






async def test_after_trusting_a_relaunch_does_not_ask_and_starts_the_servers(launch: Launch) -> None:
    launch.write_project({"db": {"command": "psql"}})
    first = launch.app()
    async with first.run_test() as pilot:
        await until(pilot, lambda: _is_prompt(first))
        await _answer(pilot, "trust")
        await until(pilot, lambda: launch.hub.states()[0].status == "ready")

    second = launch.app()
    async with second.run_test() as pilot:
        await until(pilot, lambda: launch.hub.states()[0].status == "ready")
        assert not _is_prompt(second)








async def test_mcp_without_servers_says_so(make_app: AppFactory, tmp_path: Path) -> None:
    app = make_app(mcp=McpHub(FakeConnector(), tmp_path.resolve(), [], 5.0))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/mcp")
        await until(pilot, lambda: any("No MCP servers" in n for n in _notices(app)))


ESCAPED = [
    ("\x1b", "\\x1b"),
    ("\r", "\\x0d"),
    ("\x07", "\\x07"),
    ("\n", "\\x0a"),
    ("\x00", "\\x00"),
    ("\x7f", "\\x7f"),
    ("\u202e", "\\u202e"),
    ("\u202a", "\\u202a"),
    ("\u202d", "\\u202d"),
    ("\u2066", "\\u2066"),
    ("\u2069", "\\u2069"),
    ("\u200b", "\\u200b"),
    ("é", "\\xe9"),
    ("я", "\\u044f"),
    ("\U0001f600", "\\U0001f600"),
]


@pytest.mark.parametrize("where", ["name"])
def test_every_non_printable_or_non_ascii_character_is_escaped_in_the_prompt(where: str) -> None:
    for char, shown in ESCAPED:
        bad = f"a{char}b"
        server = ServerConfig(
            bad if where == "name" else "n",
            bad if where == "command" else "cmd",
            (bad if where == "arg" else "arg",),
            {bad: "v"} if where == "env" else {},
            "project",
        )

        plain = describe(server).plain

        assert char not in plain, repr(char)
        assert f"a{shown}b" in plain, repr(char)
        assert all(c.isascii() and (c.isprintable() or c == "\n") for c in plain), repr(char)  # only our own line break




def test_the_trust_prompt_shows_header_templates_for_a_remote_server_but_no_literal_values() -> None:
    server = ServerConfig(
        "api",
        source="project",
        url="https://x.example/mcp?key=Q",
        headers={"X-Org": "${env:AWS_SECRET_ACCESS_KEY}", "X-Team": "literal-value"},
    )
    text = describe(server).plain
    assert "X-Org=${env:AWS_SECRET_ACCESS_KEY}" in text and "X-Team" in text and "literal-value" not in text
