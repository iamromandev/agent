"""MCP servers inside the app: they start in the background, say what happened, and stop with the app."""

from __future__ import annotations

from pathlib import Path

from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import ToolInfo
from core.engine.mcp.hub import McpHub
from core.engine.provider.base import Done, TextDelta
from core.testing.fakes import FakeConnection, FakeConnector
from src.tui.app import AgentApp
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, until

ECHO = ToolInfo("echo", "Echo it", {"type": "object", "properties": {"text": {"type": "string"}}})


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _hub(
    tmp_path: Path, connector: FakeConnector, *names: str, warnings: list[str] | None = None
) -> McpHub:
    return McpHub(connector, tmp_path.resolve(), [ServerConfig(n, "cmd") for n in names], 5.0, warnings or [])


def _reply(text: str = "ok") -> list:
    return [TextDelta(text), Done(1, 1)]


async def test_a_server_that_exits_is_a_warning_that_names_it(make_app: AppFactory, tmp_path: Path) -> None:
    connection = FakeConnection([ECHO])
    hub = _hub(tmp_path, FakeConnector({"a": connection}), "a")
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("mcp a ready" in n for n in _notices(app)))
        connection.trigger_exit("the server exited")
        await until(pilot, lambda: any("mcp a exited: the server exited" in n for n in _notices(app)))


async def test_config_warnings_are_shown_at_startup(make_app: AppFactory, tmp_path: Path) -> None:
    hub = _hub(tmp_path, FakeConnector(), warnings=["~/.config/agent/mcp.json: invalid JSON: boom"])
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("mcp.json: invalid JSON: boom" in n for n in _notices(app)))


# --- /mcp login and /mcp logout ---

import contextlib  # noqa: E402
import threading  # noqa: E402
import urllib.request  # noqa: E402
from typing import Any  # noqa: E402
from urllib.parse import parse_qs, urlsplit  # noqa: E402

import pytest  # noqa: E402
from core.engine.mcp.contract import InteractiveAuth, McpNeedsLogin  # noqa: E402
from src.tui import app as app_module  # noqa: E402

from tests.tui.conftest import type_and_send  # noqa: E402


class LoginConnector(FakeConnector):
    """Remote servers that need a login: without `interactive` they raise McpNeedsLogin; with it they open the
    authorization URL and wait for the redirect, like the SDK's flow."""

    async def connect(self, config: ServerConfig, cwd: Path, *, interactive: InteractiveAuth | None = None) -> Any:
        if interactive is None:
            raise McpNeedsLogin()
        await interactive.open_url(f"https://auth.example/authorize?state=S1&redirect_uri={interactive.redirect_uri}")
        await interactive.wait_code()
        return await super().connect(config, cwd)


def _remote_hub(tmp_path: Path) -> McpHub:
    return McpHub(LoginConnector(), tmp_path.resolve(), [ServerConfig("a", url="https://x.example/mcp")], 5.0)


def _browser(opened: list[str], state: str = "S1") -> Any:
    def open_(url: str) -> bool:
        opened.append(url)
        uri = parse_qs(urlsplit(url).query)["redirect_uri"][0]
        def visit() -> None:
            with contextlib.suppress(OSError):  # a callback with the wrong state is answered 400
                urllib.request.urlopen(f"{uri}?code=C&state={state}").read()

        threading.Thread(target=visit, daemon=True).start()
        return True

    return open_


async def test_mcp_login_opens_the_url_as_one_argument_and_connects(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(app_module, "open_browser", _browser(opened))
    hub = _remote_hub(tmp_path)
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("needs login" in n for n in _notices(app)))
        await type_and_send(pilot, "/mcp login a")
        await until(pilot, lambda: any("logged in" in n for n in _notices(app)))
        assert [s.status for s in hub.states()] == ["ready"] and len(opened) == 1
        assert opened[0].startswith("https://auth.example/authorize?")


async def test_a_failed_login_is_a_warning_and_the_server_keeps_needing_login(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.engine.mcp import hub as hub_module

    monkeypatch.setattr(hub_module, "LOGIN_TIMEOUT", 0.5)
    monkeypatch.setattr(app_module, "open_browser", _browser([], state="EVIL"))  # a callback with another state is ignored
    hub = _remote_hub(tmp_path)
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("needs login" in n for n in _notices(app)))
        await type_and_send(pilot, "/mcp login a")
        await until(pilot, lambda: any("login failed" in n for n in _notices(app)))
        assert [s.status for s in hub.states()] == ["needs login"]
        timeouts = [n for n in _notices(app) if "timed out" in n]
        assert len(timeouts) == 1 and "login timed out" in timeouts[0]  # one notice, and not `TimeoutError`


async def test_a_logout_that_cannot_delete_the_stored_login_is_a_warning(make_app: AppFactory, tmp_path: Path) -> None:
    import stat

    from core.engine.mcp.oauth import OAuthStore

    store = OAuthStore(tmp_path / "data" / "o.json", tmp_path / "ws")
    store._set("https://x.example/mcp", "tokens", {"access_token": "AT"})
    hub = McpHub(FakeConnector(), tmp_path.resolve(), [ServerConfig("a", url="https://x.example/mcp")], 5.0, oauth=store)
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("mcp a ready" in n for n in _notices(app)))
        (tmp_path / "data").chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            await type_and_send(pilot, "/mcp logout a")
            await until(pilot, lambda: any("logged out" in n for n in _notices(app)))
        finally:
            (tmp_path / "data").chmod(stat.S_IRWXU)
        assert any("could not delete the stored login" in n for n in _notices(app))


async def test_mcp_logout_disconnects_the_server(make_app: AppFactory, tmp_path: Path) -> None:
    hub = McpHub(FakeConnector(), tmp_path.resolve(), [ServerConfig("a", url="https://x.example/mcp")], 5.0)
    app = make_app(mcp=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("mcp a ready" in n for n in _notices(app)))
        await type_and_send(pilot, "/mcp logout a")
        await until(pilot, lambda: any("logged out" in n for n in _notices(app)))
        assert [s.status for s in hub.states()] == ["needs login"]


async def test_mcp_with_an_unknown_subcommand_shows_usage(make_app: AppFactory, tmp_path: Path) -> None:
    app = make_app(mcp=_hub(tmp_path, FakeConnector(), "a"))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/mcp frobnicate")
        await until(pilot, lambda: any("usage: /mcp" in n for n in _notices(app)))
