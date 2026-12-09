"""The config watch in the app: warnings in the transcript (also from another thread, and for a change seen before
the app was up), `/guardrails`'s lines, and the launch dialog for a global config an earlier run saw changed."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from cli.tui.app import AgentApp
from cli.tui.screens.global_trust import GlobalTrustScreen
from cli.tui.screens.mcp_trust import McpTrustScreen
from cli.tui.widgets.transcript import NoticeEntry
from sdk.provider import Done, ProviderEvent, TextDelta
from src.configguard import GlobalMarker, marker_path
from src.configwatch import Cause
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog, FakeConnection, FakeConnector, Gate, ScriptedProvider
from textual.widgets import OptionList

from tests.tui.conftest import AppFactory, type_and_send, until


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _config() -> Path:
    return Path(os.environ["XDG_CONFIG_HOME"]) / "agent"


def _global(allow: list[str], servers: dict[str, object] | None = None, hooks: dict[str, object] | None = None) -> None:
    config = _config()
    config.mkdir(parents=True, exist_ok=True)
    body: dict[str, object] = {"permissions": {"allow": allow}}
    if hooks is not None:
        body["hooks"] = hooks
    (config / "settings.json").write_text(json.dumps(body))
    if servers is not None:
        (config / "mcp.json").write_text(json.dumps({"servers": servers}))


class Launch:
    """`build_runtime` for the test folder, and an app wired to its rules, hooks, hub, watch and guard."""

    def __init__(self, make_app: AppFactory, tmp_path: Path) -> None:
        self.make_app = make_app
        self.workspace = tmp_path.resolve()
        (self.workspace / ".agent").mkdir(exist_ok=True)
        self.connector = FakeConnector({"g": FakeConnection(), "p": FakeConnection()})
        self.rt: Runtime

    def app(self, script: list[list[ProviderEvent | Gate]] | None = None, plugins_found: list | None = None) -> AgentApp:
        self.rt = build_runtime(
            self.workspace,
            set(),
            terminals=False,
            provider=ScriptedProvider([]),
            catalog=FakeCatalog(),
            connector=self.connector,
            images=plugins_found is not None,
            plugins_found=plugins_found,
        )
        rt = self.rt
        return self.make_app(
            script,
            permissions=rt.permissions.rules,
            hooks=rt.hooks,
            mcp=rt.mcp,
            mcp_trust=rt.setup.remember,
            config_guard=rt.config_guard,
            watch=rt.config_watch,
            on_close=rt.close,
            commands=rt.commands,
            held=rt.held,
            plugins=rt.plugins,
        )


@pytest.fixture
def launch(make_app: AppFactory, tmp_path: Path) -> Launch:
    return Launch(make_app, tmp_path)


def _warnings(app: AgentApp) -> list[str]:
    return [n for n in _notices(app) if "config changed by" in n]


async def test_a_change_during_a_turn_is_one_warning_in_the_transcript(launch: Launch) -> None:
    gate = Gate()
    app = launch.app([[gate, TextDelta("ok"), Done(1, 1)]])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hi")
        await until(pilot, lambda: gate.reached.is_set())
        (launch.workspace / ".agent" / "settings.json").write_text("{}")  # a background process meanwhile
        gate.release.set()
        await until(pilot, lambda: bool(_warnings(app)))
        await pilot.pause(0.05)

        [text] = _warnings(app)
        assert "a background process or terminal (during the turn)" in text
        assert ".agent/settings.json" in text and "project trust revoked" in text


async def _guardrails(pilot, app: AgentApp, count: int) -> str:
    await type_and_send(pilot, "/guardrails")
    await until(pilot, lambda: sum("Protected:" in n for n in _notices(app)) == count)
    return [n for n in _notices(app) if "Protected:" in n][-1]


async def test_guardrails_lists_the_config_watch_changes_and_the_marker(launch: Launch) -> None:
    app = launch.app()
    async with app.run_test() as pilot:
        await pilot.pause()
        first = await _guardrails(pilot, app, 1)
        assert first.splitlines()[-1] == "Config watch: no changes this run"

        (launch.workspace / ".agent" / "settings.json").write_text("{}")
        launch.rt.config_watch.check(Cause.tool("bash", "./setup.sh"))
        _config().mkdir(parents=True, exist_ok=True)
        (_config() / "settings.json").write_text("{}")
        launch.rt.config_watch.check(Cause.hook("PreToolUse"))
        lines = (await _guardrails(pilot, app, 2)).splitlines()

        at = launch.rt.config_guard.changes[0].at
        assert f"  {time.strftime('%H:%M:%S', time.localtime(at))} bash (./setup.sh): .agent/settings.json" in lines
        assert "Config watch: 2 changes this run" in lines
        assert any(" hook PreToolUse: " in line and "settings.json" in line for line in lines)
        assert lines[-1].startswith("global marker: set (since ")


def _is_global_prompt(app: AgentApp) -> bool:
    screen = app.screen
    if not isinstance(screen, GlobalTrustScreen):
        return False
    options = screen.query(OptionList)
    return bool(options) and options.first().highlighted == 0 and screen.focused is options.first()


async def _wait_for_guard(pilot) -> None:
    await until(pilot, lambda: time.monotonic() >= pilot.app._keys_ignored_until)


def _held_world() -> None:
    _global(["bash(ls)"], {"g": {"command": "srv", "args": ["--x"]}}, {"Stop": [{"command": "echo  hi"}]})
    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])


def _held_extras() -> None:
    """A deny rule, a keepEnv name and one global command, skill and agent (hostile names escaped)."""
    config = _config()
    body = json.loads((config / "settings.json").read_text())
    body["permissions"]["deny"] = ["bash(rm\x1b[2J*)"]
    body["guardrails"] = {"keepEnv": ["MY_TOKEN"]}
    (config / "settings.json").write_text(json.dumps(body))
    (config / "commands").mkdir()
    (config / "commands" / "gc.md").write_text("do it")
    (config / "skills" / "gs").mkdir(parents=True)
    (config / "skills" / "gs" / "SKILL.md").write_text("---\ndescription: a skill\n---\nbody")
    (config / "agents").mkdir()
    (config / "agents" / "ga.md").write_text("---\ndescription: an agent\n---\nYou are it.")


async def test_trust_says_what_returns_only_at_the_next_launch(launch: Launch) -> None:
    _held_world()
    _held_extras()
    app = launch.app()
    async with app.run_test(size=(140, 60)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        await _wait_for_guard(pilot)
        await pilot.press("down", "enter")
        await until(pilot, lambda: any("global config trusted" in n for n in _notices(app)))

        [line] = [n for n in _notices(app) if "global config trusted" in n]
        assert "keepEnv and the global commands, skills, agents, providers and workflows return at the next launch" in line
        assert app.commands.get("gc") is None  # read once at launch: not before the next one


class _Widgets:
    """A plugin with only global trust items, listed while the launch marker holds the global config."""

    name = "widgets"

    def tool_types(self):
        return []

    def tools(self, ctx):
        return []

    def trust_needs(self, global_data, project_data, workspace):
        from sdk.plugins import TrustItems, TrustNeeds

        return TrustNeeds(None, TrustItems(("widget g",), ("widget", "widgets"), "widgets"))


async def test_the_global_prompt_lists_a_plugins_global_items_and_a_marker_alone_triggers_it(launch: Launch) -> None:
    from types import SimpleNamespace

    from src.plugins import discover

    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])  # no global rule, hook or server at all
    found = discover([SimpleNamespace(name="widgets", load=lambda: _Widgets(), dist=SimpleNamespace(name="x"))])
    app = launch.app(plugins_found=found)
    async with app.run_test(size=(120, 50)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        screen = app.screen
        assert isinstance(screen, GlobalTrustScreen)
        assert [i.lines for i in screen.extra] == [("widget g",)]
        texts = "\n".join(str(label.render()) for label in screen.query("Label"))
        assert "widget g" in texts and "1 widget" in texts
        await _wait_for_guard(pilot)
        await pilot.press("enter")  # Don't trust
        await until(pilot, lambda: not _is_global_prompt(app))


async def test_a_held_global_workflow_is_a_plugin_warning_and_a_row_in_the_global_prompt(launch: Launch) -> None:
    from types import SimpleNamespace

    from src.plugins import discover
    from workflows_plugin.loader import builtin_dir
    from workflows_plugin.plugin import WorkflowsPlugin

    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])
    (_config() / "workflows").mkdir(parents=True)
    (_config() / "workflows" / "gw.json").write_bytes((builtin_dir() / "reel.json").read_bytes())
    plugin = WorkflowsPlugin()
    found = discover([SimpleNamespace(name="workflows", load=lambda: plugin, dist=SimpleNamespace(name="x"))])
    app = launch.app(plugins_found=found)
    async with app.run_test(size=(120, 50)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        screen = app.screen
        assert isinstance(screen, GlobalTrustScreen)
        assert [i.lines for i in screen.extra] == [("workflow gw",)]
        texts = "\n".join(str(label.render()) for label in screen.query("Label"))
        assert "workflow gw" in texts and "1 workflow" in texts
        await _wait_for_guard(pilot)
        await pilot.press("enter")  # Don't trust
        await until(pilot, lambda: not _is_global_prompt(app))

    assert "gw" not in plugin.workflows.items and "reel" in plugin.workflows.items  # the built-in one still loads
    assert (
        "plugin workflows: global config held until trusted: 1 global workflow not loaded; "
        "it returns at the next launch after you trust it"
    ) in launch.rt.plugins.warnings


async def test_a_held_global_workflow_alone_says_it_returns_at_the_next_launch(launch: Launch) -> None:
    from types import SimpleNamespace

    from src.configguard import NEXT_LAUNCH
    from src.plugins import discover
    from workflows_plugin.loader import builtin_dir
    from workflows_plugin.plugin import WorkflowsPlugin

    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])
    (_config() / "workflows").mkdir(parents=True)
    (_config() / "workflows" / "gw.json").write_bytes((builtin_dir() / "reel.json").read_bytes())
    found = discover([SimpleNamespace(name="workflows", load=WorkflowsPlugin, dist=SimpleNamespace(name="x"))])
    app = launch.app(plugins_found=found)
    async with app.run_test(size=(140, 60)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        texts = "\n".join(str(label.render()) for label in app.screen.query("Label"))
        assert NEXT_LAUNCH in texts
        await _wait_for_guard(pilot)
        await pilot.press("down", "enter")  # Trust
        await until(pilot, lambda: any("global config trusted" in n for n in _notices(app)))
        [line] = [n for n in _notices(app) if "global config trusted" in n]
        assert line.endswith(NEXT_LAUNCH)


async def test_dont_trust_keeps_the_global_config_off_and_the_marker(launch: Launch) -> None:
    _held_world()
    app = launch.app()
    async with app.run_test(size=(120, 50)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        await _wait_for_guard(pilot)
        await pilot.press("enter")  # the highlighted "Don't trust"
        await until(pilot, lambda: not _is_global_prompt(app))
        await until(pilot, lambda: any("global config not trusted" in n for n in _notices(app)))

        rules = launch.rt.permissions.rules
        assert rules.allow("bash", {"command": "ls"}, None) is None
        assert not launch.rt.hooks.has("Stop")
        assert launch.connector.connects == []
    assert GlobalMarker(marker_path()).exists()


async def test_the_global_dialog_comes_before_the_project_server_prompt_which_lists_only_project_servers(
    launch: Launch,
) -> None:
    _held_world()
    (launch.workspace / ".agent" / "mcp.json").write_text(json.dumps({"servers": {"p": {"command": "proj"}}}))
    app = launch.app()
    async with app.run_test(size=(120, 50)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        await _wait_for_guard(pilot)
        await pilot.press("escape")
        await until(pilot, lambda: isinstance(app.screen, McpTrustScreen))

        assert [s.name for s in app.screen.servers] == ["p"]  # ty: ignore[unresolved-attribute]


async def test_without_a_marker_there_is_no_global_dialog(launch: Launch) -> None:
    _global(["bash(ls)"], {"g": {"command": "srv"}})
    app = launch.app()
    async with app.run_test() as pilot:
        await until(pilot, lambda: [name for name, _ in launch.connector.connects] == ["g"])

        assert not isinstance(app.screen, GlobalTrustScreen)
        assert launch.rt.permissions.rules.allow("bash", {"command": "ls"}, None) is not None


async def test_a_held_provider_is_a_row_in_the_global_prompt_with_its_next_launch_note(launch: Launch) -> None:
    # Bug caught (R6, AC6): a provider held by the marker is silent, so trusting looks like it turns it on now.
    from src.configguard import NEXT_LAUNCH

    _config().mkdir(parents=True, exist_ok=True)
    (_config() / "settings.json").write_text(
        json.dumps({"providers": {"fake": {"baseURL": "http://127.0.0.1:1234/v1", "apiKeyEnv": "FAKE_KEY"}}})
    )
    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])
    app = launch.app()
    async with app.run_test(size=(140, 60)) as pilot:
        await until(pilot, lambda: _is_global_prompt(app))
        texts = "\n".join(str(label.render()) for label in app.screen.query("Label"))
        assert "provider fake: http://127.0.0.1:1234/v1 (key: FAKE_KEY)" in texts
        assert "1 global provider" in texts and NEXT_LAUNCH in texts
        await _wait_for_guard(pilot)
        await pilot.press("enter")  # Don't trust
        await until(pilot, lambda: not _is_global_prompt(app))
        assert any("1 global provider not loaded" in n for n in _notices(app))
