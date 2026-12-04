"""Hooks in the app: the shared trust prompt, project hooks off until trusted, `/hooks`, the transcript lines."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from pathlib import Path

import pytest
from cli.tui import StartChoice
from cli.tui.app import HELP, AgentApp
from cli.tui.screens.permission_trust import PermissionTrustScreen
from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry, UserEntry
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from src.hooks.runner import HookRun
from src.hooks.setup import Hooks
from src.hooks.setup import prepare as prepare_hooks
from src.mcp.trust import TrustStore, trust_store_path
from src.permissions.config import project_settings_path
from src.permissions.setup import PermissionSetup, plugin_trust_bytes, prepare
from src.testing.fakes import FakeRunner, Gate, exit_run
from textual.widgets import Label, OptionList

from tests.tui.conftest import AppFactory, scripted, settled, type_and_send, until

Script = list[list[ProviderEvent | Gate]]


def _read(call_id: str = "c1") -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, "read", {"path": "a.txt"})), Done(1, 1)]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


class Launch:
    """What `cli.tui.run` wires for hooks: both settings files, the trust store, a FakeRunner and the app."""

    def __init__(self, make_app: AppFactory, tmp_path: Path) -> None:
        self.make_app = make_app
        self.workspace = tmp_path.resolve()
        (self.workspace / "a.txt").write_text("hello\n")
        self.store = TrustStore(trust_store_path(name="permission-trust.json"))
        self.global_path = tmp_path / "config" / "settings.json"
        self.project_path = project_settings_path(self.workspace)
        self.runner = FakeRunner()
        self.setup: PermissionSetup
        self.hooks: Hooks

    def write(self, path: Path, **keys: object) -> bytes:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(keys).encode()
        path.write_bytes(raw)
        return raw

    def project(self, **keys: object) -> bytes:
        return self.write(self.project_path, **keys)

    def app(self, script: Script | None = None, *, plugin_trust: object = None, **kwargs: object) -> AgentApp:
        self.setup = prepare(self.workspace, self.global_path, self.store, plugin_trust=plugin_trust)  # ty: ignore[invalid-argument-type]
        self.hooks = prepare_hooks(self.setup, self.workspace, self.runner)
        warnings = (*self.setup.warnings, *self.hooks.warnings)
        return self.make_app(script, permissions=self.setup.rules, permission_warnings=warnings, hooks=self.hooks, **kwargs)


@pytest.fixture
def launch(make_app: AppFactory, tmp_path: Path) -> Launch:
    return Launch(make_app, tmp_path)


def _is_prompt(app: AgentApp) -> bool:
    screen = app.screen
    if not isinstance(screen, PermissionTrustScreen):
        return False
    options = screen.query(OptionList)
    return bool(options) and options.first().highlighted == 0 and screen.focused is options.first()


async def _answer(pilot, option_id: str) -> None:
    await until(pilot, lambda: time.monotonic() >= pilot.app._keys_ignored_until)
    options = pilot.app.screen.query_one(OptionList)
    options.highlighted = options.get_option_index(option_id)
    await pilot.press("enter")


def _notices(app: AgentApp) -> list[str]:
    """The text of every notice without its icon."""
    return [e.text.split(" ", 1)[1] for e in app.query(NoticeEntry)]


def _labels(app: AgentApp) -> list[str]:
    return [str(label.render()) for label in app.screen.query(Label)]


def _tool_results(app: AgentApp) -> list[str]:
    return [m.content for m in app.agent.history if m.role == "tool"]


async def test_the_prompt_lists_a_project_formatter_and_trust_lets_the_plugin_run_it(launch: Launch, monkeypatch: pytest.MonkeyPatch) -> None:
    from format_plugin.plugin import FormatPlugin
    from sdk.guardrails.setup import Guardrails
    from sdk.plugins import PluginContext
    from src.plugins import Plugins, trust_contributions

    empty = launch.workspace.parent / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))  # no real formatter takes part
    data = {"format": {"servers": {"mine": {"command": "/bin/sh", "args": ["-c", "x  y"], "extensions": [".m"]}}}}
    launch.project(**data)
    plugin = FormatPlugin()
    contributions, _, _ = trust_contributions([(None, plugin)], None, data, launch.workspace, frozenset())
    # the host builds the tools after the settings were read, with the gates on the rules it makes (launch.setup, below)
    plugin.tools(
        PluginContext(
            None,
            Guardrails.off(launch.workspace),
            launch.workspace,
            project_trusted=lambda: launch.setup.rules.project_trusted,
            global_active=lambda: launch.setup.rules.global_active,
        )
    )
    plugins = Plugins(active=(("format", plugin),), trust=tuple(contributions))
    app = launch.app(plugin_trust=lambda g, p: contributions, plugins=plugins)
    async with app.run_test() as pilot:
        await until(pilot, lambda: _is_prompt(app))
        text = "\n".join(_labels(app))
        assert "(1 formatter)" in text and "format mine: /bin/sh -c 'x\u2420\u00d72y'" in text
        assert "wants to run these formatters on files the agent writes" in text
        assert str(app.screen.query_one(OptionList).get_option("trust").prompt) == "Trust these formatters"
        assert "mine (project) off: untrusted" in plugin.summary()

        await _answer(pilot, "trust")
        await until(pilot, lambda: not isinstance(app.screen, PermissionTrustScreen))

        assert "mine (project) found" in plugin.summary()


def _widget_plugins(count: int = 1):
    from sdk.plugins import TrustItems, TrustNeeds
    from sdk.text import visible
    from src.plugins import Plugins

    items = TrustItems((visible("widget a  b"),) * count, ("widget", "widgets"), "widgets", "WIDGET HEADER", "WIDGET FOOTER")
    contributions = [("w", TrustNeeds(items, None, b"EV"))]
    return contributions, Plugins(trust=tuple(contributions))


async def test_a_plugins_project_line_is_in_the_prompt_and_trust_turns_its_gate_on(launch: Launch) -> None:
    raw = launch.project(widgets=True)
    contributions, plugins = _widget_plugins()
    app = launch.app(plugin_trust=lambda g, p: contributions, plugins=plugins)
    async with app.run_test() as pilot:
        await until(pilot, lambda: _is_prompt(app))
        text = "\n".join(_labels(app))
        assert "(1 widget)" in text and "widget a\u2420\u00d72b" in text
        assert "WIDGET HEADER" in text and "WIDGET FOOTER" in text
        options = app.screen.query_one(OptionList)
        assert str(options.get_option("trust").prompt) == "Trust these widgets"
        assert not launch.setup.rules.project_trusted

        await _answer(pilot, "trust")
        await until(pilot, lambda: not isinstance(app.screen, PermissionTrustScreen))

        assert launch.setup.rules.project_trusted
        assert launch.store.is_trusted(launch.workspace, raw + plugin_trust_bytes(contributions))


async def test_declining_a_plugins_items_names_them_in_the_notice(launch: Launch) -> None:
    launch.project(widgets=True)
    contributions, plugins = _widget_plugins()
    app = launch.app(plugin_trust=lambda g, p: contributions, plugins=plugins)
    async with app.run_test() as pilot:
        await until(pilot, lambda: _is_prompt(app))
        await _answer(pilot, "decline")
        await until(pilot, lambda: any("not trusted" in n for n in _notices(app)))

        assert "project settings not trusted: widgets are off for this run" in _notices(app)
        assert not launch.setup.rules.project_trusted


async def test_lsp_command_says_it_is_off_and_help_lists_it(launch: Launch) -> None:
    app = launch.app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any("LSP is off" in n for n in _notices(app)))
    assert "/lsp" in HELP


# UserPromptSubmit, Stop, SessionStart


async def test_ac9_a_blocking_prompt_hook_leaves_the_history_alone_and_puts_the_prompt_back(launch: Launch) -> None:
    launch.write(launch.global_path, hooks={"UserPromptSubmit": [{"command": "gate"}]})
    launch.runner.script = [exit_run(2, "not today\x1b[2J")]
    app = launch.app([_done()])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hello there")
        await settled(app)
        await pilot.pause()

        assert app.agent.history == [] and scripted(app).requests == []
        assert list(app.query(UserEntry)) == []
        assert app.query_one(ChatInput).text == "hello there"
        assert "hook UserPromptSubmit (global) blocked: not today\\x1b[2J" in _notices(app)
        assert not app.query_one(StatusBar).busy
        assert launch.runner.calls[0][1]["prompt"] == "hello there"


def _start(launch: Launch, script: Script | None = None, **kwargs: object) -> AgentApp:
    launch.write(launch.global_path, hooks={"SessionStart": [{"command": "hello"}]})
    return launch.app(script, **kwargs)


def _sources(launch: Launch) -> list[str]:
    return [c[1]["source"] for c in launch.runner.calls]


async def test_continue_with_nothing_to_resume_is_startup(launch: Launch) -> None:
    app = _start(launch, start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await until(pilot, lambda: _sources(launch) == ["startup"])


class SlowStart(FakeRunner):
    """The first `hang` runs wait until cancelled (a slow SessionStart hook); later ones answer at once."""

    def __init__(self, hang: int = 1) -> None:
        super().__init__()
        self.hang = hang
        self.started = 0
        self.cancelled = 0

    async def run(
        self, command: str, stdin: bytes, timeout: float, env_extra: Mapping[str, str], *, event: str = ""
    ) -> HookRun:
        self.started += 1
        if self.started <= self.hang:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return await super().run(command, stdin, timeout, env_extra)


async def test_a_message_typed_while_a_session_start_hook_runs_is_bounced_and_kept_in_the_box(launch: Launch) -> None:
    runner = SlowStart()
    launch.runner = runner
    app = _start(launch, [_done()])
    async with app.run_test() as pilot:
        await until(pilot, lambda: runner.started == 1)
        await type_and_send(pilot, "hi")
        await pilot.pause()

        assert app.query_one(ChatInput).text == "hi" and app.agent.history == []
        assert "busy \u2014 a session is loading" in _notices(app)

        await pilot.press("escape")
        await settled(app)
        await pilot.press("enter")  # the text is still in the box: now it is accepted
        await settled(app)

        assert [m.role for m in app.agent.history] == ["user", "assistant"]


async def test_without_session_start_hooks_no_worker_is_started_and_ctrl_c_right_at_launch_quits(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = launch.app([_done()])
    groups: list[str | None] = []
    original = app.run_worker

    def spy(work, *args, **kwargs):
        groups.append(kwargs.get("group"))
        return original(work, *args, **kwargs)

    monkeypatch.setattr(app, "run_worker", spy)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        await until(pilot, lambda: not app.is_running)

    assert "session-start" not in groups


async def test_plugins_command_says_there_are_none_and_help_lists_it(launch: Launch) -> None:
    app = launch.app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/plugins")
        await until(pilot, lambda: any("No plugins." in n for n in _notices(app)))
    assert "/plugins" in HELP
