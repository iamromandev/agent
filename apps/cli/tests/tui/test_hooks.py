"""Hooks in the app: the shared trust prompt, project hooks off until trusted, `/hooks`, the transcript lines."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from pathlib import Path

import pytest
from core.engine.hooks.runner import HookRun
from core.engine.hooks.setup import Hooks
from core.engine.hooks.setup import prepare as prepare_hooks
from core.engine.mcp.trust import TrustStore, trust_store_path
from core.engine.permissions.config import project_settings_path
from core.engine.permissions.setup import PermissionSetup, prepare
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.testing.fakes import FakeRunner, Gate, exit_run
from src.tui import StartChoice
from src.tui.app import HELP, AgentApp
from src.tui.screens.permission_trust import PermissionTrustScreen
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry, UserEntry
from textual.widgets import Label, OptionList

from tests.tui.conftest import AppFactory, scripted, settled, type_and_send, until

Script = list[list[ProviderEvent | Gate]]


def _read(call_id: str = "c1") -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, "read", {"path": "a.txt"})), Done(1, 1)]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


class Launch:
    """What `src.tui.run` wires for hooks: both settings files, the trust store, a FakeRunner and the app."""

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

    def app(self, script: Script | None = None, **kwargs: object) -> AgentApp:
        self.setup = prepare(self.workspace, self.global_path, self.store)
        self.hooks = prepare_hooks(self.setup, self.workspace, self.runner)
        warnings = (*self.setup.warnings, *self.hooks.warnings)
        return self.make_app(script, permissions=self.setup.rules, permission_warnings=warnings, hooks=self.hooks, **kwargs)


@pytest.fixture
def launch(make_app: AppFactory, tmp_path: Path) -> Launch:
    return Launch(make_app, tmp_path)


PRE = {"PreToolUse": [{"matcher": "read", "command": "check-read"}]}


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






async def test_the_prompt_lists_a_project_formatter_and_trust_lets_the_hub_run_it(launch: Launch) -> None:
    from core.engine.format.config import read_format
    from core.engine.format.runner import FormatHub
    from core.engine.guardrails.setup import Guardrails

    launch.project(format={"servers": {"mine": {"command": "/bin/sh", "args": ["-c", "x  y"], "extensions": [".m"]}}})
    setup = prepare(launch.workspace, launch.global_path, launch.store)
    hub = FormatHub(
        read_format(setup.global_data, setup.project_data, launch.workspace, which=lambda name: None),
        launch.workspace,
        Guardrails.off(launch.workspace),
        timeout=1,
        project_active=lambda: launch.setup.rules.project_trusted,
    )
    app = launch.app(format=hub)
    async with app.run_test() as pilot:
        await until(pilot, lambda: _is_prompt(app))
        text = "\n".join(_labels(app))
        assert "1 formatter" in text and "format mine: /bin/sh -c 'x\u2420\u00d72y'" in text
        assert hub.untrusted() != []

        await _answer(pilot, "trust")
        await until(pilot, lambda: not isinstance(app.screen, PermissionTrustScreen))

        assert hub.untrusted() == []






async def test_lsp_command_says_it_is_off_and_help_lists_it(launch: Launch) -> None:
    app = launch.app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any("LSP is off" in n for n in _notices(app)))
    assert "/lsp" in HELP






# UserPromptSubmit, Stop, SessionStart


def _system_notes(app: AgentApp, request: int = 0) -> list[str]:
    return [m.content for m in scripted(app).requests[request][0][1:] if m.role == "system"]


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


