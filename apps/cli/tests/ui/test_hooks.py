"""Hooks in the app: the shared trust prompt, project hooks off until trusted, `/hooks`, the transcript lines."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from engine.hooks.setup import Hooks
from engine.hooks.setup import prepare as prepare_hooks
from engine.mcp.trust import TrustStore, trust_store_path
from engine.permissions.config import project_settings_path
from engine.permissions.setup import PermissionSetup, prepare
from engine.testing.fakes import FakeRunner, Gate, exit_run
from sdk.provider import Done, ProviderEvent, TextDelta
from textual.widgets import Label, OptionList

from src.ui.app import AgentApp
from src.ui.screens.permission_trust import PermissionTrustScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry, UserEntry
from tests.ui.conftest import AppFactory, scripted, settled, type_and_send, until

Script = list[list[ProviderEvent | Gate]]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


class Launch:
    """What `src.ui.run` wires for hooks: both settings files, the trust store, a FakeRunner and the app."""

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
