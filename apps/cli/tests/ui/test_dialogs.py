"""What every dialog in `src.ui.screens` has in common: it answers once, however fast the keys come."""

from __future__ import annotations

import importlib
import pkgutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.approval import ApplyRequest, ApprovalRequest
from engine.provider.connect import Draft
from engine.provider.effort import EffortMenu
from engine.questions import Question
from engine.session import SessionInfo
from sdk.models import ModelInfo
from textual import events
from textual.app import App
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Input, OptionList

import src.ui.screens
from src.ui.screens.apply_tasks import ApplyTasksScreen
from src.ui.screens.approval import ApprovalScreen
from src.ui.screens.connect import ConnectPicker, CustomScreen, DisconnectPicker, DisconnectScreen, KeyScreen
from src.ui.screens.daemon_gone import DaemonGoneScreen
from src.ui.screens.discard_tasks import DiscardTasksScreen
from src.ui.screens.effort import EffortPicker
from src.ui.screens.global_trust import GlobalTrustScreen
from src.ui.screens.mcp_trust import McpTrustScreen
from src.ui.screens.models import ModelPicker
from src.ui.screens.permission_trust import PermissionTrustScreen
from src.ui.screens.question import QuestionScreen
from src.ui.screens.sessions import SessionPicker
from src.ui.screens.themes import ThemePicker
from tests.ui.conftest import until

NOW = datetime(2026, 1, 1, tzinfo=UTC)
ENTER_NEVER_CLOSES = {"DiffScreen", "UsageScreen"}  # read-only


async def _accept(draft: Draft) -> None:
    pass


def _dialogs() -> list[Screen[Any]]:
    """One of each dialog that Enter can close."""
    return [
        ApplyTasksScreen(ApplyRequest(())),
        ApprovalScreen(ApprovalRequest("bash", "bash ls", None, False)),
        ConnectPicker(()),
        CustomScreen(lambda name: None),
        DaemonGoneScreen("gone"),
        DisconnectPicker((("a", "a"),)),
        DisconnectScreen("Disconnect a?"),
        DiscardTasksScreen(2),
        EffortPicker(EffortMenu("m", ("low",), True, None, False, None, None)),
        GlobalTrustScreen((), (), (), None),
        KeyScreen(Draft("mine", "https://a.example/v1"), None, _accept),
        McpTrustScreen(()),
        ModelPicker((ModelInfo("m"),), None),
        PermissionTrustScreen(),
        QuestionScreen(Question("Which?", ("a", "b"))),
        SessionPicker((SessionInfo("s", Path(), "title", NOW, NOW, 1),)),
        ThemePicker(("textual-dark",), "textual-dark"),
    ]


async def test_two_enters_queued_together_answer_a_dialog_once_and_close_nothing_else() -> None:
    # Bug caught: the second Enter closes again, which closes the screen below or, with none, ends the app.
    found = {
        name
        for module in pkgutil.iter_modules(src.ui.screens.__path__, "src.ui.screens.")
        for name, value in vars(importlib.import_module(module.name)).items()
        if isinstance(value, type) and issubclass(value, Screen) and value.__module__ == module.name and not name.startswith("_")
    }
    assert {type(dialog).__name__ for dialog in _dialogs()} == found - ENTER_NEVER_CLOSES - {"Dialog"}

    app: App[None] = App()
    async with app.run_test() as pilot:
        driver = app._driver
        assert driver is not None
        wrong: list[str] = []
        for dialog in _dialogs():
            below: ModalScreen[None] = ModalScreen()
            await app.push_screen(below)
            results: list[Any] = []
            await app.push_screen(dialog, callback=results.append)
            await pilot.pause()
            if isinstance(dialog, CustomScreen):
                name, url = dialog.query(Input)
                name.value, url.value = "mine", "https://a.example/v1"
                url.focus()
            elif isinstance(dialog, KeyScreen):
                pass  # Enter works wherever the focus is
            elif choices := list(dialog.query(OptionList)):
                choices[0].highlighted = 0
                choices[0].focus()
            else:
                dialog.query(Button).first().focus()
            await pilot.pause()
            for _ in range(2):  # both are queued before the first is handled, as over a slow connection
                driver.send_message(events.Key("enter", "\r"))
            await until(pilot, lambda results=results: bool(results))
            await pilot.pause()
            if len(results) != 1 or app.screen is not below:
                wrong.append(type(dialog).__name__)
        assert wrong == []
