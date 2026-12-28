"""Notifications: what is sent to which terminal, and when the app sends one."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
from engine.approval import ApplyJob, ApplyRequest, Choice, Decision
from engine.permissions.config import RuleFile
from engine.permissions.rules import parse_rule
from engine.permissions.setup import Rules
from engine.questions import Questions
from engine.testing.fakes import Gate
from engine.trust import TrustAsk, TrustOutcome
from sdk.provider import Done, ProviderError, TextDelta, ToolCall, ToolCallEvent
from textual.app import App

from src.config.prefs import Prefs
from src.ui.app import AgentApp
from src.ui.notify import PHRASES, sequence
from src.ui.screens.approval import ApprovalScreen
from src.ui.screens.permission_trust import PermissionTrustScreen
from tests.ui.conftest import AppFactory, reached, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]
DONE = "\x1b]9;agent: finished\x1b\\"
APPROVAL = "\x1b]9;agent: approval needed\x1b\\"


def test_a_known_terminal_gets_the_notification_and_any_other_the_bell() -> None:
    # Bug caught: a sequence printed as garbage (or nothing at all) in a terminal that does not know it (R15, R18).
    cases: list[tuple[dict[str, str], bool | Literal["bell"], str]] = [
        ({"TERM_PROGRAM": "iTerm.app"}, True, DONE),
        ({"TERM_PROGRAM": "ghostty"}, True, DONE),
        ({"TERM_PROGRAM": "WezTerm"}, True, DONE),
        ({"TERM": "xterm-kitty"}, True, DONE),
        ({"TERM": "xterm-ghostty"}, True, DONE),
        ({"TERM_PROGRAM": "Apple_Terminal", "TERM": "xterm-256color"}, True, "\a"),
        ({"TERM_PROGRAM": "iTerm.app", "TMUX": "/tmp/t,1,0"}, True, "\a"),
        ({"TERM_PROGRAM": "iTerm.app", "TERM": "screen-256color"}, True, "\a"),
        ({"TERM_PROGRAM": "WezTerm", "TERM": "tmux-256color"}, True, "\a"),
        ({"TERM_PROGRAM": "iTerm.app"}, "bell", "\a"),
        ({"TERM_PROGRAM": "iTerm.app"}, False, ""),
    ]
    for env, mode, expected in cases:
        assert sequence("done", mode, env) == expected, (env, mode)
    assert all(p.isascii() and p.isprintable() for p in PHRASES.values())


def _unfocused(app: AgentApp, monkeypatch: pytest.MonkeyPatch, *, seconds: float = 0.0) -> tuple[list[str], list[float]]:
    """A supported terminal, what reaches it, and the app's clock (each turn takes `seconds` on it)."""
    for name in ("TMUX", "TERM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM_PROGRAM", "iTerm.app")
    sent: list[str] = []
    now = [1000.0]
    app._terminal_write = sent.append
    app._clock = lambda: now[0]
    return sent, now


@pytest.mark.parametrize("focused", [False, True], ids=["unfocused", "focused"])
async def test_asks_and_a_long_turn_notify_once_with_fixed_text_only_while_unfocused(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, focused: bool
) -> None:
    # Bug caught: no notification, two for one event, one while the user watches, or model text in it (AC12, AC13).
    hostile = "echo \x1b]9;pwned\x07"
    gate = Gate()
    script = [
        [gate, ToolCallEvent(ToolCall("1", "ask_user", {"question": hostile, "options": ["a", "b"]})), Done(1, 1)],
        [ToolCallEvent(ToolCall("2", "bash", {"command": hostile})), Done(1, 1)],
        REPLY,
    ]
    app = make_app(script, questions=Questions())
    sent, now = _unfocused(app, monkeypatch)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        app.app_focus = focused
        gate.release.set()
        await until(pilot, lambda: type(app.screen).__name__ == "QuestionScreen")
        await pilot.pause()
        now[0] += 5
        app.screen.dismiss(None)
        await until(pilot, lambda: isinstance(app.screen, ApprovalScreen) and app.screen.is_mounted)
        await pilot.pause()
        now[0] += 5
        app.screen.dismiss(Decision(Choice.DENY, "no"))  # no key press: that would mark the app focused again
        await settled(app)

    question = "\x1b]9;agent: question waiting\x1b\\"
    assert sent == ([] if focused else [question, APPROVAL, DONE])


async def test_only_a_long_turn_that_was_not_interrupted_notifies_when_it_ends(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: every short turn rings, or the user is told of a turn they stopped themselves (R14).
    failed = "\x1b]9;agent: turn failed\x1b\\"
    for seconds, end, expected in ((2, "done", []), (11, "done", [DONE]), (11, "failed", [failed]), (11, "interrupted", [])):
        gate = Gate()
        app = make_app([[gate, *([ProviderError("boom")] if end == "failed" else REPLY)]])
        sent, now = _unfocused(app, monkeypatch)
        async with app.run_test() as pilot:
            await type_and_send(pilot, "go")
            await reached(gate)
            now[0] += seconds
            app.app_focus = False
            if end == "interrupted":
                app.interrupt_turn()  # not a key press: that would mark the app focused again
            else:
                gate.release.set()
            await settled(app)

        assert sent == expected, (seconds, end)


async def test_a_subagents_end_does_not_count(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a task child's TurnEnded notifies "finished" while the parent's turn goes on.
    gate = Gate()
    script = [
        [ToolCallEvent(ToolCall("1", "task", {"prompt": "look", "description": "look"})), Done(1, 1)],
        REPLY,
        [gate, *REPLY],
    ]
    app = make_app(script, task=True)
    sent, now = _unfocused(app, monkeypatch)
    app._clock = lambda: now.__setitem__(0, now[0] + 20) or now[0]  # every look at the clock is 20 s later
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        app.app_focus = False
        await reached(gate)
        assert sent == []
        gate.release.set()
        await settled(app)

    assert sent == [DONE]


async def test_the_setting_turns_notifications_off_or_to_the_bell(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the app ignores `tui.notify` (AC14).
    cases: tuple[tuple[bool | Literal["bell"], list[str]], ...] = ((False, []), ("bell", ["\a"]))
    for mode, expected in cases:
        app = make_app(prefs=Prefs(None, None, None, None, (), notify=mode))
        sent, _ = _unfocused(app, monkeypatch)
        async with app.run_test():
            app.app_focus = False
            app._attention("done")

        assert sent == expected, mode


def test_the_terminal_is_written_only_through_a_driver_that_is_not_headless(make_app: AppFactory) -> None:
    # Bug caught: the sequence never reaches the terminal, or a headless run writes it into its output (R15).
    app = make_app()
    app._write_terminal("\a")  # no driver yet
    written: list[str] = []
    for headless in (False, True):
        app._driver = SimpleNamespace(is_headless=headless, write=written.append)  # ty: ignore[invalid-assignment]
        app._write_terminal(f"headless={headless}")

    assert written == ["headless=False"]


async def test_every_trust_prompt_and_a_tasks_choice_notify(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a prompt that blocks the agent opens without a word (R14).
    file = RuleFile((parse_rule("bash"),), (), (), b"{}", None)
    app = make_app(permissions=Rules(RuleFile((), (), (), None, None), file, False, None, lambda content: content))
    sent, now = _unfocused(app, monkeypatch)
    app.set_reactive(App.app_focus, False)
    async with app.run_test() as pilot:
        await until(pilot, lambda: isinstance(app.screen, PermissionTrustScreen))
        now[0] += 5
        app.app_focus = False
        app._on_apply_ask("a", ApplyRequest((ApplyJob(1, "id", "\x1b]9;x\x07", "done", ("f",)),)))
        await pilot.pause()

        # the global config's and the MCP servers' prompts, answered at once, then one of the daemon's
        async def no(screen: object) -> bool:
            return False

        app.push_screen_wait = no  # ty: ignore[invalid-assignment]
        monkeypatch.setattr("src.ui.app.apply_trust", lambda *args, **kwargs: TrustOutcome())
        app.config_guard = SimpleNamespace(marker_info=lambda: None)  # ty: ignore[invalid-assignment]
        app.mcp = SimpleNamespace(untrusted=lambda scope: [])  # ty: ignore[invalid-assignment]
        for ask in (app._ask_global_trust, app._ask_mcp_trust):
            now[0] += 5
            await ask()
        app.config_guard = app.mcp = None
        now[0] += 5
        app._on_trust_ask("t", TrustAsk("mcp_trust", []))
        await pilot.pause()

    trust = "\x1b]9;agent: trust prompt\x1b\\"
    assert sent == [trust, "\x1b]9;agent: choice needed\x1b\\", trust, trust, trust]
