"""/rename and /fork in the app (AC1 to AC12): the notices, the picker, the switch after a fork."""

from __future__ import annotations

import os
import stat
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from cli.tui import StartChoice
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED
from cli.tui.screens.sessions import SessionPicker
from cli.tui.screens.usage import UsageScreen
from cli.tui.widgets.chat_input import ChatInput
from cli.tui.widgets.command_suggestions import CommandSuggestions
from cli.tui.widgets.todo_panel import TodoPanel
from cli.tui.widgets.transcript import AssistantEntry, NoticeEntry, ToolEntry, UserEntry
from rich.text import Text
from sdk.provider import Done, Message, TextDelta, ToolCall, ToolCallEvent
from src.commands.builtins import BUILTINS
from src.commands.loader import load_commands
from src.hooks.config import HookEntry
from src.hooks.setup import Hooks
from src.session import SessionStore, sessions_root
from src.testing.daemon import data_home, serve
from src.testing.fakes import FakeRunner, Gate
from textual.widgets import OptionList, Static

from tests.tui.conftest import AppFactory, chat, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

SaveSession = Callable[..., Path]
REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app, text: str) -> bool:
    return any(text in n for n in _notices(app))


def _plain(prompt) -> str:
    return getattr(prompt, "plain", str(prompt))


def _picker_titles(app) -> list[str]:
    options = app.screen.query_one(OptionList)
    return [_plain(options.get_option_at_index(i).prompt) for i in range(options.option_count)]


async def _open_picker(app, pilot) -> list[str]:
    await type_and_send(pilot, "/sessions")
    await until(pilot, lambda: isinstance(app.screen, SessionPicker))
    titles = _picker_titles(app)
    await pilot.press("escape")
    await until(pilot, lambda: not isinstance(app.screen, SessionPicker))
    return titles


def _sessions() -> list[Path]:
    root = sessions_root(None)
    return sorted(root.rglob("*.jsonl")) if root.exists() else []


def _store(tmp_path: Path) -> SessionStore:
    return SessionStore(sessions_root(None), tmp_path.resolve())


async def test_ac1_rename_names_the_session_in_notices_and_picker(make_app: AppFactory, save_session: SaveSession) -> None:
    """AC1 (R1): a rename is announced, the picker shows the new title, and switching back resumes with it."""
    save_session(chat("other question", "other answer"), age=600)
    original = save_session(chat("why is test_capture failing", "because of the fixture"))
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename payment capture bug")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "payment capture bug"')

        rows = await _open_picker(app, pilot)
        assert any(row.startswith("payment capture bug") for row in rows)

        await type_and_send(pilot, "/new")
        await settled(app)
        await type_and_send(pilot, "/sessions")
        await until(pilot, lambda: isinstance(app.screen, SessionPicker))
        await pilot.press("enter")
        await settled(app)
        assert _has(app, 'Resumed "payment capture bug" (2 messages)')
    assert original.exists()


async def test_ac2_title_rules_collapse_limit_and_spaces_only(make_app: AppFactory, save_session: SaveSession) -> None:
    """AC2 (R2): whitespace collapses, 200 characters pass and 201 are refused, spaces-only is a bare /rename."""
    save_session(chat("why is test_capture failing", "ok"))
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename    fix   the   bug   ")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "fix the bug"')

        app.query_one(ChatInput).text = "/rename " + "x" * 201  # typed, this is hundreds of key presses
        await pilot.press("enter")
        await pilot.pause()
        assert _has(app, "/rename: a title may have at most 200 characters (got 201)")
        await type_and_send(pilot, "/rename")
        await pilot.pause()
        assert _has(app, 'This session is titled "fix the bug" (usage: /rename <new title>)')

        app.query_one(ChatInput).text = "/rename " + "y" * 200
        await pilot.press("enter")
        await pilot.pause()
        assert _has(app, f'Renamed this session to "{"y" * 200}"')

        await type_and_send(pilot, "/rename    ")
        await pilot.pause()
        assert _has(app, f'This session is titled "{"y" * 200}" (usage: /rename <new title>)')


async def test_ac3_bare_rename_shows_the_title_or_that_there_is_none(
    make_app: AppFactory, save_session: SaveSession
) -> None:
    """AC3 (R3): bare /rename (and spaces-only) shows the current title, or that the session has none."""
    save_session(chat("payment capture bug", "ok"))
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename")
        await pilot.pause()
        assert _has(app, 'This session is titled "payment capture bug" (usage: /rename <new title>)')
        await type_and_send(pilot, "/rename   ")
        await pilot.pause()
        assert _has(app, 'This session is titled "payment capture bug" (usage: /rename <new title>)')

    fresh = make_app([])
    async with fresh.run_test() as pilot:
        await settled(fresh)
        await type_and_send(pilot, "/rename")
        await pilot.pause()
        assert _has(fresh, "This session has no title yet (usage: /rename <title>)")


async def test_ac4_a_title_chosen_before_the_first_message_is_the_sent_one(make_app: AppFactory) -> None:
    """AC4 (R4): rename on a new session, then the first message does not replace the chosen title."""
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename empty plan work")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "empty plan work"')

        await type_and_send(pilot, "hello")
        await settled(app)
        rows = await _open_picker(app, pilot)
        assert any(row.startswith("empty plan work") for row in rows)
        assert not any(row.startswith("hello") for row in rows)


def _twelve_messages() -> list[tuple[Message, None]]:
    messages: list[tuple[Message, None]] = [(Message("user", "payment capture bug"), None)]
    for n in range(1, 6):
        messages.append((Message("assistant", f"answer {n}"), None))
        messages.append((Message("user", f"question {n}"), None))
    messages.append((Message("assistant", "answer 6"), None))
    return messages


async def test_ac5_fork_copies_the_session_and_continues_in_the_copy(
    make_app: AppFactory, save_session: SaveSession
) -> None:
    """AC5 (R5, R6, NFR1): a fork makes a second file with the same messages, leaves the original bytes alone,
    is announced, lists both titles, and takes the next message itself."""
    original = save_session(_twelve_messages())
    before = original.read_bytes()
    app = make_app([REPLY], start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/fork")
        await settled(app)
        assert _has(app, 'Forked "payment capture bug" into a new session (12 messages)')

        files = _sessions()
        assert len(files) == 2
        assert original.read_bytes() == before
        fork = next(p for p in files if p != original)
        assert fork.stem != original.stem

        rows = await _open_picker(app, pilot)
        assert any(row.startswith("payment capture bug (fork)") for row in rows)
        assert any(row.startswith("payment capture bug") and "(fork)" not in row for row in rows)

        await type_and_send(pilot, "next one")
        await settled(app)
        assert '"content":"next one"' in fork.read_text()
        assert '"content":"next one"' not in original.read_text()


async def test_ac6_after_a_fork_the_copy_keeps_todos_usage_and_model_but_no_turns(
    make_app: AppFactory, tmp_path: Path
) -> None:
    """AC6 (R7): transcript, to-do panel and usage totals carry over; the model is unchanged; the SessionStart hook
    runs once as `switch`; /undo and /diff have nothing."""
    runner = FakeRunner()
    hooks = Hooks(
        entries=(HookEntry("SessionStart", "hello", None, 60.0, "global"),),
        warnings=(),
        runner=runner,
        project_active=lambda: False,
        workspace=tmp_path.resolve(),
    )
    todo_call = ToolCallEvent(ToolCall("t1", "todo", {"items": [{"content": "write tests", "status": "in_progress"}]}))
    app = make_app([[todo_call, Done(100, 20)], REPLY], hooks=hooks)
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "plan the work")
        await settled(app)
        await pilot.pause()

        entries_before = (
            [e.text for e in app.query(UserEntry)],
            [e.text for e in app.query(AssistantEntry)],
            [e.label for e in app.query(ToolEntry)],
        )
        todos_before = app.query_one(TodoPanel).plain
        assert "write tests" in todos_before
        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        usage_before = app.screen.query_one("#usage", Static).render().plain  # ty: ignore[unresolved-attribute]
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, UsageScreen))
        model_before = app.port.model
        sources_before = [c[1]["source"] for c in runner.calls]

        await type_and_send(pilot, "/fork")
        await settled(app)
        assert _has(app, "into a new session (3 messages)")

        assert (
            [e.text for e in app.query(UserEntry)],
            [e.text for e in app.query(AssistantEntry)],
            [e.label for e in app.query(ToolEntry)],
        ) == entries_before
        assert app.query_one(TodoPanel).plain == todos_before
        assert app.port.model == model_before
        assert [c[1]["source"] for c in runner.calls] == [*sources_before, "switch"]

        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        usage_after = app.screen.query_one("#usage", Static).render().plain  # ty: ignore[unresolved-attribute]

        def tokens(text: str) -> list[str]:
            return [line for line in text.splitlines() if line.startswith(("Input tokens", "Output tokens", "Total"))]

        assert tokens(usage_after) == tokens(usage_before)
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, UsageScreen))

        await type_and_send(pilot, "/undo")
        await pilot.pause()
        assert _has(app, "Nothing to undo")
        await type_and_send(pilot, "/diff")
        await pilot.pause()
        assert _has(app, "Nothing to diff")


async def test_ac7_fork_with_nothing_to_fork_and_with_an_argument(make_app: AppFactory) -> None:
    """AC7 (R8): /fork on a new session, and /fork with an argument, both create nothing."""
    app = make_app([])
    async with app.run_test() as pilot:
        await settled(app)
        assert _sessions() == []

        await type_and_send(pilot, "/fork")
        await pilot.pause()
        assert _has(app, "Nothing to fork: this session has no messages yet")
        assert _sessions() == []

        await type_and_send(pilot, "/fork now")
        await pilot.pause()
        assert _has(app, "/fork takes no arguments")
        assert _sessions() == []


def _gate_latest(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
    """Block `SessionStore.latest` (it runs in a thread) until released, as in test_resume."""
    entered, release = threading.Event(), threading.Event()
    real = SessionStore.latest

    def gated(self: SessionStore):
        entered.set()
        assert release.wait(5.0), "the test never released the store"
        return real(self)

    monkeypatch.setattr(SessionStore, "latest", gated)
    return entered, release


async def test_ac8_both_commands_are_refused_while_busy_and_while_loading(
    make_app: AppFactory, save_session: SaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC8 (R9): during a turn and during a session load, /rename and /fork show the busy line and write nothing."""
    gate = Gate()
    original = save_session(chat("why is test_capture failing", "ok"))
    entered, release = _gate_latest(monkeypatch)
    app = make_app([[gate, *REPLY]], start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await until(pilot, entered.is_set)
        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()
        assert len([n for n in _notices(app) if "busy" in n and "a session is loading" in n]) == 2
        release.set()
        await settled(app)
        await type_and_send(pilot, "/rename")  # neither command took effect while loading
        await pilot.pause()
        assert _has(app, 'This session is titled "why is test_capture failing" (usage: /rename <new title>)')

        await type_and_send(pilot, "slow")
        await reached(gate)
        before = original.read_bytes()  # the turn's own message is saved by now; nothing more may be added
        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()
        assert _has(app, "busy — press Esc to interrupt, then /rename")
        assert _has(app, "busy — press Esc to interrupt, then /fork")
        assert original.read_bytes() == before
        assert _sessions() == [original]

        gate.release.set()
        await settled(app)


async def test_ac9_help_suggestions_and_a_clashing_custom_command(
    make_app: AppFactory, save_session: SaveSession, tmp_path: Path
) -> None:
    """AC9 (R10): /help lists both, `/re` and `/fo` offer them, and a custom rename.md is skipped as a built-in."""
    folder = tmp_path / ".agent" / "commands"
    folder.mkdir(parents=True)
    (folder / "rename.md").write_text("Rename $ARGUMENTS\n")
    commands = load_commands(tmp_path.resolve(), set(BUILTINS))
    save_session(chat("first question", "first answer"))
    app = make_app(start=StartChoice("continue"), commands=commands)
    async with app.run_test() as pilot:
        await settled(app)
        await until(pilot, lambda: any("/rename is a built-in command; skipped" in n for n in _notices(app)))

        await type_and_send(pilot, "/help")
        await pilot.pause()
        assert _has(app, "/rename") and _has(app, "name this session (/rename <title>)")
        assert _has(app, "/fork") and _has(app, "fork this session into a new one")

        for prefix, wanted in (("/re", "/rename"), ("/fo", "/fork")):
            app.query_one(ChatInput).text = ""
            await pilot.press(*prefix)
            await until(pilot, lambda: app.query_one(CommandSuggestions).is_open)
            popup = app.query_one(CommandSuggestions)
            offered = [str(popup.get_option_at_index(i).prompt) for i in range(popup.option_count)]
            assert any(wanted in text for text in offered)
            await pilot.press("escape")
            await pilot.pause()

        app.query_one(ChatInput).text = ""
        await type_and_send(pilot, "/rename payment capture bug")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "payment capture bug"')


async def test_ac10_both_commands_are_refused_in_shared_mode(serve) -> None:
    """AC10 (R11): in --shared, /rename and /fork show the not-available warning and change nothing."""
    from cli.tui.remote import RemotePort

    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        port = app.port
        assert isinstance(port, RemotePort)
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        assert await port.list_sessions() == []

        await type_and_send(pilot, "/rename x")
        await pilot.pause()
        await type_and_send(pilot, "/fork")
        await pilot.pause()

        assert sum(NOT_SHARED in n for n in _notices(app)) >= 2
        assert await port.list_sessions() == []
        assert served.provider.requests == []


async def test_ac11_a_fork_that_cannot_be_written_keeps_the_original_session(
    make_app: AppFactory, save_session: SaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC11 (R12, NFR1): when the copy cannot be written, an error is shown, no new file exists, and the app stays."""
    original = save_session(chat("why is test_capture failing", "ok"))
    before = original.read_bytes()
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        users_before = [e.text for e in app.query(UserEntry)]
        session_before = app.port.session_id

        def broken(src: object, dst: object) -> None:
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(os, "link", broken)
        await type_and_send(pilot, "/fork")
        await settled(app)

        assert _has(app, "Could not fork the session:")
        assert _sessions() == [original]
        assert original.read_bytes() == before
        assert app.port.session_id == session_before
        assert [e.text for e in app.query(UserEntry)] == users_before


async def test_ac12_titles_are_plain_text_and_the_fork_file_is_mode_0600(
    make_app: AppFactory, save_session: SaveSession, tmp_path: Path
) -> None:
    """AC12 (NFR2): `[b]bold[/b]` is shown literally and not bold, an escape sequence is written out, mode 0600."""
    save_session(chat("first question", "first answer"))
    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/rename [b]bold[/b]")
        await pilot.pause()
        assert _has(app, 'Renamed this session to "[b]bold[/b]"')

        await type_and_send(pilot, "/sessions")
        await until(pilot, lambda: isinstance(app.screen, SessionPicker))
        options = app.screen.query_one(OptionList)
        row = next(options.get_option_at_index(i).prompt for i in range(options.option_count))
        assert isinstance(row, Text)
        assert row.plain.startswith("[b]bold[/b]")
        assert all("bold" not in str(span.style) for span in row.spans)
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, SessionPicker))

        app.query_one(ChatInput).text = "/rename bad\x1b[31mred"
        await pilot.press("enter")
        await pilot.pause()
        notices = _notices(app)
        assert any("\\x1b" in n for n in notices)
        assert not any("\x1b" in n for n in notices)

        await type_and_send(pilot, "/fork")
        await settled(app)
        infos = _store(tmp_path).list()
        fork = next(i for i in infos if i.id == app.port.session_id)
        assert stat.S_IMODE(fork.path.stat().st_mode) == 0o600
