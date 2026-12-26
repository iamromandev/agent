"""The find bar: opening and leaving it, what it finds and marks, jumping between the user's messages."""

from __future__ import annotations

import pytest
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolResult
from textual.pilot import Pilot

from src.ui.app import AgentApp
from src.ui.history import PromptHistory
from src.ui.screens.sessions import SessionPicker
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.find_bar import FindBar, FindInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.terminal import TerminalView
from src.ui.widgets.transcript import ToolEntry, Transcript
from tests.ui.conftest import AppFactory, choose, dialog, reached, settled, type_and_send, until
from tests.ui.test_scrolling import fill, following, shown


def marked(app: AgentApp) -> list:
    return list(app.query_one(Transcript).query(".found"))


async def press(pilot: Pilot, *keys: str) -> None:
    await pilot.press(*keys)
    await pilot.pause(0.15)  # the reveal waits for the layout


async def find(pilot: Pilot, text: str = "") -> FindBar:
    await press(pilot, "ctrl+f")
    await press(pilot, *text)
    return pilot.app.query_one(FindBar)


async def test_esc_gives_back_the_view_and_the_box_and_enter_stays_while_the_turn_goes_on(make_app: AppFactory) -> None:
    # Bug caught: Esc in the bar interrupts the turn, loses the recall in progress, or does not return to the view.
    gate = Gate()
    history = PromptHistory(None, str)
    history.add("an earlier prompt")
    app = make_app([[TextDelta("working"), gate, Done(1, 1)]], history=history)
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript, chat = app.query_one(Transcript), app.query_one(ChatInput)
        await transcript.add_notice("info", "the needle")
        await fill(app)
        await type_and_send(pilot, "go")
        await reached(gate)
        await following(pilot, transcript)
        await press(pilot, "up")
        assert chat.text == "go" and history.browsing
        cursor = chat.cursor_location

        bar = await find(pilot, "needle")
        assert bar.display and bar.count == "1/1" and not transcript.at_end()
        await press(pilot, "escape")
        assert not bar.display and app.focused is chat
        assert (chat.text, chat.cursor_location, chat.recalled, history.browsing) == ("go", cursor, "go", True)
        await following(pilot, transcript)  # it was following, and does again
        assert app.port.turn_active and not marked(app)

        transcript.scroll_to(y=20, animate=False, immediate=True)
        await pilot.pause(0.15)
        read = shown(app)
        await find(pilot, "needle")
        assert shown(app) != read
        await press(pilot, "escape")
        assert shown(app) == read  # back to where the user was reading
        transcript.to_bottom()
        await following(pilot, transcript)

        await find(pilot, "needle")
        app.set_focus(transcript)  # a click into the conversation: Esc is still the bar's
        await press(pilot, "escape")
        assert not bar.display and app.focused is chat and app.port.turn_active

        await find(pilot, "needle")
        found = shown(app)
        await press(pilot, "enter")
        assert not bar.display and app.focused is chat and app.port.turn_active
        await transcript.write_assistant("more\n\n" * 5)
        await pilot.pause(0.2)
        assert [line for line in shown(app) if "needle" in line] == [line for line in found if "needle" in line]
        gate.release.set()
        await settled(app)


async def test_every_kind_of_entry_is_counted_and_reached_from_newest_to_oldest(make_app: AppFactory) -> None:
    # Bug caught: a kind of entry is not searched, a new match moves the view, or a removal jumps to the newest.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await transcript.add_user("a NEEDLE from me", label="/fix (global)")
        await fill(app, 30)
        await transcript.write_assistant("some **Needle** here")
        await transcript.end_assistant()
        await transcript.add_notice("warn", "needle noted")
        await transcript.add_tool("one", "grep needle")
        folded = await transcript.add_tool("two", "bash")
        await folded.finish(ToolResult("x\nthe nEeDlE\n", summary="2 lines"), None, False)
        await following(pilot, transcript)
        entries = [e for e in transcript.entries() if "needle" in e.folded()]

        bar = await find(pilot, "needle")
        reached_ = [(bar.count, marked(app))]
        for _ in range(5):
            await press(pilot, "up")
            reached_.append((bar.count, marked(app)))
        assert reached_ == [(f"{n}/5", [entries[n - 1]]) for n in (5, 4, 3, 2, 1, 1)]
        assert any("NEEDLE" in line for line in shown(app))
        await press(pilot, "down")
        assert marked(app) == [entries[1]]

        before = shown(app)
        await transcript.write_assistant("another needle")
        await transcript.end_assistant()
        await until(pilot, lambda: bar.count == "2/6")
        assert marked(app) == [entries[1]] and shown(app) == before
        await entries[1].remove()
        await until(pilot, lambda: marked(app) == [entries[0]])

        await press(pilot, *"zzz")
        assert bar.count == "no matches" and not marked(app)
        before = shown(app)
        await transcript.add_notice("info", "needlezzz at last")
        await until(pilot, lambda: bar.count == "1/1")
        await pilot.pause(0.15)
        assert [e.copy_text() for e in marked(app)] == ["needlezzz at last"] and shown(app) == before
        await press(pilot, "up")  # already at the oldest: it is shown again
        assert any("needlezzz at last" in line for line in shown(app))


async def test_a_match_deep_in_a_folded_tool_opens_it_and_moving_on_folds_it_again(make_app: AppFactory) -> None:
    # Bug caught: the tool stays folded or open, or the view shows its top instead of line 300.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await transcript.add_notice("info", "needle first")
        tool = await transcript.add_tool("one", "bash")
        output = "\n".join("here is the needle" if n == 300 else f"output {n}" for n in range(1, 401))
        await tool.finish(ToolResult(output, summary="400 lines"), None, False)
        await fill(app)
        await following(pilot, transcript)
        assert tool.collapsed

        def in_view() -> bool:
            return any("here is the needle" in line for line in shown(app))

        await find(pilot, "needle")
        assert not tool.collapsed and in_view()
        await press(pilot, "up")
        assert tool.collapsed
        await press(pilot, "down")
        assert not tool.collapsed and in_view()
        await press(pilot, "escape")
        assert tool.collapsed
        await find(pilot, "needle")
        await press(pilot, "enter")
        assert not tool.collapsed and in_view()  # what Enter keeps, stays open


async def test_with_nothing_typed_up_and_down_step_through_the_users_messages(make_app: AppFactory) -> None:
    # Bug caught: the jump starts at the wrong message, or Down past the newest does not follow again.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        for n in (1, 2, 3):
            await transcript.add_user(f"message {n}")
            transcript.close_turn()
            await fill(app, 20)
        await following(pilot, transcript)

        await find(pilot)
        assert not marked(app)
        await press(pilot, "up")
        await press(pilot, "up")
        assert [e.copy_text() for e in marked(app)] == ["message 2"]
        assert any("message 2" in line for line in shown(app))
        await press(pilot, "down")
        assert [e.copy_text() for e in marked(app)] == ["message 3"]
        await press(pilot, "down")
        assert not marked(app) and transcript.at_end()
        await press(pilot, "enter")  # the bar held it there; closed at the end, it follows
        await transcript.add_notice("info", "the last words")
        await following(pilot, transcript)


async def test_in_a_small_window_the_bar_leaves_the_input_and_a_dialog_over_it_gives_it_back(
    make_app: AppFactory,
) -> None:
    # Bug caught: the bar pushes the input off the screen, or keeps the keys from an approval opened over it.
    gate = Gate()
    bash = ToolCallEvent(ToolCall("b1", "bash", {"command": "true"}))
    app = make_app([[gate, bash, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]])
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await fill(app)
        await press(pilot, "/", "m")
        chat = app.query_one(ChatInput)
        assert chat.popup_open
        await press(pilot, "ctrl+f")
        assert not chat.popup_open  # the find key closes a suggestion list
        await press(pilot, "escape")
        chat.clear()
        await type_and_send(pilot, "go")
        await reached(gate)
        bar = await find(pilot, "line")
        mode = app.port.mode
        await press(pilot, "tab", "shift+tab")
        assert bar.display and isinstance(app.focused, FindInput) and app.port.mode is mode
        hints = app.query_one(KeyHints)
        assert 0 < bar.region.y < chat.region.y < hints.region.y < 24
        assert bar.region.height == 1
        assert hints.plain == "↑↓ older/newer · enter stay · esc back · ctrl+y copy"
        gate.release.set()
        await dialog(pilot)
        screen = app.screen
        await press(pilot, "ctrl+f")
        assert app.screen is screen  # never over a dialog
        await choose(pilot, "once")
        await settled(app)
        assert bar.display and isinstance(app.focused, FindInput)
        assert app.query_one(ToolEntry).finished


async def test_esc_right_after_a_step_is_not_undone_by_the_late_reveal(make_app: AppFactory) -> None:
    # Bug caught: the scroll to the match waits for the layout and runs after Esc gave the view back.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await transcript.add_notice("info", "needle one")
        await transcript.add_notice("info", "needle two")
        await fill(app)
        await following(pilot, transcript)
        await find(pilot, "needle")
        app.on_find_input_step(FindInput.Step(-1))  # both before the next layout, as keys in one burst
        app.on_find_input_cancelled(FindInput.Cancelled())
        await pilot.pause(0.3)
        assert transcript.at_end()


@pytest.mark.parametrize("kind", ["code", "list"])
async def test_a_match_deep_in_a_tall_reply_block_is_scrolled_to(make_app: AppFactory, kind: str) -> None:
    # Bug caught: the view shows the top of the block, and the match is screens below it.
    rows = ["here is the needle" if n == 80 else f"row {n}" for n in range(1, 101)]
    source = "```\n" + "\n".join(rows) + "\n```" if kind == "code" else "\n".join(f"- {row}" for row in rows)
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await transcript.write_assistant(source)
        await transcript.end_assistant()
        await fill(app)
        await pilot.pause(0.3)
        await find(pilot, "needle")
        await until(pilot, lambda: any("here is the needle" in line for line in shown(app)))


async def test_ctrl_f_in_a_terminal_is_the_terminals(make_app: AppFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the find key is taken from the shell or the program in it.
    app = make_app(terminals=True)
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await press(pilot, "ctrl+t")
        await until(pilot, lambda: isinstance(app.focused, TerminalView))
        view = app.focused
        assert isinstance(view, TerminalView)
        written: list[bytes] = []
        monkeypatch.setattr(view.terminal, "write", written.append)
        await press(pilot, "ctrl+f")
        assert b"\x06" in written and app.focused is view and not app.query_one(FindBar).display


@pytest.mark.parametrize("command", ["/new", "/sessions"])
async def test_a_new_or_another_session_closes_the_bar(make_app: AppFactory, command: str) -> None:
    # Bug caught: the bar stays over the emptied conversation with the old count.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await fill(app, 3)
        if command == "/sessions":  # a saved session to switch to
            await type_and_send(pilot, "an earlier session")
            await settled(app)
            await type_and_send(pilot, "/new")
            await settled(app)
        bar = await find(pilot, "line")
        await app._command(command)
        if command == "/sessions":
            await until(pilot, lambda: isinstance(app.screen, SessionPicker) and bool(app.screen.query("OptionList")))
            await press(pilot, "down", "enter")  # the earlier one
        await settled(app)
        assert not bar.display
