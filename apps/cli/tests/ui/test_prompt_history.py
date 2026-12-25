"""Recall in the box with Up and Down, what is recorded, and that the disk never holds up a prompt."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta

from src.ui.app import AgentApp
from src.ui.history import PromptHistory
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.command_suggestions import CommandSuggestions
from src.ui.widgets.path_suggestions import PathSuggestions
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, scripted, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]


def _history(*texts: str) -> PromptHistory:
    history = PromptHistory(None, str)
    for text in texts:
        history.add(text)
    return history


def _box(app: AgentApp) -> ChatInput:
    return app.query_one(ChatInput)


async def test_up_recalls_and_a_recalled_prompt_is_sent_as_a_new_one(make_app: AppFactory) -> None:
    # Bug caught: Up does nothing, or sending a recalled prompt moves or changes the stored one (AC1).
    app = make_app([REPLY, REPLY, REPLY])
    async with app.run_test() as pilot:
        for text in ("aaa", "bbb"):
            await type_and_send(pilot, text)
            await settled(app)
        await pilot.press("up", "up")
        assert _box(app).text == "aaa" and _box(app).cursor_location == (0, 3)
        await pilot.press("enter")
        await settled(app)

        assert scripted(app).requests[-1][0][-1].content == "aaa"
        await pilot.press("up", "up")
        assert _box(app).text == "bbb"


async def test_down_past_the_newest_brings_back_the_draft_and_an_edit_ends_browsing(make_app: AppFactory) -> None:
    # Bug caught: the half-typed message is lost, or Down overwrites an edited recalled prompt (AC2, R3).
    app = make_app(history=_history("earlier", "later"))
    async with app.run_test() as pilot:
        await pilot.press(*"half", "up", "up", "down", "down")
        assert _box(app).text == "half"

        await pilot.press("up", "x", "down")
        assert _box(app).text == "laterx"
        await pilot.press("up", "down")
        assert _box(app).text == "laterx"


async def test_a_message_put_back_over_a_recall_joins_the_draft_not_the_recalled_prompt(make_app: AppFactory) -> None:
    # Bug caught: the half-typed message is dropped and the recalled prompt is in the box (and can be sent) twice (R3).
    app = make_app(history=_history("earlier"))
    async with app.run_test() as pilot:
        box = _box(app)
        await pilot.press(*"half", "up")
        app._restore_draft("refused")
        await pilot.pause()
        assert box.text == "refused\nhalf" and box.recalled is None and not app.prompts.browsing
        await pilot.press("up", "up", "down")
        assert box.text == "refused\nhalf"

        box.clear()
        await pilot.press("up", "x")  # an edited recall is the user's own text
        app._restore_draft("refused")
        assert box.text == "refused\nearlierx"


async def test_up_and_down_only_move_the_cursor_between_rows(make_app: AppFactory) -> None:
    # Bug caught: Up on a middle row (or a wrapped continuation) replaces the text (AC3).
    for draft in ("one\ntwo\nthree", "word " * 50):  # three rows, and one wrapped line
        app = make_app(history=_history("earlier"))
        async with app.run_test() as pilot:
            box = _box(app)
            box.load_text(draft)
            box.move_cursor(box.document.end)
            await pilot.pause()
            rows = box.wrapped_document.height
            assert rows >= 3

            await pilot.press("up", "down")
            assert box.text == draft
            for _ in range(rows - 1):
                await pilot.press("up")
            assert box.text == draft
            await pilot.press("up")
            assert box.text == "earlier"


async def test_open_lists_keep_up_and_down_and_a_recall_opens_none(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: history steals the list's keys, or a recalled command or path opens a list that traps Up (AC4).
    (tmp_path / "notes.txt").write_text("x")
    app = make_app(history=_history("@notes", "/usage"))
    async with app.run_test() as pilot:
        await settled(app)
        commands, paths = app.query_one(CommandSuggestions), app.query_one(PathSuggestions)
        await pilot.press("slash", "up", "down")
        assert commands.is_open and _box(app).text == "/"

        await pilot.press("backspace", "up")
        assert _box(app).text == "/usage" and not commands.is_open and not paths.is_open
        await pilot.press("up")
        await pilot.pause()
        assert _box(app).text == "@notes" and not paths.is_open
        await pilot.press("down")
        await pilot.pause()
        assert _box(app).text == "/usage" and not commands.is_open

        await pilot.press("backspace")
        assert commands.is_open


async def test_everything_sent_with_enter_is_recalled_newest_first(make_app: AppFactory) -> None:
    # Bug caught: commands, `!cmd` or a mid-turn message are not recorded, or blanks and repeats are (AC5).
    gate = Gate()
    app = make_app([[gate, *REPLY], REPLY])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/usage")
        await pilot.press("escape")
        await type_and_send(pilot, "!true")
        await settled(app)
        await type_and_send(pilot, "message")
        await reached(gate)
        await type_and_send(pilot, "steer")
        await type_and_send(pilot, "steer")
        await type_and_send(pilot, "   ")
        box = _box(app)
        box.clear()
        await pilot.pause()
        seen = []
        for _ in range(5):
            await pilot.press("up")
            seen.append(box.text)

        assert seen == ["steer", "message", "!true", "/usage", "/usage"]
        gate.release.set()
        await settled(app)


async def test_saved_prompts_are_loaded_at_launch_and_a_failed_write_warns_once(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # Bug caught: the file is never read by the app, or a write failure is silent or repeated (AC6, NFR3).
    path = tmp_path / "h" / "prompts.history"
    path.parent.mkdir()
    path.write_text(json.dumps({"v": 1, "text": "yesterday"}) + "\n")
    calls: list[str] = []

    def redact(text: str) -> str:
        calls.append(text)
        raise RuntimeError("no")

    app = make_app([REPLY, REPLY], history=PromptHistory(path, redact))
    async with app.run_test() as pilot:
        await settled(app)
        await pilot.press("up")
        assert _box(app).text == "yesterday"
        _box(app).clear()
        for text in ("one", "two"):
            await type_and_send(pilot, text)
            await settled(app)
        await until(pilot, lambda: len(calls) == 2)
        await pilot.pause()

        warned = [e.text for e in app.query(NoticeEntry) if "prompt history" in e.text]
        assert len(warned) == 1


async def test_a_blocked_write_holds_up_neither_the_turn_nor_up(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the write runs on the event loop, so Enter waits for the disk (NFR4).
    release = threading.Event()

    def slow(text: str) -> str:
        release.wait(10)
        return text

    path = tmp_path / "h" / "prompts.history"
    app = make_app([REPLY], history=PromptHistory(path, slow))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await settled(app)
        assert scripted(app).requests and not release.is_set() and not path.exists()
        await pilot.press("up")
        assert _box(app).text == "go"
        release.set()

    assert path.exists()  # the quit waited for the write
