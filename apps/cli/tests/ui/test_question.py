"""The `ask_user` dialog: what answers it, what never does, and what the transcript and the session keep."""

from __future__ import annotations

import asyncio
import time

import pytest
from engine.questions import Questions
from engine.testing.fakes import Gate
from engine.testing.helpers import assert_calls_answered
from sdk.provider import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from textual import events
from textual.containers import Vertical
from textual.pilot import Pilot
from textual.widgets import Input, OptionList, Static

from src.ui import StartChoice
from src.ui.app import AgentApp
from src.ui.screens.question import QuestionScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import ToolEntry

from .conftest import AppFactory, reached, scripted, settled, type_and_send, until

OK: list[ProviderEvent] = [TextDelta("ok"), Done(1, 1)]
DECLINED = "The user declined to answer. Go on with your best judgment."


def asks(*options: str, question: str = "Which database?") -> list[ProviderEvent]:
    args: dict[str, object] = {"question": question}
    if options:
        args["options"] = list(options)
    return [ToolCallEvent(ToolCall("q1", "ask_user", args)), Done(1, 1)]


async def opened(pilot: Pilot, app: AgentApp, *, guarded: bool = False) -> QuestionScreen:
    """The dialog, mounted and focused; unless `guarded`, with the guard against stray keys over."""

    def ready() -> bool:
        screen = app.screen
        return isinstance(screen, QuestionScreen) and screen.is_mounted and isinstance(screen.focused, OptionList | Input)

    await until(pilot, ready)
    if not guarded:
        app._keys_ignored_until = 0.0
    screen = app.screen
    assert isinstance(screen, QuestionScreen)
    return screen


async def paste(pilot: Pilot, app: AgentApp, text: str) -> None:
    """What the terminal sends for a paste."""
    app.post_message(events.Paste(text))
    await pilot.pause()


def result(app: AgentApp) -> str:
    """The tool result the turn's next request holds."""
    messages = scripted(app).requests[-1][0]
    assert_calls_answered(messages)
    return next(m.content for m in messages if m.role == "tool")


def shown(app: AgentApp) -> str:
    (entry,) = app.query(ToolEntry)
    return str(entry.title)


async def test_a_picked_option_is_the_result_and_the_transcript_shows_both_also_after_a_resume(make_app: AppFactory) -> None:
    # Bug caught: the wrong option is returned, or the question and answer are gone once the session is loaded again.
    app = make_app([asks("SQLite", "Postgres"), OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await opened(pilot, app)
        await pilot.press("down", "down", "enter")
        await settled(app)
        assert result(app) == "The user answered: Postgres"
        assert "Which database?" in shown(app) and "Postgres" in shown(app)
    resumed = make_app(start=StartChoice("continue"), questions=Questions())
    async with resumed.run_test() as pilot:
        await settled(resumed)
        await until(pilot, lambda: bool(resumed.query(ToolEntry)))
        assert "Which database?" in shown(resumed) and "Postgres" in shown(resumed)


async def test_another_answer_is_typed_and_a_blank_one_keeps_the_dialog_open(make_app: AppFactory) -> None:
    # Bug caught: "Type another answer" returns its own label, or an empty answer is sent to the model; on a small
    # terminal a long question pushes the answer box off the dialog; a pasted answer loses all but its first line.
    options = [f"{n} " + "option " * 28 for n in range(4)]
    app = make_app([asks(*options, question="why " * 250), OK], questions=Questions())
    async with app.run_test(size=(80, 24)) as pilot:
        await type_and_send(pilot, "go")
        screen = await opened(pilot, app)
        await pilot.press("down", "down", "down", "down", "down", "enter", "space", "enter")
        await pilot.pause()
        assert app.screen is screen
        dialog = screen.query_one(Vertical).content_region
        for part in (screen.query_one(OptionList), screen.query_one(Input)):
            assert part.region.height > 0 and dialog.contains_region(part.region), (part, part.region, dialog)
        await paste(pilot, app, "my\r\nsql\n")
        await pilot.press("enter")
        await settled(app)
        assert result(app) == "The user answered: my sql"


async def test_escape_skips_the_question_the_turn_goes_on_and_the_input_text_stays(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: Esc interrupts the turn as in the approval dialog, or the dialog takes the text being written; typing
    # or a paste meant for the chat reaches the answer box as soon as a fixed time is over.
    monkeypatch.setattr("src.ui.app.KEY_GUARD", 1000.0)  # the guard never ends by itself here
    gate = Gate()
    app = make_app([[gate, *asks()], OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        app.query_one(ChatInput).text = "half written"  # there when the question arrives
        gate.release.set()
        await opened(pilot, app, guarded=True)
        box = app.screen.focused
        assert isinstance(box, Input)  # no options: the answer can be typed at once
        await pilot.press("p", "enter")
        for stray in (lambda: pilot.press("o"), lambda: paste(pilot, app, "now")):
            app._keys_ignored_until = time.monotonic() + 5  # the guard is nearly over
            await stray()
            await pilot.pause()
            assert app._keys_ignored_until > time.monotonic() + 500  # it starts again
        assert box.value == "" and len(scripted(app).requests) == 1
        app._keys_ignored_until = 0.0  # a pause
        await pilot.press("escape")
        await settled(app)
        assert result(app) == DECLINED and len(scripted(app).requests) == 2
        assert app.query_one(ChatInput).text == "half written"


async def test_one_enter_as_the_dialog_opens_answers_nothing(make_app: AppFactory) -> None:
    # Bug caught: the first option is preselected, so an Enter meant for the input box picks it.
    app = make_app([asks("SQLite", "Postgres"), OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        screen = await opened(pilot, app)
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is screen and len(scripted(app).requests) == 1
        await pilot.press("escape")
        await settled(app)


async def test_the_question_and_options_are_shown_literally_never_as_markup_or_escape_codes(make_app: AppFactory) -> None:
    # Bug caught: the model's text styles or moves the terminal, or its line breaks are lost.
    app = make_app([asks("[red]a[/]", "b\x1b[31m", question="[bold]why[/]\n\x1b]0;x\x07now"), OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        screen = await opened(pilot, app)
        question = screen.query_one("#question", Static).visual
        options = screen.query_one(OptionList)
        texts = [str(options.get_option_at_index(i).prompt) for i in range(2)]
        assert str(question) == "[bold]why[/]\n\\x1b]0;x\\x07now"
        assert texts == ["[red]a[/]", "b\\x1b[31m"]
        await pilot.press("escape")
        await settled(app)


async def test_ctrl_c_on_a_question_closes_it_and_interrupts_the_turn(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the dialog stays up for a turn that no longer runs, the call is left without a result, or the guard
    # against stray keys swallows ctrl+c.
    monkeypatch.setattr("src.ui.app.KEY_GUARD", 1000.0)
    app = make_app([asks("a", "b"), OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await opened(pilot, app, guarded=True)
        await pilot.press("ctrl+c")
        await settled(app)
        await until(pilot, lambda: not isinstance(app.screen, QuestionScreen))
        assert_calls_answered(app.agent.history)
        assert len(scripted(app).requests) == 1


async def test_quitting_on_a_question_leaves_a_session_that_resumes_with_a_valid_history(make_app: AppFactory) -> None:
    # Bug caught: the saved reply has a call with no result, or the quit is recorded as an answer or a skip.
    app = make_app([asks("a", "b"), OK], questions=Questions())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await opened(pilot, app)
        app.exit()
    assert len(scripted(app).requests) == 1
    resumed = make_app(start=StartChoice("continue"), questions=Questions())
    async with resumed.run_test() as pilot:
        await settled(resumed)
        await until(pilot, lambda: bool(resumed.agent.history))
        history: list[Message] = resumed.agent.history
        assert_calls_answered(history)
        (answer,) = [m.content for m in history if m.role == "tool"]
        assert "declined" not in answer and "answered" not in answer
    gate = Gate()
    late = make_app([[gate, *asks()], OK], questions=Questions())
    async with late.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        late.exit()
        gate.release.set()  # the question arrives while the app is quitting
        for _ in range(20):
            await asyncio.sleep(0)
    await late.host.idle()  # the cancelled turn's cleanup runs on its own
    assert len(scripted(late).requests) == 1
    assert_calls_answered(late.agent.history)
    assert not any("declined" in m.content for m in late.agent.history if m.role == "tool")
