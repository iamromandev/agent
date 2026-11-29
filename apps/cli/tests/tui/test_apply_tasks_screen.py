"""The apply dialog of the `tasks` tool: tick jobs, Apply or Skip, Esc is Skip, text is never markup."""

from __future__ import annotations

import time

from core.engine.approval import ApplyDecision, ApplyJob, ApplyRequest
from core.host.asks import AskEvent
from rich.text import Text
from src.tui.screens.apply_tasks import ApplyTasksScreen
from textual.app import App, ComposeResult
from textual.widgets import Checkbox, Static

from tests.tui.conftest import AppFactory, until

JOBS = (
    ApplyJob(1, "ab12", "fix the parser", "done", ("M a.py +3 \u22121", "A b.py +2")),
    ApplyJob(2, "cd34", "write docs", "done", ("M README.md +1",)),
    ApplyJob(3, "ef56", "[bold red]tidy[/] \x1b[31mup", "step limit", ("D old.py \u22124", "A [red]x\x1b[0m.py +1")),
)


class Host(App[None]):
    def __init__(self, jobs: tuple[ApplyJob, ...] = JOBS) -> None:
        super().__init__()
        self.screen_under_test = ApplyTasksScreen(ApplyRequest(jobs))
        self.results: list[tuple[str, ...] | None] = []

    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        self.push_screen(self.screen_under_test, callback=self.results.append)


def _text(widget: Static) -> str:
    content = widget.content
    return content.plain if isinstance(content, Text) else str(content)


async def test_no_job_is_ticked_at_first_and_apply_returns_the_ticked_ids_in_job_order() -> None:
    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        boxes = list(app.screen.query(Checkbox))
        assert [b.value for b in boxes] == [False, False, False]

        await pilot.click("#job-3")
        await pilot.click("#job-1")
        await pilot.click("#apply")
        await pilot.pause()

    assert app.results == [("ab12", "ef56")]


async def test_skip_and_escape_both_choose_nothing_even_with_jobs_ticked() -> None:
    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click("#job-1")
        await pilot.click("#skip")
        await pilot.pause()
    assert app.results == [()]

    again = Host()
    async with again.run_test() as pilot:
        await pilot.pause()
        await pilot.click("#job-2")
        await pilot.press("escape")
        await pilot.pause()
    assert again.results == [()]


async def test_descriptions_and_file_names_are_shown_as_plain_escaped_text_never_markup() -> None:
    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        label = next(c for c in app.screen.query(Checkbox) if c.id == "job-3")
        rows = _text(app.screen.query_one("#files-3", Static))

    assert "[bold red]tidy[/]" in str(label.label)  # the brackets are text, not a style
    assert "\x1b" not in str(label.label) and "\\x1b" in str(label.label)
    assert "A [red]x\\x1b[0m.py +1" in rows and "\x1b" not in rows
    assert "step limit" in str(label.label)


async def test_keys_typed_as_the_dialog_opens_are_ignored_for_a_moment_and_escape_then_answers_skip(
    make_app: AppFactory,
) -> None:
    app = make_app([])
    answers: list[tuple[str, object]] = []
    async with app.run_test() as pilot:
        app.port.answer = lambda ask_id, answer: (answers.append((ask_id, answer)), "ok")[1]  # ty: ignore[invalid-assignment]
        app._on_ask(AskEvent("ask1", "apply", ApplyRequest(JOBS)))
        await until(pilot, lambda: isinstance(app.screen, ApplyTasksScreen))
        assert app._keys_ignored_until > time.monotonic()

        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, ApplyTasksScreen) and answers == []

        app._keys_ignored_until = 0.0  # the moment is over
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, ApplyTasksScreen))

    assert answers == [("ask1", ApplyDecision(()))]


async def test_ticking_jobs_and_pressing_apply_in_the_app_answers_the_ask_with_the_ticked_ids(
    make_app: AppFactory,
) -> None:
    app = make_app([])
    answers: list[tuple[str, object]] = []
    async with app.run_test() as pilot:
        app.port.answer = lambda ask_id, answer: (answers.append((ask_id, answer)), "ok")[1]  # ty: ignore[invalid-assignment]
        app._on_ask(AskEvent("ask1", "apply", ApplyRequest(JOBS)))
        await until(pilot, lambda: isinstance(app.screen, ApplyTasksScreen))
        app._keys_ignored_until = 0.0
        await pilot.pause()

        await pilot.click("#job-3")
        await pilot.click("#job-1")
        await pilot.click("#apply")
        await until(pilot, lambda: not isinstance(app.screen, ApplyTasksScreen))

    assert answers == [("ask1", ApplyDecision(("ab12", "ef56")))]


def test_the_apply_dialog_is_one_of_the_screens_that_keep_the_apps_own_keys_out() -> None:
    from src.tui.app import DIALOGS

    assert ApplyTasksScreen in DIALOGS
