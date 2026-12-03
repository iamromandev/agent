"""The apply dialog of the `tasks` tool: tick jobs, Apply or Skip, Esc is Skip, text is never markup."""

from __future__ import annotations

from core.engine.approval import ApplyJob, ApplyRequest
from rich.text import Text
from src.tui.screens.apply_tasks import ApplyTasksScreen
from textual.app import App, ComposeResult
from textual.widgets import Checkbox, Static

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






def test_the_apply_dialog_is_one_of_the_screens_that_keep_the_apps_own_keys_out() -> None:
    from src.tui.app import DIALOGS

    assert ApplyTasksScreen in DIALOGS
