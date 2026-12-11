"""The apply dialog of the `tasks` tool. Fail-safe: nothing is ticked at first, and Escape (or Skip) applies nothing.

None is ticked by default on purpose: applying writes into the user's workspace, so it takes a deliberate tick per
job. Every description and file name comes from the model or its children: they are escaped and drawn as `Text`."""

from __future__ import annotations

from typing import ClassVar

from engine.approval import ApplyJob, ApplyRequest
from rich.text import Text
from sdk.text import escape_display
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Label, Static

MAX_ROWS = 200  # file rows shown per job


def job_label(job: ApplyJob) -> Text:
    text = f"job {job.number}: {escape_display(job.description)}"
    if job.status != "done":
        text += f" ({escape_display(job.status)})"
    return Text(text)


def job_files(job: ApplyJob) -> Text:
    rows = [f"  {escape_display(row)}" for row in job.files[:MAX_ROWS]]
    if len(job.files) > MAX_ROWS:
        rows.append(f"  and {len(job.files) - MAX_ROWS} more files")
    return Text("\n".join(rows) or "  no files")


class ApplyTasksScreen(ModalScreen[tuple[str, ...]]):
    DEFAULT_CSS = """
    ApplyTasksScreen { align: center middle; }
    ApplyTasksScreen > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 0 1;
    }
    ApplyTasksScreen Label { width: 100%; }
    ApplyTasksScreen #jobs { height: auto; max-height: 20; }
    ApplyTasksScreen .files { color: $text-muted; padding-left: 3; }
    ApplyTasksScreen Horizontal { height: auto; }
    ApplyTasksScreen Button { margin-right: 2; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "skip", "Skip", show=False, id="dialog.close")]
    AUTO_FOCUS = "Checkbox"

    def __init__(self, request: ApplyRequest) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(Text("Apply these jobs to the workspace?", "bold"), id="title")
            yield Label(Text("Tick the jobs to apply. A file edited since the copy was made is skipped."))
            with VerticalScroll(id="jobs"):
                for job in self.request.jobs:
                    yield Checkbox(job_label(job), False, id=f"job-{job.number}")
                    yield Static(job_files(job), classes="files", id=f"files-{job.number}")
            with Horizontal():
                yield Button("Apply", id="apply", variant="warning")
                yield Button("Skip", id="skip")

    def chosen(self) -> tuple[str, ...]:
        ticked = {box.id for box in self.query(Checkbox) if box.value}
        return tuple(job.id for job in self.request.jobs if f"job-{job.number}" in ticked)

    @on(Button.Pressed, "#apply")
    def _apply(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(self.chosen())

    @on(Button.Pressed, "#skip")
    def _skip(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(())

    def action_skip(self) -> None:
        self.dismiss(())
